"""
Plug-and-play Ray Attention adapter for `MOSS-Image` (`MOSS-Image-Base` & `MOSS-Image-SFT`,
`42`-layer Single-Stream Joint `[image, text]` Diffusion Transformer, `H = 24`, `D = 128`).

Zero external or host-framework dependencies — relies strictly on `torch` and relative
`ray_attn` modules so it drops cleanly into HuggingFace Diffusers (`MOSSImagePipeline` /
`MOSSImageTransformer`), standalone `pipeline_moss_image.py` loaders, or ComfyUI nodes.

Architecture & Optimization Map:
  1. Step-Invariant Text Refinement & Mask Compaction Cache (`ctx_lru`):
     `MOSSImageTransformer` projects Qwen3.5-9B embeddings (`4096 -> 3072`) and refines them
     through two dedicated Transformer blocks (`text_embedder`) using text-only RoPE that depends
     solely on valid prompt length. Caching compacted `context` and `text_embedder` outputs in an
     8-slot weakref-guarded LRU eliminates `aten::nonzero` boolean-mask CPU-GPU stalls and skips
     redundant 2-block text refinement across all denoising and CFG steps (`0.0` drift).
  2. Lossless `FP32` Split-Half 4D RoPE Packing (`rope_lru`):
     `MOSSImage`'s `_RoPE` stores `[sin(0..63), cos(0..63)]`, whereas `ROPE_SPLIT_HALF` expects
     `[cos(0..63), sin(0..63)]` for identical `y = [a*cos - b*sin, a*sin + b*cos]` rotation.
     Swapping the two 64-element halves once per `(H, W, S_txt)` into contiguous `FP32`
     `[1, S_img + S_txt, 1, 128]` lets `forward_single_stream_fused` fuse per-head `FP32`
     `RMSNorm(eps=1e-6)`, `ROPE_SPLIT_HALF`, and `Q40.23` `(mu_K, v_scale)` statistics into one
     zero-transpose CUDA launch per block instead of ~22 eager elementwise/transpose launches.
  3. Fused 1-Pass `MUFU.TANH` SiTU FFN (`moss_situ_ffn_act`) & Fused `F.rms_norm`:
     Evaluates `(4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(h / 25))` in a single streaming
     `Pack8` (`ld.global.cs.v4.u32` -> `3x MUFU.TANH` -> `st.global.cs.v4.u32`) CUDA kernel
     launch (collapsing 9 elementwise kernel launches into 1 pass, freeing the `2 * ffn_dim`
     projection before `ffn_down`, and saving >150 GB of HBM traffic per `4 MP` forward pass).
  4. True Homogeneous Batching + Exact Per-Prompt `f = S_txt` RoPE Grouping:
     In `MOSS-Image`, image 4D RoPE sets its `f` coordinate equal to the sample's unpadded
     `text_length`. Samples sharing the same valid `text_length` (e.g. `num_images_per_prompt > 1`)
     execute together in a single batched `[B_grp, S, dim]` pass, while heterogeneous batch items
     group by `text_length` so padded tokens never shift RoPE coordinates or bleed attention mass.
  5. Layer-Skip Compatibility (`skip_layers` / `uncond_skip_layers` / `slg_layers`):
     Preserves `MOSSImage`'s native negative-branch block skipping (e.g. `uncond_skip_layers=(22,)`)
     and positive-branch Skip-Layer Guidance (`slg_layers`) alongside `RayStepScheduler.for_moss`.
"""

from collections import OrderedDict, namedtuple
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._ops import get_ray_ops
from ..core import (
    ROPE_SPLIT_HALF,
    RayAttentionEngine,
    _is_graph_isolated,
)
from ..convrot import RayFP32Linear, project_qkv_convrot
from ..custom_ops import moss_situ_ffn_act
from ..functional import get_default_engine
from ..gguf import resolve_linear_compute_dtype
from ..scheduler import RayStepScheduler

_MossFallbackOutput = namedtuple("Transformer2DModelOutput", ["sample"])


def _make_moss_output(dit: nn.Module, sample: torch.Tensor) -> Any:
    mod = sys.modules.get(dit.__class__.__module__)
    out_cls = getattr(mod, "Transformer2DModelOutput", None) if mod is not None else None
    if out_cls is not None:
        return out_cls(sample=sample)
    return _MossFallbackOutput(sample=sample)


# ============================================================================
# 1. Timestep -> Physical Flow-Matching Noise Sigma & Validation Helpers
# ============================================================================

def _extract_moss_sigma(ts: Any, num_train_timesteps: int = 1000) -> Optional[float]:
    """
    Convert a `MOSSImageScheduler` timestep (`[0, 1000]`, where `1000` is pure Gaussian noise
    and `0` is clean latent) or normalized `sigma in [0, 1]` into physical `sigma in [0, 1]`.
    """
    if isinstance(ts, (int, float)):
        val = float(ts)
    elif isinstance(ts, torch.Tensor) and ts.numel() > 0:
        if _is_graph_isolated(ts) or torch.compiler.is_compiling():
            return None
        val = float(ts.detach().float().max().item())
    else:
        return None

    denom = float(max(1, int(num_train_timesteps)))
    if val > 1.0001:
        return max(0.0, min(1.0, val / denom))
    return max(0.0, min(1.0, val))


def set_moss_step_sigma(dit: nn.Module, sigma_or_timestep: Any) -> None:
    """Explicitly update the active step `sigma in [0, 1]` (or `[0, 1000]` timestep) on a patched MOSS DiT."""
    state = getattr(dit, "_ray_attn_moss_state", None)
    if state is None:
        return
    sig = _extract_moss_sigma(sigma_or_timestep)
    if sig is not None:
        state["step_sigma"] = sig


def _validate_moss_skip_layers(layers: Any, depth: int) -> FrozenSet[int]:
    """Validate zero-based block indices to skip on the current forward pass (matching reference contract)."""
    seq = () if layers is None else tuple(layers)
    if any(type(idx) is not int or not (0 <= idx < depth) for idx in seq):
        raise ValueError(f"skip_layers must contain integer block indices in [0, {depth}).")
    return frozenset(seq)


def _fast_rms_norm(x: torch.Tensor, norm_mod: nn.Module, eps: float = 1e-6) -> torch.Tensor:
    """Fused ATen `F.rms_norm` preserving module weight scaling across BF16/FP16/FP32 activations."""
    w = getattr(norm_mod, "weight", getattr(norm_mod, "scale", None))
    if w is not None and w.dtype != x.dtype:
        w = w.to(x.dtype)
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def _run_moss_ffn(proj_dict: nn.ModuleDict, y: torch.Tensor, can_inplace: bool) -> torch.Tensor:
    """
    Evaluate `MOSS-Image` SiTU gated MLP:
      `ffn_down((4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25)))`
    When `not up_gate.requires_grad` on CUDA, executes the fused 1-pass `MUFU.TANH`
    `moss_situ_ffn_act` CUDA kernel (collapsing 9 elementwise kernel launches into 1 streaming
    pass and freeing `up_gate` before `ffn_down` allocates its output).
    """
    del can_inplace
    up_gate = proj_dict["ffn_up_gate"](y)
    if (
        (not up_gate.requires_grad)
        and up_gate.is_cuda
        and up_gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and up_gate.shape[-1] >= 2
        and (up_gate.shape[-1] % 2) == 0
    ):
        act = moss_situ_ffn_act(up_gate)
        del up_gate
        out = proj_dict["ffn_down"](act)
        del act
        return out

    hidden, gate = up_gate.chunk(2, dim=-1)
    act = (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))
    return proj_dict["ffn_down"](act)


# ============================================================================
# 2. Public Install / Uninstall Entrypoints
# ============================================================================

def uninstall_moss_attention(dit: nn.Module) -> None:
    """Restore a `MOSSImageTransformer` instance to its exact unpatched `forward` method."""
    if hasattr(dit, "_ray_attn_moss_orig_forward"):
        dit.forward = dit._ray_attn_moss_orig_forward
        delattr(dit, "_ray_attn_moss_orig_forward")
    if hasattr(dit, "_ray_attn_scheduler"):
        delattr(dit, "_ray_attn_scheduler")
    if hasattr(dit, "_ray_attn_moss_state"):
        delattr(dit, "_ray_attn_moss_state")


def install_moss_attention(
    dit: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    flow_shift: float = 5.0,
) -> RayAttentionEngine:
    """
    Patch a `MOSSImageTransformer` (`MOSS-Image-Base` or `MOSS-Image-SFT`) in memory
    (`preset`: `"Dense"`, `"Quality"`, `"Fast"`, `"Auto"`).

    Call `uninstall_moss_attention(dit)` at any time to restore the original model.
    """
    uninstall_moss_attention(dit)
    eng = engine if engine is not None else get_default_engine()

    main_layers = getattr(dit, "layers", None)
    video_embedder = getattr(dit, "video_embedder", None)
    text_embedder = getattr(dit, "text_embedder", None)
    rope_mod = getattr(dit, "rope", None)
    time_embedding = getattr(dit, "time_embedding", None)
    shared_mod = getattr(dit, "shared_block_modulation", None)
    final_norm = getattr(dit, "final_norm_video", None)
    final_linear = getattr(dit, "final_linear_video", None)
    head_mod = getattr(dit, "video_head_modulation", None)

    if (
        main_layers is None
        or video_embedder is None
        or text_embedder is None
        or rope_mod is None
        or time_embedding is None
        or shared_mod is None
        or final_norm is None
        or final_linear is None
        or head_mod is None
    ):
        return eng

    n_layers = len(main_layers)
    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_moss(
            n_blocks=n_layers,
            preset=preset,
            dense_blocks=dense_blocks,
            flow_shift=flow_shift,
        )
    )
    dit._ray_attn_scheduler = sched

    max_lru_slots = 8
    state: Dict[str, Any] = {
        "step_sigma": None,
        "wq_wk_cache": {},
        "rope_lru": OrderedDict(),
        "ctx_lru": OrderedDict(),
        "freq_cache": {},
    }
    dit._ray_attn_moss_state = state

    # ------------------------------------------------------------------------
    # Per-block cached FP32 Q/K RMSNorm weights (`[128]`, `eps = 1e-6`)
    # ------------------------------------------------------------------------
    def _get_block_qk_weights(
        layer_idx: int, blk: nn.Module, dev: torch.device, ref_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nq = blk.q_norm
        nk = blk.k_norm
        nq_w = getattr(nq, "weight", getattr(nq, "scale", None))
        nk_w = getattr(nk, "weight", getattr(nk, "scale", None))
        if _is_graph_isolated(ref_tensor) or (
            torch.is_grad_enabled() and (nq_w.requires_grad or nk_w.requires_grad)
        ):
            return nq_w.float().to(dev), nk_w.float().to(dev)
        w_cache = state["wq_wk_cache"]
        ck = (layer_idx, dev)
        pair = w_cache.get(ck)
        if pair is None:
            pair = (
                nq_w.detach().float().to(dev).contiguous(),
                nk_w.detach().float().to(dev).contiguous(),
            )
            w_cache[ck] = pair
        return pair

    # ------------------------------------------------------------------------
    # Cached float64 timestep sinusoidal frequency vector (`10000^(-k / half)`)
    # ------------------------------------------------------------------------
    def _get_time_freqs(half: int, dev: torch.device, isolated: bool) -> torch.Tensor:
        if isolated or torch.compiler.is_compiling():
            return 10000.0 ** (-torch.arange(half, device=dev, dtype=torch.float64) / half)
        f_cache = state["freq_cache"]
        fk = (half, dev)
        freq = f_cache.get(fk)
        if freq is None:
            freq = 10000.0 ** (-torch.arange(half, device=dev, dtype=torch.float64) / half)
            f_cache[fk] = freq
        return freq

    # ------------------------------------------------------------------------
    # Cached 4D `(r, f, h, w)` RoPE builder -> `(cs_packed_fp32, rope_txt_orig)`
    #   `_RoPE.forward` returns `[1, S_img + S_txt, 128]` as `[sin_64, cos_64]`.
    #   `ROPE_SPLIT_HALF` expects `[1, S_img + S_txt, 1, 128]` as `[cos_64, sin_64]`.
    # ------------------------------------------------------------------------
    def _get_packed_rope(
        gh: int,
        gw: int,
        s_txt: int,
        act_dtype: torch.dtype,
        dev: torch.device,
        isolated: bool,
        ops_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        use_rope_lru = (not isolated) and (not torch.compiler.is_compiling())
        rope_lru: "OrderedDict[Tuple, Tuple[torch.Tensor, torch.Tensor]]" = state["rope_lru"]
        rk = (gh, gw, s_txt, act_dtype, dev, ops_id) if use_rope_lru else None
        if use_rope_lru:
            hit = rope_lru.get(rk)
            if hit is not None:
                rope_lru.move_to_end(rk)
                return hit

        rope_raw = rope_mod(gh, gw, s_txt, dev)  # [1, gh * gw + s_txt, 128] FP32: [sin_64, cos_64]
        rope_cast = rope_raw.to(act_dtype)
        rope_txt = rope_cast[:, gh * gw :]
        sin_half, cos_half = rope_cast.float().chunk(2, dim=-1)
        cs_packed = torch.cat((cos_half, sin_half), dim=-1).unsqueeze(2).contiguous()

        if use_rope_lru:
            rope_lru[rk] = (cs_packed, rope_txt)
            if len(rope_lru) > max_lru_slots:
                rope_lru.popitem(last=False)
        return cs_packed, rope_txt

    # ------------------------------------------------------------------------
    # Cached step-invariant text compaction + 2-block `text_embedder` refinement
    # ------------------------------------------------------------------------
    def _get_refined_text_single(
        enc_row: torch.Tensor,
        mask_row: Optional[torch.Tensor],
        rope_txt_fn,
        can_cache: bool,
        isolated: bool,
        ops_id: int,
    ) -> Tuple[torch.Tensor, int]:
        ctx_lru: "OrderedDict[Tuple, Tuple[List, torch.Tensor, int]]" = state["ctx_lru"]
        ck = None
        if can_cache:
            ck = (
                int(enc_row.data_ptr()),
                tuple(enc_row.shape),
                enc_row.dtype,
                int(mask_row.data_ptr()) if mask_row is not None else 0,
                enc_row.device,
                ops_id,
            )
            hit = ctx_lru.get(ck)
            if (
                hit is not None
                and hit[0][0]() is enc_row
                and (mask_row is None or (len(hit[0]) > 1 and hit[0][1]() is mask_row))
            ):
                ctx_lru.move_to_end(ck)
                return hit[1], hit[2]

        if mask_row is None:
            ctx = enc_row
        elif isolated:
            ctx = enc_row * mask_row.to(dtype=enc_row.dtype).view(1, -1, 1)
        else:
            ctx = enc_row[:, mask_row.bool()]
        s_txt = int(ctx.shape[1])
        if s_txt == 0:
            raise ValueError("Each sample needs at least one valid text token.")

        _, rope_txt = rope_txt_fn(s_txt)
        refined = text_embedder(ctx, rope_txt)

        if can_cache and ck is not None:
            try:
                wrefs = [weakref.ref(enc_row)]
                if mask_row is not None:
                    wrefs.append(weakref.ref(mask_row))
                ctx_lru[ck] = (wrefs, refined, s_txt)
                if len(ctx_lru) > max_lru_slots:
                    ctx_lru.popitem(last=False)
            except TypeError:
                pass
        return refined, s_txt

    # ------------------------------------------------------------------------
    # Single-block fused execution (`_Block`: AdaLN -> Ray Brick-MMA -> AdaLN -> SiTU FFN)
    # ------------------------------------------------------------------------
    def _run_main_block(
        layer_idx: int,
        blk: nn.Module,
        x: torch.Tensor,
        scale_a_1: torch.Tensor,
        shift_a: torch.Tensor,
        gate_a: torch.Tensor,
        scale_f_1: torch.Tensor,
        shift_f: torch.Tensor,
        gate_f: torch.Tensor,
        gh: int,
        gw: int,
        s_txt: int,
        cs_packed: torch.Tensor,
        sigma: float,
        n_brk: int,
        can_inplace: bool,
    ) -> torch.Tensor:
        _pre_b = getattr(blk, "_ray_block_prefetch_pre", None)
        if _pre_b is not None:
            _pre_b(blk, ())
        bsz, s_tot, dim = x.shape
        proj = blk.proj
        w_dtype = resolve_linear_compute_dtype(proj["q"], x.dtype)

        y = _fast_rms_norm(x, blk.norm1, 1e-6)
        if can_inplace and y.dtype == scale_a_1.dtype and y.dtype == shift_a.dtype:
            y.mul_(scale_a_1).add_(shift_a)
        else:
            y = y * scale_a_1 + shift_a
        if y.dtype != w_dtype:
            y = y.to(w_dtype)

        if callable(getattr(blk, "project_qkv", None)):
            q, k, v = blk.project_qkv(y)
        elif callable(getattr(proj, "project_qkv", None)):
            q, k, v = proj.project_qkv(y)
        else:
            q, k, v = project_qkv_convrot(proj, y)
        del y

        wq_f32, wk_f32 = _get_block_qk_weights(layer_idx, blk, x.device, x)
        eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(layer_idx, sigma, n_brk, gh * gw)

        from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

        if can_fuse_stage_c_fp8_to_out(proj["o"], q):
            out_f8, out_sc, _ = eng.forward_single_stream_fused(
                q,
                k,
                v,
                grid_hw=(gh, gw),
                prefix_tokens=0,
                suffix_tokens=s_txt,
                head_dim=128,
                wq=wq_f32,
                wk=wk_f32,
                eps=1e-6,
                cos_sin_q=cs_packed,
                rope_mode=ROPE_SPLIT_HALF,
                dense_mode=eff_dense,
                radius_h=rh,
                radius_w=rw,
                sem_margin=margin,
                max_active_bricks=cap,
                use_multipole=True,
                smooth_k=True,
                adaptive_heads=adaptive_heads,
                return_fp8=True,
            )
            del q, k, v
            attn_out = forward_to_out_stage_c_fp8_linear(proj["o"], out_f8, out_sc, out_dtype=w_dtype)
            del out_f8, out_sc
        else:
            out_nhd, _ = eng.forward_single_stream_fused(
                q,
                k,
                v,
                grid_hw=(gh, gw),
                prefix_tokens=0,
                suffix_tokens=s_txt,
                head_dim=128,
                wq=wq_f32,
                wk=wk_f32,
                eps=1e-6,
                cos_sin_q=cs_packed,
                rope_mode=ROPE_SPLIT_HALF,
                dense_mode=eff_dense,
                radius_h=rh,
                radius_w=rw,
                sem_margin=margin,
                max_active_bricks=cap,
                use_multipole=True,
                smooth_k=True,
                adaptive_heads=adaptive_heads,
            )
            del q, k, v

            attn_out = proj["o"](out_nhd.view(bsz, s_tot, dim))
            del out_nhd
        if can_inplace and attn_out.dtype == gate_a.dtype and x.dtype == attn_out.dtype:
            attn_out.mul_(gate_a)
            x.add_(attn_out)
        else:
            x = x + attn_out * gate_a
        del attn_out

        yf = _fast_rms_norm(x, blk.norm2, 1e-6)
        if can_inplace and yf.dtype == scale_f_1.dtype and yf.dtype == shift_f.dtype:
            yf.mul_(scale_f_1).add_(shift_f)
        else:
            yf = yf * scale_f_1 + shift_f
        if yf.dtype != w_dtype:
            yf = yf.to(w_dtype)

        ffn_out = _run_moss_ffn(proj, yf, can_inplace)
        del yf
        if can_inplace and ffn_out.dtype == gate_f.dtype and x.dtype == ffn_out.dtype:
            ffn_out.mul_(gate_f)
            x.add_(ffn_out)
        else:
            x = x + ffn_out * gate_f
        del ffn_out
        _post_b = getattr(blk, "_ray_block_prefetch_post", None)
        if _post_b is not None:
            _post_b(blk, (), None)
        return x

    # ------------------------------------------------------------------------
    # Patched `MOSSImageTransformer.forward`
    # ------------------------------------------------------------------------
    orig_fwd = dit.forward
    dit._ray_attn_moss_orig_forward = orig_fwd

    def _ray_moss_forward(
        hidden_states: torch.Tensor,
        timestep: Any,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        skip_layers: Optional[Iterable[int]] = None,
        *args,
        **kwargs,
    ):
        cfg = getattr(dit, "config", None)
        lat_ch = int(getattr(cfg, "latent_channels", video_embedder.in_features))
        dim = int(getattr(cfg, "dim", video_embedder.out_features))
        n_heads = int(getattr(cfg, "num_heads", main_layers[0].heads))
        freq_dim = int(getattr(cfg, "freq_dim", time_embedding[0].in_features))

        if (
            args
            or kwargs
            or not hidden_states.is_cuda
            or n_heads <= 0
            or (dim // n_heads) != 128
        ):
            return orig_fwd(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                return_dict=return_dict,
                skip_layers=skip_layers,
                *args,
                **kwargs,
            )

        skip_set = _validate_moss_skip_layers(skip_layers, n_layers)
        if hidden_states.ndim != 4 or hidden_states.shape[1] != lat_ch:
            raise ValueError("hidden_states must be [B, latent_channels, H, W].")
        batch, _, gh, gw = hidden_states.shape
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError("encoder_hidden_states must be [B, S, text_dim].")

        mask = encoder_attention_mask
        if mask is not None:
            if mask.shape != encoder_hidden_states.shape[:2]:
                raise ValueError("encoder_attention_mask must have shape [B, S].")

        dev = hidden_states.device
        isolated = _is_graph_isolated(hidden_states)
        can_inplace = (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling())
        can_cache = can_inplace and (not isolated)
        ops_id = id(get_ray_ops())

        # Resolve physical noise `sigma in [0, 1]` for `RayStepScheduler`
        sig_auto = _extract_moss_sigma(timestep)
        if sig_auto is not None:
            sigma = sig_auto
            if not isolated:
                state["step_sigma"] = sigma
        elif state["step_sigma"] is not None:
            sigma = float(state["step_sigma"])
        else:
            sigma = 0.70

        # Exact float64 sinusoidal timestep embedding -> shared 6-way block & 2-way head modulation
        if isinstance(timestep, torch.Tensor):
            times = timestep.to(device=dev, dtype=torch.float32).reshape(-1).expand(batch)
        else:
            times = torch.as_tensor(timestep, device=dev, dtype=torch.float32).reshape(-1).expand(batch)
        half = freq_dim // 2
        freq = _get_time_freqs(half, dev, isolated)
        phase = times.double()[:, None] * freq
        t_emb = torch.cat((phase.cos(), phase.sin()), dim=-1).float()
        te_all_f32 = isinstance(time_embedding, nn.Module) and (
            all(isinstance(m, RayFP32Linear) for m in time_embedding.modules() if isinstance(m, nn.Linear))
            and any(isinstance(m, RayFP32Linear) for m in time_embedding.modules())
        )
        te0_mod = time_embedding[0] if isinstance(time_embedding, (nn.Sequential, nn.ModuleList)) else time_embedding
        te0_dtype = torch.float32 if te_all_f32 else resolve_linear_compute_dtype(te0_mod, hidden_states.dtype)
        sm_dtype = resolve_linear_compute_dtype(shared_mod, hidden_states.dtype)
        hm_dtype = resolve_linear_compute_dtype(head_mod, hidden_states.dtype)
        vid_w_dtype = resolve_linear_compute_dtype(video_embedder, hidden_states.dtype)
        final_norm_dtype = resolve_linear_compute_dtype(final_norm, hidden_states.dtype)
        final_lin_dtype = resolve_linear_compute_dtype(final_linear, hidden_states.dtype)
        t_vec = time_embedding(t_emb.to(te0_dtype)).float()
        mod_all = shared_mod(t_vec if isinstance(shared_mod, RayFP32Linear) else t_vec.to(sm_dtype)).to(vid_w_dtype).view(batch, 6, -1)
        head_all = head_mod(t_vec if isinstance(head_mod, RayFP32Linear) else t_vec.to(hm_dtype)).to(final_norm_dtype).view(batch, 2, -1)
        s_img = gh * gw

        # Helper executing a homogeneous-`s_txt` slice `[B_sub, S_img + s_txt, dim]` in one batched pass
        def _run_homogeneous_group(
            vid_lat: torch.Tensor,
            txt_tok: torch.Tensor,
            mod_sub: torch.Tensor,
            head_sub: torch.Tensor,
            s_txt: int,
        ) -> torch.Tensor:
            b_sub = vid_lat.shape[0]
            vid_flat = vid_lat.flatten(2).transpose(1, 2)
            vid_emb = video_embedder(vid_flat.to(vid_w_dtype).contiguous())
            del vid_flat

            cs_packed, _ = _get_packed_rope(gh, gw, s_txt, vid_emb.dtype, dev, isolated, ops_id)
            x = torch.cat((vid_emb, txt_tok), dim=1)
            del vid_emb

            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod_sub.unbind(1)
            scale_a_1 = 1 + scale_a[:, None]
            shift_a_3d = shift_a[:, None]
            gate_a_3d = gate_a[:, None]
            scale_f_1 = 1 + scale_f[:, None]
            shift_f_3d = shift_f[:, None]
            gate_f_3d = gate_f[:, None]

            topo = eng.get_topology(x, s_img + s_txt, (1, gh, gw), num_sink_tokens=s_txt)
            n_brk = topo.num_kv_bricks

            for layer_idx in range(n_layers):
                if layer_idx not in skip_set:
                    x = _run_main_block(
                        layer_idx,
                        main_layers[layer_idx],
                        x,
                        scale_a_1,
                        shift_a_3d,
                        gate_a_3d,
                        scale_f_1,
                        shift_f_3d,
                        gate_f_3d,
                        gh,
                        gw,
                        s_txt,
                        cs_packed,
                        sigma,
                        n_brk,
                        can_inplace,
                    )

            x_img = x[:, :s_img]
            del x
            if x_img.dtype != final_norm_dtype:
                x_img = x_img.to(final_norm_dtype)
            x_img = _fast_rms_norm(x_img, final_norm, 1e-6)
            x_img = x_img * (1 + head_sub[:, 1, None]) + head_sub[:, 0, None]
            if x_img.dtype != final_lin_dtype:
                x_img = x_img.to(final_lin_dtype)
            x_out = final_linear(x_img)
            del x_img
            return x_out.transpose(1, 2).reshape(b_sub, -1, gh, gw)

        # Fast common path: `batch == 1` (standard positive / negative CFG passes in MOSSImagePipeline)
        if batch == 1:
            txt_0, s_txt_0 = _get_refined_text_single(
                encoder_hidden_states,
                mask[0] if mask is not None else None,
                lambda tl: _get_packed_rope(gh, gw, tl, vid_w_dtype, dev, isolated, ops_id),
                can_cache,
                isolated,
                ops_id,
            )
            sample = _run_homogeneous_group(hidden_states, txt_0, mod_all, head_all, s_txt_0)
        else:
            # Resolve per-sample refined text tokens; batch together whenever `s_txt` matches!
            txt_list: List[torch.Tensor] = []
            len_list: List[int] = []
            for b_i in range(batch):
                t_i, l_i = _get_refined_text_single(
                    encoder_hidden_states[b_i : b_i + 1],
                    mask[b_i] if mask is not None else None,
                    lambda tl: _get_packed_rope(gh, gw, tl, vid_w_dtype, dev, isolated, ops_id),
                    can_cache,
                    isolated,
                    ops_id,
                )
                txt_list.append(t_i)
                len_list.append(l_i)

            if len(set(len_list)) == 1:
                sample = _run_homogeneous_group(
                    hidden_states,
                    torch.cat(txt_list, dim=0),
                    mod_all,
                    head_all,
                    len_list[0],
                )
            else:
                out_slices: List[Optional[torch.Tensor]] = [None] * batch
                by_len: Dict[int, List[int]] = {}
                for b_i, l_i in enumerate(len_list):
                    by_len.setdefault(l_i, []).append(b_i)
                for s_txt_g, idxs in by_len.items():
                    if len(idxs) == 1:
                        i0 = idxs[0]
                        out_slices[i0] = _run_homogeneous_group(
                            hidden_states[i0 : i0 + 1],
                            txt_list[i0],
                            mod_all[i0 : i0 + 1],
                            head_all[i0 : i0 + 1],
                            s_txt_g,
                        )
                    else:
                        idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
                        grp_out = _run_homogeneous_group(
                            hidden_states.index_select(0, idx_t),
                            torch.cat([txt_list[i] for i in idxs], dim=0),
                            mod_all.index_select(0, idx_t),
                            head_all.index_select(0, idx_t),
                            s_txt_g,
                        )
                        for k_pos, orig_i in enumerate(idxs):
                            out_slices[orig_i] = grp_out[k_pos : k_pos + 1]
                sample = torch.cat([s for s in out_slices if s is not None], dim=0)

        if not return_dict:
            return (sample,)
        return _make_moss_output(dit, sample)

    dit.forward = _ray_moss_forward
    return eng
