"""
Plug-and-play Ray Attention adapter for `MiniMax-H3` (`33.2B` 3D Audio-Video Diffusion Transformer:
`50` `MiniMaxH3TransformerBlock`s + `2` `MiniMaxH3TokenRefinerBlock`s, `H = 56`, `D = 128`,
`video_shift = 12.0`, `audio_shift = 3.0`, Partial-96 Split-Half 3D RoPE).

Zero external or host-framework dependencies — depends strictly on Python `stdlib`, `torch`, and
relative `ray_attn` modules so it drops cleanly into HuggingFace Diffusers (`MiniMaxH3ModularPipeline` /
`MiniMaxH3Transformer3DModel` across `t2va`, `fl2va` / `i2va`, and `ref2va`), custom GGUF / INT8-ConvRot
step-loop engines, `pi-H3` 4-step LoRA schedules, `torch.compile`, and autograd `.backward()`.

Architecture & Optimization Map:
  1. Fused Zero-Transpose `FP32` `RMSNorm(128)` + `ROPE_SPLIT_PARTIAL_96` + `Q40.23` `(mu_K, v_scale)`:
     `MiniMax-H3` rotates the leading `96` channels of each `128`-dim head (`[0..47]` paired against
     `[48..95]` across `(t, h, w)` `16+16+16` frequencies) while passing `[96..127]` through unchanged.
     Packing `[cos[:, :48], sin[:, :48], zeros(S, 32)]` once per step via an 8-slot LRU cache lets
     `forward_single_stream_fused` fuse strided `Q/K/V` unpack + `FP32 RMSNorm(eps=1e-5)` + Partial-96
     3D RoPE + deterministic `Q40.23` head statistics + `WHT-INT8 / WHT-FP8` 3D Brick-MMA in one pass,
     eliminating 100+ eager/Triton norm+RoPE+transpose launches per step.
  2. Prefix-Sun Multimodal Packing (`[text | keyframe/ref conditions | target audio | target video]`):
     All leading text, reference/keyframe conditioning, and stereo audio rows (`n_sink = S - T*H*W`)
     are registered via `num_sink_tokens = -n_sink` as global bidirectional `Sun` bricks (`role = 2`)
     ahead of the contiguous `(T, H, W)` 3D `(2, 4, 8)` target video brick grid, preserving exact
     full-sequence text grounding, keyframe anchoring, and lip-sync stereo audio coupling while
     routing non-anchor 3D video bricks through 2-Tier Barnes-Hut multipoles.
  3. Zero-Sync Layout & Schedule Auto-Discovery + `RayStepScheduler.for_minimaxh3`:
     Automatically extracts target video `sigma = 1 - timestep[timestep_indices[-1]]` (`t = 1 - sigma`)
     and `(grid_t, grid_h, grid_w, n_sink)` from `position_ids` (`O(1)` cached after Step 0), while
     also supporting explicit `set_minimaxh3_step_sigma(...)` for custom denoiser step loops.
"""

from collections import OrderedDict
import inspect
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import weakref

import torch
import torch.nn as nn

from ..core import (
    ROPE_NONE,
    ROPE_SPLIT_PARTIAL_96,
    RayAttentionEngine,
    _is_graph_isolated,
)
from ..functional import get_default_engine
from ..scheduler import RayStepScheduler

QKVProjFn = Callable[[nn.Module, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


# ============================================================================
# 1. Timestep (`t = 1 - sigma` vs `sigma`) & Packed 3D Grid Inference Helpers
# ============================================================================

def _extract_minimaxh3_sigma(
    ts: Any,
    timestep_indices: Optional[torch.Tensor] = None,
    *,
    is_h3_timestep: bool = False,
) -> Optional[float]:
    """
    Resolve physical Rectified-Flow noise `sigma in [0, 1]` (`1.0` = pure Gaussian noise, `0.0` = clean):
      - When `timestep_indices` is provided (from `MiniMaxH3Transformer3DModel.forward`), `ts` is the
        sorted distinct MiniMax-H3 `timestep` vector (`t = 1 - sigma in [0, 1]`) and row `-1` is always a
        generated target-video token, so `sigma = 1.0 - float(ts[timestep_indices[-1]])`.
      - When `is_h3_timestep=True` (without `timestep_indices`), treats `[0, 1]` scalars/tensors as
        `t = 1 - sigma` (`sigma = 1.0 - val`), or `[0, 1000]` flow-match timesteps as `val / 1000.0`.
      - When `is_h3_timestep=False` (explicit `set_minimaxh3_step_sigma`), treats `[0, 1]` directly as
        physical `sigma` (`1.0 -> 0.0`), or `> 1.0` as `val / 1000.0`.
    """
    if isinstance(ts, (int, float)):
        val = float(ts)
        if val > 1.0001:
            return max(0.0, min(1.0, val / 1000.0))
        return max(0.0, min(1.0, (1.0 - val) if is_h3_timestep else val))

    if isinstance(ts, torch.Tensor) and ts.numel() > 0:
        if _is_graph_isolated(ts) or torch.compiler.is_compiling():
            return None
        if (
            timestep_indices is not None
            and isinstance(timestep_indices, torch.Tensor)
            and timestep_indices.numel() > 0
            and not _is_graph_isolated(timestep_indices)
        ):
            idx_last = int(timestep_indices[-1].detach().item())
            if 0 <= idx_last < ts.numel():
                t_vid = float(ts.reshape(-1)[idx_last].detach().float().item())
                return max(0.0, min(1.0, 1.0 - t_vid))
        val = float(ts.detach().float().reshape(-1)[0].item())
        if val > 1.0001:
            return max(0.0, min(1.0, val / 1000.0))
        return max(0.0, min(1.0, (1.0 - val) if is_h3_timestep else val))

    return None


def _infer_minimaxh3_layout_cached(
    state: Dict[str, Any],
    position_ids: Optional[torch.Tensor],
    video_indices: Optional[torch.Tensor] = None,
    audio_indices: Optional[torch.Tensor] = None,
    text_indices: Optional[torch.Tensor] = None,
    timestep_indices: Optional[torch.Tensor] = None,
) -> Optional[Tuple[Tuple[int, int, int], int]]:
    """
    Infer `((grid_t, grid_h, grid_w), n_sink)` for any MiniMax-H3 packed sequence
    (`t2va`, `fl2va` / `i2va`, or `ref2va`) in `< 30 us` on Step 0, cached in an 8-slot LRU.
    """
    if (
        position_ids is None
        or not isinstance(position_ids, torch.Tensor)
        or position_ids.ndim != 2
        or int(position_ids.size(-1)) != 3
    ):
        return None
    if _is_graph_isolated(position_ids) or torch.compiler.is_compiling():
        return None

    seq_len = int(position_ids.size(0))
    if seq_len <= 0:
        return None

    a_len = int(audio_indices.numel()) if isinstance(audio_indices, torch.Tensor) else -1
    v_len = int(video_indices.numel()) if isinstance(video_indices, torch.Tensor) else -1
    t_len = int(text_indices.numel()) if isinstance(text_indices, torch.Tensor) else -1
    cache_key = (int(position_ids.data_ptr()), seq_len, a_len, v_len, t_len)

    layout_lru: "OrderedDict[Tuple, Tuple[Any, Tuple[Tuple[int, int, int], int]]]" = state["layout_lru"]
    cached_entry = layout_lru.get(cache_key)
    if cached_entry is not None:
        pos_ref, cached_res = cached_entry
        if pos_ref() is position_ids:
            layout_lru.move_to_end(cache_key)
            return cached_res

    # Locate start of contiguous generated target-video suffix `[video_start : seq_len]`:
    video_start: Optional[int] = None
    if isinstance(audio_indices, torch.Tensor) and audio_indices.numel() > 0:
        cand = int(audio_indices[-1].detach().item()) + 1
        if 0 <= cand < seq_len:
            video_start = cand

    if video_start is None and isinstance(video_indices, torch.Tensor) and video_indices.numel() > 0:
        v_det = video_indices.detach()
        if int(v_det[-1].item()) == seq_len - 1:
            if v_det.numel() == 1:
                video_start = seq_len - 1
            else:
                # Find any gap between leading conditioning video rows and trailing target video rows
                diffs = v_det[1:] - v_det[:-1]
                gaps = torch.nonzero(diffs > 1, as_tuple=False)
                if gaps.numel() > 0:
                    gap_i = int(gaps[-1].item()) + 1
                    video_start = int(v_det[gap_i].item())
                elif (
                    isinstance(timestep_indices, torch.Tensor)
                    and timestep_indices.numel() == seq_len
                ):
                    vid_ts = timestep_indices.detach().index_select(0, v_det)
                    same_last = vid_ts == vid_ts[-1]
                    mismatch = torch.nonzero(~same_last, as_tuple=False)
                    if mismatch.numel() > 0:
                        first_tgt = int(mismatch[-1].item()) + 1
                        if first_tgt < v_det.numel():
                            video_start = int(v_det[first_tgt].item())
                    else:
                        video_start = int(v_det[0].item())
                else:
                    video_start = int(v_det[0].item())

    if video_start is None or video_start < 0 or video_start >= seq_len:
        return None

    n_vid = seq_len - video_start
    pos_vid = position_ids.detach()[video_start:]
    gt = int(torch.unique_consecutive(pos_vid[:, 0]).numel())
    if gt <= 0 or (n_vid % gt) != 0:
        return None

    rows_per_frame = n_vid // gt
    frame0 = pos_vid[:rows_per_frame]
    gh = int(torch.unique_consecutive(frame0[:, 1]).numel())
    if gh <= 0 or (rows_per_frame % gh) != 0:
        return None
    gw = rows_per_frame // gh
    if gw <= 0 or (gt * gh * gw) != n_vid:
        return None

    result = ((gt, gh, gw), int(video_start))
    layout_lru[cache_key] = (weakref.ref(position_ids), result)
    while len(layout_lru) > 8:
        layout_lru.popitem(last=False)
    return result


def set_minimaxh3_step_sigma(
    model: nn.Module,
    sigma_or_timestep: Any,
    *,
    is_h3_timestep: bool = False,
    grid_size: Optional[Tuple[int, int, int]] = None,
    num_sink_tokens: Optional[int] = None,
    position_ids: Optional[torch.Tensor] = None,
    video_indices: Optional[torch.Tensor] = None,
    audio_indices: Optional[torch.Tensor] = None,
    text_indices: Optional[torch.Tensor] = None,
    timestep_indices: Optional[torch.Tensor] = None,
) -> None:
    """
    Update active step `sigma in [0, 1]` and optional packed 3D `(T, H, W)` + `num_sink_tokens`
    layout metadata on a patched `MiniMax-H3` model (used by custom step-loop denoisers that invoke
    `model.transformer_blocks[i]` directly instead of `model.forward`).
    """
    state = getattr(model, "_ray_attn_minimaxh3_state", None)
    if state is None:
        return

    if sigma_or_timestep is not None:
        sig = _extract_minimaxh3_sigma(
            sigma_or_timestep,
            timestep_indices=timestep_indices,
            is_h3_timestep=is_h3_timestep,
        )
        if sig is not None:
            state["step_sigma"] = sig

    if grid_size is not None:
        state["grid_size"] = (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
    if num_sink_tokens is not None:
        state["num_sink_tokens"] = abs(int(num_sink_tokens))

    if position_ids is not None and grid_size is None:
        inferred = _infer_minimaxh3_layout_cached(
            state,
            position_ids=position_ids,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            timestep_indices=timestep_indices,
        )
        if inferred is not None:
            state["grid_size"], state["num_sink_tokens"] = inferred


# ============================================================================
# 2. Lossless FP32 Partial-96 Split-Half RoPE Packer (8-Slot LRU Cache)
# ============================================================================

def _pack_minimaxh3_rope_cached(
    state: Dict[str, Any],
    rotary_emb: Any,
    seq_len: int,
    head_dim: int = 128,
) -> Optional[torch.Tensor]:
    """
    Pack `MiniMaxH3RotaryPosEmbed` `(cos, sin)` of shape `(S, 96)` (or `(B_r, S, [1,] 96)`)
    into `[B_r, S, 1, 128]` `torch.float32` `[cos_48, sin_48, zeros_32]` for `ROPE_SPLIT_PARTIAL_96`.
    """
    if (
        head_dim != 128
        or rotary_emb is None
        or not isinstance(rotary_emb, (tuple, list))
        or len(rotary_emb) != 2
    ):
        return None

    cos, sin = rotary_emb
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        return None
    if int(cos.size(-1)) != 96 or int(sin.size(-1)) != 96:
        return None

    isolated = (
        _is_graph_isolated(cos)
        or _is_graph_isolated(sin)
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad))
    )
    rope_lru: "OrderedDict[Tuple, Tuple[Any, Any, torch.Tensor]]" = state["rope_lru"]
    key = None
    if not isolated:
        key = (
            int(cos.data_ptr()),
            int(sin.data_ptr()),
            tuple(cos.shape),
            int(seq_len),
            cos.device,
        )
        cached_entry = rope_lru.get(key)
        if cached_entry is not None:
            cos_ref, sin_ref, cached_packed = cached_entry
            if cos_ref() is cos and sin_ref() is sin:
                rope_lru.move_to_end(key)
                return cached_packed

    if cos.ndim == 2:
        if int(cos.size(0)) != seq_len:
            return None
        c48 = cos[:, :48].to(dtype=torch.float32).unsqueeze(0).unsqueeze(2)
        s48 = sin[:, :48].to(dtype=torch.float32).unsqueeze(0).unsqueeze(2)
    elif cos.ndim == 3:
        if int(cos.size(1)) != seq_len:
            return None
        c48 = cos[:, :, :48].to(dtype=torch.float32).unsqueeze(2)
        s48 = sin[:, :, :48].to(dtype=torch.float32).unsqueeze(2)
    elif cos.ndim == 4:
        if int(cos.size(1)) != seq_len:
            return None
        c48 = cos[:, :, :, :48].to(dtype=torch.float32)
        s48 = sin[:, :, :, :48].to(dtype=torch.float32)
    else:
        return None

    z32 = torch.zeros(
        (c48.size(0), c48.size(1), c48.size(2), 32),
        device=cos.device,
        dtype=torch.float32,
    )
    packed = torch.cat((c48, s48, z32), dim=-1).contiguous()
    if not isolated:
        rope_lru[key] = (weakref.ref(cos), weakref.ref(sin), packed)
        while len(rope_lru) > 8:
            rope_lru.popitem(last=False)
    return packed


# ============================================================================
# 3. Drop-In Attention Processor (`RayMiniMaxH3AttnProcessor`)
# ============================================================================

class RayMiniMaxH3AttnProcessor:
    """
    Zero-dependency Ray Attention processor for `MiniMaxH3Attention` (`50` main 3D Audio-Video
    blocks and `2` `MiniMaxH3TokenRefiner` text blocks).
    """

    def __init__(
        self,
        *,
        block_idx: int,
        is_refiner: bool,
        engine: RayAttentionEngine,
        scheduler: RayStepScheduler,
        state: Dict[str, Any],
        orig_processor: Any = None,
        adaptive_heads: bool = True,
        qk_fp8: bool = False,
        pv_fp4: bool = False,
        nvfp4: bool = False,
        mid_mp_slabs: Optional[int] = None,
        qkv_proj_fn: Optional[QKVProjFn] = None,
    ) -> None:
        self.block_idx = int(block_idx)
        self.is_refiner = bool(is_refiner)
        self.engine = engine
        self.scheduler = scheduler
        self.state = state
        self._orig_processor = orig_processor
        self.adaptive_heads = bool(adaptive_heads)
        self.qk_fp8 = bool(qk_fp8)
        self.pv_fp4 = bool(pv_fp4)
        self.nvfp4 = bool(nvfp4)
        self.mid_mp_slabs = mid_mp_slabs
        self.qkv_proj_fn = qkv_proj_fn

    def _get_qk_weights(
        self,
        attn: nn.Module,
        dev: torch.device,
        ref_tensor: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]:
        norm_q = getattr(attn, "norm_q", None)
        norm_k = getattr(attn, "norm_k", None)
        eps = float(getattr(norm_q, "eps", 1e-5)) if norm_q is not None else 1e-5
        wq_raw = getattr(norm_q, "weight", getattr(norm_q, "scale", None)) if norm_q is not None else None
        wk_raw = getattr(norm_k, "weight", getattr(norm_k, "scale", None)) if norm_k is not None else None
        if wq_raw is None or wk_raw is None:
            return wq_raw, wk_raw, eps

        if _is_graph_isolated(ref_tensor) or (
            torch.is_grad_enabled() and (wq_raw.requires_grad or wk_raw.requires_grad)
        ):
            return wq_raw.float(), wk_raw.float(), eps

        w_cache: Dict[Tuple[bool, int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = self.state["wq_wk_cache"]
        ck = (self.is_refiner, self.block_idx, dev)
        pair = w_cache.get(ck)
        if pair is None:
            pair = (
                wq_raw.detach().to(device=dev, dtype=torch.float32).contiguous(),
                wk_raw.detach().to(device=dev, dtype=torch.float32).contiguous(),
            )
            w_cache[ck] = pair
        return pair[0], pair[1], eps

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        heads = int(getattr(attn, "heads", 56))
        head_dim = int(getattr(attn, "head_dim", 128))

        if (
            attention_mask is not None
            or not hidden_states.is_cuda
            or head_dim != 128
            or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        ):
            if self._orig_processor is not None:
                return self._orig_processor(attn, hidden_states, rotary_emb, attention_mask)
            raise RuntimeError("RayMiniMaxH3AttnProcessor requires CUDA BF16/FP16 unmasked inputs with head_dim=128.")

        seq_len = int(hidden_states.size(1))
        cs_packed: Optional[torch.Tensor] = None
        if rotary_emb is not None:
            cs_packed = _pack_minimaxh3_rope_cached(self.state, rotary_emb, seq_len, head_dim=128)
            if cs_packed is None:
                if self._orig_processor is not None:
                    return self._orig_processor(attn, hidden_states, rotary_emb, attention_mask)
                raise RuntimeError("Unsupported MiniMax-H3 rotary_emb shape; expected (seq_len, 96).")

        can_inplace_qkv = False
        if self.qkv_proj_fn is not None:
            q, k, v = self.qkv_proj_fn(attn, hidden_states)
            can_inplace_qkv = True
        elif getattr(attn, "fused_projections", False) and hasattr(attn, "to_qkv"):
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        elif hasattr(attn, "project_qkv") and callable(attn.project_qkv):
            q, k, v = attn.project_qkv(hidden_states)
            can_inplace_qkv = True
        else:
            from ..convrot import project_qkv_convrot

            q, k, v = project_qkv_convrot(attn, hidden_states)
            can_inplace_qkv = True

        wq, wk, eps = self._get_qk_weights(attn, q.device, hidden_states)

        from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

        use_sc_fp8 = can_fuse_stage_c_fp8_to_out(attn.to_out, q)

        # 1. Text Token Refiner (`rotary_emb is None`, `S_txt ~ 32..512`):
        #    Fuses per-head `FP32 RMSNorm(128)` + `DenseMMA` in one Tensor-Core pass.
        if self.is_refiner or cs_packed is None:
            res_ref = self.engine.forward_single_stream_fused(
                q,
                k,
                v,
                grid_hw=(1, seq_len),
                head_dim=128,
                wq=wq,
                wk=wk,
                eps=eps,
                rope_mode=ROPE_NONE,
                dense_mode=True,
                qk_fp8=self.qk_fp8,
                return_fp8=use_sc_fp8,
                pv_fp4=self.pv_fp4,
                nvfp4=self.nvfp4,
                allow_inplace=can_inplace_qkv,
            )
            if use_sc_fp8:
                return forward_to_out_stage_c_fp8_linear(attn.to_out, res_ref[0], res_ref[1], out_dtype=q.dtype)
            out_ref = res_ref[0].reshape(hidden_states.size(0), seq_len, heads * head_dim).type_as(q)
            out_ref = attn.to_out[0](out_ref)
            out_ref = attn.to_out[1](out_ref)
            return out_ref

        # 2. Main 50-Block 3D Audio-Video Packed Self-Attention:
        grid = self.state.get("grid_size")
        n_sink = int(self.state.get("num_sink_tokens", 0))
        sig_opt = self.state.get("step_sigma")
        sig = 1.0 if sig_opt is None else float(sig_opt)

        if grid is not None and (n_sink + grid[0] * grid[1] * grid[2]) == seq_len:
            gt, gh, gw = int(grid[0]), int(grid[1]), int(grid[2])
            topo = self.engine.get_topology(q, seq_len, (gt, gh, gw), num_sink_tokens=-n_sink)
            num_sun_bricks = max(0, topo.num_kv_bricks - topo.num_vid_bricks)
            plan = self.scheduler.resolve_3d(
                block_idx=self.block_idx,
                sigma=sig,
                num_bricks=topo.num_kv_bricks,
                seq_len=topo.seq_len,
                grid_t=gt,
                num_sun_bricks=num_sun_bricks,
            )
            # Keep first/last temporal slab anchors in Quality preset; skip in Fast so semantic budget dominates
            keep_ta = bool(self.scheduler.is_qual)
            eff_mid_mp = 4 if self.mid_mp_slabs is None else int(self.mid_mp_slabs)
            res = self.engine.forward_single_stream_fused(
                q,
                k,
                v,
                grid_size=(gt, gh, gw),
                num_sink_tokens=-n_sink,
                head_dim=128,
                wq=wq,
                wk=wk,
                eps=eps,
                cos_sin_q=cs_packed,
                cos_sin_k=cs_packed,
                rope_mode=ROPE_SPLIT_PARTIAL_96,
                dense_mode=plan.dense_mode,
                radius_t=plan.radius_t,
                radius_h=plan.radius_h,
                radius_w=plan.radius_w,
                sem_margin=plan.sem_margin,
                max_active_bricks=plan.max_active_bricks,
                keep_temporal_anchors=keep_ta,
                mid_mp_slabs=eff_mid_mp,
                adaptive_heads=self.adaptive_heads,
                qk_fp8=self.qk_fp8,
                return_fp8=use_sc_fp8,
                pv_fp4=self.pv_fp4,
                nvfp4=self.nvfp4,
                allow_inplace=can_inplace_qkv,
            )
        else:
            # Safe DenseMMA fallback when 3D layout metadata was not supplied on a direct block call
            res = self.engine.forward_single_stream_fused(
                q,
                k,
                v,
                grid_hw=(1, seq_len),
                head_dim=128,
                wq=wq,
                wk=wk,
                eps=eps,
                cos_sin_q=cs_packed,
                cos_sin_k=cs_packed,
                rope_mode=ROPE_SPLIT_PARTIAL_96,
                dense_mode=True,
                qk_fp8=self.qk_fp8,
                return_fp8=use_sc_fp8,
                pv_fp4=self.pv_fp4,
                nvfp4=self.nvfp4,
                allow_inplace=can_inplace_qkv,
            )

        if use_sc_fp8:
            return forward_to_out_stage_c_fp8_linear(attn.to_out, res[0], res[1], out_dtype=q.dtype)
        out_main = res[0].reshape(hidden_states.size(0), seq_len, heads * head_dim).type_as(q)
        out_main = attn.to_out[0](out_main)
        out_main = attn.to_out[1](out_main)
        return out_main


# ============================================================================
# 4. Public Install / Uninstall Entrypoints
# ============================================================================

def _iter_minimaxh3_attn_modules(model: nn.Module) -> List[Tuple[bool, int, nn.Module]]:
    """Return `[(is_refiner, block_idx, attn_module), ...]` across refiner & main blocks."""
    found: List[Tuple[bool, int, nn.Module]] = []
    refiner = getattr(model, "token_refiner", None)
    ref_blocks = getattr(refiner, "refiner_blocks", None) if refiner is not None else None
    if ref_blocks is not None:
        for r_idx, r_blk in enumerate(ref_blocks):
            attn = getattr(r_blk, "attn", None)
            if attn is not None:
                found.append((True, r_idx, attn))

    main_blocks = getattr(model, "transformer_blocks", None)
    if main_blocks is None:
        main_blocks = getattr(model, "blocks", None)
    if main_blocks is not None:
        for b_idx, blk in enumerate(main_blocks):
            attn = getattr(blk, "attn", None) or getattr(blk, "self_attn", None)
            if attn is not None:
                found.append((False, b_idx, attn))
    return found


def uninstall_minimaxh3_attention(model: nn.Module) -> None:
    """Restore original attention processors and remove pre-hooks installed by `install_minimaxh3_attention`."""
    hooks: Optional[List[Any]] = getattr(model, "_ray_attn_minimaxh3_hooks", None)
    if hooks is not None:
        for h in hooks:
            try:
                h.remove()
            except Exception:
                pass
        delattr(model, "_ray_attn_minimaxh3_hooks")

    for _is_ref, _b_idx, attn in _iter_minimaxh3_attn_modules(model):
        if hasattr(attn, "_ray_attn_orig_processor"):
            orig_proc = attn._ray_attn_orig_processor
            if hasattr(attn, "set_processor"):
                attn.set_processor(orig_proc)
            else:
                attn.processor = orig_proc
            delattr(attn, "_ray_attn_orig_processor")
        if hasattr(attn, "_ray_attn_orig_forward"):
            attn.forward = attn._ray_attn_orig_forward
            delattr(attn, "_ray_attn_orig_forward")

    for attr in ("_ray_attn_scheduler", "_ray_attn_minimaxh3_state", "_ray_attn_engine"):
        if hasattr(model, attr):
            delattr(model, attr)


def install_minimaxh3_attention(
    model: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    qk_fp8: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
    mid_mp_slabs: Optional[int] = None,
    flow_shift: float = 12.0,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
    qkv_proj_fn: Optional[QKVProjFn] = None,
) -> RayAttentionEngine:
    """
    Install fused Ray Attention (`RMSNorm(128) + ROPE_SPLIT_PARTIAL_96 + Prefix-Sun 3D Brick-MMA`
    + empirical 50-block Jacobian `RayStepScheduler.for_minimaxh3`) on a `MiniMaxH3Transformer3DModel`
    (`preset`: `"Dense"`, `"Quality"`, `"Fast"`, `"Auto"`).

    Call `uninstall_minimaxh3_attention(model)` at any time to restore the original model.
    """
    uninstall_minimaxh3_attention(model)
    eng = engine if engine is not None else get_default_engine()

    attn_entries = _iter_minimaxh3_attn_modules(model)
    n_main = sum(1 for is_ref, _, _ in attn_entries if not is_ref)
    if n_main <= 0:
        return eng

    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_minimaxh3(
            n_blocks=n_main,
            preset=preset,
            dense_blocks=dense_blocks,
            flow_shift=flow_shift,
        )
    )

    state: Dict[str, Any] = {
        "step_sigma": None,
        "grid_size": None,
        "num_sink_tokens": 0,
        "wq_wk_cache": {},
        "rope_lru": OrderedDict(),
        "layout_lru": OrderedDict(),
    }
    model._ray_attn_engine = eng
    model._ray_attn_scheduler = sched
    model._ray_attn_minimaxh3_state = state

    # Pre-hook on `model.forward` to auto-discover `(timestep, timestep_indices, position_ids, ...)`
    sig_params: List[str] = []
    try:
        sig_params = list(inspect.signature(model.forward).parameters.keys())
    except Exception:
        sig_params = []

    def _resolve_arg(name: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if name in kwargs:
            return kwargs[name]
        if name in sig_params:
            idx = sig_params.index(name)
            if idx < len(args):
                return args[idx]
        return None

    def _model_pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        ts = _resolve_arg("timestep", args, kwargs)
        ts_idx = _resolve_arg("timestep_indices", args, kwargs)
        pos_ids = _resolve_arg("position_ids", args, kwargs)
        vid_idx = _resolve_arg("video_indices", args, kwargs)
        aud_idx = _resolve_arg("audio_indices", args, kwargs)
        txt_idx = _resolve_arg("text_indices", args, kwargs)

        sig_val = _extract_minimaxh3_sigma(ts, timestep_indices=ts_idx, is_h3_timestep=True)
        if sig_val is not None:
            state["step_sigma"] = sig_val

        inferred = _infer_minimaxh3_layout_cached(
            state,
            position_ids=pos_ids,
            video_indices=vid_idx,
            audio_indices=aud_idx,
            text_indices=txt_idx,
            timestep_indices=ts_idx,
        )
        if inferred is not None:
            state["grid_size"], state["num_sink_tokens"] = inferred

    hooks: List[Any] = [model.register_forward_pre_hook(_model_pre_hook, with_kwargs=True)]
    model._ray_attn_minimaxh3_hooks = hooks

    for is_ref, b_idx, attn in attn_entries:
        orig_proc = getattr(attn, "processor", None)
        proc = RayMiniMaxH3AttnProcessor(
            block_idx=b_idx,
            is_refiner=is_ref,
            engine=eng,
            scheduler=sched,
            state=state,
            orig_processor=orig_proc,
            adaptive_heads=adaptive_heads,
            qk_fp8=qk_fp8,
            pv_fp4=pv_fp4,
            nvfp4=nvfp4,
            mid_mp_slabs=mid_mp_slabs,
            qkv_proj_fn=qkv_proj_fn,
        )
        if orig_proc is not None or hasattr(attn, "set_processor"):
            attn._ray_attn_orig_processor = orig_proc
            if hasattr(attn, "set_processor"):
                attn.set_processor(proc)
            else:
                attn.processor = proc
        else:
            orig_fwd = attn.forward
            attn._ray_attn_orig_forward = orig_fwd

            def _make_fwd(p: RayMiniMaxH3AttnProcessor, a_mod: nn.Module):
                def _patched_forward(
                    hidden_states: torch.Tensor,
                    rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                    attention_mask: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
                    return p(a_mod, hidden_states, rotary_emb, attention_mask)

                return _patched_forward

            attn.forward = _make_fwd(proc, attn)

    return eng
