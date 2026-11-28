"""
Project-agnostic Ray Attention adapter for the `Qwen-Image` family:
  - `Qwen-Image 2.1` (`Qwen-Image-2.1` Base & `Qwen-Image-2.1-Turbo`, Single-Stream Block-Causal + Prefix-KV-Cached DiT, `D = 128`),
  - `Qwen-Image 1.0` (`QwenImageTransformer2DModel`, Dual-Stream `[Img, Txt]` MMDiT, `D = 128`, routed automatically via `RayFluxQwenJointProcessor`).

Zero external framework or host imports — depends strictly on `torch` and `ray_attn`.
"""

from collections import OrderedDict, namedtuple
import math
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._ops import get_ray_ops
from ..core import ROPE_INTERLEAVED, RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..scheduler import RayStepScheduler
from .diffusers_mmdit import RayFluxQwenJointProcessor

_FallbackOutput = namedtuple("Transformer2DModelOutput", ["sample"])
_IMG_TOKENS_PER_SLOT = 4


def _make_model_output(dit: nn.Module, sample: torch.Tensor) -> Any:
    mod = sys.modules.get(dit.__class__.__module__)
    out_cls = getattr(mod, "Transformer2DModelOutput", None) if mod is not None else None
    if out_cls is not None:
        return out_cls(sample=sample)
    return _FallbackOutput(sample=sample)


def _apply_complex_rope_prefix(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_rot = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(x_rot * freqs_cis.unsqueeze(1)).flatten(3).type_as(x)


def _prefix_segments(image_ids: torch.Tensor, prefix_len: int) -> List[Tuple[int, int, bool]]:
    if prefix_len <= 0:
        return []
    prefix_ids = image_ids[:prefix_len].tolist()
    segments: List[Tuple[int, int, bool]] = []
    start = 0
    for idx in range(1, prefix_len + 1):
        if idx == prefix_len or prefix_ids[idx] != prefix_ids[start]:
            segments.append((start, idx, prefix_ids[start] < 0))
            start = idx
    return segments


def _select_mod_rows(params: torch.Tensor, target_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if target_mask is None:
        return params.unsqueeze(1)
    real, zero = params[:-1].unsqueeze(1), params[-1:].unsqueeze(0)
    return torch.where(target_mask.view(1, -1, 1), real, zero)


def uninstall_qwen_image21_attention(dit: nn.Module) -> None:
    if hasattr(dit, "_ray_attn_qwen21_orig_old_forward"):
        orig = dit._ray_attn_qwen21_orig_old_forward
        if hasattr(dit, "_old_forward"):
            dit._old_forward = orig
        else:
            dit.forward = orig
        delattr(dit, "_ray_attn_qwen21_orig_old_forward")
    if hasattr(dit, "_ray_attn_qwen21_orig_forward"):
        orig = dit._ray_attn_qwen21_orig_forward
        if hasattr(dit, "_old_forward") and dit._old_forward is getattr(dit, "_ray_attn_qwen21_wrapper", None):
            dit._old_forward = orig
        else:
            dit.forward = orig
        delattr(dit, "_ray_attn_qwen21_orig_forward")
    if hasattr(dit, "_ray_attn_qwen21_wrapper"):
        delattr(dit, "_ray_attn_qwen21_wrapper")
    if hasattr(dit, "_ray_attn_scheduler"):
        delattr(dit, "_ray_attn_scheduler")


def uninstall_qwen_image_attention(dit: nn.Module) -> None:
    uninstall_qwen_image21_attention(dit)
    orig_procs = getattr(dit, "_ray_attn_qwen_orig_procs", None)
    if orig_procs is not None:
        blocks = getattr(dit, "transformer_blocks", ())
        for idx, proc in orig_procs.items():
            if 0 <= idx < len(blocks) and hasattr(blocks[idx], "attn"):
                attn_mod = blocks[idx].attn
                if hasattr(attn_mod, "set_processor"):
                    attn_mod.set_processor(proc)
                else:
                    attn_mod.processor = proc
        delattr(dit, "_ray_attn_qwen_orig_procs")


def install_qwen_image21_attention(
    dit: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
) -> RayAttentionEngine:
    """
    Patches a `QwenImage21Transformer2DModel` (`Qwen-Image-2.1` Base or `Qwen-Image-2.1-Turbo`) in memory:
      1) Preserves `accelerate` `AlignDevicesHook` (`enable_model_cpu_offload()`) transparently when present,
      2) Caches `image_pad_mask`, `prefix_len`, `valid_pre_idx`, and packed 3-axis Interleaved RoPE `[Img, IdentityPrefix]`
         in an 8-slot `OrderedDict` LRU cache (`0` `.tolist()` / `.nonzero()` CPU-GPU pipeline stalls on cached steps),
      3) Skips redundant `txt_in`, joint-sequence `repeat_interleave` scatter, and `128` full-tensor `torch.where`
         modulation broadcasts on `kv_cache_mode == "cached"` steps,
      4) Executes fused `RMSNorm(128) + 3D Interleaved RoPE + Zero-Cat Cached-Prefix Brick-MMA` (`forward_mmdit_joint`
         with `need_txt_out=False`) and in-place `SwiGLU` across all `32` blocks.
    Call `uninstall_qwen_image_attention(dit)` to restore.
    """
    uninstall_qwen_image_attention(dit)
    eng = engine if engine is not None else get_default_engine()

    blocks = getattr(dit, "transformer_blocks", ())
    n_blocks = len(blocks)
    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_qwen_image(n_blocks, preset=preset, dense_blocks=dense_blocks)
    )
    dit._ray_attn_scheduler = sched

    from ..convrot import RayFP32Linear, project_qkv_convrot, project_shared_convrot
    from ..gguf import resolve_linear_compute_dtype

    def _proj_qkv(attn_m: nn.Module, h_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if callable(getattr(attn_m, "project_qkv", None)):
            return attn_m.project_qkv(h_t)
        return project_qkv_convrot(attn_m, h_t)

    max_lru_slots = 8
    norm_w_cache: Dict[Tuple[int, torch.device], Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]] = {}
    dummy_q_cache: Dict[Tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
    meta_cache: "OrderedDict[Tuple, Tuple]" = OrderedDict()
    shape_meta_cache: "OrderedDict[Tuple, Tuple]" = OrderedDict()

    def _extract_norm_weight(mod: Optional[nn.Module], dev: torch.device, isolated_mode: bool = False) -> Optional[torch.Tensor]:
        if mod is None:
            return None
        w = getattr(mod, "weight", None)
        if w is None:
            w = getattr(mod, "scale", None)
        if w is None:
            return None
        wf = w.float() if isolated_mode else w.detach().float()
        if "ZeroCenter" in type(mod).__name__:
            wf = wf + 1.0
        return wf.to(dev) if isolated_mode else wf.to(dev).contiguous()

    def _get_attn_norm_weights(idx: int, attn_mod: nn.Module, dev: torch.device, ref_tensor: torch.Tensor):
        nq = getattr(attn_mod, "norm_q", None)
        nk = getattr(attn_mod, "norm_k", None)
        eps_val = float(getattr(nq, "eps", 1e-6)) if nq is not None else 1e-6
        wq_raw = getattr(nq, "weight", None) if nq is not None else None
        wk_raw = getattr(nk, "weight", None) if nk is not None else None
        if _is_graph_isolated(ref_tensor) or (
            torch.is_grad_enabled()
            and ((wq_raw is not None and wq_raw.requires_grad) or (wk_raw is not None and wk_raw.requires_grad))
        ):
            return _extract_norm_weight(nq, dev, True), _extract_norm_weight(nk, dev, True), eps_val
        ck = (idx, dev)
        hit = norm_w_cache.get(ck)
        if hit is None:
            hit = (_extract_norm_weight(nq, dev, False), _extract_norm_weight(nk, dev, False), eps_val)
            norm_w_cache[ck] = hit
        return hit

    def _get_dummy_q(bsz: int, s_pre: int, n_heads: int, head_dim: int, dtype: torch.dtype, dev: torch.device, ref_tensor: torch.Tensor) -> torch.Tensor:
        if _is_graph_isolated(ref_tensor):
            return torch.zeros((1, 1, n_heads, head_dim), dtype=dtype, device=dev).expand(bsz, s_pre, n_heads, head_dim)
        dk = (n_heads * head_dim, dtype, dev)
        base = dummy_q_cache.get(dk)
        if base is None:
            base = torch.zeros((1, 1, n_heads, head_dim), dtype=dtype, device=dev)
            dummy_q_cache[dk] = base
        return base.expand(bsz, s_pre, n_heads, head_dim)

    def _run_swiglu(mlp: nn.Module, x_in: torch.Tensor, can_inplace: bool) -> torch.Tensor:
        if hasattr(mlp, "out") and (
            callable(getattr(mlp, "project_ffn", None)) or (hasattr(mlp, "gate_layer") and hasattr(mlp, "proj"))
        ):
            if callable(getattr(mlp, "project_ffn", None)):
                g, u = mlp.project_ffn(x_in)
            else:
                g, u = project_shared_convrot(x_in, (mlp.gate_layer, mlp.proj))
            if not can_inplace:
                return mlp.out(F.silu(g) * u)
            F.silu(g, inplace=True)
            g.mul_(u)
            del u
            out = mlp.out(g)
            del g
            return out
        return mlp(x_in)

    def _attend_img_with_prefix(
        b_idx: int,
        attn_mod: nn.Module,
        qi: torch.Tensor,
        ki: torch.Tensor,
        vi: torch.Tensor,
        k_pre_v: Optional[torch.Tensor],
        v_pre_v: Optional[torch.Tensor],
        gh: int,
        gw: int,
        s_pre_valid: int,
        cs_img_id: torch.Tensor,
        t_val: float,
        n_brk: int,
        *,
        fuse_to_out: bool = False,
    ) -> torch.Tensor:
        from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

        bsz, s_img, inner_dim = qi.shape
        head_dim = inner_dim // attn_mod.heads
        n_heads = inner_dim // head_dim
        wq_f32, wk_f32, eps_q = _get_attn_norm_weights(b_idx, attn_mod, qi.device, qi)
        eff_dense, _, rh, rw, margin, cap = sched.resolve_2d(b_idx, t_val, n_brk, s_img)
        use_sc = fuse_to_out and can_fuse_stage_c_fp8_to_out(blk_to_out := getattr(attn_mod, "to_out", None), qi)

        if s_pre_valid > 0 and k_pre_v is not None and v_pre_v is not None:
            qt_dummy = _get_dummy_q(bsz, s_pre_valid, n_heads, head_dim, qi.dtype, qi.device, qi)
            if use_sc:
                out_f8, out_sc, _, _, _ = eng.forward_mmdit_joint(
                    qi,
                    ki,
                    vi,
                    qt_dummy,
                    k_pre_v,
                    v_pre_v,
                    grid_hw=(gh, gw),
                    head_dim=head_dim,
                    wq_img=wq_f32,
                    wk_img=wk_f32,
                    wq_txt=None,
                    wk_txt=None,
                    eps=eps_q,
                    need_txt_out=False,
                    cos_sin_q=cs_img_id,
                    rope_mode=ROPE_INTERLEAVED,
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
                return forward_to_out_stage_c_fp8_linear(blk_to_out, out_f8, out_sc, out_dtype=qi.dtype)
            out_img, _, _ = eng.forward_mmdit_joint(
                qi,
                ki,
                vi,
                qt_dummy,
                k_pre_v,
                v_pre_v,
                grid_hw=(gh, gw),
                head_dim=head_dim,
                wq_img=wq_f32,
                wk_img=wk_f32,
                wq_txt=None,
                wk_txt=None,
                eps=eps_q,
                need_txt_out=False,
                cos_sin_q=cs_img_id,
                rope_mode=ROPE_INTERLEAVED,
                dense_mode=eff_dense,
                radius_h=rh,
                radius_w=rw,
                sem_margin=margin,
                max_active_bricks=cap,
                use_multipole=True,
                smooth_k=True,
                adaptive_heads=adaptive_heads,
            )
            return out_img.reshape(bsz, s_img, inner_dim)

        if use_sc:
            out_f8, out_sc, _ = eng.forward_single_stream_fused(
                qi,
                ki,
                vi,
                grid_hw=(gh, gw),
                prefix_tokens=0,
                head_dim=head_dim,
                wq=wq_f32,
                wk=wk_f32,
                eps=eps_q,
                cos_sin_q=cs_img_id,
                rope_mode=ROPE_INTERLEAVED,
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
            return forward_to_out_stage_c_fp8_linear(blk_to_out, out_f8, out_sc, out_dtype=qi.dtype)

        out_nhd, _ = eng.forward_single_stream_fused(
            qi,
            ki,
            vi,
            grid_hw=(gh, gw),
            prefix_tokens=0,
            head_dim=head_dim,
            wq=wq_f32,
            wk=wk_f32,
            eps=eps_q,
            cos_sin_q=cs_img_id,
            rope_mode=ROPE_INTERLEAVED,
            dense_mode=eff_dense,
            radius_h=rh,
            radius_w=rw,
            sem_margin=margin,
            max_active_bricks=cap,
            use_multipole=True,
            smooth_k=True,
            adaptive_heads=adaptive_heads,
        )
        if fuse_to_out and blk_to_out is not None:
            out_flat = out_nhd.reshape(bsz, s_img, inner_dim)
            return blk_to_out[1](blk_to_out[0](out_flat))
        return out_nhd.reshape(bsz, s_img, inner_dim)

    use_hook_slot = hasattr(dit, "_hf_hook") and hasattr(dit, "_old_forward")
    orig_fwd = dit._old_forward if use_hook_slot else dit.forward

    def _ray_qwen21_forward(
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: List[List[Tuple[int, int, int]]],
        img_mask: torch.Tensor,
        encoder_hidden_states_mask: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        kv_cache: Any = None,
        kv_cache_mode: Optional[str] = None,
        return_dict: bool = True,
        *args,
        **kwargs,
    ):
        cfg = getattr(dit, "config", None)
        head_dim = int(getattr(cfg, "attention_head_dim", 128))
        causal_cond = bool(getattr(cfg, "causal_condition", True))
        sp_size = int(getattr(dit, "sp_world_size", 1))
        isolated = _is_graph_isolated(hidden_states)

        if (
            args
            or kwargs
            or (not hidden_states.is_cuda)
            or head_dim != 128
            or sp_size > 1
            or (attention_kwargs and len(attention_kwargs) > 0)
            or (torch.is_grad_enabled() and getattr(dit, "gradient_checkpointing", False))
            or not img_shapes
            or not img_shapes[0]
        ):
            return orig_fwd(
                hidden_states,
                encoder_hidden_states,
                timestep,
                img_shapes,
                img_mask,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=kv_cache,
                kv_cache_mode=kv_cache_mode,
                return_dict=return_dict,
                *args,
                **kwargs,
            )

        if kv_cache is not None and (not causal_cond or kv_cache_mode not in ("extract", "cached")):
            return orig_fwd(
                hidden_states,
                encoder_hidden_states,
                timestep,
                img_shapes,
                img_mask,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=kv_cache,
                kv_cache_mode=kv_cache_mode,
                return_dict=return_dict,
            )
        if kv_cache is None and kv_cache_mode is not None:
            return orig_fwd(
                hidden_states,
                encoder_hidden_states,
                timestep,
                img_shapes,
                img_mask,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=kv_cache,
                kv_cache_mode=kv_cache_mode,
                return_dict=return_dict,
            )

        shapes_0 = tuple((int(s[0]), int(s[1]), int(s[2])) for s in img_shapes[0])
        tf, gh, gw = shapes_0[-1]
        target_tokens = tf * gh * gw
        if tf != 1 or gh < 8 or gw < 8 or target_tokens <= 0:
            return orig_fwd(
                hidden_states,
                encoder_hidden_states,
                timestep,
                img_shapes,
                img_mask,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=kv_cache,
                kv_cache_mode=kv_cache_mode,
                return_dict=return_dict,
            )

        bsz = int(hidden_states.shape[0])
        dev = hidden_states.device
        ops = get_ray_ops()
        can_cache = (not torch.is_grad_enabled()) and (not isolated)
        can_inplace = (not torch.is_grad_enabled()) and (not torch.compiler.is_compiling())

        sk = (
            tuple(img_mask.shape),
            shapes_0,
            () if encoder_hidden_states_mask is None else tuple(encoder_hidden_states_mask.shape),
            int(encoder_hidden_states.shape[1]),
            bsz,
            dev,
            id(ops),
        )
        mk = None
        hit_meta = None
        meta_valid = False
        if not torch.compiler.is_compiling():
            mk = (
                int(img_mask.data_ptr()),
                tuple(img_mask.shape),
                shapes_0,
                0 if encoder_hidden_states_mask is None else int(encoder_hidden_states_mask.data_ptr()),
                () if encoder_hidden_states_mask is None else tuple(encoder_hidden_states_mask.shape),
                bsz,
                dev,
                id(ops),
            )
            hit_meta = meta_cache.get(mk)
            if hit_meta is not None:
                w_im, w_em = hit_meta[0]
                if w_im() is img_mask and (w_em is None or w_em() is encoder_hidden_states_mask):
                    if not isolated:
                        meta_cache.move_to_end(mk)
                    meta_valid = True

        if not meta_valid and isolated:
            hit_shape = shape_meta_cache.get(sk)
            if hit_shape is not None:
                hit_meta = hit_shape
                meta_valid = True

        if meta_valid:
            (
                _,
                supported_layout,
                repeats,
                image_pad_mask,
                target_token_mask,
                prefix_len,
                valid_pre_idx,
                s_pre_valid,
                rotary_pre,
                cs_img_id,
                seg_specs,
            ) = hit_meta
        elif isolated:
            if kv_cache_mode == "cached" and kv_cache is not None:
                cached_k0, _ = kv_cache.get_layer(0).get()
                s_pre_valid = int(cached_k0.shape[1])
                valid_pre_idx = None
                prefix_len = s_pre_valid
                repeats = None
                image_pad_mask = None
                target_token_mask = None
                rotary_pre = None
                seg_specs = []
                img_only_mask = torch.ones((target_tokens,), dtype=torch.bool, device=dev)
                rot_img = dit.pos_embed([(1, gh, gw)], img_only_mask, device=dev)[-target_tokens:]
                cs_img_only = (torch.view_as_real(rot_img) if rot_img.is_complex() else rot_img).reshape(1, target_tokens, 1, 128)
                if s_pre_valid > 0:
                    id_c = torch.ones((s_pre_valid, 64), dtype=torch.complex64, device=dev)
                    cs_id = torch.view_as_real(id_c).reshape(1, s_pre_valid, 1, 128)
                    cs_img_id = torch.cat([cs_img_only, cs_id], dim=1).contiguous()
                else:
                    cs_img_id = cs_img_only.contiguous()
                supported_layout = True
            else:
                return orig_fwd(
                    hidden_states,
                    encoder_hidden_states,
                    timestep,
                    img_shapes,
                    img_mask,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    attention_kwargs=attention_kwargs,
                    kv_cache=kv_cache,
                    kv_cache_mode=kv_cache_mode,
                    return_dict=return_dict,
                )
        else:
            repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
            image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)
            image_ids, target_token_mask = dit.build_token_metadata(image_pad_mask, list(shapes_0))
            prefix_len = int((~target_token_mask).sum().item())
            total_joint = int(target_token_mask.shape[0])
            supported_layout = (
                total_joint == prefix_len + target_tokens
                and bool(target_token_mask[prefix_len:].all().item())
            )

            valid_pre_idx = None
            s_pre_valid = prefix_len
            rotary_pre = None
            cs_img_id = None
            seg_specs = []

            if supported_layout:
                joint_key_valid = None
                if encoder_hidden_states_mask is not None:
                    joint_key_valid = torch.ones(bsz, total_joint, dtype=torch.bool, device=dev)
                    text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
                    vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]]
                    joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]
                    if bsz > 1 and not bool(torch.equal(joint_key_valid[0], joint_key_valid[-1])):
                        supported_layout = False

                if supported_layout:
                    if joint_key_valid is not None:
                        pre_valid_0 = joint_key_valid[0, :prefix_len]
                        if not bool(pre_valid_0.all().item()):
                            valid_pre_idx = torch.nonzero(pre_valid_0, as_tuple=False).squeeze(-1)
                            s_pre_valid = int(valid_pre_idx.numel())

                    rotary_full = dit.pos_embed(list(shapes_0), image_pad_mask, device=dev)
                    rotary_pre = rotary_full[:prefix_len]
                    rotary_img = rotary_full[prefix_len:]
                    cs_img_only = (torch.view_as_real(rotary_img) if rotary_img.is_complex() else rotary_img).reshape(
                        1, target_tokens, 1, 128
                    )
                    if s_pre_valid > 0:
                        id_c = torch.ones((s_pre_valid, 64), dtype=torch.complex64, device=dev)
                        cs_id = torch.view_as_real(id_c).reshape(1, s_pre_valid, 1, 128)
                        cs_img_id = torch.cat([cs_img_only, cs_id], dim=1).contiguous()
                    else:
                        cs_img_id = cs_img_only.contiguous()

                    raw_segs = _prefix_segments(image_ids, prefix_len)
                    for s_beg, s_end, is_txt in raw_segs:
                        s_mask = None
                        if is_txt:
                            s_len = s_end - s_beg
                            s_mask = torch.cat(
                                [
                                    torch.ones(s_len, s_beg, dtype=torch.bool, device=dev),
                                    torch.tril(torch.ones(s_len, s_len, dtype=torch.bool, device=dev)),
                                ],
                                dim=1,
                            )[None, None]
                        if joint_key_valid is not None:
                            kv_sub = joint_key_valid[:, None, None, :s_end]
                            s_mask = kv_sub if s_mask is None else (s_mask & kv_sub)
                        seg_specs.append((s_beg, s_end, s_mask))

            if can_cache and mk is not None:
                try:
                    w_refs = (
                        weakref.ref(img_mask),
                        None if encoder_hidden_states_mask is None else weakref.ref(encoder_hidden_states_mask),
                    )
                    entry_val = (
                        w_refs,
                        supported_layout,
                        repeats,
                        image_pad_mask,
                        target_token_mask,
                        prefix_len,
                        valid_pre_idx,
                        s_pre_valid,
                        rotary_pre,
                        cs_img_id,
                        seg_specs,
                    )
                    meta_cache[mk] = entry_val
                    if len(meta_cache) > max_lru_slots:
                        meta_cache.popitem(last=False)
                    shape_meta_cache[sk] = entry_val
                    if len(shape_meta_cache) > max_lru_slots:
                        shape_meta_cache.popitem(last=False)
                except TypeError:
                    pass

        if not supported_layout:
            return orig_fwd(
                hidden_states,
                encoder_hidden_states,
                timestep,
                img_shapes,
                img_mask,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=kv_cache,
                kv_cache_mode=kv_cache_mode,
                return_dict=return_dict,
            )

        t_val = 0.55 if isolated else (float(timestep.detach().flatten()[0].item()) if timestep.numel() > 0 else 1.0)
        if t_val > 1.001:
            t_val = t_val / 1000.0

        topo = eng.get_topology(hidden_states, target_tokens + s_pre_valid, (1, gh, gw), num_sink_tokens=s_pre_valid)
        n_brk = topo.num_kv_bricks

        # =====================================================================
        # FAST PATH A: `kv_cache_mode == "cached"` (Steps 1 .. N-1)
        # =====================================================================
        if kv_cache_mode == "cached" and kv_cache is not None:
            img_in_toks = hidden_states[:, -target_tokens:] if hidden_states.shape[1] > target_tokens else hidden_states
            img_in_dt = resolve_linear_compute_dtype(dit.img_in, img_in_toks.dtype)
            img_has_f32 = isinstance(dit.img_in, nn.Module) and any(isinstance(m, RayFP32Linear) for m in dit.img_in.modules())
            img_states = dit.img_in(
                img_in_toks if img_has_f32 or img_in_toks.dtype == img_in_dt else img_in_toks.to(img_in_dt)
            )

            t_in = timestep.to(img_states.dtype)
            t_cat = torch.cat([t_in, t_in.new_zeros(1)], dim=0) if causal_cond else t_in
            temb = dit.time_text_embed(t_cat, img_states)
            mod_dt = resolve_linear_compute_dtype(dit.modulation, img_states.dtype)
            mod_has_f32 = isinstance(dit.modulation, nn.Module) and any(
                isinstance(m, RayFP32Linear) for m in dit.modulation.modules()
            )
            mod_full = dit.modulation(
                temb if mod_has_f32 or temb.dtype == mod_dt else temb.to(mod_dt)
            ).to(img_states.dtype)
            mod_real = (mod_full[:-1] if causal_cond else mod_full).unsqueeze(1)
            s1, g1, s2, g2 = mod_real.chunk(4, dim=-1)
            one_plus_s1 = 1.0 + s1
            tanh_g1 = g1.tanh()
            one_plus_s2 = 1.0 + s2
            tanh_g2 = g2.tanh()

            for b_idx, blk in enumerate(blocks):
                _pre_b = getattr(blk, "_ray_block_prefetch_pre", None)
                if _pre_b is not None:
                    _pre_b(blk, ())
                h_mod1 = blk.img_norm1(img_states)
                h_mod1 = h_mod1.mul_(one_plus_s1) if can_inplace else (h_mod1 * one_plus_s1)
                qi, ki, vi = _proj_qkv(blk.attn, h_mod1)
                del h_mod1

                cached_k, cached_v = kv_cache.get_layer(b_idx).get()
                k_pre_v = cached_k if valid_pre_idx is None else cached_k.index_select(1, valid_pre_idx)
                v_pre_v = cached_v if valid_pre_idx is None else cached_v.index_select(1, valid_pre_idx)

                attn_out = _attend_img_with_prefix(
                    b_idx, blk.attn, qi, ki, vi, k_pre_v, v_pre_v, gh, gw, s_pre_valid, cs_img_id, t_val, n_brk,
                    fuse_to_out=True,
                )
                del qi, ki, vi
                img_states = img_states + tanh_g1 * attn_out
                del attn_out

                h_mod2 = blk.img_norm2(img_states)
                h_mod2 = h_mod2.mul_(one_plus_s2) if can_inplace else (h_mod2 * one_plus_s2)
                mlp_out = _run_swiglu(blk.img_mlp, h_mod2, can_inplace)
                del h_mod2
                img_states = img_states + tanh_g2 * mlp_out
                del mlp_out

                if img_states.dtype == torch.float16:
                    img_states = img_states.clamp(-65504, 65504)
                _post_b = getattr(blk, "_ray_block_prefetch_post", None)
                if _post_b is not None:
                    _post_b(blk, (), None)

            temb_real = temb[:-1] if causal_cond else temb
            out_scale = 1.0 + dit.norm_out.linear(dit.norm_out.silu(temb_real).to(img_states.dtype)).unsqueeze(1)
            img_states = dit.norm_out.norm(img_states) * out_scale
            output = dit.proj_out(img_states)
            if not return_dict:
                return (output,)
            return _make_model_output(dit, output)

        # =====================================================================
        # PATH B: `kv_cache_mode == "extract"` or `None` (Step 0 / uncached)
        # =====================================================================
        img_in_dt = resolve_linear_compute_dtype(dit.img_in, hidden_states.dtype)
        img_has_f32 = isinstance(dit.img_in, nn.Module) and any(isinstance(m, RayFP32Linear) for m in dit.img_in.modules())
        img_proj = dit.img_in(
            hidden_states if img_has_f32 or hidden_states.dtype == img_in_dt else hidden_states.to(img_in_dt)
        )
        txt_in_dt = resolve_linear_compute_dtype(dit.txt_in, img_proj.dtype)
        txt_has_f32 = isinstance(dit.txt_in, nn.Module) and any(isinstance(m, RayFP32Linear) for m in dit.txt_in.modules())
        txt_proj = dit.txt_in(
            encoder_hidden_states
            if txt_has_f32 or encoder_hidden_states.dtype == txt_in_dt
            else encoder_hidden_states.to(txt_in_dt)
        )
        if txt_proj.dtype != img_proj.dtype:
            txt_proj = txt_proj.to(img_proj.dtype)

        joint_states = torch.cat(
            [
                txt_proj,
                txt_proj.new_zeros(bsz, target_tokens // _IMG_TOKENS_PER_SLOT, txt_proj.shape[2]),
            ],
            dim=1,
        )
        joint_states = joint_states.repeat_interleave(repeats, dim=1)
        if torch.compiler.is_compiling():
            joint_states = joint_states.clone()
        joint_states[:, image_pad_mask] = img_proj
        del img_proj, txt_proj

        t_in = timestep.to(joint_states.dtype)
        if causal_cond:
            t_cat = torch.cat([t_in, t_in.new_zeros(1)], dim=0)
            mod_mask = target_token_mask
        else:
            t_cat = t_in
            mod_mask = None
        temb = dit.time_text_embed(t_cat, joint_states)
        mod_dt = resolve_linear_compute_dtype(dit.modulation, joint_states.dtype)
        mod_has_f32 = isinstance(dit.modulation, nn.Module) and any(
            isinstance(m, RayFP32Linear) for m in dit.modulation.modules()
        )
        mod_full = dit.modulation(
            temb if mod_has_f32 or temb.dtype == mod_dt else temb.to(mod_dt)
        ).to(joint_states.dtype)
        mod1, mod2 = mod_full.chunk(2, dim=-1)
        s1_raw, g1_raw = mod1.chunk(2, dim=-1)
        s2_raw, g2_raw = mod2.chunk(2, dim=-1)
        one_plus_s1_j = 1.0 + _select_mod_rows(s1_raw, mod_mask)
        tanh_g1_j = _select_mod_rows(g1_raw, mod_mask).tanh()
        one_plus_s2_j = 1.0 + _select_mod_rows(s2_raw, mod_mask)
        tanh_g2_j = _select_mod_rows(g2_raw, mod_mask).tanh()

        for b_idx, blk in enumerate(blocks):
            _pre_b = getattr(blk, "_ray_block_prefetch_pre", None)
            if _pre_b is not None:
                _pre_b(blk, ())
            h_mod1 = blk.img_norm1(joint_states)
            h_mod1 = h_mod1.mul_(one_plus_s1_j) if can_inplace else (h_mod1 * one_plus_s1_j)

            if prefix_len > 0:
                h_pre = h_mod1[:, :prefix_len]
                h_img = h_mod1[:, prefix_len:]
                del h_mod1

                q_p, k_p, v_p = _proj_qkv(blk.attn, h_pre)
                q_pre = q_p.unflatten(-1, (-1, head_dim))
                k_pre = k_p.unflatten(-1, (-1, head_dim))
                v_pre = v_p.unflatten(-1, (-1, head_dim))
                del h_pre, q_p, k_p, v_p
                q_pre = blk.attn.norm_q(q_pre).to(v_pre.dtype)
                k_pre = blk.attn.norm_k(k_pre).to(v_pre.dtype)
                if rotary_pre is not None:
                    q_pre = _apply_complex_rope_prefix(q_pre, rotary_pre)
                    k_pre = _apply_complex_rope_prefix(k_pre, rotary_pre)

                if kv_cache is not None and kv_cache_mode == "extract":
                    kv_cache.get_layer(b_idx).store(k_pre.clone(), v_pre.clone())

                pre_outs: List[torch.Tensor] = []
                q_pre_hnd = q_pre.transpose(1, 2)
                k_pre_hnd = k_pre.transpose(1, 2)
                v_pre_hnd = v_pre.transpose(1, 2)
                for s_beg, s_end, s_mask in seg_specs:
                    seg_o = F.scaled_dot_product_attention(
                        q_pre_hnd[:, :, s_beg:s_end, :],
                        k_pre_hnd[:, :, :s_end, :],
                        v_pre_hnd[:, :, :s_end, :],
                        attn_mask=s_mask,
                        dropout_p=0.0,
                        is_causal=False,
                    ).transpose(1, 2)
                    pre_outs.append(seg_o.reshape(bsz, s_end - s_beg, -1))
                del q_pre, q_pre_hnd, k_pre_hnd, v_pre_hnd
                out_pre_flat = torch.cat(pre_outs, dim=1) if len(pre_outs) > 1 else pre_outs[0]

                qi, ki, vi = _proj_qkv(blk.attn, h_img)
                del h_img

                k_pre_v = k_pre if valid_pre_idx is None else k_pre.index_select(1, valid_pre_idx)
                v_pre_v = v_pre if valid_pre_idx is None else v_pre.index_select(1, valid_pre_idx)
                out_img_flat = _attend_img_with_prefix(
                    b_idx, blk.attn, qi, ki, vi, k_pre_v, v_pre_v, gh, gw, s_pre_valid, cs_img_id, t_val, n_brk
                )
                del qi, ki, vi, k_pre, v_pre
                attn_flat = torch.cat([out_pre_flat, out_img_flat], dim=1)
                del out_pre_flat, out_img_flat
                attn_out = blk.attn.to_out[1](blk.attn.to_out[0](attn_flat))
                del attn_flat
            else:
                qi, ki, vi = _proj_qkv(blk.attn, h_mod1)
                del h_mod1
                attn_out = _attend_img_with_prefix(
                    b_idx, blk.attn, qi, ki, vi, None, None, gh, gw, 0, cs_img_id, t_val, n_brk,
                    fuse_to_out=True,
                )
                del qi, ki, vi

            joint_states = joint_states + tanh_g1_j * attn_out
            del attn_out

            h_mod2 = blk.img_norm2(joint_states)
            h_mod2 = h_mod2.mul_(one_plus_s2_j) if can_inplace else (h_mod2 * one_plus_s2_j)
            mlp_out = _run_swiglu(blk.img_mlp, h_mod2, can_inplace)
            del h_mod2
            joint_states = joint_states + tanh_g2_j * mlp_out
            del mlp_out

            if joint_states.dtype == torch.float16:
                joint_states = joint_states.clamp(-65504, 65504)
            _post_b = getattr(blk, "_ray_block_prefetch_post", None)
            if _post_b is not None:
                _post_b(blk, (), None)

        joint_states = dit.norm_out(joint_states, temb, mod_mask)
        output = dit.proj_out(joint_states)
        if not return_dict:
            return (output,)
        return _make_model_output(dit, output)

    dit._ray_attn_qwen21_wrapper = _ray_qwen21_forward
    if use_hook_slot:
        dit._ray_attn_qwen21_orig_old_forward = orig_fwd
        dit._old_forward = _ray_qwen21_forward
    else:
        dit._ray_attn_qwen21_orig_forward = orig_fwd
        dit.forward = _ray_qwen21_forward
    return eng


def install_qwen_image_attention(
    dit: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
) -> RayAttentionEngine:
    """
    Umbrella dispatcher for the `Qwen-Image` family:
      - `Qwen-Image 2.1` (`QwenImage21Transformer2DModel`, single-stream + prefix KV cache) -> `install_qwen_image21_attention`
      - `Qwen-Image 1.0` (`QwenImageTransformer2DModel`, dual-stream `add_q_proj` MMDiT) -> per-block `RayFluxQwenJointProcessor`
    """
    blocks = getattr(dit, "transformer_blocks", ())
    if len(blocks) > 0 and hasattr(blocks[0], "attn") and hasattr(blocks[0].attn, "add_q_proj"):
        uninstall_qwen_image_attention(dit)
        eng = engine if engine is not None else get_default_engine()
        orig_procs: Dict[int, Any] = {}
        proc = RayFluxQwenJointProcessor(preset=preset, adaptive_heads=adaptive_heads, engine=eng)
        for idx, blk in enumerate(blocks):
            attn_mod = getattr(blk, "attn", None)
            if attn_mod is None:
                continue
            orig_procs[idx] = getattr(attn_mod, "processor", None)
            if hasattr(attn_mod, "set_processor"):
                attn_mod.set_processor(proc)
            else:
                attn_mod.processor = proc
        dit._ray_attn_qwen_orig_procs = orig_procs
        return eng

    return install_qwen_image21_attention(
        dit,
        preset=preset,
        adaptive_heads=adaptive_heads,
        engine=engine,
        scheduler=scheduler,
        dense_blocks=dense_blocks,
    )
