"""
Plug-and-play Ray Attention adapter for `LTX-Video` / `LTX-2.5 22B` (`LTXAVModel` & `LTXVModel`).

Zero project-specific imports: duck-typed against `model.transformer_blocks[*].attn1` plus
optional `model._prepare_timestep` / `model._process_transformer_blocks` hooks so `(T, H, W)`
3D grid topology, keyframe guide suffix tokens (`I2V` / `FLF2V` / `IC-LoRA` / `RefMod`),
`step_sigma`, `block_idx`, and per-step `FP32` 3D RoPE packing work automatically with zero
host-engine modifications.
"""

import math
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn

from .. import custom_ops
from .._ops import get_ray_ops
from ..core import ROPE_INTERLEAVED, ROPE_NONE, ROPE_SPLIT_HALF, RayAttentionEngine, _is_graph_isolated
from ..functional import get_default_engine
from ..scheduler import RayStepScheduler


def _is_guide_attn_mask(mask: Any, seq_len: int = 0) -> bool:
    """Duck-typed check for LTX `GuideAttentionMask` (`guide_start`, `tracked_count`, `noisy_mask`)."""
    if mask is None or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    g_start = getattr(mask, "guide_start", None)
    t_count = getattr(mask, "tracked_count", None)
    noisy_m = getattr(mask, "noisy_mask", None)
    if not isinstance(g_start, int) or not isinstance(t_count, int) or not isinstance(noisy_m, torch.Tensor):
        return False
    if g_start < 128 or t_count <= 0:
        return False
    if seq_len > 0 and (g_start + t_count != seq_len):
        return False
    return True


def _sdpa_with_lse(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    key_log_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute exact `(out_hnd [B, H, M, D], lse_bhs [B, H, M] in FP32 natural log)` for guide cross-terms.
    Accepts zero-copy strided `BHSD` views (`q.transpose(1, 2)`) directly via cuDNN / Flash / MemEff SDPA.
    """
    m_len = int(q_hnd.size(2))
    scale = 1.0 / math.sqrt(float(q_hnd.size(-1)))
    if key_log_bias is None:
        try:
            res = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q_hnd, k_hnd, v_hnd, None, True, 0.0, False, False, scale=scale
            )
            return res[0], res[1].squeeze(-1)[..., :m_len].float()
        except Exception:
            pass
        try:
            res = torch.ops.aten._scaled_dot_product_flash_attention(
                q_hnd, k_hnd, v_hnd, 0.0, False, False, scale=scale
            )
            return res[0], res[1].squeeze(-1)[..., :m_len].float()
        except Exception:
            pass

    try:
        bias_arg = key_log_bias.to(dtype=q_hnd.dtype).expand(q_hnd.size(0), q_hnd.size(1), m_len, k_hnd.size(2)) if key_log_bias is not None else None
        res = torch.ops.aten._scaled_dot_product_efficient_attention(
            q_hnd, k_hnd, v_hnd, bias_arg, True, 0.0, False, scale=scale
        )
        return res[0], res[1].squeeze(-1)[..., :m_len].float()
    except Exception:
        pass

    b, h, _, d = q_hnd.shape
    out_hnd = torch.empty((b, h, m_len, d), device=q_hnd.device, dtype=v_hnd.dtype)
    lse_bhs = torch.empty((b, h, m_len), device=q_hnd.device, dtype=torch.float32)
    k_t = k_hnd.transpose(-2, -1)
    bias_f32 = key_log_bias.float() if key_log_bias is not None else None
    tile_m = 1024
    for m0 in range(0, m_len, tile_m):
        m1 = min(m_len, m0 + tile_m)
        scores = torch.matmul(q_hnd[:, :, m0:m1], k_t).float() * scale
        if bias_f32 is not None:
            scores = scores + bias_f32
        lse_c = torch.logsumexp(scores, dim=-1)
        valid = torch.isfinite(lse_c).unsqueeze(-1)
        probs = torch.where(valid, torch.exp(scores - torch.where(valid, lse_c.unsqueeze(-1), 0.0)), 0.0).to(
            v_hnd.dtype
        )
        out_hnd[:, :, m0:m1] = torch.matmul(probs, v_hnd)
        lse_bhs[:, :, m0:m1] = lse_c
    return out_hnd, lse_bhs


def _merge_lse_pair(
    o1_nhd: torch.Tensor,
    lse1_bhs: torch.Tensor,
    o2_nhd: torch.Tensor,
    lse2_bhs: torch.Tensor,
) -> torch.Tensor:
    """Exact overflow-free 2-partition Softmax merge: `(e^L1 O1 + e^L2 O2) / (e^L1 + e^L2)`."""
    diff = (lse2_bhs - lse1_bhs).nan_to_num(nan=0.0, posinf=88.0, neginf=-88.0)
    w2 = torch.sigmoid(diff).transpose(1, 2).unsqueeze(-1).to(o1_nhd.dtype)
    return torch.lerp(o1_nhd, o2_nhd, w2)


def uninstall_ltx_attention(model: nn.Module) -> None:
    if hasattr(model, "_ray_attn_orig_prepare_timestep"):
        model._prepare_timestep = model._ray_attn_orig_prepare_timestep
        delattr(model, "_ray_attn_orig_prepare_timestep")
    if hasattr(model, "_ray_attn_orig_prepare_pe"):
        model._prepare_positional_embeddings = model._ray_attn_orig_prepare_pe
        delattr(model, "_ray_attn_orig_prepare_pe")
    if hasattr(model, "_ray_attn_orig_process_blocks"):
        model._process_transformer_blocks = model._ray_attn_orig_process_blocks
        delattr(model, "_ray_attn_orig_process_blocks")
    if hasattr(model, "_ray_attn_scheduler"):
        delattr(model, "_ray_attn_scheduler")
    if hasattr(model, "_ray_attn_state"):
        delattr(model, "_ray_attn_state")

    blocks = getattr(model, "transformer_blocks", None)
    if blocks is None:
        return
    for blk in blocks:
        attn = getattr(blk, "attn1", None)
        if attn is not None and hasattr(attn, "_ray_attn_orig_forward"):
            attn.forward = attn._ray_attn_orig_forward
            delattr(attn, "_ray_attn_orig_forward")


def _infer_grid_from_orig_shape(
    orig_shape: Any,
    seq_len: int,
    num_guide_tokens: int,
    patch_size: Any = (1, 1, 1),
):
    if not isinstance(orig_shape, (list, tuple)) or len(orig_shape) != 5:
        return None, num_guide_tokens
    ph = int(patch_size[1]) if isinstance(patch_size, (list, tuple)) and len(patch_size) >= 3 else 1
    pw = int(patch_size[2]) if isinstance(patch_size, (list, tuple)) and len(patch_size) >= 3 else 1
    h_lat = int(orig_shape[3]) // max(1, ph)
    w_lat = int(orig_shape[4]) // max(1, pw)
    spatial = h_lat * w_lat
    if spatial <= 0:
        return None, num_guide_tokens

    vid_tokens = int(seq_len) - int(num_guide_tokens)
    if vid_tokens > 0 and (vid_tokens % spatial == 0):
        return (vid_tokens // spatial, h_lat, w_lat), int(num_guide_tokens)
    if int(seq_len) > 0 and (int(seq_len) % spatial == 0):
        return (int(seq_len) // spatial, h_lat, w_lat), 0
    return None, num_guide_tokens


def _unpack_ltx_rope(cs_q: torch.Tensor, split_q: bool) -> torch.Tensor:
    if split_q:
        cos_f, sin_f = cs_q[..., :64], cs_q[..., 64:]
    else:
        cos_f, sin_f = cs_q[..., 0::2], cs_q[..., 1::2]
    return torch.stack((cos_f, -sin_f, sin_f, cos_f), dim=-1).unflatten(-1, (2, 2))


def install_ltx_attention(
    model: nn.Module,
    preset: str = "Quality",
    adaptive_heads: bool = True,
    mid_mp_slabs: Optional[int] = None,
    engine: Optional[RayAttentionEngine] = None,
    scheduler: Optional[RayStepScheduler] = None,
    dense_blocks: Optional[Iterable[int]] = None,
) -> RayAttentionEngine:
    """
    Patches `model.transformer_blocks[*].attn1` in memory with fused `RMSNorm + 3D RoPE +
    2-Tier Multipole 3D-Brick MMA + Epilogue HeadGate`, plus automatic step/grid state hooks
    on `LTXAVModel` / `LTXVModel`. Call `uninstall_ltx_attention(model)` to restore.
    """
    uninstall_ltx_attention(model)
    eng = engine if engine is not None else get_default_engine()

    blocks = getattr(model, "transformer_blocks", None)
    if blocks is None:
        return eng

    sched = (
        scheduler
        if scheduler is not None
        else RayStepScheduler.for_ltx(len(blocks), preset=preset, dense_blocks=dense_blocks)
    )
    eff_mid_slabs = int(mid_mp_slabs) if mid_mp_slabs is not None else (24 if sched.is_qual else 12)
    state: Dict[str, Any] = {
        "grid_size": None,
        "num_guide_tokens": 0,
        "step_sigma": 0.0,
        "step_cs_q": None,
        "step_rope_mode": ROPE_NONE,
        "guide_mask_info": None,
    }
    model._ray_attn_scheduler = sched
    model._ray_attn_state = state

    if hasattr(model, "_prepare_timestep") and callable(model._prepare_timestep):
        orig_prep_ts = model._prepare_timestep
        model._ray_attn_orig_prepare_timestep = orig_prep_ts

        def _wrapped_prepare_timestep(timestep, batch_size, hidden_dtype, **kwargs):
            if isinstance(timestep, torch.Tensor) and timestep.numel() > 0 and not _is_graph_isolated(timestep):
                state["step_sigma"] = float(timestep.detach().max().item())
            return orig_prep_ts(timestep, batch_size, hidden_dtype, **kwargs)

        model._prepare_timestep = _wrapped_prepare_timestep

    if hasattr(model, "_prepare_positional_embeddings") and callable(model._prepare_positional_embeddings):
        orig_prep_pe = model._prepare_positional_embeddings
        model._ray_attn_orig_prepare_pe = orig_prep_pe

        def _wrapped_prepare_pe(pixel_coords, frame_rate, x_dtype, *args, **kwargs):
            pe = orig_prep_pe(pixel_coords, frame_rate, x_dtype, *args, **kwargs)
            if torch.is_grad_enabled() or pe is None:
                return pe
            # Pack 3D video RoPE into native BF16/FP16 `[B, S, H, 128]` right inside `_prepare_positional_embeddings`
            # and drop `rot_q` (`[B, S, H, 64, 2, 2]`) BEFORE returning `pe` to `LTXBaseModel._forward`,
            # saving 2.36 GB of VRAM and 50% RoPE HBM traffic on 30s 1344x768 clips!
            is_av_pe = (
                isinstance(pe, (list, tuple))
                and len(pe) == 2
                and isinstance(pe[0], (list, tuple))
                and len(pe[0]) == 2
                and isinstance(pe[0][0], (list, tuple))
                and len(pe[0][0]) == 2
                and isinstance(pe[0][0][0], torch.Tensor)
            )
            if is_av_pe:
                rot_q, split_q = pe[0][0]
                if rot_q.is_cuda and rot_q.ndim == 6 and rot_q.size(1) >= 128 and rot_q.size(3) == 64:
                    state["step_cs_q"] = custom_ops.pack_ltx_rope(rot_q, bool(split_q), keep_dtype=True)
                    state["step_rope_mode"] = ROPE_SPLIT_HALF if split_q else ROPE_INTERLEAVED
                    av_cross_v = pe[0][1]
                    a_pair = pe[1]
                    del rot_q, pe
                    return [((None, split_q), av_cross_v), a_pair]
                return pe

            is_v_pe = (
                isinstance(pe, (list, tuple))
                and len(pe) == 2
                and isinstance(pe[0], torch.Tensor)
            )
            if is_v_pe:
                rot_q, split_q = pe
                if rot_q.is_cuda and rot_q.ndim == 6 and rot_q.size(1) >= 128 and rot_q.size(3) == 64:
                    state["step_cs_q"] = custom_ops.pack_ltx_rope(rot_q, bool(split_q), keep_dtype=True)
                    state["step_rope_mode"] = ROPE_SPLIT_HALF if split_q else ROPE_INTERLEAVED
                    del rot_q, pe
                    return (None, split_q)
            return pe

        model._prepare_positional_embeddings = _wrapped_prepare_pe

    if hasattr(model, "_process_transformer_blocks") and callable(model._process_transformer_blocks):
        orig_proc_blocks = model._process_transformer_blocks
        model._ray_attn_orig_process_blocks = orig_proc_blocks

        def _wrapped_process_blocks(
            x,
            context,
            attention_mask,
            timestep,
            pe,
            transformer_options={},
            self_attention_mask=None,
            **kwargs,
        ):
            t_opts = transformer_options or {}
            vx = x[0] if isinstance(x, (list, tuple)) else x
            vx_seq_len = int(vx.shape[1]) if isinstance(vx, torch.Tensor) and vx.ndim >= 2 else 0

            n_guides = int(kwargs.get("num_guide_tokens", t_opts.get("num_guide_tokens", 0)))
            if n_guides <= 0 and _is_guide_attn_mask(self_attention_mask, vx_seq_len):
                n_guides = int(self_attention_mask.tracked_count)
            orig_shape = (
                kwargs.get("orig_shape")
                or t_opts.get("v_orig_shape")
                or t_opts.get("orig_shape")
            )
            patch_sz = getattr(getattr(model, "patchifier", None), "patch_size", (1, 1, 1))
            g_size = t_opts.get("grid_size")
            if g_size is None:
                g_size, n_guides = _infer_grid_from_orig_shape(orig_shape, vx_seq_len, n_guides, patch_sz)

            state["grid_size"] = g_size
            state["num_guide_tokens"] = n_guides

            guide_mask_ok = (
                _is_guide_attn_mask(self_attention_mask, vx_seq_len)
                and g_size is not None
                and (int(g_size[0]) * int(g_size[1]) * int(g_size[2]) == int(self_attention_mask.guide_start))
            )
            if guide_mask_ok:
                g_s = int(self_attention_mask.guide_start)
                t_c = int(self_attention_mask.tracked_count)
                lw_1d = self_attention_mask.noisy_mask[0, 0, 0, g_s : g_s + t_c].detach().float()
                lw_min = float(lw_1d.min().item())
                lw_max = float(lw_1d.max().item())
                is_z = lw_max <= -1e20
                is_u = (not is_z) and ((lw_max - lw_min) <= 1e-6)
                state["guide_mask_info"] = (self_attention_mask, is_z, is_u, lw_1d)
            else:
                state["guide_mask_info"] = None

            can_prepack_v_pe = (
                g_size is not None
                and vx_seq_len >= 128
                and isinstance(vx, torch.Tensor)
                and vx.is_cuda
                and (self_attention_mask is None or guide_mask_ok)
                and not t_opts.get("stg_self_attn_blocks")
            )

            if state["step_cs_q"] is not None and not can_prepack_v_pe and pe is not None:
                # Reconstruct `rot_q` on the rare fallback path (e.g. arbitrary dense mask or STG)
                cs_q_cur = state["step_cs_q"]
                if (
                    isinstance(pe, (list, tuple))
                    and len(pe) == 2
                    and isinstance(pe[0], (list, tuple))
                    and len(pe[0]) == 2
                    and isinstance(pe[0][0], (list, tuple))
                    and pe[0][0][0] is None
                ):
                    split_q = bool(pe[0][0][1])
                    pe = [((_unpack_ltx_rope(cs_q_cur, split_q), split_q), pe[0][1]), pe[1]]
                elif isinstance(pe, (list, tuple)) and len(pe) == 2 and pe[0] is None:
                    split_q = bool(pe[1])
                    pe = (_unpack_ltx_rope(cs_q_cur, split_q), split_q)
            elif state["step_cs_q"] is None and can_prepack_v_pe and pe is not None:
                is_av_pe = (
                    isinstance(pe, (list, tuple))
                    and len(pe) == 2
                    and isinstance(pe[0], (list, tuple))
                    and len(pe[0]) == 2
                    and isinstance(pe[0][0], (list, tuple))
                    and len(pe[0][0]) == 2
                    and isinstance(pe[0][0][0], torch.Tensor)
                )
                is_v_pe = (
                    not is_av_pe
                    and isinstance(pe, (list, tuple))
                    and len(pe) == 2
                    and isinstance(pe[0], torch.Tensor)
                )
                keep_dt = not torch.is_grad_enabled()
                if is_av_pe:
                    rot_q, split_q = pe[0][0]
                    state["step_cs_q"] = custom_ops.pack_ltx_rope(rot_q, bool(split_q), keep_dtype=keep_dt)
                    state["step_rope_mode"] = ROPE_SPLIT_HALF if split_q else ROPE_INTERLEAVED
                    pe = [((None, split_q), pe[0][1]), pe[1]]
                    del rot_q
                elif is_v_pe:
                    rot_q, split_q = pe
                    state["step_cs_q"] = custom_ops.pack_ltx_rope(rot_q, bool(split_q), keep_dtype=keep_dt)
                    state["step_rope_mode"] = ROPE_SPLIT_HALF if split_q else ROPE_INTERLEAVED
                    pe = (None, split_q)
                    del rot_q

            try:
                return orig_proc_blocks(
                    x,
                    context,
                    attention_mask,
                    timestep,
                    pe,
                    transformer_options=transformer_options,
                    self_attention_mask=self_attention_mask,
                    **kwargs,
                )
            finally:
                state["step_cs_q"] = None
                state["step_rope_mode"] = ROPE_NONE
                state["grid_size"] = None
                state["guide_mask_info"] = None

        model._process_transformer_blocks = _wrapped_process_blocks

    for default_blk_idx, blk in enumerate(blocks):
        attn = getattr(blk, "attn1", None)
        if attn is None:
            continue
        orig_fwd = attn.forward
        attn._ray_attn_orig_forward = orig_fwd

        def _make_wrapped(attn_mod, orig_fn, blk_i: int):
            from ..convrot import project_qkv_convrot, project_shared_convrot

            w_cache = {}

            def _get_norm_weights(dtype, dev, ref_tensor: torch.Tensor):
                wq_p = getattr(attn_mod.q_norm, "weight", getattr(attn_mod.q_norm, "scale", None))
                wk_p = getattr(attn_mod.k_norm, "weight", getattr(attn_mod.k_norm, "scale", None))
                if _is_graph_isolated(ref_tensor) or (
                    torch.is_grad_enabled() and (wq_p.requires_grad or wk_p.requires_grad)
                ):
                    return wq_p.to(device=dev, dtype=dtype), wk_p.to(device=dev, dtype=dtype)
                ck = (dtype, dev)
                pair = w_cache.get(ck)
                if pair is None:
                    pair = (
                        wq_p.detach().to(device=dev, dtype=dtype).contiguous(),
                        wk_p.detach().to(device=dev, dtype=dtype).contiguous(),
                    )
                    w_cache[ck] = pair
                return pair

            def _wrapped_forward(x, context=None, mask=None, pe=None, k_pe=None, transformer_options={}):
                t_opts = transformer_options or {}
                seq_len_in = int(x.shape[1]) if isinstance(x, torch.Tensor) and x.ndim >= 2 else 0
                is_guide_m = _is_guide_attn_mask(mask, seq_len_in)
                if (
                    context is not None
                    or (mask is not None and not is_guide_m)
                    or t_opts.get("stg_skip_self_attn", False)
                    or not bool(t_opts.get("is_video_self_attn", True))
                    or not x.is_cuda
                    or getattr(attn_mod, "dim_head", 0) not in (64, 128)
                    or seq_len_in < 128
                    or getattr(attn_mod.q_norm, "weight", getattr(attn_mod.q_norm, "scale", None)) is None
                    or getattr(attn_mod.k_norm, "weight", getattr(attn_mod.k_norm, "scale", None)) is None
                ):
                    if pe is not None and pe[0] is None and state["step_cs_q"] is not None:
                        pe = (_unpack_ltx_rope(state["step_cs_q"], bool(pe[1])), pe[1])
                    return orig_fn(
                        x, context=context, mask=mask, pe=pe, k_pe=k_pe, transformer_options=transformer_options
                    )

                b, seq_len, _ = x.shape
                num_guide_tokens = int(t_opts.get("num_guide_tokens", state["num_guide_tokens"]))
                if is_guide_m and num_guide_tokens <= 0:
                    num_guide_tokens = int(mask.tracked_count)
                grid_size = t_opts.get("grid_size") or state["grid_size"]
                if grid_size is None:
                    v_orig_shape = t_opts.get("v_orig_shape") or t_opts.get("orig_shape")
                    patch_sz = getattr(getattr(model, "patchifier", None), "patch_size", (1, 1, 1))
                    grid_size, num_guide_tokens = _infer_grid_from_orig_shape(
                        v_orig_shape, seq_len, num_guide_tokens, patch_sz
                    )

                if grid_size is None or (
                    is_guide_m and (int(grid_size[0]) * int(grid_size[1]) * int(grid_size[2]) != int(mask.guide_start))
                ):
                    if pe is not None and pe[0] is None and state["step_cs_q"] is not None:
                        pe = (_unpack_ltx_rope(state["step_cs_q"], bool(pe[1])), pe[1])
                    return orig_fn(
                        x, context=context, mask=mask, pe=pe, k_pe=k_pe, transformer_options=transformer_options
                    )

                heads = attn_mod.heads
                dim_head = attn_mod.dim_head
                to_gate = getattr(attn_mod, "to_gate_logits", None)
                proj_qkv_gate = getattr(attn_mod, "project_qkv_gate", None)
                proj_qkv = getattr(attn_mod, "project_qkv", None)
                if callable(proj_qkv_gate):
                    q_r, k_r, v_r, gate_logits = proj_qkv_gate(x)
                    q = q_r.view(b, seq_len, heads, dim_head)
                    k = k_r.view(b, seq_len, heads, dim_head)
                    v = v_r.view(b, seq_len, heads, dim_head)
                elif callable(proj_qkv):
                    q, k, v = proj_qkv(x)
                    q = q.view(b, seq_len, heads, dim_head)
                    k = k.view(b, seq_len, heads, dim_head)
                    v = v.view(b, seq_len, heads, dim_head)
                    gate_logits = to_gate(x) if to_gate is not None else None
                elif to_gate is not None and hasattr(attn_mod, "to_q") and hasattr(attn_mod, "to_k") and hasattr(attn_mod, "to_v"):
                    q_r, k_r, v_r, gate_logits = project_shared_convrot(
                        x, (attn_mod.to_q, attn_mod.to_k, attn_mod.to_v, to_gate)
                    )
                    q = q_r.view(b, seq_len, heads, dim_head)
                    k = k_r.view(b, seq_len, heads, dim_head)
                    v = v_r.view(b, seq_len, heads, dim_head)
                else:
                    q_r, k_r, v_r = project_qkv_convrot(attn_mod, x)
                    q = q_r.view(b, seq_len, heads, dim_head)
                    k = k_r.view(b, seq_len, heads, dim_head)
                    v = v_r.view(b, seq_len, heads, dim_head)
                    gate_logits = to_gate(x) if to_gate is not None else None

                cs_q = state["step_cs_q"]
                cs_k = None
                r_mode = state["step_rope_mode"] if cs_q is not None else ROPE_NONE
                ultra_long_vram_guard = (seq_len >= 49152)

                if cs_q is None and pe is not None and pe[0] is not None:
                    rot_q, split_q = pe
                    r_mode = ROPE_SPLIT_HALF if split_q else ROPE_INTERLEAVED
                    if ultra_long_vram_guard:
                        cs_q = custom_ops.pack_ltx_rope(rot_q, bool(split_q), keep_dtype=not torch.is_grad_enabled())
                    else:
                        cs_q = eng.pack_rot_matrix_cached(rot_q, split_pe=bool(split_q))

                if k_pe is not None and k_pe[0] is not None:
                    rot_k, split_k = k_pe
                    if ultra_long_vram_guard:
                        cs_k = custom_ops.pack_ltx_rope(rot_k, bool(split_k), keep_dtype=not torch.is_grad_enabled())
                    else:
                        cs_k = eng.pack_rot_matrix_cached(rot_k, split_pe=bool(split_k))

                block_idx = int(t_opts.get("block_idx", blk_i))
                step_sigma = float(t_opts.get("step_sigma", state["step_sigma"]))
                eps = float(getattr(attn_mod.q_norm, "eps", 1e-5))
                wq_c, wk_c = _get_norm_weights(q.dtype, q.device, x)

                if is_guide_m:
                    g_start = int(mask.guide_start)
                    t_count = int(mask.tracked_count)
                    gm_info = state["guide_mask_info"]
                    if gm_info is not None and gm_info[0] is mask:
                        _, is_zero, is_unif, lw_1d = gm_info
                    else:
                        lw_1d = mask.noisy_mask[0, 0, 0, g_start : g_start + t_count].detach().float()
                        lw_min = float(lw_1d.min().item())
                        lw_max = float(lw_1d.max().item())
                        is_zero = lw_max <= -1e20
                        is_unif = (not is_zero) and ((lw_max - lw_min) <= 1e-6)

                    if not q.is_contiguous():
                        q = q.contiguous()
                    if not k.is_contiguous():
                        k = k.contiguous()
                    get_ray_ops().ray_attn_ltx_rmsnorm_rope_inplace(
                        q, k, wq_c, wk_c, cs_q, cs_k, int(r_mode), 0, eps
                    )

                    topo_vid = eng.get_topology(q[:, :g_start], g_start, grid_size, num_sink_tokens=0)
                    eff_dense, rt, rh, rw, margin, cap = sched.resolve_3d(
                        block_idx, step_sigma, topo_vid.num_kv_bricks, g_start, grid_t=int(grid_size[0])
                    )
                    out_nn, _, lse_nn = eng.forward_nhd(
                        q[:, :g_start],
                        k[:, :g_start],
                        v[:, :g_start],
                        grid_size=grid_size,
                        num_sink_tokens=0,
                        dense_mode=eff_dense,
                        radius_t=rt,
                        radius_h=rh,
                        radius_w=rw,
                        sem_margin=margin,
                        max_active_bricks=cap,
                        use_multipole=True,
                        smooth_k=True,
                        adaptive_heads=adaptive_heads,
                        keep_temporal_anchors=True,
                        mid_mp_slabs=eff_mid_slabs,
                        rope_mode=ROPE_NONE,
                        gate_logits=None,
                        return_lse=True,
                    )

                    q_g_hnd = q[:, g_start:].transpose(1, 2)
                    k_g_hnd = k[:, g_start:].transpose(1, 2)
                    v_g_hnd = v[:, g_start:].transpose(1, 2)
                    if is_zero:
                        out_vid = out_nn
                        out_gg, _ = _sdpa_with_lse(q_g_hnd, k_g_hnd, v_g_hnd, None)
                        out_guide = out_gg.transpose(1, 2)
                    else:
                        q_n_hnd = q[:, :g_start].transpose(1, 2)
                        k_n_hnd = k[:, :g_start].transpose(1, 2)
                        v_n_hnd = v[:, :g_start].transpose(1, 2)
                        if is_unif:
                            c_val = lw_1d[0]
                            out_ng, lse_ng = _sdpa_with_lse(q_n_hnd, k_g_hnd, v_g_hnd, None)
                            out_vid = _merge_lse_pair(out_nn, lse_nn, out_ng.transpose(1, 2), lse_ng + c_val)
                            del out_ng, lse_ng
                            out_gn, lse_gn = _sdpa_with_lse(q_g_hnd, k_n_hnd, v_n_hnd, None)
                            out_gg, lse_gg = _sdpa_with_lse(q_g_hnd, k_g_hnd, v_g_hnd, None)
                            out_guide = _merge_lse_pair(
                                out_gg.transpose(1, 2), lse_gg, out_gn.transpose(1, 2), lse_gn + c_val
                            )
                            del out_gn, lse_gn, out_gg, lse_gg
                        else:
                            out_ng, lse_ng = _sdpa_with_lse(
                                q_n_hnd, k_g_hnd, v_g_hnd, lw_1d.view(1, 1, 1, t_count)
                            )
                            out_vid = _merge_lse_pair(out_nn, lse_nn, out_ng.transpose(1, 2), lse_ng)
                            del out_ng, lse_ng
                            out_gn, lse_gn = _sdpa_with_lse(q_g_hnd, k_n_hnd, v_n_hnd, None)
                            out_gg, lse_gg = _sdpa_with_lse(q_g_hnd, k_g_hnd, v_g_hnd, None)
                            out_guide = _merge_lse_pair(
                                out_gg.transpose(1, 2),
                                lse_gg,
                                out_gn.transpose(1, 2),
                                lse_gn + lw_1d.view(1, 1, t_count),
                            )
                            del out_gn, lse_gn, out_gg, lse_gg

                    out_nhd = torch.cat([out_vid, out_guide], dim=1)
                    if gate_logits is not None:
                        out_nhd.mul_((2.0 * torch.sigmoid(gate_logits)).unsqueeze(-1))
                    del q, k, v, gate_logits, cs_k, out_nn, lse_nn, out_vid, out_guide
                    return attn_mod.to_out(out_nhd.reshape(b, seq_len, heads * dim_head))

                topo = eng.get_topology(q, seq_len, grid_size, num_sink_tokens=num_guide_tokens)
                n_brk = topo.num_kv_bricks

                eff_dense, rt, rh, rw, margin, cap = sched.resolve_3d(
                    block_idx, step_sigma, n_brk, seq_len, grid_t=int(grid_size[0])
                )

                from ..fp8_linear import can_fuse_stage_c_fp8_to_out, forward_to_out_stage_c_fp8_linear

                if can_fuse_stage_c_fp8_to_out(attn_mod.to_out, q):
                    out_f8, out_sc, _ = eng.forward_ltx_fused(
                        q, k, v,
                        wq_c, wk_c,
                        grid_size=grid_size, num_sink_tokens=num_guide_tokens,
                        cos_sin_q=cs_q, cos_sin_k=cs_k, rope_mode=r_mode,
                        eps=eps, gate_logits=gate_logits,
                        dense_mode=eff_dense, radius_t=rt, radius_h=rh, radius_w=rw,
                        sem_margin=margin, max_active_bricks=cap,
                        use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
                        keep_temporal_anchors=True, mid_mp_slabs=eff_mid_slabs,
                        return_fp8=True,
                        allow_inplace=True,
                    )
                    del q, k, v, gate_logits, cs_k
                    return forward_to_out_stage_c_fp8_linear(attn_mod.to_out, out_f8, out_sc, out_dtype=x.dtype)

                out_nhd, _ = eng.forward_ltx_fused(
                    q, k, v,
                    wq_c, wk_c,
                    grid_size=grid_size, num_sink_tokens=num_guide_tokens,
                    cos_sin_q=cs_q, cos_sin_k=cs_k, rope_mode=r_mode,
                    eps=eps, gate_logits=gate_logits,
                    dense_mode=eff_dense, radius_t=rt, radius_h=rh, radius_w=rw,
                    sem_margin=margin, max_active_bricks=cap,
                    use_multipole=True, smooth_k=True, adaptive_heads=adaptive_heads,
                    keep_temporal_anchors=True, mid_mp_slabs=eff_mid_slabs,
                    allow_inplace=True,
                )

                del q, k, v, gate_logits, cs_k
                return attn_mod.to_out(out_nhd.reshape(b, seq_len, heads * dim_head))

            return _wrapped_forward

        attn.forward = _make_wrapped(attn, orig_fwd, default_blk_idx)
    return eng
