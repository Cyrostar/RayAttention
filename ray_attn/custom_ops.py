"""
First-class `torch.library.custom_op` + `register_fake` + `register_autograd` bindings for Ray Attention.

Enables zero-graph-break `torch.compile(..., fullgraph=True)`, `AOTAutograd` joint forward+backward
compilation, `torch.utils.checkpoint`, and `mode="reduce-overhead"` CUDA Graphs across:
  - `pack_ltx_rope`, `pack_cos_sin`, `build_3d_brick_lut`
  - `nhd_fwd` / `nhd_fwd_fp8` / `nhd_bwd`
  - `single_stream_fwd` / `single_stream_fwd_fp8` / `single_stream_bwd`
  - `mmdit_joint_fwd` / `mmdit_joint_fwd_fp8` / `mmdit_joint_bwd`
  - `ltx_fused_fwd` / `ltx_fused_fwd_fp8` / `ltx_fused_bwd`

Supports all 4 head dimensions `D in {64, 96, 128, 256}` (native Tensor-Core CUDA backward for
`D in {64, 128}`, exact differentiable SDPA backward fallback for `D in {96, 256}`), native
`WHT + FP8` `Q @ K^T` (`qk_fp8=True`), and fused post-attention `FP8 E4M3` activation quantization
epilogues (`*_fwd_fp8`).
"""

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from ._ops import EXT_MODULE_NAME, get_ray_ops

CUSTOM_OP_NAMESPACE = "ray_attn_dev" if EXT_MODULE_NAME.endswith("_dev") else "ray_attn"


def _opt_grad(tensor: torch.Tensor, want: bool) -> Optional[torch.Tensor]:
    if not want or tensor is None or tensor.numel() == 0:
        return None
    return tensor


def _unique_returns(tensors, ref: torch.Tensor):
    """Ensure 0-numel placeholder returns never share a StorageImpl across custom_op return slots."""
    return tuple(
        ref.new_empty((0,), dtype=t.dtype) if t.numel() == 0 else t
        for t in tensors
    )


def _saveable_aux(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Clone auxiliary non-grad tensors (RoPE / LUTs) if created under `torch.inference_mode()`."""
    if t is not None and (not torch.compiler.is_compiling()) and t.is_inference():
        return t.clone()
    return t


def _nhd_shape_from_input(x: torch.Tensor, head_dim: int) -> Tuple[int, int, int, int]:
    if x.ndim == 4:
        return int(x.size(0)), int(x.size(1)), int(x.size(2)), int(x.size(3))
    b = int(x.size(0))
    s = int(x.size(1))
    h = int(x.size(2)) // int(head_dim)
    return b, s, h, int(head_dim)


def _num_q_sb(
    seq_len: int,
    brick_valid_count: torch.Tensor,
    dense_mode: bool,
    causal_span: int = 0,
    has_mask_or_varlen: bool = False,
) -> int:
    if dense_mode and int(causal_span) == 0 and not has_mask_or_varlen:
        raw_flat = max(2, (int(seq_len) + 63) // 64)
        num_kv_bricks = (raw_flat + 1) & ~1
    else:
        num_kv_bricks = int(brick_valid_count.size(0))
    return num_kv_bricks // 2


# ============================================================================
# Differentiable PyTorch SDPA Backward Helpers for Extended Head Dims (D=96, 256)
# ============================================================================

def _apply_py_rope_nhd(
    x_f32: torch.Tensor,
    cos_sin: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
) -> torch.Tensor:
    if int(rope_mode) == 0 or cos_sin is None or cos_sin.numel() == 0:
        return x_f32
    b, s, h, d = x_f32.shape
    cs = cos_sin.to(dtype=torch.float32)
    s_r = int(cs.size(1))
    off = int(rope_seq_offset)
    t0 = max(0, off)
    t1 = min(s, off + s_r)
    if t1 <= t0:
        return x_f32
    cs_slice = cs[:, (t0 - off):(t1 - off), :, :]
    if cs_slice.size(0) == 1 and b > 1:
        cs_slice = cs_slice.expand(b, -1, -1, -1)
    if cs_slice.size(2) == 1 and h > 1:
        cs_slice = cs_slice.expand(-1, -1, h, -1)

    seg = x_f32[:, t0:t1, :, :]
    if int(rope_mode) == 1:  # ROPE_SPLIT_HALF
        half = d // 2
        c = cs_slice[..., :half]
        sn = cs_slice[..., half:]
        x0 = seg[..., :half]
        x1 = seg[..., half:]
        rot = torch.cat([c * x0 - sn * x1, sn * x0 + c * x1], dim=-1)
    elif int(rope_mode) == 3 and d >= 96:  # ROPE_SPLIT_PARTIAL_96
        c = cs_slice[..., :48]
        sn = cs_slice[..., 48:96]
        x0 = seg[..., :48]
        x1 = seg[..., 48:96]
        xp = seg[..., 96:]
        rot = torch.cat([c * x0 - sn * x1, sn * x0 + c * x1, xp], dim=-1)
    else:  # ROPE_INTERLEAVED
        c = cs_slice[..., 0::2]
        sn = cs_slice[..., 1::2]
        xe = seg[..., 0::2]
        xo = seg[..., 1::2]
        rot = torch.stack([c * xe - sn * xo, sn * xe + c * xo], dim=-1).flatten(-2)

    if t0 == 0 and t1 == s:
        return rot
    parts = []
    if t0 > 0:
        parts.append(x_f32[:, :t0])
    parts.append(rot)
    if t1 < s:
        parts.append(x_f32[:, t1:])
    return torch.cat(parts, dim=1)


def _apply_py_per_head_rmsnorm(
    x: torch.Tensor,
    head_dim: int,
    w: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    b, s, h, d = _nhd_shape_from_input(x, head_dim)
    xf = x.reshape(b, s, h, d).to(torch.float32)
    if w is None or w.numel() == 0:
        return xf
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    wf = w.to(torch.float32)
    if wf.numel() == d:
        wf = wf.view(1, 1, 1, d)
    else:
        wf = wf.view(1, 1, h, d)
    return xf * rrms * wf


def _apply_py_full_row_rmsnorm(
    x_nhd: torch.Tensor,
    w_hd: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    b, s, h, d = x_nhd.shape
    xf = x_nhd.reshape(b, s, h * d).to(torch.float32)
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    wf = w_hd.to(torch.float32).view(1, 1, h * d)
    return (xf * rrms * wf).view(b, s, h, d)


def _build_py_causal_mask(
    seq_len: int,
    causal_span: int,
    causal_prefix: int,
    causal_vid_end: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    span = int(causal_span)
    if span <= 0:
        return None
    pref = int(causal_prefix)
    vend = int(causal_vid_end)
    idx = torch.arange(seq_len, device=device, dtype=torch.int64)
    is_vid = (idx >= pref) & (idx < vend)
    vid_blk = torch.div(idx - pref, span, rounding_mode="floor")
    q_blk = torch.where(idx < pref, torch.full_like(idx, -1), torch.where(is_vid, vid_blk, torch.full_like(idx, (1 << 29))))
    k_blk = torch.where(idx < pref, torch.full_like(idx, -1), torch.where(is_vid, vid_blk, torch.full_like(idx, (1 << 28))))
    return k_blk.unsqueeze(0) <= q_blk.unsqueeze(1)


def _build_py_combined_mask(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    brick_to_seq: Optional[torch.Tensor] = None,
    brick_valid_count: Optional[torch.Tensor] = None,
    brick_coords: Optional[torch.Tensor] = None,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Optional[torch.Tensor]:
    mask: Optional[torch.Tensor] = None
    has_tok_cblk = token_causal_qk is not None and token_causal_qk.numel() > 0
    has_reg = region_ids is not None and region_ids.numel() > 0
    any_causal = has_tok_cblk or (int(causal_span) > 0)

    if bool(is_varlen) and brick_to_seq is not None and brick_valid_count is not None and brick_coords is not None:
        num_kv_bricks = int(brick_valid_count.size(0))
        b2s_2d = brick_to_seq.view(num_kv_bricks, 64)
        seg_n = (brick_coords[:, 3] >> 8).to(torch.int32)
        slot_idx = torch.arange(64, device=device, dtype=torch.int32).unsqueeze(0)
        valid = (slot_idx < brick_valid_count.unsqueeze(1)) & (b2s_2d >= 0) & (b2s_2d < seq_len)
        tok_seg = torch.full((seq_len,), -1, device=device, dtype=torch.int32)
        tok_seg[b2s_2d[valid].to(torch.int64)] = seg_n.unsqueeze(1).expand_as(b2s_2d)[valid]
        seg_m = ((tok_seg.unsqueeze(1) == tok_seg.unsqueeze(0)) & (tok_seg.unsqueeze(1) >= 0)).view(1, 1, seq_len, seq_len)
        mask = seg_m if mask is None else (mask & seg_m)

    if has_tok_cblk:
        q_cblk = token_causal_qk[0].to(torch.int64)
        k_cblk = token_causal_qk[1].to(torch.int64)
        tc_m = (k_cblk.unsqueeze(0) <= q_cblk.unsqueeze(1)).view(1, 1, seq_len, seq_len)
        mask = tc_m if mask is None else (mask & tc_m)
    elif int(causal_span) > 0:
        cm = _build_py_causal_mask(seq_len, causal_span, causal_prefix, causal_vid_end, device)
        if cm is not None:
            cm4 = cm.view(1, 1, seq_len, seq_len)
            mask = cm4 if mask is None else (mask & cm4)

    if has_reg:
        reg = region_ids.to(torch.int64)
        if reg.ndim == 1:
            reg = reg.unsqueeze(0)
        else:
            reg = reg.reshape(-1, seq_len)
        reg = (reg & 15) if any_causal else (reg & 31)

        if region_allow_bits is not None and region_allow_bits.numel() > 0:
            ab = region_allow_bits.to(torch.int64).reshape(-1, 32)
        else:
            r_idx = torch.arange(32, device=device, dtype=torch.int64)
            ab = torch.where(r_idx == 0, torch.full_like(r_idx, -1), (1 << r_idx) | 1).unsqueeze(0)

        b_eff = max(int(reg.size(0)), int(ab.size(0)))
        if b_eff > 1:
            b_eff = int(batch_size)
        reg_b = reg.expand(b_eff, seq_len)
        ab_b = ab.expand(b_eff, 32)
        q_allow = torch.gather(ab_b, 1, reg_b)
        rm4 = (((q_allow.unsqueeze(2) >> reg_b.unsqueeze(1)) & 1) != 0).unsqueeze(1)
        mask = rm4 if mask is None else (mask & rm4)

    return mask


def _apply_py_gate(
    out_nhd: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
) -> torch.Tensor:
    if gate_logits is None or gate_logits.numel() == 0:
        return out_nhd
    b, s, h, d = out_nhd.shape
    gf = gate_logits.to(torch.float32)
    if gf.numel() == b * s * h * d:
        return out_nhd * torch.sigmoid(gf.view(b, s, h, d))
    return out_nhd * (2.0 * torch.sigmoid(gf.view(b, s, h, 1)))


def _sdpa_nhd_f32(
    qf: torch.Tensor,
    kf: torch.Tensor,
    vf: torch.Tensor,
    sm_scale: float,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    compute_dtype: torch.dtype = torch.bfloat16,
    brick_to_seq: Optional[torch.Tensor] = None,
    brick_valid_count: Optional[torch.Tensor] = None,
    brick_coords: Optional[torch.Tensor] = None,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> torch.Tensor:
    b = int(qf.size(0))
    h_q = int(qf.size(2))
    h_kv = int(kf.size(2))
    s = int(qf.size(1))
    eff_scale = float(sm_scale) if float(sm_scale) > 0.0 else (1.0 / (float(qf.size(-1)) ** 0.5))
    mask = _build_py_combined_mask(
        b, s, qf.device,
        causal_span=causal_span,
        causal_prefix=causal_prefix,
        causal_vid_end=causal_vid_end,
        brick_to_seq=brick_to_seq,
        brick_valid_count=brick_valid_count,
        brick_coords=brick_coords,
        region_ids=region_ids,
        region_allow_bits=region_allow_bits,
        token_causal_qk=token_causal_qk,
        is_varlen=is_varlen,
    )
    qh = qf.transpose(1, 2).to(compute_dtype)
    kh = kf.transpose(1, 2).to(compute_dtype)
    vh = vf.transpose(1, 2).to(compute_dtype)
    if mask is not None:
        row_any = mask.any(dim=-1, keepdim=True)
        safe_mask = mask | (~row_any)
        oh = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=safe_mask, scale=eff_scale, enable_gqa=(h_q != h_kv)
        )
        oh = oh * row_any.to(oh.dtype)
    else:
        oh = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=None, scale=eff_scale, enable_gqa=(h_q != h_kv)
        )
    return oh.transpose(1, 2).to(torch.float32)


# ============================================================================
# 1. RoPE Packing & Brick Topology LUT Custom Ops
# ============================================================================

@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::pack_ltx_rope", mutates_args=())
def pack_ltx_rope(rot_matrix: torch.Tensor, split_pe: bool = True, keep_dtype: bool = False) -> torch.Tensor:
    return get_ray_ops().pack_ltx_rope(rot_matrix, bool(split_pe), bool(keep_dtype))


@pack_ltx_rope.register_fake
def _pack_ltx_rope_fake(rot_matrix: torch.Tensor, split_pe: bool = True, keep_dtype: bool = False) -> torch.Tensor:
    b, s, h, half_d = rot_matrix.size(0), rot_matrix.size(1), rot_matrix.size(2), rot_matrix.size(3)
    out_dt = rot_matrix.dtype if keep_dtype else torch.float32
    return rot_matrix.new_empty((b, s, h, half_d * 2), dtype=out_dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::pack_cos_sin", mutates_args=())
def pack_cos_sin(cos_in: torch.Tensor, sin_in: torch.Tensor, split_pe: bool = True) -> torch.Tensor:
    return get_ray_ops().pack_cos_sin(cos_in, sin_in, bool(split_pe))


@pack_cos_sin.register_fake
def _pack_cos_sin_fake(cos_in: torch.Tensor, sin_in: torch.Tensor, split_pe: bool = True) -> torch.Tensor:
    b, s, h, half_d = cos_in.size(0), cos_in.size(1), cos_in.size(2), cos_in.size(3)
    return cos_in.new_empty((b, s, h, half_d * 2), dtype=torch.float32)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::build_3d_brick_lut", mutates_args=())
def build_3d_brick_lut(
    ref_tensor: torch.Tensor,
    seq_len: int,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    num_sink_tokens: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().build_3d_brick_lut(
        ref_tensor, int(seq_len), int(grid_t), int(grid_h), int(grid_w), int(num_sink_tokens)
    )
    return res[0], res[1], res[2]


@build_3d_brick_lut.register_fake
def _build_3d_brick_lut_fake(
    ref_tensor: torch.Tensor,
    seq_len: int,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    num_sink_tokens: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_2d = int(grid_t) <= 1
    bt = 1 if is_2d else 2
    bh = 8 if is_2d else 4
    bw = 8
    nt = (int(grid_t) + bt - 1) // bt
    nh = (int(grid_h) + bh - 1) // bh
    nw = (int(grid_w) + bw - 1) // bw
    num_vid_bricks = nt * nh * nw
    grid_vol = int(grid_t) * int(grid_h) * int(grid_w)
    prefix_sink = (-int(num_sink_tokens)) if int(num_sink_tokens) < 0 else 0
    vid_end = prefix_sink + grid_vol
    suffix_count = (int(seq_len) - vid_end) if int(seq_len) > vid_end else 0
    num_sun_bricks = (prefix_sink + suffix_count + 63) // 64
    raw_bricks = max(2, num_vid_bricks + num_sun_bricks)
    num_kv_bricks = (raw_bricks + 1) & ~1
    return (
        ref_tensor.new_empty((num_kv_bricks * 64,), dtype=torch.int32),
        ref_tensor.new_empty((num_kv_bricks,), dtype=torch.int32),
        ref_tensor.new_empty((num_kv_bricks, 4), dtype=torch.int32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::build_varlen_brick_lut", mutates_args=())
def build_varlen_brick_lut(
    ref_tensor: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seg_grids: torch.Tensor,
    seg_brk_offsets: torch.Tensor,
    num_kv_bricks: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().build_varlen_brick_lut(
        ref_tensor, cu_seqlens, seg_grids, seg_brk_offsets, int(num_kv_bricks)
    )
    return res[0], res[1], res[2]


@build_varlen_brick_lut.register_fake
def _build_varlen_brick_lut_fake(
    ref_tensor: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seg_grids: torch.Tensor,
    seg_brk_offsets: torch.Tensor,
    num_kv_bricks: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eff_bricks = max(2, (int(num_kv_bricks) + 1) & ~1)
    return (
        ref_tensor.new_empty((eff_bricks * 64,), dtype=torch.int32),
        ref_tensor.new_empty((eff_bricks,), dtype=torch.int32),
        ref_tensor.new_empty((eff_bricks, 4), dtype=torch.int32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::build_varlen_token_causal", mutates_args=())
def build_varlen_token_causal(
    ref_tensor: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seg_grids: torch.Tensor,
    seg_cblk_frames: torch.Tensor,
    total_tokens: int,
) -> torch.Tensor:
    return get_ray_ops().build_varlen_token_causal(
        ref_tensor, cu_seqlens, seg_grids, seg_cblk_frames, int(total_tokens)
    )


@build_varlen_token_causal.register_fake
def _build_varlen_token_causal_fake(
    ref_tensor: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seg_grids: torch.Tensor,
    seg_cblk_frames: torch.Tensor,
    total_tokens: int,
) -> torch.Tensor:
    return ref_tensor.new_empty((2, max(0, int(total_tokens))), dtype=torch.int32)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::moss_situ_ffn_act", mutates_args=())
def moss_situ_ffn_act(up_gate: torch.Tensor) -> torch.Tensor:
    return get_ray_ops().moss_situ_ffn_act(up_gate)


@moss_situ_ffn_act.register_fake
def _moss_situ_ffn_act_fake(up_gate: torch.Tensor) -> torch.Tensor:
    out_shape = list(up_gate.shape)
    out_shape[-1] = out_shape[-1] // 2
    return up_gate.new_empty(out_shape)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_dequant", mutates_args=())
def gguf_dequant(
    qweight: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().gguf_dequant(
        qweight, int(qtype), int(rows), int(cols), int(out_dtype_code)
    )


@gguf_dequant.register_fake
def _gguf_dequant_fake(
    qweight: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return qweight.new_empty((max(0, int(rows)), max(0, int(cols))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_extract_row_amax", mutates_args=())
def gguf_extract_row_amax(
    qweight: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
    exact: bool = False,
) -> torch.Tensor:
    return get_ray_ops().gguf_extract_row_amax(
        qweight, int(qtype), int(rows), int(cols), bool(exact)
    )


@gguf_extract_row_amax.register_fake
def _gguf_extract_row_amax_fake(
    qweight: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
    exact: bool = False,
) -> torch.Tensor:
    return qweight.new_empty((max(0, int(rows)),), dtype=torch.float32)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_dequant_to_fp8", mutates_args=())
def gguf_dequant_to_fp8(
    qweight: torch.Tensor,
    w_inv_row_scale: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
) -> torch.Tensor:
    return get_ray_ops().gguf_dequant_to_fp8(
        qweight, w_inv_row_scale, int(qtype), int(rows), int(cols)
    )


@gguf_dequant_to_fp8.register_fake
def _gguf_dequant_to_fp8_fake(
    qweight: torch.Tensor,
    w_inv_row_scale: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
) -> torch.Tensor:
    return qweight.new_empty((max(0, int(rows)), max(0, int(cols))), dtype=torch.float8_e4m3fn)


def _cublas_blocked_ue8m0_numel(rows: int, cols: int) -> int:
    n_row_tiles = (max(0, int(rows)) + 127) // 128
    n_k_tiles = ((max(0, int(cols)) // 32) + 3) // 4
    return n_row_tiles * n_k_tiles * 512


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_dequant_to_mxfp8", mutates_args=())
def gguf_dequant_to_mxfp8(
    qweight: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
    swizzled_scales: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    res = get_ray_ops().gguf_dequant_to_mxfp8(
        qweight, int(qtype), int(rows), int(cols), bool(swizzled_scales)
    )
    return res[0], res[1]


@gguf_dequant_to_mxfp8.register_fake
def _gguf_dequant_to_mxfp8_fake(
    qweight: torch.Tensor,
    qtype: int,
    rows: int,
    cols: int,
    swizzled_scales: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r = max(0, int(rows))
    c = max(0, int(cols))
    sf_shape = (_cublas_blocked_ue8m0_numel(r, c),) if swizzled_scales else (r, c // 32)
    return (
        qweight.new_empty((r, c), dtype=torch.float8_e4m3fn),
        qweight.new_empty(sf_shape, dtype=torch.uint8),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_quant_act_fp8", mutates_args=())
def gguf_quant_act_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    res = get_ray_ops().gguf_quant_act_fp8(x)
    return res[0], res[1]


@gguf_quant_act_fp8.register_fake
def _gguf_quant_act_fp8_fake(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r, c = int(x.size(0)), int(x.size(1))
    return (
        x.new_empty((r, c), dtype=torch.float8_e4m3fn),
        x.new_empty((r,), dtype=torch.float32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_quant_act_mxfp8", mutates_args=())
def gguf_quant_act_mxfp8(
    x: torch.Tensor,
    swizzled_scales: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    res = get_ray_ops().gguf_quant_act_mxfp8(x, bool(swizzled_scales))
    return res[0], res[1]


@gguf_quant_act_mxfp8.register_fake
def _gguf_quant_act_mxfp8_fake(
    x: torch.Tensor,
    swizzled_scales: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r, c = int(x.size(0)), int(x.size(1))
    sf_shape = (_cublas_blocked_ue8m0_numel(r, c),) if swizzled_scales else (r, c // 32)
    return (
        x.new_empty((r, c), dtype=torch.float8_e4m3fn),
        x.new_empty(sf_shape, dtype=torch.uint8),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_fp8_rescale_epilogue", mutates_args=())
def gguf_fp8_rescale_epilogue(
    mm_out: torch.Tensor,
    x_row_amax: torch.Tensor,
    w_row_amax: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().gguf_fp8_rescale_epilogue(
        mm_out, x_row_amax, w_row_amax, bias, int(out_dtype_code)
    )


@gguf_fp8_rescale_epilogue.register_fake
def _gguf_fp8_rescale_epilogue_fake(
    mm_out: torch.Tensor,
    x_row_amax: torch.Tensor,
    w_row_amax: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return mm_out.new_empty((int(mm_out.size(0)), int(mm_out.size(1))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_stage_c_to_fp8_row", mutates_args=())
def gguf_stage_c_to_fp8_row(
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    res = get_ray_ops().gguf_stage_c_to_fp8_row(out_fp8, out_scale, int(head_dim))
    return res[0], res[1]


@gguf_stage_c_to_fp8_row.register_fake
def _gguf_stage_c_to_fp8_row_fake(
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    hd = int(head_dim)
    cols = int(out_fp8.size(-2)) * hd if (out_fp8.ndim >= 2 and int(out_fp8.size(-1)) == hd) else int(out_fp8.size(-1))
    rows = int(out_fp8.numel()) // cols
    return (
        out_fp8.new_empty((rows, cols), dtype=torch.float8_e4m3fn),
        out_scale.new_empty((rows,), dtype=torch.float32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::gguf_stage_c_to_mxfp8", mutates_args=())
def gguf_stage_c_to_mxfp8(
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    head_dim: int,
    swizzled_scales: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    res = get_ray_ops().gguf_stage_c_to_mxfp8(
        out_fp8, out_scale, int(head_dim), bool(swizzled_scales)
    )
    return res[0], res[1]


@gguf_stage_c_to_mxfp8.register_fake
def _gguf_stage_c_to_mxfp8_fake(
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    head_dim: int,
    swizzled_scales: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    hd = int(head_dim)
    cols = int(out_fp8.size(-2)) * hd if (out_fp8.ndim >= 2 and int(out_fp8.size(-1)) == hd) else int(out_fp8.size(-1))
    rows = int(out_fp8.numel()) // cols
    sf_shape = (_cublas_blocked_ue8m0_numel(rows, cols),) if swizzled_scales else (rows, cols // 32)
    return (
        out_fp8.new_empty((rows, cols), dtype=torch.float8_e4m3fn),
        out_fp8.new_empty(sf_shape, dtype=torch.uint8),
    )


# ----------------------------------------------------------------------------
# 1F. Zero-Spill `INT8 ConvRot` Activation/Weight Quantizer & `W8A8` Epilogues
# ----------------------------------------------------------------------------

@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::convrot_quant_act_int8", mutates_args=())
def convrot_quant_act_int8(
    x: torch.Tensor,
    convrot: bool = True,
    group_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    res = get_ray_ops().convrot_quant_act_int8(x, bool(convrot), int(group_size))
    return res[0], res[1]


@convrot_quant_act_int8.register_fake
def _convrot_quant_act_int8_fake(
    x: torch.Tensor,
    convrot: bool = True,
    group_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del convrot, group_size
    rows, cols = int(x.size(0)), int(x.size(1))
    return (
        x.new_empty((rows, cols), dtype=torch.int8),
        x.new_empty((rows, 1), dtype=torch.float32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::convrot_dequant_weight", mutates_args=())
def convrot_dequant_weight(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    convrot: bool = True,
    group_size: int = 256,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().convrot_dequant_weight(
        qweight, weight_scale, bool(convrot), int(group_size), int(out_dtype_code)
    )


@convrot_dequant_weight.register_fake
def _convrot_dequant_weight_fake(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    convrot: bool = True,
    group_size: int = 256,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    del weight_scale, convrot, group_size
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return qweight.new_empty((int(qweight.size(0)), int(qweight.size(1))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::convrot_int8_rescale_epilogue", mutates_args=())
def convrot_int8_rescale_epilogue(
    mm_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().convrot_int8_rescale_epilogue(
        mm_i32, x_scale, w_scale, bias, int(out_dtype_code)
    )


@convrot_int8_rescale_epilogue.register_fake
def _convrot_int8_rescale_epilogue_fake(
    mm_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    del x_scale, w_scale, bias
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return mm_i32.new_empty((int(mm_i32.size(0)), int(mm_i32.size(1))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::convrot_int8_gemv_dequant", mutates_args=())
def convrot_int8_gemv_dequant(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().convrot_int8_gemv_dequant(
        x_q, w_q, x_scale, w_scale, bias, int(out_dtype_code)
    )


@convrot_int8_gemv_dequant.register_fake
def _convrot_int8_gemv_dequant_fake(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    del x_scale, w_scale, bias
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return x_q.new_empty((int(x_q.size(0)), int(w_q.size(0))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::convrot_stage_c_quant_int8", mutates_args=())
def convrot_stage_c_quant_int8(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    head_dim: int,
    convrot: bool = True,
    group_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_out, s_out = get_ray_ops().convrot_stage_c_quant_int8(
        stage_c_fp8, stage_c_scale, int(head_dim), bool(convrot), int(group_size)
    )
    return q_out, s_out


@convrot_stage_c_quant_int8.register_fake
def _convrot_stage_c_quant_int8_fake(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    head_dim: int,
    convrot: bool = True,
    group_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del convrot, group_size
    num_heads = int(stage_c_scale.size(-1))
    rows = int(stage_c_scale.numel()) // num_heads
    cols = num_heads * int(head_dim)
    return (
        stage_c_fp8.new_empty((rows, cols), dtype=torch.int8),
        stage_c_fp8.new_empty((rows, 1), dtype=torch.float32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::convrot_quant_tensorwise_int8", mutates_args=())
def convrot_quant_tensorwise_int8(
    x: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_out, s_out = get_ray_ops().convrot_quant_tensorwise_int8(x, scale)
    return q_out, s_out


@convrot_quant_tensorwise_int8.register_fake
def _convrot_quant_tensorwise_int8_fake(
    x: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del scale
    return (
        x.new_empty(x.shape, dtype=torch.int8),
        x.new_empty((), dtype=torch.float32),
    )


# ----------------------------------------------------------------------------
# 1G. Zero-Unpack `FP8` Linear Weight Unpack/Quant, Activation Quantizers, Epilogue, GEMV, & Block MMA
# ----------------------------------------------------------------------------

@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_dequant_weight", mutates_args=())
def fp8_dequant_weight(
    qweight: torch.Tensor,
    weight_scale: Optional[torch.Tensor] = None,
    scale_mode: int = 0,
    block_n: int = 128,
    block_k: int = 128,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().fp8_dequant_weight(
        qweight, weight_scale, int(scale_mode), int(block_n), int(block_k), int(out_dtype_code)
    )


@fp8_dequant_weight.register_fake
def _fp8_dequant_weight_fake(
    qweight: torch.Tensor,
    weight_scale: Optional[torch.Tensor] = None,
    scale_mode: int = 0,
    block_n: int = 128,
    block_k: int = 128,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    del weight_scale, scale_mode, block_n, block_k
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return qweight.new_empty((int(qweight.size(0)), int(qweight.size(1))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_quant_weight", mutates_args=())
def fp8_quant_weight(
    weight: torch.Tensor,
    scale_mode: int = 2,
    block_n: int = 128,
    block_k: int = 128,
    is_e5m2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    qw_out, ws_out = get_ray_ops().fp8_quant_weight(
        weight, int(scale_mode), int(block_n), int(block_k), bool(is_e5m2)
    )
    return qw_out, ws_out


@fp8_quant_weight.register_fake
def _fp8_quant_weight_fake(
    weight: torch.Tensor,
    scale_mode: int = 2,
    block_n: int = 128,
    block_k: int = 128,
    is_e5m2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = int(weight.size(0)), int(weight.size(1))
    dt = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
    mode = int(scale_mode)
    if mode == 0:
        ws_shape: Tuple[int, ...] = (0,)
    elif mode == 1:
        ws_shape = (1,)
    elif mode == 2:
        ws_shape = (rows, 1)
    else:
        bn, bk = max(1, int(block_n)), max(1, int(block_k))
        ws_shape = ((rows + bn - 1) // bn, (cols + bk - 1) // bk)
    return (
        weight.new_empty((rows, cols), dtype=dt),
        weight.new_empty(ws_shape, dtype=torch.float32),
    )

@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_quant_act_dynamic", mutates_args=())
def fp8_quant_act_dynamic(
    x: torch.Tensor,
    is_e5m2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_out, s_out = get_ray_ops().fp8_quant_act_dynamic(x, bool(is_e5m2))
    return q_out, s_out


@fp8_quant_act_dynamic.register_fake
def _fp8_quant_act_dynamic_fake(
    x: torch.Tensor,
    is_e5m2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = int(x.size(0)), int(x.size(1))
    dt = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
    return (
        x.new_empty((rows, cols), dtype=dt),
        x.new_empty((rows, 1), dtype=torch.float32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_quant_act_static", mutates_args=())
def fp8_quant_act_static(
    x: torch.Tensor,
    input_scale: torch.Tensor,
    is_e5m2: bool = False,
) -> torch.Tensor:
    return get_ray_ops().fp8_quant_act_static(x, input_scale, bool(is_e5m2))


@fp8_quant_act_static.register_fake
def _fp8_quant_act_static_fake(
    x: torch.Tensor,
    input_scale: torch.Tensor,
    is_e5m2: bool = False,
) -> torch.Tensor:
    del input_scale
    dt = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
    return x.new_empty((int(x.size(0)), int(x.size(1))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_quant_act_block128", mutates_args=())
def fp8_quant_act_block128(
    x: torch.Tensor,
    is_e5m2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_out, s_out = get_ray_ops().fp8_quant_act_block128(x, bool(is_e5m2))
    return q_out, s_out


@fp8_quant_act_block128.register_fake
def _fp8_quant_act_block128_fake(
    x: torch.Tensor,
    is_e5m2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = int(x.size(0)), int(x.size(1))
    sb_k = (cols + 127) // 128
    dt = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
    return (
        x.new_empty((rows, cols), dtype=dt),
        x.new_empty((rows, sb_k), dtype=torch.float32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_rescale_epilogue", mutates_args=())
def fp8_rescale_epilogue(
    mm_out: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
    global_scale: float = 1.0,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().fp8_rescale_epilogue(
        mm_out, x_scale, w_scale, float(global_scale), bias, int(out_dtype_code)
    )


@fp8_rescale_epilogue.register_fake
def _fp8_rescale_epilogue_fake(
    mm_out: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
    global_scale: float = 1.0,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    del x_scale, w_scale, global_scale, bias
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return mm_out.new_empty((int(mm_out.size(0)), int(mm_out.size(1))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_small_m_gemv", mutates_args=())
def fp8_small_m_gemv(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    x_scale: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    block_n: int = 128,
    block_k: int = 128,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().fp8_small_m_gemv(
        x_fp8, w_fp8, x_scale, w_scale, int(block_n), int(block_k), bias, int(out_dtype_code)
    )


@fp8_small_m_gemv.register_fake
def _fp8_small_m_gemv_fake(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    x_scale: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    block_n: int = 128,
    block_k: int = 128,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    del x_scale, w_scale, block_n, block_k, bias
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return x_fp8.new_empty((int(x_fp8.size(0)), int(w_fp8.size(0))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_block128_mma", mutates_args=())
def fp8_block128_mma(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    x_scale: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    block_n: int = 128,
    block_k: int = 128,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    return get_ray_ops().fp8_block128_mma(
        x_fp8, w_fp8, x_scale, w_scale, int(block_n), int(block_k), bias, int(out_dtype_code)
    )


@fp8_block128_mma.register_fake
def _fp8_block128_mma_fake(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    x_scale: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    block_n: int = 128,
    block_k: int = 128,
    bias: Optional[torch.Tensor] = None,
    out_dtype_code: int = 1,
) -> torch.Tensor:
    del x_scale, w_scale, block_n, block_k, bias
    code = int(out_dtype_code)
    dt = torch.float16 if code == 0 else (torch.bfloat16 if code == 1 else torch.float32)
    return x_fp8.new_empty((int(x_fp8.size(0)), int(w_fp8.size(0))), dtype=dt)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_stage_c_to_row", mutates_args=())
def fp8_stage_c_to_row(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_out, s_out = get_ray_ops().fp8_stage_c_to_row(stage_c_fp8, stage_c_scale, int(head_dim))
    return q_out, s_out


@fp8_stage_c_to_row.register_fake
def _fp8_stage_c_to_row_fake(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_heads = int(stage_c_scale.size(-1))
    rows = int(stage_c_scale.numel()) // num_heads
    cols = num_heads * int(head_dim)
    return (
        stage_c_fp8.new_empty((rows, cols), dtype=torch.float8_e4m3fn),
        stage_c_fp8.new_empty((rows, 1), dtype=torch.float32),
    )


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_stage_c_to_static", mutates_args=())
def fp8_stage_c_to_static(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    input_scale: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    return get_ray_ops().fp8_stage_c_to_static(stage_c_fp8, stage_c_scale, input_scale, int(head_dim))


@fp8_stage_c_to_static.register_fake
def _fp8_stage_c_to_static_fake(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    input_scale: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    del input_scale
    num_heads = int(stage_c_scale.size(-1))
    rows = int(stage_c_scale.numel()) // num_heads
    cols = num_heads * int(head_dim)
    return stage_c_fp8.new_empty((rows, cols), dtype=torch.float8_e4m3fn)


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::fp8_stage_c_to_block128", mutates_args=())
def fp8_stage_c_to_block128(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_out, s_out = get_ray_ops().fp8_stage_c_to_block128(stage_c_fp8, stage_c_scale, int(head_dim))
    return q_out, s_out


@fp8_stage_c_to_block128.register_fake
def _fp8_stage_c_to_block128_fake(
    stage_c_fp8: torch.Tensor,
    stage_c_scale: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_heads = int(stage_c_scale.size(-1))
    rows = int(stage_c_scale.numel()) // num_heads
    cols = num_heads * int(head_dim)
    sb_k = (cols + 127) // 128
    return (
        stage_c_fp8.new_empty((rows, cols), dtype=torch.float8_e4m3fn),
        stage_c_fp8.new_empty((rows, sb_k), dtype=torch.float32),
    )


# ============================================================================
# 2. NHD Attention (`nhd_fwd`, `nhd_fwd_fp8`, & `nhd_bwd`)
# ============================================================================

def _py_nhd_bwd(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    grad_out: torch.Tensor,
    sm_scale: float,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    gate_logits: Optional[torch.Tensor],
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    brick_to_seq: Optional[torch.Tensor] = None,
    brick_valid_count: Optional[torch.Tensor] = None,
    brick_coords: Optional[torch.Tensor] = None,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    has_gate = gate_logits is not None and gate_logits.numel() > 0
    if not (need_dq or need_dk or need_dv or (need_dgate and has_gate)):
        return None, None, None, None
    with torch.enable_grad():
        qd = q_nhd.detach().requires_grad_(bool(need_dq))
        kd = k_nhd.detach().requires_grad_(bool(need_dk))
        vd = v_nhd.detach().requires_grad_(bool(need_dv))
        gd = gate_logits.detach().requires_grad_(bool(need_dgate and has_gate)) if has_gate else None
        qf = _apply_py_rope_nhd(qd.to(torch.float32), cos_sin_q, rope_mode, rope_seq_offset)
        kf = _apply_py_rope_nhd(
            kd.to(torch.float32),
            cos_sin_k if (cos_sin_k is not None and cos_sin_k.numel() > 0) else cos_sin_q,
            rope_mode,
            rope_seq_offset,
        )
        of = _sdpa_nhd_f32(
            qf, kf, vd.to(torch.float32), sm_scale,
            causal_span, causal_prefix, causal_vid_end, compute_dtype=q_nhd.dtype,
            brick_to_seq=brick_to_seq,
            brick_valid_count=brick_valid_count,
            brick_coords=brick_coords,
            region_ids=region_ids,
            region_allow_bits=region_allow_bits,
            token_causal_qk=token_causal_qk,
            is_varlen=is_varlen,
        )
        of = _apply_py_gate(of, gd)
        inputs, slots = [], []
        for idx, (flag, t) in enumerate(((need_dq, qd), (need_dk, kd), (need_dv, vd), (need_dgate and has_gate, gd))):
            if flag and t is not None:
                inputs.append(t)
                slots.append(idx)
        grads = torch.autograd.grad(of, inputs, grad_outputs=grad_out.to(torch.float32), allow_unused=True)
    outs: List[Optional[torch.Tensor]] = [None, None, None, None]
    refs = (q_nhd, k_nhd, v_nhd, gate_logits)
    for slot, g in zip(slots, grads):
        ref = refs[slot]
        outs[slot] = torch.zeros_like(ref, memory_format=torch.contiguous_format) if g is None else g.to(ref.dtype).contiguous()
    return outs[0], outs[1], outs[2], outs[3]


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::nhd_bwd", mutates_args=())
def nhd_bwd(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    out_nhd: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    gate_logits: Optional[torch.Tensor],
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_nhd_bwd(
        q_nhd, k_nhd, v_nhd, out_nhd, grad_out, lse,
        brick_to_seq, brick_valid_count, brick_coords,
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset),
        gate_logits, int(mid_mp_slabs), int(q_win_sb),
        bool(need_dq), bool(need_dk), bool(need_dv), bool(need_dgate),
        int(causal_span), int(causal_prefix), int(causal_vid_end), bool(bwd_fp8),
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
    )
    return _unique_returns((res[0], res[1], res[2], res[3]), q_nhd)


@nhd_bwd.register_fake
def _nhd_bwd_fake(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    out_nhd: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    gate_logits: Optional[torch.Tensor],
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq = torch.empty_like(q_nhd, memory_format=torch.contiguous_format) if need_dq else q_nhd.new_empty((0,))
    dk = torch.empty_like(k_nhd, memory_format=torch.contiguous_format) if need_dk else q_nhd.new_empty((0,))
    dv = torch.empty_like(v_nhd, memory_format=torch.contiguous_format) if need_dv else q_nhd.new_empty((0,))
    has_gate = gate_logits is not None and gate_logits.numel() > 0
    dgate = (
        torch.empty_like(gate_logits, memory_format=torch.contiguous_format)
        if (need_dgate and has_gate)
        else q_nhd.new_empty((0,))
    )
    return dq, dk, dv, dgate


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::nhd_fwd", mutates_args=())
def nhd_fwd(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    adaptive_heads: bool,
    rope_mode: int,
    rope_seq_offset: int,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_nhd_forward(
        q_nhd, k_nhd, v_nhd,
        brick_to_seq, brick_valid_count, brick_coords,
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), bool(return_stats), bool(adaptive_heads),
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset), gate_logits,
        int(mid_mp_slabs), int(q_win_sb), bool(emit_lse),
        int(causal_span), int(causal_prefix), int(causal_vid_end),
        bool(qk_fp8), False,
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
        bool(pv_fp4), bool(nvfp4),
    )
    out = res[0]
    stats = res[1]
    lse = res[2] if emit_lse else q_nhd.new_empty((0,), dtype=torch.float32)
    return out, stats, lse


@nhd_fwd.register_fake
def _nhd_fwd_fake(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    adaptive_heads: bool,
    rope_mode: int,
    rope_seq_offset: int,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, h_q, d = int(q_nhd.size(0)), int(q_nhd.size(1)), int(q_nhd.size(2)), int(q_nhd.size(3))
    out = q_nhd.new_empty((b, s, h_q, d))
    has_mv = (
        (region_ids is not None and region_ids.numel() > 0)
        or (token_causal_qk is not None and token_causal_qk.numel() > 0)
        or bool(is_varlen)
    )
    nq_sb = _num_q_sb(s, brick_valid_count, dense_mode, causal_span, has_mv)
    stats = (
        q_nhd.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_nhd.new_empty((0,), dtype=torch.int32)
    )
    lse = (
        q_nhd.new_empty((b, h_q, s), dtype=torch.float32)
        if (emit_lse and s > 0)
        else q_nhd.new_empty((0,), dtype=torch.float32)
    )
    return out, stats, lse


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::nhd_fwd_fp8", mutates_args=())
def nhd_fwd_fp8(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    adaptive_heads: bool,
    rope_mode: int,
    rope_seq_offset: int,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_nhd_forward(
        q_nhd, k_nhd, v_nhd,
        brick_to_seq, brick_valid_count, brick_coords,
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), bool(return_stats), bool(adaptive_heads),
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset), gate_logits,
        int(mid_mp_slabs), int(q_win_sb), bool(emit_lse),
        int(causal_span), int(causal_prefix), int(causal_vid_end),
        bool(qk_fp8), True,
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
        bool(pv_fp4), bool(nvfp4),
    )
    out_fp8 = res[0]
    stats = res[1]
    lse = res[2] if emit_lse else q_nhd.new_empty((0,), dtype=torch.float32)
    out_scale = res[3] if emit_lse else res[2]
    return out_fp8, out_scale, stats, lse


@nhd_fwd_fp8.register_fake
def _nhd_fwd_fp8_fake(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    adaptive_heads: bool,
    rope_mode: int,
    rope_seq_offset: int,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, h_q, d = int(q_nhd.size(0)), int(q_nhd.size(1)), int(q_nhd.size(2)), int(q_nhd.size(3))
    out_fp8 = q_nhd.new_empty((b, s, h_q, d), dtype=torch.float8_e4m3fn)
    out_scale = q_nhd.new_empty((b, s, h_q), dtype=torch.float32)
    has_mv = (
        (region_ids is not None and region_ids.numel() > 0)
        or (token_causal_qk is not None and token_causal_qk.numel() > 0)
        or bool(is_varlen)
    )
    nq_sb = _num_q_sb(s, brick_valid_count, dense_mode, causal_span, has_mv)
    stats = (
        q_nhd.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_nhd.new_empty((0,), dtype=torch.int32)
    )
    lse = (
        q_nhd.new_empty((b, h_q, s), dtype=torch.float32)
        if (emit_lse and s > 0)
        else q_nhd.new_empty((0,), dtype=torch.float32)
    )
    return out_fp8, out_scale, stats, lse


def _nhd_setup_context(ctx, inputs, output):
    (
        q_nhd, k_nhd, v_nhd, gate_logits, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        sm_scale, dense_mode, use_multipole, smooth_k,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, _return_stats, adaptive_heads,
        rope_mode, rope_seq_offset, mid_mp_slabs, q_win_sb, _emit_lse,
        causal_span, causal_prefix, causal_vid_end, _qk_fp8, bwd_fp8,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        _pv_fp4, _nvfp4,
    ) = inputs
    out_nhd, stats, lse = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(stats, lse)
    ctx.save_for_backward(
        q_nhd, k_nhd, v_nhd, out_nhd, lse, gate_logits,
        _saveable_aux(cos_sin_q), _saveable_aux(cos_sin_k),
        _saveable_aux(brick_to_seq), _saveable_aux(brick_valid_count), _saveable_aux(brick_coords),
        _saveable_aux(region_ids), _saveable_aux(region_allow_bits), _saveable_aux(token_causal_qk),
    )
    ctx.cfg = (
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), int(rope_mode), int(rope_seq_offset), int(mid_mp_slabs), int(q_win_sb),
        int(causal_span), int(causal_prefix), int(causal_vid_end), bool(bwd_fp8), bool(is_varlen),
    )


def _nhd_backward(ctx, grad_out, _grad_stats, _grad_lse):
    (
        q_nhd, k_nhd, v_nhd, out_nhd, lse, gate_logits, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        region_ids, region_allow_bits, token_causal_qk,
    ) = ctx.saved_tensors
    (
        sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, rope_mode, rope_seq_offset, mid_mp_slabs, q_win_sb,
        causal_span, causal_prefix, causal_vid_end, bwd_fp8, is_varlen,
    ) = ctx.cfg

    need_dq = bool(ctx.needs_input_grad[0])
    need_dk = bool(ctx.needs_input_grad[1])
    need_dv = bool(ctx.needs_input_grad[2])
    need_dgate = bool(ctx.needs_input_grad[3]) and (gate_logits is not None)

    if grad_out is None:
        grad_out = torch.zeros_like(out_nhd)

    if int(q_nhd.size(-1)) not in (64, 128):
        dq_p, dk_p, dv_p, dgate_p = _py_nhd_bwd(
            q_nhd, k_nhd, v_nhd, grad_out, sm_scale,
            cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, gate_logits,
            need_dq, need_dk, need_dv, need_dgate,
            causal_span, causal_prefix, causal_vid_end,
            brick_to_seq, brick_valid_count, brick_coords,
            region_ids, region_allow_bits, token_causal_qk, is_varlen,
        )
        return (dq_p, dk_p, dv_p, dgate_p, *([None] * 33))

    dq, dk, dv, dgate = nhd_bwd(
        q_nhd, k_nhd, v_nhd, out_nhd, grad_out, lse,
        brick_to_seq, brick_valid_count, brick_coords,
        sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
        cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, gate_logits,
        mid_mp_slabs, q_win_sb, need_dq, need_dk, need_dv, need_dgate,
        causal_span, causal_prefix, causal_vid_end, bwd_fp8,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
    )
    return (
        _opt_grad(dq, need_dq),
        _opt_grad(dk, need_dk),
        _opt_grad(dv, need_dv),
        _opt_grad(dgate, need_dgate),
        *([None] * 33),
    )


nhd_fwd.register_autograd(_nhd_backward, setup_context=_nhd_setup_context)


# ============================================================================
# 3. Single-Stream Fused Attention (`single_stream_fwd`, `single_stream_fwd_fp8`, & `single_stream_bwd`)
# ============================================================================

def _py_single_stream_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    grad_out: torch.Tensor,
    head_dim: int,
    wq: Optional[torch.Tensor],
    wk: Optional[torch.Tensor],
    eps: float,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    gate_logits: Optional[torch.Tensor],
    sm_scale: float,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    brick_to_seq: Optional[torch.Tensor] = None,
    brick_valid_count: Optional[torch.Tensor] = None,
    brick_coords: Optional[torch.Tensor] = None,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[
    Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor],
    Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor],
]:
    hd = int(head_dim)
    has_wq = wq is not None and wq.numel() > 0
    has_wk = wk is not None and wk.numel() > 0
    has_gate = gate_logits is not None and gate_logits.numel() > 0
    any_w = need_dq or need_dk or need_dv or (need_dwq and has_wq) or (need_dwk and has_wk) or (need_dgate and has_gate)
    if not any_w:
        return None, None, None, None, None, None
    b, s, h_k, _ = _nhd_shape_from_input(k_in, hd)
    with torch.enable_grad():
        qd = q_in.detach().requires_grad_(bool(need_dq))
        kd = k_in.detach().requires_grad_(bool(need_dk))
        vd = v_in.detach().requires_grad_(bool(need_dv))
        wqd = wq.detach().requires_grad_(bool(need_dwq and has_wq)) if has_wq else None
        wkd = wk.detach().requires_grad_(bool(need_dwk and has_wk)) if has_wk else None
        gd = gate_logits.detach().requires_grad_(bool(need_dgate and has_gate)) if has_gate else None

        qf = _apply_py_rope_nhd(_apply_py_per_head_rmsnorm(qd, hd, wqd, eps), cos_sin_q, rope_mode, rope_seq_offset)
        kf = _apply_py_rope_nhd(
            _apply_py_per_head_rmsnorm(kd, hd, wkd, eps),
            cos_sin_k if (cos_sin_k is not None and cos_sin_k.numel() > 0) else cos_sin_q,
            rope_mode,
            rope_seq_offset,
        )
        vf = vd.reshape(b, s, h_k, hd).to(torch.float32)
        of = _sdpa_nhd_f32(
            qf, kf, vf, sm_scale, causal_span, causal_prefix, causal_vid_end, compute_dtype=q_in.dtype,
            brick_to_seq=brick_to_seq,
            brick_valid_count=brick_valid_count,
            brick_coords=brick_coords,
            region_ids=region_ids,
            region_allow_bits=region_allow_bits,
            token_causal_qk=token_causal_qk,
            is_varlen=is_varlen,
        )
        of = _apply_py_gate(of, gd)
        spec = [
            (need_dq, qd), (need_dk, kd), (need_dv, vd),
            (need_dwq and has_wq, wqd), (need_dwk and has_wk, wkd), (need_dgate and has_gate, gd),
        ]
        inputs, slots = [], []
        for idx, (flag, t) in enumerate(spec):
            if flag and t is not None:
                inputs.append(t)
                slots.append(idx)
        grads = torch.autograd.grad(of, inputs, grad_outputs=grad_out.to(torch.float32), allow_unused=True)

    outs: List[Optional[torch.Tensor]] = [None] * 6
    refs = (q_in, k_in, v_in, wq, wk, gate_logits)
    for slot, g in zip(slots, grads):
        ref = refs[slot]
        outs[slot] = torch.zeros_like(ref, memory_format=torch.contiguous_format) if g is None else g.to(ref.dtype).contiguous()
    return outs[0], outs[1], outs[2], outs[3], outs[4], outs[5]


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::single_stream_bwd", mutates_args=())
def single_stream_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    out_nhd: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    wq: Optional[torch.Tensor],
    wk: Optional[torch.Tensor],
    eps: float,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    gate_logits: Optional[torch.Tensor],
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_single_stream_fused_bwd(
        q_in, k_in, v_in, out_nhd, grad_out, lse,
        brick_to_seq, brick_valid_count, brick_coords,
        int(head_dim), wq, wk, float(eps), cos_sin_q, cos_sin_k,
        int(rope_mode), int(rope_seq_offset), gate_logits,
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), int(mid_mp_slabs), int(q_win_sb),
        bool(need_dq), bool(need_dk), bool(need_dv), bool(need_dwq), bool(need_dwk), bool(need_dgate),
        int(causal_span), int(causal_prefix), int(causal_vid_end), bool(bwd_fp8),
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
    )
    return _unique_returns((res[0], res[1], res[2], res[3], res[4], res[5]), q_in)


@single_stream_bwd.register_fake
def _single_stream_bwd_fake(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    out_nhd: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    wq: Optional[torch.Tensor],
    wk: Optional[torch.Tensor],
    eps: float,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    gate_logits: Optional[torch.Tensor],
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq = torch.empty_like(q_in, memory_format=torch.contiguous_format) if need_dq else q_in.new_empty((0,))
    dk = torch.empty_like(k_in, memory_format=torch.contiguous_format) if need_dk else q_in.new_empty((0,))
    dv = torch.empty_like(v_in, memory_format=torch.contiguous_format) if need_dv else q_in.new_empty((0,))
    dwq = (
        torch.empty_like(wq, memory_format=torch.contiguous_format)
        if (need_dwq and wq is not None and wq.numel() > 0)
        else q_in.new_empty((0,), dtype=torch.float32)
    )
    dwk = (
        torch.empty_like(wk, memory_format=torch.contiguous_format)
        if (need_dwk and wk is not None and wk.numel() > 0)
        else q_in.new_empty((0,), dtype=torch.float32)
    )
    dgate = (
        torch.empty_like(gate_logits, memory_format=torch.contiguous_format)
        if (need_dgate and gate_logits is not None and gate_logits.numel() > 0)
        else q_in.new_empty((0,))
    )
    return dq, dk, dv, dwq, dwk, dgate


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::single_stream_fwd", mutates_args=())
def single_stream_fwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: Optional[torch.Tensor],
    wk: Optional[torch.Tensor],
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_single_stream_fused_forward(
        q_in, k_in, v_in,
        brick_to_seq, brick_valid_count, brick_coords,
        int(head_dim), wq, wk, float(eps), cos_sin_q, cos_sin_k,
        int(rope_mode), int(rope_seq_offset), gate_logits,
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), bool(return_stats), int(mid_mp_slabs), int(q_win_sb),
        bool(emit_lse), False,
        int(causal_span), int(causal_prefix), int(causal_vid_end),
        bool(qk_fp8), False,
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
        bool(pv_fp4), bool(nvfp4),
    )
    out = res[0]
    stats = res[1]
    lse = res[2] if emit_lse else q_in.new_empty((0,), dtype=torch.float32)
    return out, stats, lse


@single_stream_fwd.register_fake
def _single_stream_fwd_fake(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: Optional[torch.Tensor],
    wk: Optional[torch.Tensor],
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, h_q, d = _nhd_shape_from_input(q_in, head_dim)
    out = q_in.new_empty((b, s, h_q, d))
    has_mv = (
        (region_ids is not None and region_ids.numel() > 0)
        or (token_causal_qk is not None and token_causal_qk.numel() > 0)
        or bool(is_varlen)
    )
    nq_sb = _num_q_sb(s, brick_valid_count, dense_mode, causal_span, has_mv)
    stats = (
        q_in.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_in.new_empty((0,), dtype=torch.int32)
    )
    lse = (
        q_in.new_empty((b, h_q, s), dtype=torch.float32)
        if (emit_lse and s > 0)
        else q_in.new_empty((0,), dtype=torch.float32)
    )
    return out, stats, lse


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::single_stream_fwd_fp8", mutates_args=())
def single_stream_fwd_fp8(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: Optional[torch.Tensor],
    wk: Optional[torch.Tensor],
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_single_stream_fused_forward(
        q_in, k_in, v_in,
        brick_to_seq, brick_valid_count, brick_coords,
        int(head_dim), wq, wk, float(eps), cos_sin_q, cos_sin_k,
        int(rope_mode), int(rope_seq_offset), gate_logits,
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), bool(return_stats), int(mid_mp_slabs), int(q_win_sb),
        bool(emit_lse), False,
        int(causal_span), int(causal_prefix), int(causal_vid_end),
        bool(qk_fp8), True,
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
        bool(pv_fp4), bool(nvfp4),
    )
    out_fp8 = res[0]
    stats = res[1]
    lse = res[2] if emit_lse else q_in.new_empty((0,), dtype=torch.float32)
    out_scale = res[3] if emit_lse else res[2]
    return out_fp8, out_scale, stats, lse


@single_stream_fwd_fp8.register_fake
def _single_stream_fwd_fp8_fake(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: Optional[torch.Tensor],
    wk: Optional[torch.Tensor],
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, h_q, d = _nhd_shape_from_input(q_in, head_dim)
    out_fp8 = q_in.new_empty((b, s, h_q, d), dtype=torch.float8_e4m3fn)
    out_scale = q_in.new_empty((b, s, h_q), dtype=torch.float32)
    has_mv = (
        (region_ids is not None and region_ids.numel() > 0)
        or (token_causal_qk is not None and token_causal_qk.numel() > 0)
        or bool(is_varlen)
    )
    nq_sb = _num_q_sb(s, brick_valid_count, dense_mode, causal_span, has_mv)
    stats = (
        q_in.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_in.new_empty((0,), dtype=torch.int32)
    )
    lse = (
        q_in.new_empty((b, h_q, s), dtype=torch.float32)
        if (emit_lse and s > 0)
        else q_in.new_empty((0,), dtype=torch.float32)
    )
    return out_fp8, out_scale, stats, lse


def _single_stream_setup_context(ctx, inputs, output):
    (
        q_in, k_in, v_in, wq, wk, gate_logits, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        head_dim, eps, rope_mode, rope_seq_offset, sm_scale,
        dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, _return_stats, mid_mp_slabs, q_win_sb, _emit_lse,
        causal_span, causal_prefix, causal_vid_end, _qk_fp8, bwd_fp8,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        _pv_fp4, _nvfp4,
    ) = inputs
    out_nhd, stats, lse = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(stats, lse)
    ctx.save_for_backward(
        q_in, k_in, v_in, out_nhd, lse, wq, wk, gate_logits,
        _saveable_aux(cos_sin_q), _saveable_aux(cos_sin_k),
        _saveable_aux(brick_to_seq), _saveable_aux(brick_valid_count), _saveable_aux(brick_coords),
        _saveable_aux(region_ids), _saveable_aux(region_allow_bits), _saveable_aux(token_causal_qk),
    )
    ctx.cfg = (
        int(head_dim), float(eps), int(rope_mode), int(rope_seq_offset), float(sm_scale),
        bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), int(mid_mp_slabs), int(q_win_sb),
        int(causal_span), int(causal_prefix), int(causal_vid_end), bool(bwd_fp8), bool(is_varlen),
    )


def _single_stream_backward(ctx, grad_out, _grad_stats, _grad_lse):
    (
        q_in, k_in, v_in, out_nhd, lse, wq, wk, gate_logits, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        region_ids, region_allow_bits, token_causal_qk,
    ) = ctx.saved_tensors
    (
        head_dim, eps, rope_mode, rope_seq_offset, sm_scale,
        dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, mid_mp_slabs, q_win_sb,
        causal_span, causal_prefix, causal_vid_end, bwd_fp8, is_varlen,
    ) = ctx.cfg

    need_dq = bool(ctx.needs_input_grad[0])
    need_dk = bool(ctx.needs_input_grad[1])
    need_dv = bool(ctx.needs_input_grad[2])
    need_dwq = bool(ctx.needs_input_grad[3]) and (wq is not None)
    need_dwk = bool(ctx.needs_input_grad[4]) and (wk is not None)
    need_dgate = bool(ctx.needs_input_grad[5]) and (gate_logits is not None)

    if grad_out is None:
        grad_out = torch.zeros_like(out_nhd)

    if int(head_dim) not in (64, 128):
        dq_p, dk_p, dv_p, dwq_p, dwk_p, dgate_p = _py_single_stream_bwd(
            q_in, k_in, v_in, grad_out, head_dim, wq, wk, eps,
            cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, gate_logits, sm_scale,
            need_dq, need_dk, need_dv, need_dwq, need_dwk, need_dgate,
            causal_span, causal_prefix, causal_vid_end,
            brick_to_seq, brick_valid_count, brick_coords,
            region_ids, region_allow_bits, token_causal_qk, is_varlen,
        )
        return (dq_p, dk_p, dv_p, dwq_p, dwk_p, dgate_p, *([None] * 35))

    dq, dk, dv, dwq, dwk, dgate = single_stream_bwd(
        q_in, k_in, v_in, out_nhd, grad_out, lse,
        brick_to_seq, brick_valid_count, brick_coords,
        head_dim, wq, wk, eps, cos_sin_q, cos_sin_k,
        rope_mode, rope_seq_offset, gate_logits,
        sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, mid_mp_slabs, q_win_sb,
        need_dq, need_dk, need_dv, need_dwq, need_dwk, need_dgate,
        causal_span, causal_prefix, causal_vid_end, bwd_fp8,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
    )
    return (
        _opt_grad(dq, need_dq),
        _opt_grad(dk, need_dk),
        _opt_grad(dv, need_dv),
        _opt_grad(dwq, need_dwq),
        _opt_grad(dwk, need_dwk),
        _opt_grad(dgate, need_dgate),
        *([None] * 35),
    )


single_stream_fwd.register_autograd(_single_stream_backward, setup_context=_single_stream_setup_context)


# ============================================================================
# 4. Dual-Stream MMDiT Joint Attention (`mmdit_joint_fwd`, `mmdit_joint_fwd_fp8`, & `mmdit_joint_bwd`)
# ============================================================================

def _py_mmdit_joint_bwd(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    grad_out_img: torch.Tensor,
    grad_out_txt: Optional[torch.Tensor],
    head_dim: int,
    wq_img: Optional[torch.Tensor],
    wk_img: Optional[torch.Tensor],
    wq_txt: Optional[torch.Tensor],
    wk_txt: Optional[torch.Tensor],
    eps: float,
    need_txt_out: bool,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    need_dqi: bool,
    need_dki: bool,
    need_dvi: bool,
    need_dqt: bool,
    need_dkt: bool,
    need_dvt: bool,
    need_dwqi: bool,
    need_dwki: bool,
    need_dwqt: bool,
    need_dwkt: bool,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
) -> List[Optional[torch.Tensor]]:
    hd = int(head_dim)
    has_wqi = wq_img is not None and wq_img.numel() > 0
    has_wki = wk_img is not None and wk_img.numel() > 0
    has_wqt = wq_txt is not None and wq_txt.numel() > 0
    has_wkt = wk_txt is not None and wk_txt.numel() > 0
    need_qi_br = need_dqi or (need_dwqi and has_wqi)
    need_qt_br = need_txt_out and (need_dqt or (need_dwqt and has_wqt))
    need_ki_br = need_dki or (need_dwki and has_wki)
    need_kt_br = need_dkt or (need_dwkt and has_wkt)
    outs: List[Optional[torch.Tensor]] = [None] * 10
    if not (need_qi_br or need_qt_br or need_ki_br or need_kt_br or need_dvi or need_dvt):
        return outs
    b, s_img, _, _ = _nhd_shape_from_input(q_img, hd)
    _, s_txt, _, _ = _nhd_shape_from_input(q_txt, hd)
    _, _, h_k, _ = _nhd_shape_from_input(k_img, hd)
    with torch.enable_grad():
        qid = q_img.detach().requires_grad_(bool(need_dqi))
        kid = k_img.detach().requires_grad_(bool(need_dki))
        vid = v_img.detach().requires_grad_(bool(need_dvi))
        qtd = q_txt.detach().requires_grad_(bool(need_dqt and need_txt_out))
        ktd = k_txt.detach().requires_grad_(bool(need_dkt))
        vtd = v_txt.detach().requires_grad_(bool(need_dvt))
        wqid = wq_img.detach().requires_grad_(bool(need_dwqi and has_wqi)) if has_wqi else None
        wkid = wk_img.detach().requires_grad_(bool(need_dwki and has_wki)) if has_wki else None
        wqtd = wq_txt.detach().requires_grad_(bool(need_dwqt and has_wqt and need_txt_out)) if has_wqt else None
        wktd = wk_txt.detach().requires_grad_(bool(need_dwkt and has_wkt)) if has_wkt else None

        q_joint = torch.cat([_apply_py_per_head_rmsnorm(qid, hd, wqid, eps), _apply_py_per_head_rmsnorm(qtd, hd, wqtd, eps)], dim=1)
        k_joint = torch.cat([_apply_py_per_head_rmsnorm(kid, hd, wkid, eps), _apply_py_per_head_rmsnorm(ktd, hd, wktd, eps)], dim=1)
        v_joint = torch.cat([vid.reshape(b, s_img, h_k, hd).to(torch.float32), vtd.reshape(b, s_txt, h_k, hd).to(torch.float32)], dim=1)
        q_joint = _apply_py_rope_nhd(q_joint, cos_sin_q, rope_mode, rope_seq_offset)
        k_joint = _apply_py_rope_nhd(
            k_joint,
            cos_sin_k if (cos_sin_k is not None and cos_sin_k.numel() > 0) else cos_sin_q,
            rope_mode,
            rope_seq_offset,
        )
        o_joint = _sdpa_nhd_f32(
            q_joint, k_joint, v_joint, sm_scale, compute_dtype=q_img.dtype,
            region_ids=region_ids, region_allow_bits=region_allow_bits,
        )
        go_img = grad_out_img.reshape(b, s_img, -1, hd).to(torch.float32)
        if need_txt_out and grad_out_txt is not None and grad_out_txt.numel() > 0:
            go_txt = grad_out_txt.reshape(b, s_txt, -1, hd).to(torch.float32)
            go_joint = torch.cat([go_img, go_txt], dim=1)
            target = o_joint
        else:
            go_joint = go_img
            target = o_joint[:, :s_img]

        spec = [
            (need_dqi, qid), (need_dki, kid), (need_dvi, vid),
            (need_dqt and need_txt_out, qtd), (need_dkt, ktd), (need_dvt, vtd),
            (need_dwqi and has_wqi, wqid), (need_dwki and has_wki, wkid),
            (need_dwqt and has_wqt and need_txt_out, wqtd), (need_dwkt and has_wkt, wktd),
        ]
        inputs, slots = [], []
        for idx, (flag, t) in enumerate(spec):
            if flag and t is not None:
                inputs.append(t)
                slots.append(idx)
        grads = torch.autograd.grad(target, inputs, grad_outputs=go_joint, allow_unused=True)

    refs = (q_img, k_img, v_img, q_txt, k_txt, v_txt, wq_img, wk_img, wq_txt, wk_txt)
    for slot, g in zip(slots, grads):
        ref = refs[slot]
        outs[slot] = torch.zeros_like(ref, memory_format=torch.contiguous_format) if g is None else g.to(ref.dtype).contiguous()
    if not need_txt_out:
        if need_dqt and outs[3] is None:
            outs[3] = torch.zeros_like(q_txt)
        if need_dwqt and wq_txt is not None and outs[8] is None:
            outs[8] = torch.zeros_like(wq_txt)
    return outs


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::mmdit_joint_bwd", mutates_args=())
def mmdit_joint_bwd(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    out_img: torch.Tensor,
    out_txt: Optional[torch.Tensor],
    grad_out_img: torch.Tensor,
    grad_out_txt: Optional[torch.Tensor],
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    wq_img: Optional[torch.Tensor],
    wk_img: Optional[torch.Tensor],
    wq_txt: Optional[torch.Tensor],
    wk_txt: Optional[torch.Tensor],
    eps: float,
    need_txt_out: bool,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dqi: bool,
    need_dki: bool,
    need_dvi: bool,
    need_dqt: bool,
    need_dkt: bool,
    need_dvt: bool,
    need_dwqi: bool,
    need_dwki: bool,
    need_dwqt: bool,
    need_dwkt: bool,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    res = get_ray_ops().ray_attn_mmdit_joint_bwd(
        q_img, k_img, v_img, q_txt, k_txt, v_txt,
        out_img, out_txt, grad_out_img, grad_out_txt, lse,
        brick_to_seq, brick_valid_count, brick_coords, int(head_dim),
        wq_img, wk_img, wq_txt, wk_txt, float(eps), bool(need_txt_out),
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset),
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), int(mid_mp_slabs), int(q_win_sb),
        bool(need_dqi), bool(need_dki), bool(need_dvi),
        bool(need_dqt), bool(need_dkt), bool(need_dvt),
        bool(need_dwqi), bool(need_dwki), bool(need_dwqt), bool(need_dwkt), bool(bwd_fp8),
        region_ids, region_allow_bits,
    )
    return _unique_returns(
        (res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8], res[9]), q_img
    )


@mmdit_joint_bwd.register_fake
def _mmdit_joint_bwd_fake(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    out_img: torch.Tensor,
    out_txt: Optional[torch.Tensor],
    grad_out_img: torch.Tensor,
    grad_out_txt: Optional[torch.Tensor],
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    wq_img: Optional[torch.Tensor],
    wk_img: Optional[torch.Tensor],
    wq_txt: Optional[torch.Tensor],
    wk_txt: Optional[torch.Tensor],
    eps: float,
    need_txt_out: bool,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dqi: bool,
    need_dki: bool,
    need_dvi: bool,
    need_dqt: bool,
    need_dkt: bool,
    need_dvt: bool,
    need_dwqi: bool,
    need_dwki: bool,
    need_dwqt: bool,
    need_dwkt: bool,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    has_wqi = wq_img is not None and wq_img.numel() > 0
    has_wki = wk_img is not None and wk_img.numel() > 0
    has_wqt = wq_txt is not None and wq_txt.numel() > 0
    has_wkt = wk_txt is not None and wk_txt.numel() > 0

    need_qi_br = need_dqi or (need_dwqi and has_wqi)
    need_qt_br = need_txt_out and (need_dqt or (need_dwqt and has_wqt))
    need_ki_br = need_dki or (need_dwki and has_wki)
    need_kt_br = need_dkt or (need_dwkt and has_wkt)
    any_work = need_qi_br or need_qt_br or need_ki_br or need_kt_br or need_dvi or need_dvt

    if not any_work:
        return (
            *(q_img.new_empty((0,)) for _ in range(6)),
            *(q_img.new_empty((0,), dtype=torch.float32) for _ in range(4)),
        )

    dqi = torch.empty_like(q_img, memory_format=torch.contiguous_format) if need_dqi else q_img.new_empty((0,))
    dki = torch.empty_like(k_img, memory_format=torch.contiguous_format) if need_dki else q_img.new_empty((0,))
    dvi = torch.empty_like(v_img, memory_format=torch.contiguous_format) if need_dvi else q_img.new_empty((0,))
    dqt = torch.empty_like(q_txt, memory_format=torch.contiguous_format) if need_dqt else q_img.new_empty((0,))
    dkt = torch.empty_like(k_txt, memory_format=torch.contiguous_format) if need_dkt else q_img.new_empty((0,))
    dvt = torch.empty_like(v_txt, memory_format=torch.contiguous_format) if need_dvt else q_img.new_empty((0,))

    dwqi = (
        torch.empty_like(wq_img, memory_format=torch.contiguous_format)
        if (need_dwqi and has_wqi)
        else q_img.new_empty((0,), dtype=torch.float32)
    )
    dwki = (
        torch.empty_like(wk_img, memory_format=torch.contiguous_format)
        if (need_dwki and has_wki)
        else q_img.new_empty((0,), dtype=torch.float32)
    )
    dwqt = (
        torch.empty_like(wq_txt, memory_format=torch.contiguous_format)
        if (need_dwqt and has_wqt)
        else q_img.new_empty((0,), dtype=torch.float32)
    )
    dwkt = (
        torch.empty_like(wk_txt, memory_format=torch.contiguous_format)
        if (need_dwkt and has_wkt)
        else q_img.new_empty((0,), dtype=torch.float32)
    )
    return dqi, dki, dvi, dqt, dkt, dvt, dwqi, dwki, dwqt, dwkt


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::mmdit_joint_fwd", mutates_args=())
def mmdit_joint_fwd(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    wq_img: Optional[torch.Tensor],
    wk_img: Optional[torch.Tensor],
    wq_txt: Optional[torch.Tensor],
    wk_txt: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    need_txt_out: bool,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_mmdit_joint_forward(
        q_img, k_img, v_img, q_txt, k_txt, v_txt,
        brick_to_seq, brick_valid_count, brick_coords, int(head_dim),
        wq_img, wk_img, wq_txt, wk_txt, float(eps), bool(need_txt_out),
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset),
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), bool(return_stats), int(mid_mp_slabs), int(q_win_sb),
        bool(emit_lse), bool(qk_fp8), False,
        region_ids, region_allow_bits,
        bool(pv_fp4), bool(nvfp4),
    )
    out_img, out_txt, stats = res[0], res[1], res[2]
    lse = res[3] if emit_lse else q_img.new_empty((0,), dtype=torch.float32)
    return out_img, out_txt, stats, lse


@mmdit_joint_fwd.register_fake
def _mmdit_joint_fwd_fake(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    wq_img: Optional[torch.Tensor],
    wk_img: Optional[torch.Tensor],
    wq_txt: Optional[torch.Tensor],
    wk_txt: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    need_txt_out: bool,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s_img, h_q, d = _nhd_shape_from_input(q_img, head_dim)
    _, s_txt, _, _ = _nhd_shape_from_input(q_txt, head_dim)
    s_tot = s_img + s_txt
    out_img = q_img.new_empty((b, s_img, h_q, d))
    out_txt = q_img.new_empty((b, s_txt, h_q, d)) if need_txt_out else q_img.new_empty((0,))
    has_mv = region_ids is not None and region_ids.numel() > 0
    nq_sb = _num_q_sb(s_tot, brick_valid_count, dense_mode, 0, has_mv)
    stats = (
        q_img.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_img.new_empty((0,), dtype=torch.int32)
    )
    lse_len = s_img + (s_txt if (need_txt_out and s_txt > 0) else 0)
    lse = (
        q_img.new_empty((b, h_q, lse_len), dtype=torch.float32)
        if (emit_lse and lse_len > 0)
        else q_img.new_empty((0,), dtype=torch.float32)
    )
    return out_img, out_txt, stats, lse


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::mmdit_joint_fwd_fp8", mutates_args=())
def mmdit_joint_fwd_fp8(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    wq_img: Optional[torch.Tensor],
    wk_img: Optional[torch.Tensor],
    wq_txt: Optional[torch.Tensor],
    wk_txt: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    need_txt_out: bool,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_mmdit_joint_forward(
        q_img, k_img, v_img, q_txt, k_txt, v_txt,
        brick_to_seq, brick_valid_count, brick_coords, int(head_dim),
        wq_img, wk_img, wq_txt, wk_txt, float(eps), bool(need_txt_out),
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset),
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), bool(return_stats), int(mid_mp_slabs), int(q_win_sb),
        bool(emit_lse), bool(qk_fp8), True,
        region_ids, region_allow_bits,
        bool(pv_fp4), bool(nvfp4),
    )
    out_img, out_txt, stats = res[0], res[1], res[2]
    if emit_lse:
        lse = res[3]
        sc_img, sc_txt = res[4], res[5]
    else:
        lse = q_img.new_empty((0,), dtype=torch.float32)
        sc_img, sc_txt = res[3], res[4]
    return _unique_returns((out_img, sc_img, out_txt, sc_txt, stats, lse), q_img)


@mmdit_joint_fwd_fp8.register_fake
def _mmdit_joint_fwd_fp8_fake(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    wq_img: Optional[torch.Tensor],
    wk_img: Optional[torch.Tensor],
    wq_txt: Optional[torch.Tensor],
    wk_txt: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    head_dim: int,
    eps: float,
    need_txt_out: bool,
    rope_mode: int,
    rope_seq_offset: int,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s_img, h_q, d = _nhd_shape_from_input(q_img, head_dim)
    _, s_txt, _, _ = _nhd_shape_from_input(q_txt, head_dim)
    s_tot = s_img + s_txt
    out_img = q_img.new_empty((b, s_img, h_q, d), dtype=torch.float8_e4m3fn)
    sc_img = q_img.new_empty((b, s_img, h_q), dtype=torch.float32)
    out_txt = q_img.new_empty((b, s_txt, h_q, d), dtype=torch.float8_e4m3fn) if need_txt_out else q_img.new_empty((0,), dtype=torch.float8_e4m3fn)
    sc_txt = q_img.new_empty((b, s_txt, h_q), dtype=torch.float32) if need_txt_out else q_img.new_empty((0,), dtype=torch.float32)
    has_mv = region_ids is not None and region_ids.numel() > 0
    nq_sb = _num_q_sb(s_tot, brick_valid_count, dense_mode, 0, has_mv)
    stats = (
        q_img.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_img.new_empty((0,), dtype=torch.int32)
    )
    lse_len = s_img + (s_txt if (need_txt_out and s_txt > 0) else 0)
    lse = (
        q_img.new_empty((b, h_q, lse_len), dtype=torch.float32)
        if (emit_lse and lse_len > 0)
        else q_img.new_empty((0,), dtype=torch.float32)
    )
    return out_img, sc_img, out_txt, sc_txt, stats, lse


def _mmdit_joint_setup_context(ctx, inputs, output):
    (
        q_img, k_img, v_img, q_txt, k_txt, v_txt,
        wq_img, wk_img, wq_txt, wk_txt, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        head_dim, eps, need_txt_out, rope_mode, rope_seq_offset, sm_scale,
        dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, _return_stats, mid_mp_slabs, q_win_sb, _emit_lse,
        _qk_fp8, bwd_fp8, region_ids, region_allow_bits,
        _pv_fp4, _nvfp4,
    ) = inputs
    out_img, out_txt, stats, lse = output
    ctx.set_materialize_grads(False)
    if need_txt_out:
        ctx.mark_non_differentiable(stats, lse)
    else:
        ctx.mark_non_differentiable(out_txt, stats, lse)
    ctx.save_for_backward(
        q_img, k_img, v_img, q_txt, k_txt, v_txt,
        out_img, (out_txt if need_txt_out else None), lse,
        wq_img, wk_img, wq_txt, wk_txt,
        _saveable_aux(cos_sin_q), _saveable_aux(cos_sin_k),
        _saveable_aux(brick_to_seq), _saveable_aux(brick_valid_count), _saveable_aux(brick_coords),
        _saveable_aux(region_ids), _saveable_aux(region_allow_bits),
    )
    ctx.cfg = (
        int(head_dim), float(eps), bool(need_txt_out), int(rope_mode), int(rope_seq_offset),
        float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), int(mid_mp_slabs), int(q_win_sb), bool(bwd_fp8),
    )


def _mmdit_joint_backward(ctx, grad_out_img, grad_out_txt, _grad_stats, _grad_lse):
    (
        q_img, k_img, v_img, q_txt, k_txt, v_txt,
        out_img, out_txt, lse,
        wq_img, wk_img, wq_txt, wk_txt, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        region_ids, region_allow_bits,
    ) = ctx.saved_tensors
    (
        head_dim, eps, need_txt_out, rope_mode, rope_seq_offset,
        sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, mid_mp_slabs, q_win_sb, bwd_fp8,
    ) = ctx.cfg

    need_dqi = bool(ctx.needs_input_grad[0])
    need_dki = bool(ctx.needs_input_grad[1])
    need_dvi = bool(ctx.needs_input_grad[2])
    need_dqt = bool(ctx.needs_input_grad[3])
    need_dkt = bool(ctx.needs_input_grad[4])
    need_dvt = bool(ctx.needs_input_grad[5])
    need_dwqi = bool(ctx.needs_input_grad[6]) and (wq_img is not None)
    need_dwki = bool(ctx.needs_input_grad[7]) and (wk_img is not None)
    need_dwqt = bool(ctx.needs_input_grad[8]) and (wq_txt is not None)
    need_dwkt = bool(ctx.needs_input_grad[9]) and (wk_txt is not None)

    if grad_out_img is None:
        grad_out_img = torch.zeros_like(out_img)

    if int(head_dim) not in (64, 128):
        py_outs = _py_mmdit_joint_bwd(
            q_img, k_img, v_img, q_txt, k_txt, v_txt,
            grad_out_img, (grad_out_txt if need_txt_out else None), head_dim,
            wq_img, wk_img, wq_txt, wk_txt, eps, need_txt_out,
            cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, sm_scale,
            need_dqi, need_dki, need_dvi, need_dqt, need_dkt, need_dvt,
            need_dwqi, need_dwki, need_dwqt, need_dwkt,
            region_ids, region_allow_bits,
        )
        return (*py_outs, *([None] * 31))

    dqi, dki, dvi, dqt, dkt, dvt, dwqi, dwki, dwqt, dwkt = mmdit_joint_bwd(
        q_img, k_img, v_img, q_txt, k_txt, v_txt,
        out_img, out_txt, grad_out_img, (grad_out_txt if need_txt_out else None), lse,
        brick_to_seq, brick_valid_count, brick_coords, head_dim,
        wq_img, wk_img, wq_txt, wk_txt, eps, need_txt_out,
        cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset,
        sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, mid_mp_slabs, q_win_sb,
        need_dqi, need_dki, need_dvi, need_dqt, need_dkt, need_dvt,
        need_dwqi, need_dwki, need_dwqt, need_dwkt, bwd_fp8,
        region_ids, region_allow_bits,
    )
    if not need_txt_out:
        if need_dqt and dqt.numel() == 0:
            dqt = torch.zeros_like(q_txt)
        if need_dwqt and wq_txt is not None and dwqt.numel() == 0:
            dwqt = torch.zeros_like(wq_txt)

    return (
        _opt_grad(dqi, need_dqi),
        _opt_grad(dki, need_dki),
        _opt_grad(dvi, need_dvi),
        _opt_grad(dqt, need_dqt),
        _opt_grad(dkt, need_dkt),
        _opt_grad(dvt, need_dvt),
        _opt_grad(dwqi, need_dwqi),
        _opt_grad(dwki, need_dwki),
        _opt_grad(dwqt, need_dwqt),
        _opt_grad(dwkt, need_dwkt),
        *([None] * 31),
    )


mmdit_joint_fwd.register_autograd(_mmdit_joint_backward, setup_context=_mmdit_joint_setup_context)


# ============================================================================
# 5. LTX Full-Row Fused 3D Attention (`ltx_fused_fwd`, `ltx_fused_fwd_fp8`, & `ltx_fused_bwd`)
# ============================================================================

def _py_ltx_fused_bwd(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    grad_out: torch.Tensor,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    eps: float,
    gate_logits: Optional[torch.Tensor],
    sm_scale: float,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    brick_to_seq: Optional[torch.Tensor] = None,
    brick_valid_count: Optional[torch.Tensor] = None,
    brick_coords: Optional[torch.Tensor] = None,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[
    Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor],
    Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor],
]:
    has_gate = gate_logits is not None and gate_logits.numel() > 0
    any_w = need_dq or need_dk or need_dv or need_dwq or need_dwk or (need_dgate and has_gate)
    if not any_w:
        return None, None, None, None, None, None
    with torch.enable_grad():
        qd = q_nhd.detach().requires_grad_(bool(need_dq))
        kd = k_nhd.detach().requires_grad_(bool(need_dk))
        vd = v_nhd.detach().requires_grad_(bool(need_dv))
        wqd = wq.detach().requires_grad_(bool(need_dwq))
        wkd = wk.detach().requires_grad_(bool(need_dwk))
        gd = gate_logits.detach().requires_grad_(bool(need_dgate and has_gate)) if has_gate else None

        qf = _apply_py_rope_nhd(_apply_py_full_row_rmsnorm(qd, wqd, eps), cos_sin_q, rope_mode, rope_seq_offset)
        kf = _apply_py_rope_nhd(
            _apply_py_full_row_rmsnorm(kd, wkd, eps),
            cos_sin_k if (cos_sin_k is not None and cos_sin_k.numel() > 0) else cos_sin_q,
            rope_mode,
            rope_seq_offset,
        )
        of = _sdpa_nhd_f32(
            qf, kf, vd.to(torch.float32), sm_scale,
            causal_span, causal_prefix, causal_vid_end, compute_dtype=q_nhd.dtype,
            brick_to_seq=brick_to_seq,
            brick_valid_count=brick_valid_count,
            brick_coords=brick_coords,
            region_ids=region_ids,
            region_allow_bits=region_allow_bits,
            token_causal_qk=token_causal_qk,
            is_varlen=is_varlen,
        )
        of = _apply_py_gate(of, gd)
        spec = [
            (need_dq, qd), (need_dk, kd), (need_dv, vd),
            (need_dwq, wqd), (need_dwk, wkd), (need_dgate and has_gate, gd),
        ]
        inputs, slots = [], []
        for idx, (flag, t) in enumerate(spec):
            if flag and t is not None:
                inputs.append(t)
                slots.append(idx)
        grads = torch.autograd.grad(of, inputs, grad_outputs=grad_out.to(torch.float32), allow_unused=True)

    outs: List[Optional[torch.Tensor]] = [None] * 6
    refs = (q_nhd, k_nhd, v_nhd, wq, wk, gate_logits)
    for slot, g in zip(slots, grads):
        ref = refs[slot]
        outs[slot] = torch.zeros_like(ref, memory_format=torch.contiguous_format) if g is None else g.to(ref.dtype).contiguous()
    return outs[0], outs[1], outs[2], outs[3], outs[4], outs[5]


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::ltx_fused_bwd", mutates_args=())
def ltx_fused_bwd(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    out_nhd: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    eps: float,
    gate_logits: Optional[torch.Tensor],
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_ltx_fused_bwd(
        q_nhd, k_nhd, v_nhd, wq, wk, out_nhd, grad_out, lse,
        brick_to_seq, brick_valid_count, brick_coords,
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset), float(eps),
        gate_logits, float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k),
        bool(adaptive_heads), int(radius_t), int(radius_h), int(radius_w),
        float(sem_margin), int(max_active_bricks), bool(keep_temporal_anchors),
        int(mid_mp_slabs), int(q_win_sb),
        bool(need_dq), bool(need_dk), bool(need_dv), bool(need_dwq), bool(need_dwk), bool(need_dgate),
        int(causal_span), int(causal_prefix), int(causal_vid_end), bool(bwd_fp8),
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
    )
    return _unique_returns((res[0], res[1], res[2], res[3], res[4], res[5]), q_nhd)


@ltx_fused_bwd.register_fake
def _ltx_fused_bwd_fake(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    out_nhd: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    rope_mode: int,
    rope_seq_offset: int,
    eps: float,
    gate_logits: Optional[torch.Tensor],
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dgate: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq = torch.empty_like(q_nhd, memory_format=torch.contiguous_format) if need_dq else q_nhd.new_empty((0,))
    dk = torch.empty_like(k_nhd, memory_format=torch.contiguous_format) if need_dk else q_nhd.new_empty((0,))
    dv = torch.empty_like(v_nhd, memory_format=torch.contiguous_format) if need_dv else q_nhd.new_empty((0,))
    dwq = (
        torch.empty_like(wq, memory_format=torch.contiguous_format)
        if need_dwq
        else q_nhd.new_empty((0,), dtype=torch.float32)
    )
    dwk = (
        torch.empty_like(wk, memory_format=torch.contiguous_format)
        if need_dwk
        else q_nhd.new_empty((0,), dtype=torch.float32)
    )
    dgate = (
        torch.empty_like(gate_logits, memory_format=torch.contiguous_format)
        if (need_dgate and gate_logits is not None and gate_logits.numel() > 0)
        else q_nhd.new_empty((0,))
    )
    return dq, dk, dv, dwq, dwk, dgate


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::ltx_fused_fwd", mutates_args=())
def ltx_fused_fwd(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    rope_mode: int,
    rope_seq_offset: int,
    eps: float,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_ltx_fused_forward(
        q_nhd, k_nhd, v_nhd, wq, wk,
        brick_to_seq, brick_valid_count, brick_coords,
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset), float(eps),
        gate_logits, float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k),
        bool(adaptive_heads), int(radius_t), int(radius_h), int(radius_w),
        float(sem_margin), int(max_active_bricks), bool(keep_temporal_anchors),
        bool(return_stats), int(mid_mp_slabs), int(q_win_sb),
        bool(emit_lse), False,
        int(causal_span), int(causal_prefix), int(causal_vid_end),
        bool(qk_fp8), False,
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
        bool(pv_fp4), bool(nvfp4),
    )
    out = res[0]
    stats = res[1]
    lse = res[2] if emit_lse else q_nhd.new_empty((0,), dtype=torch.float32)
    return out, stats, lse


@ltx_fused_fwd.register_fake
def _ltx_fused_fwd_fake(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    rope_mode: int,
    rope_seq_offset: int,
    eps: float,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, h_q, d = int(q_nhd.size(0)), int(q_nhd.size(1)), int(q_nhd.size(2)), int(q_nhd.size(3))
    out = q_nhd.new_empty((b, s, h_q, d))
    has_mv = (
        (region_ids is not None and region_ids.numel() > 0)
        or (token_causal_qk is not None and token_causal_qk.numel() > 0)
        or bool(is_varlen)
    )
    nq_sb = _num_q_sb(s, brick_valid_count, dense_mode, causal_span, has_mv)
    stats = (
        q_nhd.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_nhd.new_empty((0,), dtype=torch.int32)
    )
    lse = (
        q_nhd.new_empty((b, h_q, s), dtype=torch.float32)
        if (emit_lse and s > 0)
        else q_nhd.new_empty((0,), dtype=torch.float32)
    )
    return out, stats, lse


@torch.library.custom_op(f"{CUSTOM_OP_NAMESPACE}::ltx_fused_fwd_fp8", mutates_args=())
def ltx_fused_fwd_fp8(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    rope_mode: int,
    rope_seq_offset: int,
    eps: float,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = get_ray_ops().ray_attn_ltx_fused_forward(
        q_nhd, k_nhd, v_nhd, wq, wk,
        brick_to_seq, brick_valid_count, brick_coords,
        cos_sin_q, cos_sin_k, int(rope_mode), int(rope_seq_offset), float(eps),
        gate_logits, float(sm_scale), bool(dense_mode), bool(use_multipole), bool(smooth_k),
        bool(adaptive_heads), int(radius_t), int(radius_h), int(radius_w),
        float(sem_margin), int(max_active_bricks), bool(keep_temporal_anchors),
        bool(return_stats), int(mid_mp_slabs), int(q_win_sb),
        bool(emit_lse), False,
        int(causal_span), int(causal_prefix), int(causal_vid_end),
        bool(qk_fp8), True,
        region_ids, region_allow_bits, token_causal_qk, bool(is_varlen),
        bool(pv_fp4), bool(nvfp4),
    )
    out_fp8 = res[0]
    stats = res[1]
    lse = res[2] if emit_lse else q_nhd.new_empty((0,), dtype=torch.float32)
    out_scale = res[3] if emit_lse else res[2]
    return out_fp8, out_scale, stats, lse


@ltx_fused_fwd_fp8.register_fake
def _ltx_fused_fwd_fp8_fake(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    cos_sin_q: Optional[torch.Tensor],
    cos_sin_k: Optional[torch.Tensor],
    brick_to_seq: torch.Tensor,
    brick_valid_count: torch.Tensor,
    brick_coords: torch.Tensor,
    rope_mode: int,
    rope_seq_offset: int,
    eps: float,
    sm_scale: float,
    dense_mode: bool,
    use_multipole: bool,
    smooth_k: bool,
    adaptive_heads: bool,
    radius_t: int,
    radius_h: int,
    radius_w: int,
    sem_margin: float,
    max_active_bricks: int,
    keep_temporal_anchors: bool,
    return_stats: bool,
    mid_mp_slabs: int,
    q_win_sb: int,
    emit_lse: bool,
    causal_span: int = 0,
    causal_prefix: int = 0,
    causal_vid_end: int = 0,
    qk_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_bits: Optional[torch.Tensor] = None,
    token_causal_qk: Optional[torch.Tensor] = None,
    is_varlen: bool = False,
    pv_fp4: bool = False,
    nvfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, h_q, d = int(q_nhd.size(0)), int(q_nhd.size(1)), int(q_nhd.size(2)), int(q_nhd.size(3))
    out_fp8 = q_nhd.new_empty((b, s, h_q, d), dtype=torch.float8_e4m3fn)
    out_scale = q_nhd.new_empty((b, s, h_q), dtype=torch.float32)
    has_mv = (
        (region_ids is not None and region_ids.numel() > 0)
        or (token_causal_qk is not None and token_causal_qk.numel() > 0)
        or bool(is_varlen)
    )
    nq_sb = _num_q_sb(s, brick_valid_count, dense_mode, causal_span, has_mv)
    stats = (
        q_nhd.new_empty((b * h_q, nq_sb, 4), dtype=torch.int32)
        if (return_stats and not dense_mode)
        else q_nhd.new_empty((0,), dtype=torch.int32)
    )
    lse = (
        q_nhd.new_empty((b, h_q, s), dtype=torch.float32)
        if (emit_lse and s > 0)
        else q_nhd.new_empty((0,), dtype=torch.float32)
    )
    return out_fp8, out_scale, stats, lse


def _ltx_fused_setup_context(ctx, inputs, output):
    (
        q_nhd, k_nhd, v_nhd, wq, wk, gate_logits, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        rope_mode, rope_seq_offset, eps, sm_scale,
        dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, _return_stats, mid_mp_slabs, q_win_sb, _emit_lse,
        causal_span, causal_prefix, causal_vid_end, _qk_fp8, bwd_fp8,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        _pv_fp4, _nvfp4,
    ) = inputs
    out_nhd, stats, lse = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(stats, lse)
    ctx.save_for_backward(
        q_nhd, k_nhd, v_nhd, wq, wk, out_nhd, lse, gate_logits,
        _saveable_aux(cos_sin_q), _saveable_aux(cos_sin_k),
        _saveable_aux(brick_to_seq), _saveable_aux(brick_valid_count), _saveable_aux(brick_coords),
        _saveable_aux(region_ids), _saveable_aux(region_allow_bits), _saveable_aux(token_causal_qk),
    )
    ctx.cfg = (
        int(rope_mode), int(rope_seq_offset), float(eps), float(sm_scale),
        bool(dense_mode), bool(use_multipole), bool(smooth_k), bool(adaptive_heads),
        int(radius_t), int(radius_h), int(radius_w), float(sem_margin), int(max_active_bricks),
        bool(keep_temporal_anchors), int(mid_mp_slabs), int(q_win_sb),
        int(causal_span), int(causal_prefix), int(causal_vid_end), bool(bwd_fp8), bool(is_varlen),
    )


def _ltx_fused_backward(ctx, grad_out, _grad_stats, _grad_lse):
    (
        q_nhd, k_nhd, v_nhd, wq, wk, out_nhd, lse, gate_logits, cos_sin_q, cos_sin_k,
        brick_to_seq, brick_valid_count, brick_coords,
        region_ids, region_allow_bits, token_causal_qk,
    ) = ctx.saved_tensors
    (
        rope_mode, rope_seq_offset, eps, sm_scale,
        dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, mid_mp_slabs, q_win_sb,
        causal_span, causal_prefix, causal_vid_end, bwd_fp8, is_varlen,
    ) = ctx.cfg

    need_dq = bool(ctx.needs_input_grad[0])
    need_dk = bool(ctx.needs_input_grad[1])
    need_dv = bool(ctx.needs_input_grad[2])
    need_dwq = bool(ctx.needs_input_grad[3])
    need_dwk = bool(ctx.needs_input_grad[4])
    need_dgate = bool(ctx.needs_input_grad[5]) and (gate_logits is not None)

    if grad_out is None:
        grad_out = torch.zeros_like(out_nhd)

    if int(q_nhd.size(-1)) not in (64, 128):
        dq_p, dk_p, dv_p, dwq_p, dwk_p, dgate_p = _py_ltx_fused_bwd(
            q_nhd, k_nhd, v_nhd, wq, wk, grad_out,
            cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, eps, gate_logits, sm_scale,
            need_dq, need_dk, need_dv, need_dwq, need_dwk, need_dgate,
            causal_span, causal_prefix, causal_vid_end,
            brick_to_seq, brick_valid_count, brick_coords,
            region_ids, region_allow_bits, token_causal_qk, is_varlen,
        )
        return (dq_p, dk_p, dv_p, dwq_p, dwk_p, dgate_p, *([None] * 34))

    dq, dk, dv, dwq, dwk, dgate = ltx_fused_bwd(
        q_nhd, k_nhd, v_nhd, wq, wk, out_nhd, grad_out, lse,
        brick_to_seq, brick_valid_count, brick_coords,
        cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, eps, gate_logits,
        sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
        radius_t, radius_h, radius_w, sem_margin, max_active_bricks,
        keep_temporal_anchors, mid_mp_slabs, q_win_sb,
        need_dq, need_dk, need_dv, need_dwq, need_dwk, need_dgate,
        causal_span, causal_prefix, causal_vid_end, bwd_fp8,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
    )
    return (
        _opt_grad(dq, need_dq),
        _opt_grad(dk, need_dk),
        _opt_grad(dv, need_dv),
        _opt_grad(dwq, need_dwq),
        _opt_grad(dwk, need_dwk),
        _opt_grad(dgate, need_dgate),
        *([None] * 34),
    )


ltx_fused_fwd.register_autograd(_ltx_fused_backward, setup_context=_ltx_fused_setup_context)
