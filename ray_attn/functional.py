"""
Drop-in functional PyTorch API for Ray Attention (`ray_attention`, `ray_varlen_attention`,
`ray_mmdit_joint_attention`, `ray_single_stream_attention`, `ray_ltx_fused_attention`,
`ray_out_of_core_attention`).
"""

import math
from typing import Optional, Sequence, Tuple, Union

import torch

from ._ops import get_ray_ops, release_loaded_workspace
from .core import (
    ROPE_INTERLEAVED,
    ROPE_NONE,
    ROPE_SPLIT_HALF,
    ROPE_SPLIT_PARTIAL_96,
    RayAttentionEngine,
    RayVarlenTopology,
    _normalize_region_ids,
    _resolve_causal_args,
    pack_regional_allow_bits,
)

_DEFAULT_ENGINE: Optional[RayAttentionEngine] = None


def get_default_engine() -> RayAttentionEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = RayAttentionEngine()
    return _DEFAULT_ENGINE


def release_workspace() -> None:
    """Frees static CUDA workspace buffers and cached LUTs/RoPE tables."""
    if _DEFAULT_ENGINE is not None:
        _DEFAULT_ENGINE.release_workspace()
    else:
        release_loaded_workspace()


def _infer_grid_size(
    seq_len: int,
    grid_size: Optional[Tuple[int, int, int]],
    grid_hw: Optional[Tuple[int, int]],
    num_sink_tokens: int,
) -> Tuple[int, int, int]:
    if grid_size is not None:
        return int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
    if grid_hw is not None:
        return 1, int(grid_hw[0]), int(grid_hw[1])
    visual_tokens = max(1, int(seq_len) - abs(int(num_sink_tokens)))
    side = int(math.isqrt(visual_tokens))
    if side * side == visual_tokens:
        return 1, side, side
    raise ValueError(
        f"Cannot auto-infer square 2D grid from visual_tokens={visual_tokens} (seq_len={seq_len}, "
        f"num_sink_tokens={num_sink_tokens}). Pass `grid_size=(T, H, W)` or `grid_hw=(H, W)` explicitly."
    )


def dequantize_fp8_output(
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize a fused post-attention `FP8 E4M3` output (`[B, S, H, D]` or `[B, H, S, D]`)
    and per-(token, head) `FP32` scale (`[B, S, H]` or `[B, H, S]`) back to `dtype`.
    """
    return (out_fp8.to(torch.float32) * out_scale.unsqueeze(-1)).to(dtype)


def ray_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: Union[Sequence[int], torch.Tensor],
    grid_sizes: Optional[Sequence[Optional[Union[Tuple[int, int], Tuple[int, int, int]]]]] = None,
    num_sink_tokens: Union[int, Sequence[int]] = 0,
    varlen_topo: Optional[RayVarlenTopology] = None,
    tensor_layout: str = "NHD",
    sm_scale: Optional[float] = None,
    dense_mode: bool = False,
    step_sigma: Optional[float] = None,
    radius_t: Optional[int] = None,
    radius_h: Optional[int] = None,
    radius_w: Optional[int] = None,
    sem_margin: Optional[float] = None,
    max_active_bricks: Optional[int] = None,
    use_multipole: bool = True,
    smooth_k: bool = True,
    keep_temporal_anchors: Optional[bool] = None,
    adaptive_heads: bool = True,
    mid_mp_slabs: Optional[int] = None,
    cos_sin_q: Optional[torch.Tensor] = None,
    cos_sin_k: Optional[torch.Tensor] = None,
    rope_mode: int = ROPE_NONE,
    rope_seq_offset: int = 0,
    gate_logits: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    causal_t: Union[bool, Sequence[bool]] = False,
    causal_block_frames: Union[int, Sequence[int]] = 0,
    qk_fp8: bool = False,
    return_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_mask: Optional[torch.Tensor] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
):
    """
    Packed variable-length multi-resolution 2D/3D attention (`cu_seqlens`) with zero padding waste.

    Accepts either 3D `[S_total, H, D]` (FlashAttention varlen layout) or 4D `[B, S_total, H, D]`
    (`tensor_layout="NHD"`) / `[B, H, S_total, D]` (`tensor_layout="HND"`), returning the same rank
    and layout as `q`.
    """
    squeeze_b = (q.ndim == 3)
    if squeeze_b:
        if k.ndim != 3 or v.ndim != 3:
            raise ValueError("When q is 3D [S_total, H, D], k and v must also be 3D.")
        q_nhd = q.unsqueeze(0)
        k_nhd = k.unsqueeze(0)
        v_nhd = v.unsqueeze(0)
        layout = "NHD"
    else:
        layout = tensor_layout.strip().upper()
        if layout == "HND":
            q_nhd = q.transpose(1, 2).contiguous()
            k_nhd = k.transpose(1, 2).contiguous()
            v_nhd = v.transpose(1, 2).contiguous()
        elif layout == "NHD":
            q_nhd, k_nhd, v_nhd = q, k, v
        else:
            raise ValueError(f"Unsupported tensor_layout='{tensor_layout}'. Expected 'NHD' or 'HND'.")

    csq = cos_sin_q.unsqueeze(0) if (cos_sin_q is not None and cos_sin_q.ndim == 3) else cos_sin_q
    csk = cos_sin_k.unsqueeze(0) if (cos_sin_k is not None and cos_sin_k.ndim == 3) else cos_sin_k
    gl = gate_logits.unsqueeze(0) if (squeeze_b and gate_logits is not None and gate_logits.ndim in (2, 3)) else gate_logits

    res = get_default_engine().forward_varlen(
        q_nhd,
        k_nhd,
        v_nhd,
        cu_seqlens=cu_seqlens,
        grid_sizes=grid_sizes,
        num_sink_tokens=num_sink_tokens,
        varlen_topo=varlen_topo,
        sm_scale=sm_scale,
        dense_mode=dense_mode,
        step_sigma=step_sigma,
        radius_t=radius_t,
        radius_h=radius_h,
        radius_w=radius_w,
        sem_margin=sem_margin,
        max_active_bricks=max_active_bricks,
        use_multipole=use_multipole,
        smooth_k=smooth_k,
        keep_temporal_anchors=keep_temporal_anchors,
        adaptive_heads=adaptive_heads,
        mid_mp_slabs=mid_mp_slabs,
        cos_sin_q=csq,
        cos_sin_k=csk,
        rope_mode=rope_mode,
        rope_seq_offset=rope_seq_offset,
        gate_logits=gl,
        return_lse=return_lse,
        causal_t=causal_t,
        causal_block_frames=causal_block_frames,
        qk_fp8=qk_fp8,
        return_fp8=return_fp8,
        bwd_fp8=bwd_fp8,
        region_ids=region_ids,
        region_allow_mask=region_allow_mask,
        pv_fp4=pv_fp4,
        nvfp4=nvfp4,
    )
    if return_fp8:
        out_fp8, out_scale = res[0], res[1]
        if squeeze_b:
            out_fp8 = out_fp8.squeeze(0)
            out_scale = out_scale.squeeze(0)
        elif layout == "HND":
            out_fp8 = out_fp8.transpose(1, 2)
            out_scale = out_scale.transpose(1, 2)
        if return_lse:
            lse_out = res[3].squeeze(0) if squeeze_b else res[3]
            return out_fp8, out_scale, lse_out
        return out_fp8, out_scale

    out_nhd = res[0]
    if squeeze_b:
        out_ret = out_nhd.squeeze(0)
    elif layout == "HND":
        out_ret = out_nhd.transpose(1, 2)
    else:
        out_ret = out_nhd
    if return_lse:
        lse_out = res[2].squeeze(0) if squeeze_b else res[2]
        return out_ret, lse_out
    return out_ret


def ray_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grid_size: Optional[Tuple[int, int, int]] = None,
    grid_hw: Optional[Tuple[int, int]] = None,
    num_sink_tokens: Union[int, Sequence[int]] = 0,
    tensor_layout: str = "NHD",
    sm_scale: Optional[float] = None,
    dense_mode: bool = False,
    step_sigma: Optional[float] = None,
    radius_t: Optional[int] = None,
    radius_h: Optional[int] = None,
    radius_w: Optional[int] = None,
    sem_margin: Optional[float] = None,
    max_active_bricks: Optional[int] = None,
    use_multipole: bool = True,
    smooth_k: bool = True,
    keep_temporal_anchors: Optional[bool] = None,
    adaptive_heads: bool = True,
    mid_mp_slabs: Optional[int] = None,
    cos_sin_q: Optional[torch.Tensor] = None,
    cos_sin_k: Optional[torch.Tensor] = None,
    rope_mode: int = ROPE_NONE,
    rope_seq_offset: int = 0,
    gate_logits: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    causal_t: Union[bool, Sequence[bool]] = False,
    causal_block_frames: Union[int, Sequence[int]] = 0,
    qk_fp8: bool = False,
    return_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_mask: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[Union[Sequence[int], torch.Tensor]] = None,
    grid_sizes: Optional[Sequence[Optional[Union[Tuple[int, int], Tuple[int, int, int]]]]] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
):
    """
    Drop-in 2D/3D Spatiotemporal Brick-MMA + Barnes-Hut Multipole attention (`D in {64, 96, 128, 256}`).

    Supports both `tensor_layout="NHD"` (`[B, S, H, D]`, zero-copy native) and
    `tensor_layout="HND"` (`[B, H, S, D]`, matching `F.scaled_dot_product_attention` / `sageattn`),
    packed variable-length multi-resolution sequences (`cu_seqlens` + `grid_sizes`),
    regional prompt masking (`region_ids` + `region_allow_mask`),
    native 3D causal (`causal_t=True`) & block-causal (`causal_block_frames=B_f`) masking,
    native `WHT + FP8` `Q @ K^T` (`qk_fp8=True`), Blackwell `SM120a` block-scaled `NVFP4`
    (`pv_fp4=True` / `nvfp4=True`), `FP8` backward (`bwd_fp8=True`), and fused
    post-attention `FP8 E4M3` activation quantization (`return_fp8=True`).
    """
    if cu_seqlens is not None:
        return ray_varlen_attention(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            grid_sizes=grid_sizes,
            num_sink_tokens=num_sink_tokens,
            tensor_layout=tensor_layout,
            sm_scale=sm_scale,
            dense_mode=dense_mode,
            step_sigma=step_sigma,
            radius_t=radius_t,
            radius_h=radius_h,
            radius_w=radius_w,
            sem_margin=sem_margin,
            max_active_bricks=max_active_bricks,
            use_multipole=use_multipole,
            smooth_k=smooth_k,
            keep_temporal_anchors=keep_temporal_anchors,
            adaptive_heads=adaptive_heads,
            mid_mp_slabs=mid_mp_slabs,
            cos_sin_q=cos_sin_q,
            cos_sin_k=cos_sin_k,
            rope_mode=rope_mode,
            rope_seq_offset=rope_seq_offset,
            gate_logits=gate_logits,
            return_lse=return_lse,
            causal_t=causal_t,
            causal_block_frames=causal_block_frames,
            qk_fp8=qk_fp8,
            return_fp8=return_fp8,
            bwd_fp8=bwd_fp8,
            region_ids=region_ids,
            region_allow_mask=region_allow_mask,
            pv_fp4=pv_fp4,
            nvfp4=nvfp4,
        )

    layout = tensor_layout.strip().upper()
    if layout == "HND":
        q_nhd = q.transpose(1, 2).contiguous()
        k_nhd = k.transpose(1, 2).contiguous()
        v_nhd = v.transpose(1, 2).contiguous()
    elif layout == "NHD":
        q_nhd, k_nhd, v_nhd = q, k, v
    else:
        raise ValueError(f"Unsupported tensor_layout='{tensor_layout}'. Expected 'NHD' or 'HND'.")

    eff_sink = int(num_sink_tokens)
    eff_grid = _infer_grid_size(int(q_nhd.size(1)), grid_size, grid_hw, eff_sink)
    res = get_default_engine().forward_nhd(
        q_nhd,
        k_nhd,
        v_nhd,
        grid_size=eff_grid,
        num_sink_tokens=eff_sink,
        sm_scale=sm_scale,
        dense_mode=dense_mode,
        step_sigma=step_sigma,
        radius_t=radius_t,
        radius_h=radius_h,
        radius_w=radius_w,
        sem_margin=sem_margin,
        max_active_bricks=max_active_bricks,
        use_multipole=use_multipole,
        smooth_k=smooth_k,
        keep_temporal_anchors=keep_temporal_anchors,
        adaptive_heads=adaptive_heads,
        mid_mp_slabs=mid_mp_slabs,
        cos_sin_q=cos_sin_q,
        cos_sin_k=cos_sin_k,
        rope_mode=rope_mode,
        rope_seq_offset=rope_seq_offset,
        gate_logits=gate_logits,
        return_lse=return_lse,
        causal_t=bool(causal_t),
        causal_block_frames=int(causal_block_frames),
        qk_fp8=qk_fp8,
        return_fp8=return_fp8,
        bwd_fp8=bwd_fp8,
        region_ids=region_ids,
        region_allow_mask=region_allow_mask,
        pv_fp4=pv_fp4,
        nvfp4=nvfp4,
    )
    if return_fp8:
        out_fp8, out_scale = res[0], res[1]
        if layout == "HND":
            out_fp8 = out_fp8.transpose(1, 2)
            out_scale = out_scale.transpose(1, 2)
        if return_lse:
            return out_fp8, out_scale, res[3]
        return out_fp8, out_scale

    out_nhd = res[0]
    out_ret = out_nhd.transpose(1, 2) if layout == "HND" else out_nhd
    if return_lse:
        return out_ret, res[2]
    return out_ret


def ray_mmdit_joint_attention(
    q_img: torch.Tensor,
    k_img: torch.Tensor,
    v_img: torch.Tensor,
    q_txt: torch.Tensor,
    k_txt: torch.Tensor,
    v_txt: torch.Tensor,
    grid_hw: Optional[Tuple[int, int]] = None,
    head_dim: int = 64,
    wq_img: Optional[torch.Tensor] = None,
    wk_img: Optional[torch.Tensor] = None,
    wq_txt: Optional[torch.Tensor] = None,
    wk_txt: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    need_txt_out: bool = True,
    cos_sin_q: Optional[torch.Tensor] = None,
    cos_sin_k: Optional[torch.Tensor] = None,
    rope_mode: int = ROPE_NONE,
    dense_mode: bool = False,
    step_sigma: Optional[float] = None,
    return_lse: bool = False,
    qk_fp8: bool = False,
    return_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    img_region_ids: Optional[torch.Tensor] = None,
    txt_region_ids: Optional[torch.Tensor] = None,
    region_allow_mask: Optional[torch.Tensor] = None,
    grid_size: Optional[Tuple[int, int, int]] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
    **kwargs,
):
    """Fused Dual-Stream MMDiT `[Img, Txt]` QKNorm + RoPE + 2D/3D Brick-MMA + Zero-Copy Dual Scatter."""
    res = get_default_engine().forward_mmdit_joint(
        q_img,
        k_img,
        v_img,
        q_txt,
        k_txt,
        v_txt,
        grid_hw=grid_hw,
        grid_size=grid_size,
        head_dim=head_dim,
        wq_img=wq_img,
        wk_img=wk_img,
        wq_txt=wq_txt,
        wk_txt=wk_txt,
        eps=eps,
        need_txt_out=need_txt_out,
        cos_sin_q=cos_sin_q,
        cos_sin_k=cos_sin_k,
        rope_mode=rope_mode,
        dense_mode=dense_mode,
        step_sigma=step_sigma,
        return_lse=return_lse,
        qk_fp8=qk_fp8,
        return_fp8=return_fp8,
        bwd_fp8=bwd_fp8,
        region_ids=region_ids,
        img_region_ids=img_region_ids,
        txt_region_ids=txt_region_ids,
        region_allow_mask=region_allow_mask,
        pv_fp4=pv_fp4,
        nvfp4=nvfp4,
        **kwargs,
    )
    if return_fp8:
        if return_lse:
            return res[0], res[1], res[2], res[3], res[5]
        return res[0], res[1], res[2], res[3]
    if return_lse:
        return res[0], res[1], res[3]
    return res[0], res[1]


def ray_single_stream_attention(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    grid_hw: Optional[Tuple[int, int]] = None,
    prefix_tokens: int = 0,
    suffix_tokens: int = 0,
    head_dim: int = 128,
    wq: Optional[torch.Tensor] = None,
    wk: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    cos_sin_q: Optional[torch.Tensor] = None,
    cos_sin_k: Optional[torch.Tensor] = None,
    rope_mode: int = ROPE_INTERLEAVED,
    gate_logits: Optional[torch.Tensor] = None,
    dense_mode: bool = False,
    return_lse: bool = False,
    qk_fp8: bool = False,
    return_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_mask: Optional[torch.Tensor] = None,
    grid_size: Optional[Tuple[int, int, int]] = None,
    num_sink_tokens: Optional[int] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
    **kwargs,
):
    """Fused Single-Stream DiT In-Place FP32 QKNorm + RoPE + GQA 2D/3D Brick-MMA + Epilogue Sigmoid Gate."""
    res = get_default_engine().forward_single_stream_fused(
        q_in,
        k_in,
        v_in,
        grid_hw=grid_hw,
        grid_size=grid_size,
        num_sink_tokens=num_sink_tokens,
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
        head_dim=head_dim,
        wq=wq,
        wk=wk,
        eps=eps,
        cos_sin_q=cos_sin_q,
        cos_sin_k=cos_sin_k,
        rope_mode=rope_mode,
        gate_logits=gate_logits,
        dense_mode=dense_mode,
        return_lse=return_lse,
        qk_fp8=qk_fp8,
        return_fp8=return_fp8,
        bwd_fp8=bwd_fp8,
        region_ids=region_ids,
        region_allow_mask=region_allow_mask,
        pv_fp4=pv_fp4,
        nvfp4=nvfp4,
        **kwargs,
    )
    if return_fp8:
        if return_lse:
            return res[0], res[1], res[3]
        return res[0], res[1]
    if return_lse:
        return res[0], res[2]
    return res[0]


def ray_ltx_fused_attention(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    grid_size: Optional[Tuple[int, int, int]] = None,
    grid_hw: Optional[Tuple[int, int]] = None,
    num_sink_tokens: int = 0,
    cos_sin_q: Optional[torch.Tensor] = None,
    cos_sin_k: Optional[torch.Tensor] = None,
    rope_mode: int = ROPE_SPLIT_HALF,
    rope_seq_offset: int = 0,
    eps: float = 1e-5,
    gate_logits: Optional[torch.Tensor] = None,
    dense_mode: bool = False,
    return_lse: bool = False,
    qk_fp8: bool = False,
    return_fp8: bool = False,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_mask: Optional[torch.Tensor] = None,
    pv_fp4: bool = False,
    nvfp4: bool = False,
    **kwargs,
):
    """Fused LTX Full-Row `[H*D]` QKNorm + 3D RoPE + 2-Tier Multipole Brick-MMA + Epilogue HeadGate."""
    eff_grid = _infer_grid_size(int(q_nhd.size(1)), grid_size, grid_hw, num_sink_tokens)
    res = get_default_engine().forward_ltx_fused(
        q_nhd,
        k_nhd,
        v_nhd,
        wq,
        wk,
        grid_size=eff_grid,
        num_sink_tokens=num_sink_tokens,
        cos_sin_q=cos_sin_q,
        cos_sin_k=cos_sin_k,
        rope_mode=rope_mode,
        rope_seq_offset=rope_seq_offset,
        eps=eps,
        gate_logits=gate_logits,
        dense_mode=dense_mode,
        return_lse=return_lse,
        qk_fp8=qk_fp8,
        return_fp8=return_fp8,
        bwd_fp8=bwd_fp8,
        region_ids=region_ids,
        region_allow_mask=region_allow_mask,
        pv_fp4=pv_fp4,
        nvfp4=nvfp4,
        **kwargs,
    )
    if return_fp8:
        if return_lse:
            return res[0], res[1], res[3]
        return res[0], res[1]
    if return_lse:
        return res[0], res[2]
    return res[0]


def ray_out_of_core_attention(
    q_src: torch.Tensor,
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    grid_size: Tuple[int, int, int],
    num_sink_tokens: int = 0,
    query_slabs: int = 8,
    halo_pad_slabs: int = 2,
    pv_fp4: bool = False,
    nvfp4: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Out-of-core `100K – 300K+` token streaming attention from pinned CPU RAM (or GPU slabs)."""
    return get_default_engine().forward_out_of_core_streaming(
        q_src,
        k_src,
        v_src,
        grid_size=grid_size,
        num_sink_tokens=num_sink_tokens,
        query_slabs=query_slabs,
        halo_pad_slabs=halo_pad_slabs,
        pv_fp4=pv_fp4,
        nvfp4=nvfp4,
        **kwargs,
    )


def ray_bwd_prepass(
    do_pri: torch.Tensor,
    o_pri: torch.Tensor,
    gate_logits: Optional[torch.Tensor] = None,
    need_dgate: bool = True,
    do_aux: Optional[torch.Tensor] = None,
    o_aux: Optional[torch.Tensor] = None,
    s_aux_total: int = 0,
    head_dim: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Fused Backward Pre-Pass (`Delta_i`, `dO_raw`, `dGate`).

    Returns `(delta_bhs, do_raw_nhd, dgate)`:
      - `delta_bhs`: `[B, H_q, S]` in `torch.float32` (`sum_d dO_{raw, d} * O_{raw, d}`)
      - `do_raw_nhd`: contiguous `[B, S_tot, H_q, D]` un-gated upstream gradient (zero-copy alias when ungated & contiguous)
      - `dgate`: exact gradient matching `gate_logits.shape` & `gate_logits.dtype` (or `None` when ungated / `need_dgate=False`)
    """
    delta_bhs, do_raw_nhd, dgate = get_ray_ops().ray_attn_bwd_prepass(
        do_pri,
        o_pri,
        gate_logits,
        bool(need_dgate),
        do_aux,
        o_aux,
        int(s_aux_total),
        int(head_dim),
    )
    return delta_bhs, do_raw_nhd, (dgate if (gate_logits is not None and need_dgate and dgate.numel() > 0) else None)


def ray_bwd_dq(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    do_raw_nhd: torch.Tensor,
    lse_bhs: torch.Tensor,
    delta_bhs: torch.Tensor,
    grid_size: Optional[Tuple[int, int, int]] = None,
    grid_hw: Optional[Tuple[int, int]] = None,
    num_sink_tokens: Union[int, Sequence[int]] = 0,
    sm_scale: Optional[float] = None,
    dense_mode: bool = False,
    use_multipole: bool = True,
    smooth_k: bool = True,
    adaptive_heads: bool = True,
    radius_t: int = 1,
    radius_h: int = 1,
    radius_w: int = 1,
    sem_margin: float = 1.4,
    max_active_bricks: int = 0,
    keep_temporal_anchors: bool = True,
    cos_sin_q: Optional[torch.Tensor] = None,
    cos_sin_k: Optional[torch.Tensor] = None,
    rope_mode: int = ROPE_NONE,
    rope_seq_offset: int = 0,
    mid_mp_slabs: int = 4,
    q_win_sb: int = 128,
    out_seq_len_req: int = 0,
    aux_seq_len_req: int = 0,
    need_mp_grads: bool = True,
    causal_t: Union[bool, Sequence[bool]] = False,
    causal_block_frames: Union[int, Sequence[int]] = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_mask: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[Union[Sequence[int], torch.Tensor]] = None,
    grid_sizes: Optional[Sequence[Optional[Union[Tuple[int, int], Tuple[int, int, int]]]]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Query-Parallel Tensor-Core Backward `dQ` + Multipole Centroid Gradients (`dMu_K`, `dV_bar`).

    Returns `(dq_pri, dq_aux_or_none, dk_mp_or_none, dv_mp_or_none)`.
    """
    batch_size = int(q_nhd.size(0))
    seq_len = int(q_nhd.size(1))
    eng = get_default_engine()
    if cu_seqlens is not None:
        vtopo = eng.get_varlen_topology(
            q_nhd, cu_seqlens=cu_seqlens, grid_sizes=grid_sizes,
            num_sink_tokens=num_sink_tokens, causal_t=causal_t, causal_block_frames=causal_block_frames,
        )
        b2s, bvalid, bcoords = vtopo.brick_to_seq, vtopo.brick_valid_count, vtopo.brick_coords
        tok_cblk = vtopo.token_causal_qk
        c_span, c_pref, c_vend = 0, 0, 0
        is_vl = True
    else:
        eff_sink = int(num_sink_tokens)
        eff_grid = _infer_grid_size(seq_len, grid_size, grid_hw, eff_sink)
        topo = eng.get_topology(q_nhd, seq_len, eff_grid, num_sink_tokens=eff_sink)
        b2s, bvalid, bcoords = topo.brick_to_seq, topo.brick_valid_count, topo.brick_coords
        tok_cblk = None
        c_span, c_pref, c_vend = _resolve_causal_args(topo, causal_t=bool(causal_t), causal_block_frames=int(causal_block_frames))
        is_vl = False

    reg_u8 = _normalize_region_ids(region_ids, batch_size, seq_len, q_nhd.device)
    allow_bits = pack_regional_allow_bits(region_allow_mask, q_nhd.device, batch_size=batch_size) if reg_u8 is not None else None
    scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(q_nhd.size(-1))))

    dq_pri, dq_aux, dk_mp, dv_mp = get_ray_ops().ray_attn_bwd_dq(
        q_nhd,
        k_nhd,
        v_nhd,
        do_raw_nhd,
        lse_bhs,
        delta_bhs,
        b2s,
        bvalid,
        bcoords,
        scale_val,
        bool(dense_mode),
        bool(use_multipole),
        bool(smooth_k),
        bool(adaptive_heads),
        int(radius_t),
        int(radius_h),
        int(radius_w),
        float(sem_margin),
        int(max_active_bricks),
        bool(keep_temporal_anchors),
        cos_sin_q,
        cos_sin_k,
        int(rope_mode),
        int(rope_seq_offset),
        int(mid_mp_slabs),
        int(q_win_sb),
        int(out_seq_len_req),
        int(aux_seq_len_req),
        bool(need_mp_grads),
        int(c_span),
        int(c_pref),
        int(c_vend),
        bool(bwd_fp8),
        reg_u8,
        allow_bits,
        tok_cblk,
        is_vl,
    )
    return (
        dq_pri,
        (dq_aux if dq_aux.numel() > 0 else None),
        (dk_mp if dk_mp.numel() > 0 else None),
        (dv_mp if dv_mp.numel() > 0 else None),
    )


def ray_bwd_dkv(
    q_nhd: torch.Tensor,
    k_nhd: torch.Tensor,
    v_nhd: torch.Tensor,
    do_raw_nhd: torch.Tensor,
    lse_bhs: torch.Tensor,
    delta_bhs: torch.Tensor,
    dk_mp: Optional[torch.Tensor] = None,
    dv_mp: Optional[torch.Tensor] = None,
    grid_size: Optional[Tuple[int, int, int]] = None,
    grid_hw: Optional[Tuple[int, int]] = None,
    num_sink_tokens: Union[int, Sequence[int]] = 0,
    sm_scale: Optional[float] = None,
    dense_mode: bool = False,
    use_multipole: bool = True,
    smooth_k: bool = True,
    adaptive_heads: bool = True,
    radius_t: int = 1,
    radius_h: int = 1,
    radius_w: int = 1,
    sem_margin: float = 1.4,
    max_active_bricks: int = 0,
    keep_temporal_anchors: bool = True,
    cos_sin_q: Optional[torch.Tensor] = None,
    cos_sin_k: Optional[torch.Tensor] = None,
    rope_mode: int = ROPE_NONE,
    rope_seq_offset: int = 0,
    mid_mp_slabs: int = 4,
    kv_pri_seq_len_req: int = 0,
    kv_aux_seq_len_req: int = 0,
    reuse_bwd_ws: bool = False,
    causal_t: Union[bool, Sequence[bool]] = False,
    causal_block_frames: Union[int, Sequence[int]] = 0,
    bwd_fp8: bool = False,
    region_ids: Optional[torch.Tensor] = None,
    region_allow_mask: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[Union[Sequence[int], torch.Tensor]] = None,
    grid_sizes: Optional[Sequence[Optional[Union[Tuple[int, int], Tuple[int, int, int]]]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Transposed-CSR Key-Parallel Tensor-Core Backward `dK, dV` + Multipole Pullback + Native GQA Reduction.

    Returns `(dk_pri, dv_pri, dk_aux_or_none, dv_aux_or_none)`.
    """
    batch_size = int(q_nhd.size(0))
    seq_len = int(q_nhd.size(1))
    eng = get_default_engine()
    if cu_seqlens is not None:
        vtopo = eng.get_varlen_topology(
            q_nhd, cu_seqlens=cu_seqlens, grid_sizes=grid_sizes,
            num_sink_tokens=num_sink_tokens, causal_t=causal_t, causal_block_frames=causal_block_frames,
        )
        b2s, bvalid, bcoords = vtopo.brick_to_seq, vtopo.brick_valid_count, vtopo.brick_coords
        tok_cblk = vtopo.token_causal_qk
        c_span, c_pref, c_vend = 0, 0, 0
        is_vl = True
    else:
        eff_sink = int(num_sink_tokens)
        eff_grid = _infer_grid_size(seq_len, grid_size, grid_hw, eff_sink)
        topo = eng.get_topology(q_nhd, seq_len, eff_grid, num_sink_tokens=eff_sink)
        b2s, bvalid, bcoords = topo.brick_to_seq, topo.brick_valid_count, topo.brick_coords
        tok_cblk = None
        c_span, c_pref, c_vend = _resolve_causal_args(topo, causal_t=bool(causal_t), causal_block_frames=int(causal_block_frames))
        is_vl = False

    reg_u8 = _normalize_region_ids(region_ids, batch_size, seq_len, q_nhd.device)
    allow_bits = pack_regional_allow_bits(region_allow_mask, q_nhd.device, batch_size=batch_size) if reg_u8 is not None else None
    scale_val = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(q_nhd.size(-1))))

    dk_pri, dv_pri, dk_aux, dv_aux = get_ray_ops().ray_attn_bwd_dkv(
        q_nhd,
        k_nhd,
        v_nhd,
        do_raw_nhd,
        lse_bhs,
        delta_bhs,
        b2s,
        bvalid,
        bcoords,
        dk_mp,
        dv_mp,
        scale_val,
        bool(dense_mode),
        bool(use_multipole),
        bool(smooth_k),
        bool(adaptive_heads),
        int(radius_t),
        int(radius_h),
        int(radius_w),
        float(sem_margin),
        int(max_active_bricks),
        bool(keep_temporal_anchors),
        cos_sin_q,
        cos_sin_k,
        int(rope_mode),
        int(rope_seq_offset),
        int(mid_mp_slabs),
        int(kv_pri_seq_len_req),
        int(kv_aux_seq_len_req),
        bool(reuse_bwd_ws),
        int(c_span),
        int(c_pref),
        int(c_vend),
        bool(bwd_fp8),
        reg_u8,
        allow_bits,
        tok_cblk,
        is_vl,
    )
    return (
        dk_pri,
        dv_pri,
        (dk_aux if dk_aux.numel() > 0 else None),
        (dv_aux if dv_aux.numel() > 0 else None),
    )
