"""
Custom Sparse + 2-Tier Multipole `torch.autograd.Function` bridges for Ray Attention.

Wires `O(S)` canonical `FP32 LSE`, fused `(Delta_i, dO_raw, dGate)`, query-parallel Tensor-Core `dQ` +
Tier-1/Tier-2 multipole `(dMu_K, dV_bar)`, deterministic transposed-CSR key-parallel Tensor-Core `dK, dV` +
native `GQA` + multipole pullback, and zero-duplicate-VRAM forward `RMSNorm + RoPE` replay + fused backward.
"""

from typing import Optional

import torch

from ._ops import get_ray_ops


def _opt_grad_or_none(tensor: torch.Tensor, want: bool) -> Optional[torch.Tensor]:
    if not want or tensor is None or tensor.numel() == 0:
        return None
    return tensor


class _RayAttnNHDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        causal_span: int = 0,
        causal_prefix: int = 0,
        causal_vid_end: int = 0,
    ):
        ops = get_ray_ops()
        res = ops.ray_attn_nhd_forward(
            q_nhd,
            k_nhd,
            v_nhd,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            float(sm_scale),
            bool(dense_mode),
            bool(use_multipole),
            bool(smooth_k),
            int(radius_t),
            int(radius_h),
            int(radius_w),
            float(sem_margin),
            int(max_active_bricks),
            bool(keep_temporal_anchors),
            bool(return_stats),
            bool(adaptive_heads),
            cos_sin_q,
            cos_sin_k,
            int(rope_mode),
            int(rope_seq_offset),
            gate_logits,
            int(mid_mp_slabs),
            int(q_win_sb),
            True,  # return_lse=True (per-layer owned tensor for multi-layer safety!)
            int(causal_span),
            int(causal_prefix),
            int(causal_vid_end),
        )
        out_nhd, stats, lse = res[0], res[1], res[2]
        ctx.save_for_backward(q_nhd, k_nhd, v_nhd, out_nhd, lse, gate_logits, cos_sin_q, cos_sin_k)
        ctx.topo = (brick_to_seq, brick_valid_count, brick_coords)
        ctx.cfg = (
            float(sm_scale),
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
            int(rope_mode),
            int(rope_seq_offset),
            int(mid_mp_slabs),
            int(q_win_sb),
            int(causal_span),
            int(causal_prefix),
            int(causal_vid_end),
        )
        ctx.mark_non_differentiable(stats, lse)
        return out_nhd, stats, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_stats: Optional[torch.Tensor], _grad_lse: Optional[torch.Tensor]):
        q_nhd, k_nhd, v_nhd, out_nhd, lse, gate_logits, cos_sin_q, cos_sin_k = ctx.saved_tensors
        brick_to_seq, brick_valid_count, brick_coords = ctx.topo
        (
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            rope_mode,
            rope_seq_offset,
            mid_mp_slabs,
            q_win_sb,
            causal_span,
            causal_prefix,
            causal_vid_end,
        ) = ctx.cfg

        need_dq = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        need_dgate = bool(ctx.needs_input_grad[3]) and (gate_logits is not None)

        if grad_out is None:
            grad_out = torch.zeros_like(out_nhd)

        dq, dk, dv, dgate = get_ray_ops().ray_attn_nhd_bwd(
            q_nhd,
            k_nhd,
            v_nhd,
            out_nhd,
            grad_out,
            lse,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            cos_sin_q,
            cos_sin_k,
            rope_mode,
            rope_seq_offset,
            gate_logits,
            mid_mp_slabs,
            q_win_sb,
            need_dq,
            need_dk,
            need_dv,
            need_dgate,
            causal_span,
            causal_prefix,
            causal_vid_end,
        )

        return (
            _opt_grad_or_none(dq, need_dq),
            _opt_grad_or_none(dk, need_dk),
            _opt_grad_or_none(dv, need_dv),
            _opt_grad_or_none(dgate, need_dgate),
            *([None] * 24),
        )


class _RayAttnSingleStreamFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        causal_span: int = 0,
        causal_prefix: int = 0,
        causal_vid_end: int = 0,
    ):
        ops = get_ray_ops()
        res = ops.ray_attn_single_stream_fused_forward(
            q_in,
            k_in,
            v_in,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            int(head_dim),
            wq,
            wk,
            float(eps),
            cos_sin_q,
            cos_sin_k,
            int(rope_mode),
            int(rope_seq_offset),
            gate_logits,
            float(sm_scale),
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
            bool(return_stats),
            int(mid_mp_slabs),
            int(q_win_sb),
            True,  # return_lse=True
            False,
            int(causal_span),
            int(causal_prefix),
            int(causal_vid_end),
        )
        out_nhd, stats, lse = res[0], res[1], res[2]
        ctx.save_for_backward(q_in, k_in, v_in, out_nhd, lse, wq, wk, gate_logits, cos_sin_q, cos_sin_k)
        ctx.topo = (brick_to_seq, brick_valid_count, brick_coords)
        ctx.cfg = (
            int(head_dim),
            float(eps),
            int(rope_mode),
            int(rope_seq_offset),
            float(sm_scale),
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
            int(mid_mp_slabs),
            int(q_win_sb),
            int(causal_span),
            int(causal_prefix),
            int(causal_vid_end),
        )
        ctx.mark_non_differentiable(stats, lse)
        return out_nhd, stats, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_stats: Optional[torch.Tensor], _grad_lse: Optional[torch.Tensor]):
        q_in, k_in, v_in, out_nhd, lse, wq, wk, gate_logits, cos_sin_q, cos_sin_k = ctx.saved_tensors
        brick_to_seq, brick_valid_count, brick_coords = ctx.topo
        (
            head_dim,
            eps,
            rope_mode,
            rope_seq_offset,
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            mid_mp_slabs,
            q_win_sb,
            causal_span,
            causal_prefix,
            causal_vid_end,
        ) = ctx.cfg

        need_dq = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        need_dwq = bool(ctx.needs_input_grad[3]) and (wq is not None)
        need_dwk = bool(ctx.needs_input_grad[4]) and (wk is not None)
        need_dgate = bool(ctx.needs_input_grad[5]) and (gate_logits is not None)

        if grad_out is None:
            grad_out = torch.zeros_like(out_nhd)

        dq, dk, dv, dwq, dwk, dgate = get_ray_ops().ray_attn_single_stream_fused_bwd(
            q_in,
            k_in,
            v_in,
            out_nhd,
            grad_out,
            lse,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            head_dim,
            wq,
            wk,
            eps,
            cos_sin_q,
            cos_sin_k,
            rope_mode,
            rope_seq_offset,
            gate_logits,
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            mid_mp_slabs,
            q_win_sb,
            need_dq,
            need_dk,
            need_dv,
            need_dwq,
            need_dwk,
            need_dgate,
            causal_span,
            causal_prefix,
            causal_vid_end,
        )

        return (
            _opt_grad_or_none(dq, need_dq),
            _opt_grad_or_none(dk, need_dk),
            _opt_grad_or_none(dv, need_dv),
            _opt_grad_or_none(dwq, need_dwq),
            _opt_grad_or_none(dwk, need_dwk),
            _opt_grad_or_none(dgate, need_dgate),
            *([None] * 26),
        )


class _RayAttnMMDiTJointFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
    ):
        ops = get_ray_ops()
        res = ops.ray_attn_mmdit_joint_forward(
            q_img,
            k_img,
            v_img,
            q_txt,
            k_txt,
            v_txt,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            int(head_dim),
            wq_img,
            wk_img,
            wq_txt,
            wk_txt,
            float(eps),
            bool(need_txt_out),
            cos_sin_q,
            cos_sin_k,
            int(rope_mode),
            int(rope_seq_offset),
            float(sm_scale),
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
            bool(return_stats),
            int(mid_mp_slabs),
            int(q_win_sb),
            True,  # return_lse=True
        )
        out_img, out_txt, stats, lse = res[0], res[1], res[2], res[3]
        ctx.save_for_backward(
            q_img, k_img, v_img, q_txt, k_txt, v_txt,
            out_img, (out_txt if need_txt_out else None), lse,
            wq_img, wk_img, wq_txt, wk_txt, cos_sin_q, cos_sin_k,
        )
        ctx.topo = (brick_to_seq, brick_valid_count, brick_coords)
        ctx.cfg = (
            int(head_dim),
            float(eps),
            bool(need_txt_out),
            int(rope_mode),
            int(rope_seq_offset),
            float(sm_scale),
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
            int(mid_mp_slabs),
            int(q_win_sb),
        )
        if need_txt_out:
            ctx.mark_non_differentiable(stats, lse)
        else:
            ctx.mark_non_differentiable(out_txt, stats, lse)
        return out_img, out_txt, stats, lse

    @staticmethod
    def backward(
        ctx,
        grad_out_img: torch.Tensor,
        grad_out_txt: Optional[torch.Tensor],
        _grad_stats: Optional[torch.Tensor],
        _grad_lse: Optional[torch.Tensor],
    ):
        (
            q_img, k_img, v_img, q_txt, k_txt, v_txt,
            out_img, out_txt, lse,
            wq_img, wk_img, wq_txt, wk_txt, cos_sin_q, cos_sin_k,
        ) = ctx.saved_tensors
        brick_to_seq, brick_valid_count, brick_coords = ctx.topo
        (
            head_dim,
            eps,
            need_txt_out,
            rope_mode,
            rope_seq_offset,
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            mid_mp_slabs,
            q_win_sb,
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

        dqi, dki, dvi, dqt, dkt, dvt, dwqi, dwki, dwqt, dwkt = get_ray_ops().ray_attn_mmdit_joint_bwd(
            q_img,
            k_img,
            v_img,
            q_txt,
            k_txt,
            v_txt,
            out_img,
            out_txt,
            grad_out_img,
            grad_out_txt if need_txt_out else None,
            lse,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            head_dim,
            wq_img,
            wk_img,
            wq_txt,
            wk_txt,
            eps,
            need_txt_out,
            cos_sin_q,
            cos_sin_k,
            rope_mode,
            rope_seq_offset,
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            mid_mp_slabs,
            q_win_sb,
            need_dqi,
            need_dki,
            need_dvi,
            need_dqt,
            need_dkt,
            need_dvt,
            need_dwqi,
            need_dwki,
            need_dwqt,
            need_dwkt,
        )

        return (
            _opt_grad_or_none(dqi, need_dqi),
            _opt_grad_or_none(dki, need_dki),
            _opt_grad_or_none(dvi, need_dvi),
            _opt_grad_or_none(dqt, need_dqt),
            _opt_grad_or_none(dkt, need_dkt),
            _opt_grad_or_none(dvt, need_dvt),
            _opt_grad_or_none(dwqi, need_dwqi),
            _opt_grad_or_none(dwki, need_dwki),
            _opt_grad_or_none(dwqt, need_dwqt),
            _opt_grad_or_none(dwkt, need_dwkt),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _RayAttnLTXFusedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        causal_span: int = 0,
        causal_prefix: int = 0,
        causal_vid_end: int = 0,
    ):
        ops = get_ray_ops()
        res = ops.ray_attn_ltx_fused_forward(
            q_nhd,
            k_nhd,
            v_nhd,
            wq,
            wk,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            cos_sin_q,
            cos_sin_k,
            int(rope_mode),
            int(rope_seq_offset),
            float(eps),
            gate_logits,
            float(sm_scale),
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
            bool(return_stats),
            int(mid_mp_slabs),
            int(q_win_sb),
            True,  # return_lse=True
            False,
            int(causal_span),
            int(causal_prefix),
            int(causal_vid_end),
        )
        out_nhd, stats, lse = res[0], res[1], res[2]
        ctx.save_for_backward(q_nhd, k_nhd, v_nhd, wq, wk, out_nhd, lse, gate_logits, cos_sin_q, cos_sin_k)
        ctx.topo = (brick_to_seq, brick_valid_count, brick_coords)
        ctx.cfg = (
            int(rope_mode),
            int(rope_seq_offset),
            float(eps),
            float(sm_scale),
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
            int(mid_mp_slabs),
            int(q_win_sb),
            int(causal_span),
            int(causal_prefix),
            int(causal_vid_end),
        )
        ctx.mark_non_differentiable(stats, lse)
        return out_nhd, stats, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_stats: Optional[torch.Tensor], _grad_lse: Optional[torch.Tensor]):
        q_nhd, k_nhd, v_nhd, wq, wk, out_nhd, lse, gate_logits, cos_sin_q, cos_sin_k = ctx.saved_tensors
        brick_to_seq, brick_valid_count, brick_coords = ctx.topo
        (
            rope_mode,
            rope_seq_offset,
            eps,
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            mid_mp_slabs,
            q_win_sb,
            causal_span,
            causal_prefix,
            causal_vid_end,
        ) = ctx.cfg

        need_dq = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        need_dwq = bool(ctx.needs_input_grad[3])
        need_dwk = bool(ctx.needs_input_grad[4])
        need_dgate = bool(ctx.needs_input_grad[5]) and (gate_logits is not None)

        if grad_out is None:
            grad_out = torch.zeros_like(out_nhd)

        dq, dk, dv, dwq, dwk, dgate = get_ray_ops().ray_attn_ltx_fused_bwd(
            q_nhd,
            k_nhd,
            v_nhd,
            wq,
            wk,
            out_nhd,
            grad_out,
            lse,
            brick_to_seq,
            brick_valid_count,
            brick_coords,
            cos_sin_q,
            cos_sin_k,
            rope_mode,
            rope_seq_offset,
            eps,
            gate_logits,
            sm_scale,
            dense_mode,
            use_multipole,
            smooth_k,
            adaptive_heads,
            radius_t,
            radius_h,
            radius_w,
            sem_margin,
            max_active_bricks,
            keep_temporal_anchors,
            mid_mp_slabs,
            q_win_sb,
            need_dq,
            need_dk,
            need_dv,
            need_dwq,
            need_dwk,
            need_dgate,
            causal_span,
            causal_prefix,
            causal_vid_end,
        )

        return (
            _opt_grad_or_none(dq, need_dq),
            _opt_grad_or_none(dk, need_dk),
            _opt_grad_or_none(dv, need_dv),
            _opt_grad_or_none(dwq, need_dwq),
            _opt_grad_or_none(dwk, need_dwk),
            _opt_grad_or_none(dgate, need_dgate),
            *([None] * 25),
        )
