#pragma once

// ============================================================================
// Low-Level Autograd Backward Primitives (`D = 64` or `128`)
//
// How the O(S) Sparse + Multipole Backward Pass is decomposed:
//   1. `ray_attn_bwd_prepass` :
//        Computes `Delta_i = sum_d(dO_raw * O_raw) == sum_d(dO * O_out)` in FP32,
//        un-gates `dO` into `dO_raw` (skipping allocation zero-copy when ungated
//        single-stream!), and emits singularity-free `dGate`.
//   2. `ray_attn_bwd_dq` :
//        Query-parallel pass computing `dQ` and far-field multipole gradients
//        `(dK_mp, dV_mp)`. When the sequence fits in a single query window
//        (`eff_q_win == num_q_sb`), marks `g_ws.bwd_ws_ready = true`.
//   3. `ray_attn_bwd_dkv` :
//        Key-parallel pass computing `dK, dV` via transposed CSR `(h_q, m_sb)`
//        edges + multipole pullback + native GQA head reduction. When `reuse_bwd_ws`
//        matches `g_ws.bwd_ws_*`, skips re-gathering Q/dO/K/V and re-running the
//        coarse router.
//   4. `ray_attn_per_head_rmsnorm_rope_bwd` / `ray_attn_full_row_rmsnorm_rope_bwd` :
//        Fused inverse-RoPE + RMSNorm backward `(dx, dw)`.
// ============================================================================

#include "ray_attn_workspace.h"

namespace ray_attn {
namespace host {

inline std::vector<torch::Tensor> ray_attn_bwd_prepass(
    torch::Tensor dO_pri,
    torch::Tensor O_pri,
    c10::optional<torch::Tensor> gate_logits = c10::nullopt,
    bool need_dgate = true,
    c10::optional<torch::Tensor> dO_aux = c10::nullopt,
    c10::optional<torch::Tensor> O_aux = c10::nullopt,
    int64_t s_aux_total = 0,
    int64_t head_dim = 0)
{
    TORCH_CHECK(dO_pri.is_cuda() && O_pri.is_cuda(), "dO_pri and O_pri must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(O_pri.device());

    const auto dt = O_pri.scalar_type();
    TORCH_CHECK(dt == torch::kFloat16 || dt == torch::kBFloat16, "O_pri must be FP16 or BF16");
    if (dO_pri.scalar_type() != dt) {
        dO_pri = dO_pri.to(dt);
    }

    if (head_dim <= 0) {
        if (O_pri.dim() == 4) {
            head_dim = O_pri.size(3);
        } else if (dO_pri.dim() == 4) {
            head_dim = dO_pri.size(3);
        }
    }
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "ray_attn_bwd_prepass requires head_dim = 64 or 128");

    torch::Tensor do_p = prepare_nhd_view(dO_pri, head_dim);
    torch::Tensor o_p  = prepare_nhd_view(O_pri, head_dim);
    TORCH_CHECK(do_p.sizes() == o_p.sizes(), "dO_pri and O_pri shapes must match after NHD view");

    const int64_t batch_size = o_p.size(0);
    const int64_t s_pri      = o_p.size(1);
    const int64_t h_q_count  = o_p.size(2);

    const bool has_aux_tensors = (
        dO_aux.has_value() && dO_aux->defined() && dO_aux->numel() > 0 &&
        O_aux.has_value()  && O_aux->defined()  && O_aux->numel() > 0
    );

    torch::Tensor do_a, o_a;
    const void* do_aux_ptr = nullptr;
    const void* o_aux_ptr  = nullptr;
    int64_t do_aux_bs = 0, do_aux_ss = 0, o_aux_bs = 0, o_aux_ss = 0;
    int64_t s_aux = 0;

    if (has_aux_tensors) {
        torch::Tensor raw_doa = *dO_aux;
        if (raw_doa.scalar_type() != dt) raw_doa = raw_doa.to(dt);
        do_a = prepare_nhd_view(raw_doa, head_dim);
        o_a  = prepare_nhd_view(*O_aux, head_dim);
        TORCH_CHECK(do_a.sizes() == o_a.sizes() && o_a.size(0) == batch_size && o_a.size(2) == h_q_count,
                    "dO_aux and O_aux must match batch_size, h_q_count, and head_dim");
        s_aux      = o_a.size(1);
        do_aux_ptr = do_a.data_ptr();
        o_aux_ptr  = o_a.data_ptr();
        do_aux_bs  = do_a.stride(0);
        do_aux_ss  = do_a.stride(1);
        o_aux_bs   = o_a.stride(0);
        o_aux_ss   = o_a.stride(1);
    } else if (s_aux_total > 0) {
        // MMDiT Joint final layer (`need_txt_out=False`): zero-fill trailing `s_aux_total` rows in `dO_raw`.
        s_aux = s_aux_total;
    }

    const int64_t s_delta = s_pri + (has_aux_tensors ? s_aux : 0);

    torch::Tensor gate_c;
    const void* gate_ptr = nullptr;
    int gate_mode = 0;
    torch::Tensor dgate;
    void* dgate_ptr = nullptr;
    bool dgate_fp32 = false;

    if (gate_logits.has_value() && gate_logits->defined() && gate_logits->numel() > 0) {
        const torch::Tensor& g_in = *gate_logits;
        const int64_t n_per_head = batch_size * s_pri * h_q_count;
        const int64_t n_per_elem = n_per_head * head_dim;
        TORCH_CHECK(g_in.numel() == n_per_head || g_in.numel() == n_per_elem,
                    "gate_logits must have numel == B*S*H_q (per-head 2*sigmoid) or B*S*H_q*D (per-element sigmoid)");
        gate_mode = (g_in.numel() == n_per_elem) ? 2 : 1;

        gate_c = (g_in.scalar_type() == dt) ? g_in : g_in.to(dt);
        if (!gate_c.is_contiguous()) gate_c = gate_c.contiguous();
        gate_ptr = gate_c.data_ptr();

        if (need_dgate) {
            TORCH_CHECK(g_in.scalar_type() == dt || g_in.scalar_type() == torch::kFloat32,
                        "gate_logits dtype must match O_pri or be FP32");
            dgate = torch::empty_like(g_in, torch::MemoryFormat::Contiguous);
            dgate_ptr  = dgate.data_ptr();
            dgate_fp32 = (g_in.scalar_type() == torch::kFloat32);
        }
    }

    if (!dgate.defined()) {
        dgate = torch::empty({0}, o_p.options());
    }

    auto delta_bhs = torch::empty({batch_size, h_q_count, s_delta}, o_p.options().dtype(torch::kFloat32));

    // Zero-copy fast path when ungated, single-stream, and `dO_pri` is already contiguous `[B, S, H_q, D]`.
    const bool zero_copy_do = (gate_mode == 0 && s_aux == 0 && do_p.is_contiguous());
    torch::Tensor do_raw_nhd = zero_copy_do
        ? do_p
        : torch::empty({batch_size, s_pri + s_aux, h_q_count, head_dim}, o_p.options());
    void* do_raw_ptr = zero_copy_do ? nullptr : do_raw_nhd.data_ptr();

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(o_p.device().index()).stream();

    launch_ray_attn_bwd_prepass(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        do_p.data_ptr(), do_p.stride(0), do_p.stride(1),
        o_p.data_ptr(),  o_p.stride(0),  o_p.stride(1),
        do_aux_ptr, do_aux_bs, do_aux_ss,
        o_aux_ptr,  o_aux_bs,  o_aux_ss,
        gate_ptr,
        delta_bhs.data_ptr<float>(),
        do_raw_ptr,
        dgate_ptr,
        dgate_fp32,
        gate_mode,
        batch_size,
        s_pri,
        s_aux,
        s_delta,
        h_q_count
    );

    return {delta_bhs, do_raw_nhd, dgate};
}

inline std::vector<torch::Tensor> ray_attn_bwd_dq(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor V_nhd,
    torch::Tensor dO_raw_nhd,
    torch::Tensor lse_bhs,
    torch::Tensor delta_bhs,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 1,
    int64_t radius_h = 1,
    int64_t radius_w = 1,
    double sem_margin = 1.4,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = true,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 0,
    int64_t rope_seq_offset = 0,
    int64_t mid_mp_slabs = 4,
    int64_t q_win_sb = 128,
    int64_t out_seq_len_req = 0,
    int64_t aux_seq_len_req = 0,
    bool need_mp_grads = true,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool bwd_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false)
{
    TORCH_CHECK(Q_nhd.is_cuda() && K_nhd.is_cuda() && V_nhd.is_cuda() && dO_raw_nhd.is_cuda(),
                "Q, K, V, dO_raw must be CUDA tensors");
    TORCH_CHECK(lse_bhs.is_cuda() && delta_bhs.is_cuda(), "lse_bhs and delta_bhs must be CUDA tensors");
    TORCH_CHECK(Q_nhd.dim() == 4 && K_nhd.dim() == 4 && V_nhd.dim() == 4 && dO_raw_nhd.dim() == 4,
                "Expected 4D NHD [B, S, H, D] Q, K, V, dO_raw");

    const int64_t head_dim = Q_nhd.size(3);
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "ray_attn_bwd_dq requires head_dim = 64 or 128");
    const auto dt = Q_nhd.scalar_type();
    TORCH_CHECK(dt == torch::kFloat16 || dt == torch::kBFloat16, "Expected FP16 or BF16 Q, K, V");

    c10::cuda::CUDAGuard device_guard(Q_nhd.device());
    bwd_fp8 = bwd_fp8 && device_has_fp8_tc(Q_nhd.device());
    ActiveWorkspaceScope _ws_scope(Q_nhd.device());
    auto& g_ws = active_ws();
    if (!Q_nhd.is_contiguous()) Q_nhd = Q_nhd.contiguous();
    if (!K_nhd.is_contiguous()) K_nhd = K_nhd.contiguous();
    if (!V_nhd.is_contiguous()) V_nhd = V_nhd.contiguous();
    if (dO_raw_nhd.scalar_type() != dt) dO_raw_nhd = dO_raw_nhd.to(dt);
    if (!dO_raw_nhd.is_contiguous()) dO_raw_nhd = dO_raw_nhd.contiguous();
    if (lse_bhs.scalar_type() != torch::kFloat32) lse_bhs = lse_bhs.to(torch::kFloat32);
    if (!lse_bhs.is_contiguous()) lse_bhs = lse_bhs.contiguous();
    if (delta_bhs.scalar_type() != torch::kFloat32) delta_bhs = delta_bhs.to(torch::kFloat32);
    if (!delta_bhs.is_contiguous()) delta_bhs = delta_bhs.contiguous();

    const int64_t batch_size  = Q_nhd.size(0);
    const int64_t seq_len     = Q_nhd.size(1);
    const int64_t h_q_count   = Q_nhd.size(2);
    const int64_t h_kv_count  = K_nhd.size(2);
    const int64_t lse_seq_len = lse_bhs.size(2);
    TORCH_CHECK(h_q_count % h_kv_count == 0, "H_q must be divisible by H_kv");
    TORCH_CHECK(lse_bhs.sizes() == delta_bhs.sizes() && lse_bhs.size(0) == batch_size && lse_bhs.size(1) == h_q_count,
                "lse_bhs and delta_bhs must have matching shape [B, H_q, S_lse]");

    const int64_t out_seq_len = (out_seq_len_req > 0) ? out_seq_len_req : seq_len;
    const int64_t aux_seq_len = (aux_seq_len_req > 0) ? aux_seq_len_req : 0;

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = seq_len;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;
    int eff_rope_mode = static_cast<int>(rope_mode);

    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined()) {
        csq_c = *cos_sin_q;
        if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined()) {
            csk_c = *cos_sin_k;
            if (csk_c.scalar_type() != torch::kFloat32) csk_c = csk_c.to(torch::kFloat32);
            if (!csk_c.is_contiguous()) csk_c = csk_c.contiguous();
            csk_ptr         = csk_c.data_ptr();
            h_kv_rope_count = csk_c.size(2);
        } else {
            csk_ptr         = csq_ptr;
            h_kv_rope_count = h_q_rope_count;
        }
    } else {
        eff_rope_mode = 0;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_nhd.device().index()).stream();
    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, Q_nhd.device(), batch_size, seq_len,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );

    const bool causal_dense   = (dense_mode && eff_span != 0);
    const bool need_brick_lut = (!dense_mode || causal_dense);
    const bool eff_smooth_k   = (eff_span != 0) ? false : smooth_k;

    int64_t num_kv_bricks = 0;
    if (need_brick_lut) {
        TORCH_CHECK(brick_to_seq.defined() && brick_to_seq.is_cuda() &&
                    brick_valid_count.defined() && brick_valid_count.is_cuda() &&
                    brick_coords.defined() && brick_coords.is_cuda(),
                    "Topology tensors must be CUDA tensors in sparse or causal mode");
        if (!brick_to_seq.is_contiguous()) brick_to_seq = brick_to_seq.contiguous();
        if (!brick_valid_count.is_contiguous()) brick_valid_count = brick_valid_count.contiguous();
        if (!brick_coords.is_contiguous()) brick_coords = brick_coords.contiguous();
        num_kv_bricks = brick_valid_count.size(0);
    } else {
        int64_t raw_flat = (seq_len + 63) / 64;
        if (raw_flat < 2) raw_flat = 2;
        num_kv_bricks = (raw_flat + 1) & ~int64_t(1);
    }
    const int64_t num_q_sb  = num_kv_bricks / 2;
    const float eff_scale   = (sm_scale > 0.0)
        ? static_cast<float>(sm_scale)
        : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    int64_t eff_q_win = num_q_sb;
    if (q_win_sb > 0) {
        int64_t min_split_sb = (q_win_sb >= 128) ? 256 : (q_win_sb + 16);
        if (num_q_sb > min_split_sb) {
            eff_q_win = q_win_sb;
        }
    }

    const bool need_mp = (!dense_mode && use_multipole);
    const bool use_macro = (need_mp && num_kv_bricks >= 384 && mid_mp_slabs > 0);
    const int64_t num_macro_groups = use_macro ? ((num_kv_bricks + 15) / 16) : 0;
    const int64_t mp_stride_bricks = num_kv_bricks + num_macro_groups;

    const int64_t min_act_cap = (num_kv_bricks <= 1024) ? num_kv_bricks : 512;
    const int64_t active_stride = (!dense_mode && max_active_bricks > 0 && eff_span >= 0)
        ? std::min<int64_t>(num_kv_bricks, std::max<int64_t>(min_act_cap, max_active_bricks * 2))
        : num_kv_bricks;
    const int64_t skipped_stride = num_kv_bricks;

    g_ws.ensure_bwd(
        Q_nhd.device(),
        dt,
        head_dim,
        batch_size * h_q_count,
        batch_size * h_kv_count,
        batch_size * h_kv_count,
        eff_q_win,
        num_kv_bricks,
        mp_stride_bricks,
        active_stride,
        skipped_stride,
        !dense_mode,
        need_mp,
        causal_dense,
        bwd_fp8
    );

    auto q_opts   = Q_nhd.options();
    auto f32_opts = q_opts.dtype(torch::kFloat32);
    auto dq_pri   = torch::empty({batch_size, out_seq_len, h_q_count, head_dim}, q_opts);
    auto dq_aux   = (aux_seq_len > 0)
        ? torch::empty({batch_size, aux_seq_len, h_q_count, head_dim}, q_opts)
        : torch::empty({0}, q_opts);

    torch::Tensor dk_mp_full, dv_mp_full;
    float* dk_mp_ptr = nullptr;
    float* dv_mp_ptr = nullptr;
    if (need_mp && need_mp_grads) {
        dk_mp_full = torch::empty({batch_size, h_kv_count, mp_stride_bricks * 4, head_dim}, f32_opts);
        dv_mp_full = torch::empty({batch_size, h_kv_count, mp_stride_bricks * 4, head_dim}, f32_opts);
        dk_mp_ptr  = dk_mp_full.data_ptr<float>();
        dv_mp_ptr  = dv_mp_full.data_ptr<float>();
    }

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;

    launch_ray_attn_bwd_dq(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        Q_nhd.data_ptr(),
        K_nhd.data_ptr(),
        V_nhd.data_ptr(),
        dO_raw_nhd.data_ptr(),
        lse_bhs.data_ptr<float>(),
        delta_bhs.data_ptr<float>(),
        csq_ptr,
        csk_ptr,
        need_brick_lut ? brick_to_seq.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? brick_valid_count.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? brick_coords.data_ptr<int32_t>() : nullptr,
        (dense_mode && !bwd_fp8) ? nullptr : g_ws.mu_K.data_ptr<float>(),
        (dense_mode && !bwd_fp8) ? nullptr : g_ws.v_scale.data_ptr<float>(),
        g_ws.bwd_Q_sb.data_ptr(),
        g_ws.bwd_dO_sb.data_ptr(),
        g_ws.bwd_lse_sb.data_ptr<float>(),
        g_ws.bwd_delta_sb.data_ptr<float>(),
        g_ws.bwd_K_brk.data_ptr(),
        g_ws.bwd_V_brk.data_ptr(),
        dense_mode ? nullptr : g_ws.Q_bar.data_ptr(),
        dense_mode ? nullptr : g_ws.K_bar.data_ptr(),
        need_mp ? g_ws.bwd_K_mp_t.data_ptr() : nullptr,
        need_mp ? g_ws.bwd_V_mp_t.data_ptr() : nullptr,
        need_mp ? g_ws.bwd_mp_log2w.data_ptr<float>() : nullptr,
        dense_mode ? nullptr : g_ws.S_coarse.data_ptr<float>(),
        dense_mode ? nullptr : g_ws.head_importance.data_ptr<float>(),
        need_brick_lut ? g_ws.active_indices.data_ptr<int32_t>() : nullptr,
        dense_mode ? nullptr : g_ws.skipped_indices.data_ptr<int32_t>(),
        need_brick_lut ? g_ws.brick_counts.data_ptr<int32_t>() : nullptr,
        dq_pri.data_ptr(),
        (aux_seq_len > 0) ? dq_aux.data_ptr() : nullptr,
        dk_mp_ptr,
        dv_mp_ptr,
        eff_scale,
        batch_size,
        seq_len,
        out_seq_len,
        aux_seq_len,
        lse_seq_len,
        h_q_count,
        h_q_count,
        h_kv_count,
        h_kv_count,
        h_kv_count,
        num_q_sb,
        eff_q_win,
        num_kv_bricks,
        num_macro_groups,
        mp_stride_bricks,
        active_stride,
        skipped_stride,
        dense_mode,
        use_multipole,
        use_macro,
        static_cast<int>(mid_mp_slabs),
        eff_smooth_k,
        (eff_span != 0) ? false : adaptive_heads,
        static_cast<int>(radius_t),
        static_cast<int>(radius_h),
        static_cast<int>(radius_w),
        static_cast<float>(sem_margin),
        static_cast<int>(max_active_bricks),
        keep_temporal_anchors,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_q_rope_count,
        0,
        h_kv_rope_count,
        0,
        static_cast<int32_t>(eff_span),
        static_cast<int32_t>(eff_pref),
        static_cast<int32_t>(eff_vend),
        bwd_fp8 ? g_ws.bwd_q_fp8_sc.data_ptr<float>()  : nullptr,
        bwd_fp8 ? g_ws.bwd_kv_fp8_sc.data_ptr<float>() : nullptr,
        bwd_fp8
    );

    // Record workspace validity so an immediately following `ray_attn_bwd_dkv` call
    // can reuse `bwd_Q_sb`, `bwd_dO_sb`, `bwd_K_brk`, `bwd_V_brk`, and `active_indices`.
    if (eff_q_win == num_q_sb) {
        g_ws.bwd_ws_ready          = true;
        g_ws.bwd_ws_fp8            = bwd_fp8;
        g_ws.bwd_ws_smooth_k       = eff_smooth_k;
        g_ws.bwd_ws_batch          = batch_size;
        g_ws.bwd_ws_seq_len        = seq_len;
        g_ws.bwd_ws_lse_len        = lse_seq_len;
        g_ws.bwd_ws_hq             = h_q_count;
        g_ws.bwd_ws_hkv            = h_kv_count;
        g_ws.bwd_ws_d              = head_dim;
        g_ws.bwd_ws_num_q_sb       = num_q_sb;
        g_ws.bwd_ws_num_kv_brk     = num_kv_bricks;
        g_ws.bwd_ws_act_stride     = active_stride;
        g_ws.bwd_ws_dense          = dense_mode;
        g_ws.bwd_ws_causal_span    = eff_span;
        g_ws.bwd_ws_causal_prefix  = eff_pref;
        g_ws.bwd_ws_causal_vid_end = eff_vend;
    } else {
        g_ws.bwd_ws_ready = false;
    }

    torch::Tensor dk_mp_out = (need_mp && need_mp_grads)
        ? dk_mp_full.narrow(2, 0, num_kv_bricks * 4).contiguous()
        : torch::empty({0}, f32_opts);
    torch::Tensor dv_mp_out = (need_mp && need_mp_grads)
        ? dv_mp_full.narrow(2, 0, num_kv_bricks * 4).contiguous()
        : torch::empty({0}, f32_opts);

    return {dq_pri, dq_aux, dk_mp_out, dv_mp_out};
}

inline std::vector<torch::Tensor> ray_attn_bwd_dkv(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor V_nhd,
    torch::Tensor dO_raw_nhd,
    torch::Tensor lse_bhs,
    torch::Tensor delta_bhs,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    c10::optional<torch::Tensor> dK_mp_opt = c10::nullopt,
    c10::optional<torch::Tensor> dV_mp_opt = c10::nullopt,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 1,
    int64_t radius_h = 1,
    int64_t radius_w = 1,
    double sem_margin = 1.4,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = true,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 0,
    int64_t rope_seq_offset = 0,
    int64_t mid_mp_slabs = 4,
    int64_t kv_pri_seq_len_req = 0,
    int64_t kv_aux_seq_len_req = 0,
    bool reuse_bwd_ws = false,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool bwd_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false)
{
    TORCH_CHECK(Q_nhd.is_cuda() && K_nhd.is_cuda() && V_nhd.is_cuda() && dO_raw_nhd.is_cuda(),
                "Q, K, V, dO_raw must be CUDA tensors");
    TORCH_CHECK(lse_bhs.is_cuda() && delta_bhs.is_cuda(), "lse_bhs and delta_bhs must be CUDA tensors");
    TORCH_CHECK(Q_nhd.dim() == 4 && K_nhd.dim() == 4 && V_nhd.dim() == 4 && dO_raw_nhd.dim() == 4,
                "Expected 4D NHD [B, S, H, D] Q, K, V, dO_raw");

    const int64_t head_dim = Q_nhd.size(3);
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "ray_attn_bwd_dkv requires head_dim = 64 or 128");
    const auto dt = K_nhd.scalar_type();
    TORCH_CHECK(dt == torch::kFloat16 || dt == torch::kBFloat16, "Expected FP16 or BF16 Q, K, V");

    c10::cuda::CUDAGuard device_guard(K_nhd.device());
    bwd_fp8 = bwd_fp8 && device_has_fp8_tc(K_nhd.device());
    ActiveWorkspaceScope _ws_scope(K_nhd.device());
    auto& g_ws = active_ws();
    if (Q_nhd.scalar_type() != dt) Q_nhd = Q_nhd.to(dt);
    if (!Q_nhd.is_contiguous()) Q_nhd = Q_nhd.contiguous();
    if (!K_nhd.is_contiguous()) K_nhd = K_nhd.contiguous();
    if (V_nhd.scalar_type() != dt) V_nhd = V_nhd.to(dt);
    if (!V_nhd.is_contiguous()) V_nhd = V_nhd.contiguous();
    if (dO_raw_nhd.scalar_type() != dt) dO_raw_nhd = dO_raw_nhd.to(dt);
    if (!dO_raw_nhd.is_contiguous()) dO_raw_nhd = dO_raw_nhd.contiguous();
    if (lse_bhs.scalar_type() != torch::kFloat32) lse_bhs = lse_bhs.to(torch::kFloat32);
    if (!lse_bhs.is_contiguous()) lse_bhs = lse_bhs.contiguous();
    if (delta_bhs.scalar_type() != torch::kFloat32) delta_bhs = delta_bhs.to(torch::kFloat32);
    if (!delta_bhs.is_contiguous()) delta_bhs = delta_bhs.contiguous();

    const int64_t batch_size  = Q_nhd.size(0);
    const int64_t seq_len     = Q_nhd.size(1);
    const int64_t h_q_count   = Q_nhd.size(2);
    const int64_t h_kv_count  = K_nhd.size(2);
    const int64_t lse_seq_len = lse_bhs.size(2);
    TORCH_CHECK(h_q_count % h_kv_count == 0, "H_q must be divisible by H_kv");
    TORCH_CHECK(K_nhd.size(0) == batch_size && K_nhd.size(1) == seq_len && K_nhd.size(3) == head_dim,
                "K_nhd shape mismatch");
    TORCH_CHECK(V_nhd.sizes() == K_nhd.sizes(), "V_nhd must match K_nhd shape");
    TORCH_CHECK(lse_bhs.sizes() == delta_bhs.sizes() && lse_bhs.size(0) == batch_size && lse_bhs.size(1) == h_q_count,
                "lse_bhs and delta_bhs must both have shape [B, H_q, S_lse]");

    const int64_t kv_pri_seq_len = (kv_pri_seq_len_req > 0) ? kv_pri_seq_len_req : seq_len;
    const int64_t kv_aux_seq_len = (kv_aux_seq_len_req > 0) ? kv_aux_seq_len_req : 0;
    TORCH_CHECK(kv_pri_seq_len + kv_aux_seq_len <= seq_len, "kv_pri_seq_len + kv_aux_seq_len exceeds seq_len");

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = seq_len;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;
    int eff_rope_mode = static_cast<int>(rope_mode);

    if (eff_rope_mode != 0 && ((cos_sin_q.has_value() && cos_sin_q->defined()) ||
                               (cos_sin_k.has_value() && cos_sin_k->defined()))) {
        if (cos_sin_q.has_value() && cos_sin_q->defined()) {
            csq_c = *cos_sin_q;
            if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
            if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
            csq_ptr        = csq_c.data_ptr();
            b_rope_count   = csq_c.size(0);
            rope_seq_len   = csq_c.size(1);
            h_q_rope_count = csq_c.size(2);
        }
        if (cos_sin_k.has_value() && cos_sin_k->defined()) {
            csk_c = *cos_sin_k;
            if (csk_c.scalar_type() != torch::kFloat32) csk_c = csk_c.to(torch::kFloat32);
            if (!csk_c.is_contiguous()) csk_c = csk_c.contiguous();
            csk_ptr         = csk_c.data_ptr();
            b_rope_count    = csk_c.size(0);
            rope_seq_len    = csk_c.size(1);
            h_kv_rope_count = csk_c.size(2);
            if (csq_ptr == nullptr) {
                csq_ptr        = csk_ptr;
                h_q_rope_count = h_kv_rope_count;
            }
        } else {
            csk_ptr         = csq_ptr;
            h_kv_rope_count = h_q_rope_count;
        }
    } else {
        eff_rope_mode = 0;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(K_nhd.device().index()).stream();
    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    const bool did_prep_mask = prepare_runtime_mask_args(
        g_ws, stream, K_nhd.device(), batch_size, seq_len,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );

    const bool causal_dense   = (dense_mode && eff_span != 0);
    const bool need_brick_lut = (!dense_mode || causal_dense);
    const bool eff_smooth_k   = (eff_span != 0) ? false : smooth_k;

    int64_t num_kv_bricks = 0;
    if (need_brick_lut) {
        TORCH_CHECK(brick_to_seq.defined() && brick_to_seq.is_cuda() &&
                    brick_valid_count.defined() && brick_valid_count.is_cuda() &&
                    brick_coords.defined() && brick_coords.is_cuda(),
                    "Topology tensors must be CUDA tensors in sparse or causal mode");
        if (!brick_to_seq.is_contiguous()) brick_to_seq = brick_to_seq.contiguous();
        if (!brick_valid_count.is_contiguous()) brick_valid_count = brick_valid_count.contiguous();
        if (!brick_coords.is_contiguous()) brick_coords = brick_coords.contiguous();
        num_kv_bricks = brick_valid_count.size(0);
    } else {
        int64_t raw_flat = (seq_len + 63) / 64;
        if (raw_flat < 2) raw_flat = 2;
        num_kv_bricks = (raw_flat + 1) & ~int64_t(1);
    }
    const int64_t num_q_sb  = num_kv_bricks / 2;
    const int64_t gqa_ratio = h_q_count / h_kv_count;
    const float eff_scale   = (sm_scale > 0.0)
        ? static_cast<float>(sm_scale)
        : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    const int64_t min_act_cap = (num_kv_bricks <= 1024) ? num_kv_bricks : 512;
    const int64_t active_stride = (!dense_mode && max_active_bricks > 0 && eff_span >= 0)
        ? std::min<int64_t>(num_kv_bricks, std::max<int64_t>(min_act_cap, max_active_bricks * 2))
        : num_kv_bricks;
    const int64_t skipped_stride = num_kv_bricks;
    const int64_t max_edges_per_hkv = gqa_ratio * num_q_sb * active_stride;

    // Note: `!did_prep_mask` ensures that if a standalone `ray_attn_bwd_dkv` call
    // overwrote `g_ws.mask_desc_buf` in-place with a new mask tensor, it will not
    // reuse stale `active_indices` routed under an earlier mask even at the same address.
    const bool eff_reuse = (
        reuse_bwd_ws &&
        !did_prep_mask &&
        g_ws.bwd_ws_ready &&
        g_ws.bwd_ws_fp8 == bwd_fp8 &&
        g_ws.bwd_ws_smooth_k == eff_smooth_k &&
        g_ws.bwd_ws_batch == batch_size &&
        g_ws.bwd_ws_seq_len == seq_len &&
        g_ws.bwd_ws_lse_len == lse_seq_len &&
        g_ws.bwd_ws_hq == h_q_count &&
        g_ws.bwd_ws_hkv == h_kv_count &&
        g_ws.bwd_ws_d == head_dim &&
        g_ws.bwd_ws_num_q_sb == num_q_sb &&
        g_ws.bwd_ws_num_kv_brk == num_kv_bricks &&
        g_ws.bwd_ws_act_stride == active_stride &&
        g_ws.bwd_ws_dense == dense_mode &&
        g_ws.bwd_ws_causal_span == eff_span &&
        g_ws.bwd_ws_causal_prefix == eff_pref &&
        g_ws.bwd_ws_causal_vid_end == eff_vend &&
        g_ws.bwd_Q_sb.defined() &&
        g_ws.bwd_Q_sb.scalar_type() == dt
    );

    if (!eff_reuse) {
        g_ws.ensure_bwd(
            K_nhd.device(),
            dt,
            head_dim,
            batch_size * h_q_count,
            batch_size * h_kv_count,
            batch_size * h_kv_count,
            num_q_sb,
            num_kv_bricks,
            num_kv_bricks,
            active_stride,
            skipped_stride,
            !dense_mode,
            /*need_mp=*/false,
            causal_dense,
            bwd_fp8
        );
    }
    if (need_brick_lut) {
        g_ws.ensure_bwd_csr(K_nhd.device(), batch_size * h_kv_count, num_kv_bricks, max_edges_per_hkv);
    }

    const float* dk_mp_ptr = nullptr;
    const float* dv_mp_ptr = nullptr;
    int64_t mp_head_poles  = num_kv_bricks * 4;
    torch::Tensor dk_mp_c, dv_mp_c;
    const bool eff_mp = (!dense_mode && use_multipole &&
                         dK_mp_opt.has_value() && dK_mp_opt->defined() && dK_mp_opt->numel() > 0 &&
                         dV_mp_opt.has_value() && dV_mp_opt->defined() && dV_mp_opt->numel() > 0);
    if (eff_mp) {
        dk_mp_c = *dK_mp_opt;
        dv_mp_c = *dV_mp_opt;
        if (dk_mp_c.scalar_type() != torch::kFloat32) dk_mp_c = dk_mp_c.to(torch::kFloat32);
        if (dv_mp_c.scalar_type() != torch::kFloat32) dv_mp_c = dv_mp_c.to(torch::kFloat32);
        if (!dk_mp_c.is_contiguous()) dk_mp_c = dk_mp_c.contiguous();
        if (!dv_mp_c.is_contiguous()) dv_mp_c = dv_mp_c.contiguous();
        TORCH_CHECK(dk_mp_c.dim() == 4 && dv_mp_c.sizes() == dk_mp_c.sizes(),
                    "dK_mp and dV_mp must be 4D [B, H_kv, poles, D] tensors with matching shapes");
        TORCH_CHECK(dk_mp_c.size(0) == batch_size && dk_mp_c.size(1) == h_kv_count &&
                    dk_mp_c.size(2) >= num_kv_bricks * 4 && dk_mp_c.size(3) == head_dim,
                    "dK_mp / dV_mp shape mismatch");
        mp_head_poles = dk_mp_c.size(2);
        dk_mp_ptr     = dk_mp_c.data_ptr<float>();
        dv_mp_ptr     = dv_mp_c.data_ptr<float>();
    }

    auto kv_opts = K_nhd.options();
    auto dk_pri  = torch::empty({batch_size, kv_pri_seq_len, h_kv_count, head_dim}, kv_opts);
    auto dv_pri  = torch::empty({batch_size, kv_pri_seq_len, h_kv_count, head_dim}, kv_opts);
    auto dk_aux  = (kv_aux_seq_len > 0)
        ? torch::empty({batch_size, kv_aux_seq_len, h_kv_count, head_dim}, kv_opts)
        : torch::empty({0}, kv_opts);
    auto dv_aux  = (kv_aux_seq_len > 0)
        ? torch::empty({batch_size, kv_aux_seq_len, h_kv_count, head_dim}, kv_opts)
        : torch::empty({0}, kv_opts);

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;

    launch_ray_attn_bwd_dkv(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        Q_nhd.data_ptr(),
        K_nhd.data_ptr(),
        V_nhd.data_ptr(),
        dO_raw_nhd.data_ptr(),
        lse_bhs.data_ptr<float>(),
        delta_bhs.data_ptr<float>(),
        csq_ptr,
        csk_ptr,
        need_brick_lut ? brick_to_seq.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? brick_valid_count.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? brick_coords.data_ptr<int32_t>() : nullptr,
        dk_mp_ptr,
        dv_mp_ptr,
        (dense_mode && !bwd_fp8) ? nullptr : g_ws.mu_K.data_ptr<float>(),
        (dense_mode && !bwd_fp8) ? nullptr : g_ws.v_scale.data_ptr<float>(),
        g_ws.bwd_Q_sb.data_ptr(),
        g_ws.bwd_dO_sb.data_ptr(),
        g_ws.bwd_lse_sb.data_ptr<float>(),
        g_ws.bwd_delta_sb.data_ptr<float>(),
        g_ws.bwd_K_brk.data_ptr(),
        g_ws.bwd_V_brk.data_ptr(),
        dense_mode ? nullptr : g_ws.Q_bar.data_ptr(),
        dense_mode ? nullptr : g_ws.K_bar.data_ptr(),
        dense_mode ? nullptr : g_ws.S_coarse.data_ptr<float>(),
        dense_mode ? nullptr : g_ws.head_importance.data_ptr<float>(),
        need_brick_lut ? g_ws.active_indices.data_ptr<int32_t>() : nullptr,
        dense_mode ? nullptr : g_ws.skipped_indices.data_ptr<int32_t>(),
        need_brick_lut ? g_ws.brick_counts.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? g_ws.bwd_csr_counts.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? g_ws.bwd_csr_offsets.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? g_ws.bwd_csr_cursors.data_ptr<int32_t>() : nullptr,
        need_brick_lut ? g_ws.bwd_csr_edges.data_ptr<int32_t>() : nullptr,
        dk_pri.data_ptr(),
        dv_pri.data_ptr(),
        (kv_aux_seq_len > 0) ? dk_aux.data_ptr() : nullptr,
        (kv_aux_seq_len > 0) ? dv_aux.data_ptr() : nullptr,
        eff_scale,
        batch_size,
        seq_len,
        kv_pri_seq_len,
        kv_aux_seq_len,
        lse_seq_len,
        h_q_count,
        h_q_count,
        h_kv_count,
        h_kv_count,
        h_kv_count,
        num_q_sb,
        num_kv_bricks,
        mp_head_poles,
        active_stride,
        skipped_stride,
        max_edges_per_hkv,
        dense_mode,
        eff_mp,
        eff_reuse,
        static_cast<int>(mid_mp_slabs),
        eff_smooth_k,
        (eff_span != 0) ? false : adaptive_heads,
        static_cast<int>(radius_t),
        static_cast<int>(radius_h),
        static_cast<int>(radius_w),
        static_cast<float>(sem_margin),
        static_cast<int>(max_active_bricks),
        keep_temporal_anchors,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_q_rope_count,
        0,
        h_kv_rope_count,
        0,
        static_cast<int32_t>(eff_span),
        static_cast<int32_t>(eff_pref),
        static_cast<int32_t>(eff_vend),
        bwd_fp8 ? g_ws.bwd_q_fp8_sc.data_ptr<float>()  : nullptr,
        bwd_fp8 ? g_ws.bwd_kv_fp8_sc.data_ptr<float>() : nullptr,
        bwd_fp8
    );

    if (!eff_reuse) {
        g_ws.bwd_ws_ready          = true;
        g_ws.bwd_ws_fp8            = bwd_fp8;
        g_ws.bwd_ws_smooth_k       = eff_smooth_k;
        g_ws.bwd_ws_batch          = batch_size;
        g_ws.bwd_ws_seq_len        = seq_len;
        g_ws.bwd_ws_lse_len        = lse_seq_len;
        g_ws.bwd_ws_hq             = h_q_count;
        g_ws.bwd_ws_hkv            = h_kv_count;
        g_ws.bwd_ws_d              = head_dim;
        g_ws.bwd_ws_num_q_sb       = num_q_sb;
        g_ws.bwd_ws_num_kv_brk     = num_kv_bricks;
        g_ws.bwd_ws_act_stride     = active_stride;
        g_ws.bwd_ws_dense          = dense_mode;
        g_ws.bwd_ws_causal_span    = eff_span;
        g_ws.bwd_ws_causal_prefix  = eff_pref;
        g_ws.bwd_ws_causal_vid_end = eff_vend;
    }

    return {dk_pri, dv_pri, dk_aux, dv_aux};
}

inline std::vector<torch::Tensor> ray_attn_per_head_rmsnorm_rope_bwd(
    torch::Tensor dz_nhd,
    torch::Tensor x_in,
    int64_t head_dim,
    c10::optional<torch::Tensor> w_opt = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_opt = c10::nullopt,
    double eps = 1e-6,
    int64_t cs_s_start = 0,
    int64_t s_tot_cs_req = 0,
    int64_t rope_mode = 0,
    int64_t rope_seq_offset = 0,
    bool need_dx = true,
    bool need_dw = true)
{
    TORCH_CHECK(dz_nhd.is_cuda() && x_in.is_cuda(), "dz_nhd and x_in must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(x_in.device());

    const auto dt = x_in.scalar_type();
    TORCH_CHECK(dt == torch::kFloat16 || dt == torch::kBFloat16, "Expected FP16 or BF16");
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "Expected head_dim = 64 or 128");

    if (dz_nhd.scalar_type() != dt) dz_nhd = dz_nhd.to(dt);
    if (!dz_nhd.is_contiguous()) dz_nhd = dz_nhd.contiguous();

    torch::Tensor xv = prepare_nhd_view(x_in, head_dim);
    const int64_t batch_size = xv.size(0);
    const int64_t seq_len    = xv.size(1);
    const int64_t h_count    = xv.size(2);
    const int64_t s_tot_cs   = (s_tot_cs_req > 0) ? s_tot_cs_req : (cs_s_start + seq_len);

    torch::Tensor w_c;
    const float* w_ptr = nullptr;
    bool w_per_head    = false;
    if (w_opt.has_value() && w_opt->defined() && w_opt->numel() > 0) {
        w_c = *w_opt;
        if (w_c.scalar_type() != torch::kFloat32 || w_c.device() != x_in.device()) {
            w_c = w_c.to(x_in.device(), torch::kFloat32);
        }
        if (!w_c.is_contiguous()) w_c = w_c.contiguous();
        const int64_t wn = w_c.numel();
        TORCH_CHECK(wn == head_dim || wn == h_count * head_dim, "Per-head RMSNorm weight must have numel == D or H * D");
        w_per_head = (wn == h_count * head_dim);
        w_ptr      = w_c.data_ptr<float>();
    }

    torch::Tensor cs_c;
    const float* cs_ptr   = nullptr;
    int64_t b_rope_count  = 1;
    int64_t rope_seq_len  = s_tot_cs;
    int64_t h_rope_count  = 1;
    int eff_rope_mode     = static_cast<int>(rope_mode);
    if (eff_rope_mode != 0 && cos_sin_opt.has_value() && cos_sin_opt->defined() && cos_sin_opt->numel() > 0) {
        cs_c = *cos_sin_opt;
        if (cs_c.scalar_type() != torch::kFloat32) cs_c = cs_c.to(torch::kFloat32);
        if (!cs_c.is_contiguous()) cs_c = cs_c.contiguous();
        cs_ptr       = cs_c.data_ptr<float>();
        b_rope_count = cs_c.size(0);
        rope_seq_len = cs_c.size(1);
        h_rope_count = cs_c.size(2);
    } else {
        eff_rope_mode = 0;
    }

    auto empty_x = torch::empty({0}, x_in.options());
    auto empty_w = torch::empty({0}, x_in.options().dtype(torch::kFloat32));

    if (!need_dx && (!need_dw || w_ptr == nullptr)) {
        return {empty_x, empty_w};
    }

    // Identity fast path when neither RMSNorm weight nor RoPE rotation was applied.
    if (w_ptr == nullptr && eff_rope_mode == 0) {
        torch::Tensor dx_ret = need_dx ? dz_nhd.reshape(x_in.sizes()) : empty_x;
        return {dx_ret, empty_w};
    }

    torch::Tensor dx_nhd = need_dx
        ? torch::empty({batch_size, seq_len, h_count, head_dim}, x_in.options())
        : empty_x;
    torch::Tensor dw_f32 = (need_dw && w_ptr != nullptr)
        ? torch::empty({w_c.numel()}, x_in.options().dtype(torch::kFloat32))
        : empty_w;

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_in.device().index()).stream();

    launch_per_head_rmsnorm_inv_rope_bwd(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        dz_nhd.data_ptr(),
        xv.data_ptr(),
        xv.stride(0),
        xv.stride(1),
        w_ptr,
        w_per_head,
        cs_ptr,
        need_dx ? dx_nhd.data_ptr() : nullptr,
        (need_dw && w_ptr != nullptr) ? dw_f32.data_ptr<float>() : nullptr,
        static_cast<float>(eps),
        batch_size,
        seq_len,
        cs_s_start,
        s_tot_cs,
        h_count,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_rope_count
    );

    torch::Tensor dx_ret = need_dx ? dx_nhd.reshape(x_in.sizes()) : empty_x;
    torch::Tensor dw_ret = empty_w;
    if (need_dw && w_ptr != nullptr) {
        dw_ret = (w_opt->scalar_type() == torch::kFloat32)
            ? dw_f32.reshape(w_opt->sizes())
            : dw_f32.to(w_opt->scalar_type()).reshape(w_opt->sizes());
    }
    return {dx_ret, dw_ret};
}

inline std::vector<torch::Tensor> ray_attn_full_row_rmsnorm_rope_bwd(
    torch::Tensor dz_nhd,
    torch::Tensor x_nhd,
    torch::Tensor w_in,
    c10::optional<torch::Tensor> cos_sin_opt = c10::nullopt,
    double eps = 1e-5,
    int64_t rope_mode = 1,
    int64_t rope_seq_offset = 0,
    bool need_dx = true,
    bool need_dw = true)
{
    TORCH_CHECK(dz_nhd.is_cuda() && x_nhd.is_cuda(), "dz_nhd and x_nhd must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(x_nhd.device());

    const auto dt = x_nhd.scalar_type();
    TORCH_CHECK(dt == torch::kFloat16 || dt == torch::kBFloat16, "Expected FP16 or BF16");
    TORCH_CHECK(x_nhd.dim() == 4, "Expected 4D [B, S, H, D] x_nhd");
    const int64_t batch_size = x_nhd.size(0);
    const int64_t seq_len    = x_nhd.size(1);
    const int64_t h_count    = x_nhd.size(2);
    const int64_t head_dim   = x_nhd.size(3);
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "Expected head_dim = 64 or 128");
    const int64_t max_heads  = (head_dim == 64) ? 128 : 64;
    TORCH_CHECK(h_count <= max_heads, "Full-row RMSNorm+RoPE backward exceeded max head count");

    if (!x_nhd.is_contiguous()) x_nhd = x_nhd.contiguous();
    if (dz_nhd.scalar_type() != dt) dz_nhd = dz_nhd.to(dt);
    if (!dz_nhd.is_contiguous()) dz_nhd = dz_nhd.contiguous();

    TORCH_CHECK(w_in.defined() && w_in.numel() == h_count * head_dim, "Full-row RMSNorm weight must have numel == H * D");
    torch::Tensor w_c = w_in.to(x_nhd.device(), dt);
    if (!w_c.is_contiguous()) w_c = w_c.contiguous();

    torch::Tensor cs_c;
    const float* cs_ptr  = nullptr;
    int64_t b_rope_count = 1;
    int64_t rope_seq_len = seq_len;
    int64_t h_rope_count = 1;
    int eff_rope_mode    = static_cast<int>(rope_mode);
    if (eff_rope_mode != 0 && cos_sin_opt.has_value() && cos_sin_opt->defined() && cos_sin_opt->numel() > 0) {
        cs_c = *cos_sin_opt;
        if (cs_c.scalar_type() != torch::kFloat32) cs_c = cs_c.to(torch::kFloat32);
        if (!cs_c.is_contiguous()) cs_c = cs_c.contiguous();
        cs_ptr       = cs_c.data_ptr<float>();
        b_rope_count = cs_c.size(0);
        rope_seq_len = cs_c.size(1);
        h_rope_count = cs_c.size(2);
    } else {
        eff_rope_mode = 0;
    }

    auto empty_x = torch::empty({0}, x_nhd.options());
    auto empty_w = torch::empty({0}, x_nhd.options().dtype(torch::kFloat32));
    if (!need_dx && !need_dw) {
        return {empty_x, empty_w};
    }

    torch::Tensor dx_out = need_dx ? torch::empty_like(x_nhd) : empty_x;
    torch::Tensor dw_f32 = need_dw
        ? torch::empty({h_count * head_dim}, x_nhd.options().dtype(torch::kFloat32))
        : empty_w;

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_nhd.device().index()).stream();

    launch_full_row_rmsnorm_inv_rope_bwd(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        dz_nhd.data_ptr(),
        x_nhd.data_ptr(),
        w_c.data_ptr(),
        cs_ptr,
        need_dx ? dx_out.data_ptr() : nullptr,
        need_dw ? dw_f32.data_ptr<float>() : nullptr,
        static_cast<float>(eps),
        batch_size,
        seq_len,
        h_count,
        eff_rope_mode,
        b_rope_count,
        rope_seq_offset,
        rope_seq_len,
        h_rope_count
    );

    torch::Tensor dw_ret = empty_w;
    if (need_dw) {
        dw_ret = (w_in.scalar_type() == torch::kFloat32)
            ? dw_f32.reshape(w_in.sizes())
            : dw_f32.to(w_in.scalar_type()).reshape(w_in.sizes());
    }
    return {dx_out, dw_ret};
}

} // namespace host
} // namespace ray_attn
