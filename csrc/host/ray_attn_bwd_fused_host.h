#pragma once

// ============================================================================
// End-to-End Fused Autograd Backward Orchestrators (`D = 64` or `128`)
//
// How the four fused backward entrypoints eliminate saved-activation VRAM:
//   - Forward `autograd.Function`s save ONLY the raw input tensors (`Q_in`,
//     `K_in`, `V_in`), `O_out`, and the `O(S)` FP32 `lse_bhs` vector — zero
//     normalized/rotated `Q_post`/`K_post` copies are retained across layers!
//   - On backward entry, the fused orchestrators replay forward `QKNorm + RoPE`
//     into the transient `g_ws.joint_Q/K/V` scratch arena (~20 us on GPU),
//     execute `ray_attn_bwd_prepass` -> `ray_attn_bwd_dq` -> `ray_attn_bwd_dkv`
//     (reusing gathered brick buffers and router bitmasks via `reuse_bwd_ws`),
//     and finish with fused inverse-RoPE + RMSNorm backward `(dx, dw)`.
//
// Entrypoints in this header:
//   1. `ray_attn_nhd_bwd`                 : Standard `[B, S, H, D]` NHD backward
//   2. `ray_attn_single_stream_fused_bwd` : Single-Stream DiT (Flux single, Qwen,
//                                           Z-Image, Cosmos, Wan) per-head norm+RoPE+gate
//   3. `ray_attn_mmdit_joint_bwd`         : Dual-Stream MMDiT `[Img, Txt]` joint
//                                           per-head norm+RoPE+dual-scatter backward
//   4. `ray_attn_ltx_fused_bwd`           : LTX-Video / LTX-2.3 full-row `[H*D]`
//                                           RMSNorm + 3D RoPE + head-gate backward
// ============================================================================

#include "ray_attn_bwd_core_host.h"

namespace ray_attn {
namespace host {

// ----------------------------------------------------------------------------
// 1. Standard NHD Attention Backward (`Prepass -> dQ -> dKV`)
// ----------------------------------------------------------------------------
inline std::vector<torch::Tensor> ray_attn_nhd_bwd(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor V_nhd,
    torch::Tensor O_nhd,
    torch::Tensor dO_nhd,
    torch::Tensor lse_bhs,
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
    double sem_margin = 1.5,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = true,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 0,
    int64_t rope_seq_offset = 0,
    c10::optional<torch::Tensor> gate_logits = c10::nullopt,
    int64_t mid_mp_slabs = 4,
    int64_t q_win_sb = 128,
    bool need_dq = true,
    bool need_dk = true,
    bool need_dv = true,
    bool need_dgate = true,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool bwd_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false)
{
    c10::cuda::CUDAGuard device_guard(Q_nhd.device());
    bwd_fp8 = bwd_fp8 && device_has_fp8_tc(Q_nhd.device());
    ActiveWorkspaceScope _ws_scope(Q_nhd.device());
    auto& g_ws = active_ws();

    // Phase 1: Compute Softmax `Delta_i = sum_d(dO * O_out)`, un-gated `dO_raw`, and `dGate`.
    auto pre = ray_attn_bwd_prepass(dO_nhd, O_nhd, gate_logits, need_dgate, c10::nullopt, c10::nullopt, 0, Q_nhd.size(3));
    torch::Tensor delta_bhs  = pre[0];
    torch::Tensor do_raw_nhd = pre[1];
    torch::Tensor dgate      = pre[2];

    auto empty_t = torch::empty({0}, Q_nhd.options());
    const bool need_kv_kern = need_dk || need_dv;
    if (!need_dq && !need_kv_kern) {
        return {empty_t, empty_t, empty_t, dgate};
    }

    // Phase 2: Pack optional regional or ragged varlen causal masks into `g_ws.mask_desc_buf`
    // once so both `bwd_dq` and `bwd_dkv` consume the same effective causal/mask arguments.
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_nhd.device().index()).stream();
    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, Q_nhd.device(), Q_nhd.size(0), Q_nhd.size(1),
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );

    // Note: Even when `need_dq == false` (e.g. frozen query projection), `bwd_dq` must still
    // run when sparse multipoles are active so `(dK_mp, dV_mp)` are accumulated for `bwd_dkv`.
    const bool need_mp = need_kv_kern && !dense_mode && use_multipole;
    const bool run_dq  = need_dq || need_mp;

    torch::Tensor dq_out = empty_t;
    c10::optional<torch::Tensor> dk_mp_opt = c10::nullopt;
    c10::optional<torch::Tensor> dv_mp_opt = c10::nullopt;

    // Phase 3: Query-parallel `dQ` + far-field multipole gradient accumulation.
    if (run_dq) {
        auto dq_res = ray_attn_bwd_dq(
            Q_nhd, K_nhd, V_nhd, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, mid_mp_slabs, q_win_sb,
            /*out_seq_len_req=*/0, /*aux_seq_len_req=*/0, /*need_mp_grads=*/need_mp,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        if (need_dq) dq_out = dq_res[0];
        if (need_mp && dq_res[2].numel() > 0) {
            dk_mp_opt = dq_res[2];
            dv_mp_opt = dq_res[3];
        }
    }

    // Phase 4: Key-parallel `dK, dV` via transposed CSR + multipole pullback (`reuse_bwd_ws=run_dq`).
    torch::Tensor dk_out = empty_t;
    torch::Tensor dv_out = empty_t;
    if (need_kv_kern) {
        auto dkv_res = ray_attn_bwd_dkv(
            Q_nhd, K_nhd, V_nhd, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            dk_mp_opt, dv_mp_opt,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            cos_sin_q, cos_sin_k, rope_mode, rope_seq_offset, mid_mp_slabs,
            /*kv_pri_seq_len_req=*/0, /*kv_aux_seq_len_req=*/0, /*reuse_bwd_ws=*/run_dq,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        if (need_dk) dk_out = dkv_res[0];
        if (need_dv) dv_out = dkv_res[1];
    }

    return {dq_out, dk_out, dv_out, dgate};
}

// ----------------------------------------------------------------------------
// 2. Fused Single-Stream DiT Backward (Per-Head QKNorm + RoPE + GQA + Gate)
// ----------------------------------------------------------------------------
inline std::vector<torch::Tensor> ray_attn_single_stream_fused_bwd(
    torch::Tensor Q_in,
    torch::Tensor K_in,
    torch::Tensor V_in,
    torch::Tensor O_nhd,
    torch::Tensor dO_in,
    torch::Tensor lse_bhs,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    int64_t head_dim,
    c10::optional<torch::Tensor> wq = c10::nullopt,
    c10::optional<torch::Tensor> wk = c10::nullopt,
    double eps = 1e-5,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 2,
    int64_t rope_seq_offset = 0,
    c10::optional<torch::Tensor> gate_logits = c10::nullopt,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 0,
    int64_t radius_h = 2,
    int64_t radius_w = 2,
    double sem_margin = 1.4,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = false,
    int64_t mid_mp_slabs = 0,
    int64_t q_win_sb = 128,
    bool need_dq = true,
    bool need_dk = true,
    bool need_dv = true,
    bool need_dwq = true,
    bool need_dwk = true,
    bool need_dgate = true,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool bwd_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false)
{
    c10::cuda::CUDAGuard device_guard(Q_in.device());
    bwd_fp8 = bwd_fp8 && device_has_fp8_tc(Q_in.device());
    ActiveWorkspaceScope _ws_scope(Q_in.device());
    auto& g_ws = active_ws();
    const auto dt = Q_in.scalar_type();

    // Phase 1: Prepass for `Delta`, un-gated `dO_raw`, and epilogue `dGate`.
    auto pre = ray_attn_bwd_prepass(dO_in, O_nhd, gate_logits, need_dgate, c10::nullopt, c10::nullopt, 0, head_dim);
    torch::Tensor delta_bhs  = pre[0];
    torch::Tensor do_raw_nhd = pre[1];
    torch::Tensor dgate      = pre[2];

    auto empty_t = torch::empty({0}, Q_in.options());
    auto empty_w = torch::empty({0}, Q_in.options().dtype(torch::kFloat32));
    const bool need_q_br    = need_dq || (need_dwq && wq.has_value() && wq->defined() && wq->numel() > 0);
    const bool need_k_br    = need_dk || (need_dwk && wk.has_value() && wk->defined() && wk->numel() > 0);
    const bool need_kv_kern = need_k_br || need_dv;
    if (!need_q_br && !need_kv_kern) {
        return {empty_t, empty_t, empty_t, empty_w, empty_w, dgate};
    }

    // Phase 2: Replay forward per-head QKNorm + RoPE from raw `(Q_in, K_in, V_in)` into
    // transient `g_ws.joint_Q/K/V` (~20 us, zero saved activations across transformer blocks).
    torch::Tensor qi = prepare_nhd_view(Q_in, head_dim);
    torch::Tensor ki = prepare_nhd_view(K_in, head_dim);
    torch::Tensor vi = prepare_nhd_view(V_in, head_dim);
    const int64_t batch_size = qi.size(0);
    const int64_t s_tot      = qi.size(1);
    const int64_t h_q_count  = qi.size(2);
    const int64_t h_kv_count = ki.size(2);

    auto q_opts = torch::TensorOptions().device(Q_in.device()).dtype(dt);
    RayAttnWorkspace::ensure_cap(g_ws.joint_Q, batch_size * s_tot * h_q_count  * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.joint_K, batch_size * s_tot * h_kv_count * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.joint_V, batch_size * s_tot * h_kv_count * head_dim, q_opts);
    torch::Tensor jq = g_ws.joint_Q.narrow(0, 0, batch_size * s_tot * h_q_count  * head_dim).view({batch_size, s_tot, h_q_count,  head_dim});
    torch::Tensor jk = g_ws.joint_K.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});
    torch::Tensor jv = g_ws.joint_V.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});

    auto prep_w = [&](const c10::optional<torch::Tensor>& w_opt, int64_t h_cnt, torch::Tensor& holder, bool& per_head) -> const void* {
        per_head = false;
        if (!w_opt.has_value() || !w_opt->defined() || w_opt->numel() == 0) return nullptr;
        holder = *w_opt;
        if (holder.scalar_type() != torch::kFloat32 || holder.device() != qi.device()) {
            holder = holder.to(qi.device(), torch::kFloat32);
        }
        if (!holder.is_contiguous()) holder = holder.contiguous();
        per_head = (holder.numel() == h_cnt * head_dim);
        return holder.data_ptr();
    };

    torch::Tensor wq_c, wk_c;
    bool wq_ph = false, wk_ph = false;
    const void* wq_ptr = prep_w(wq, h_q_count,  wq_c, wq_ph);
    const void* wk_ptr = prep_w(wk, h_kv_count, wk_c, wk_ph);

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = s_tot;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;
    int eff_rope_mode = static_cast<int>(rope_mode);
    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined() && cos_sin_q->numel() > 0) {
        csq_c = *cos_sin_q;
        if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined() && cos_sin_k->numel() > 0) {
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

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_in.device().index()).stream();

    // Passing `mu_K=nullptr, v_scale=nullptr` skips global stats reduction during replay;
    // `ray_attn_bwd_dq` / `ray_attn_bwd_dkv` compute exact per-brick / global stats internally.
    launch_fused_mmdit_qkv_pack_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        qi.data_ptr(), qi.stride(0), qi.stride(1),
        ki.data_ptr(), ki.stride(0), ki.stride(1),
        vi.data_ptr(), vi.stride(0), vi.stride(1),
        nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 0,
        wq_ptr, wq_ph, wk_ptr, wk_ph, nullptr, false, nullptr, false,
        csq_ptr, csk_ptr,
        jq.data_ptr(), jk.data_ptr(), jv.data_ptr(),
        /*mu_K=*/nullptr, /*v_scale=*/nullptr,
        static_cast<float>(eps),
        batch_size, s_tot, 0, h_q_count, h_kv_count,
        eff_rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_kv_rope_count,
        /*smooth_k=*/false
    );

    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, Q_in.device(), batch_size, s_tot,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );

    // Phase 3: Attention backward (`dQ` + `dKV`) on post-RoPE `(jq, jk, jv)` (`rope_mode=0`).
    const bool need_mp = need_kv_kern && !dense_mode && use_multipole;
    const bool run_dq  = need_q_br || need_mp;

    torch::Tensor dq_post;
    c10::optional<torch::Tensor> dk_mp_opt = c10::nullopt;
    c10::optional<torch::Tensor> dv_mp_opt = c10::nullopt;
    if (run_dq) {
        auto dq_res = ray_attn_bwd_dq(
            jq, jk, jv, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            c10::nullopt, c10::nullopt, /*rope_mode=*/0, 0, mid_mp_slabs, q_win_sb,
            0, 0, need_mp,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        dq_post = dq_res[0];
        if (need_mp && dq_res[2].numel() > 0) {
            dk_mp_opt = dq_res[2];
            dv_mp_opt = dq_res[3];
        }
    }

    torch::Tensor dk_post, dv_post;
    if (need_kv_kern) {
        auto dkv_res = ray_attn_bwd_dkv(
            jq, jk, jv, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            dk_mp_opt, dv_mp_opt,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            c10::nullopt, c10::nullopt, /*rope_mode=*/0, 0, mid_mp_slabs,
            0, 0, /*reuse_bwd_ws=*/run_dq,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        dk_post = dkv_res[0];
        dv_post = dkv_res[1];
    }

    // Phase 4: Fused inverse-RoPE + per-head RMSNorm backward back to raw `(Q_in, K_in)` shapes.
    c10::optional<torch::Tensor> eff_cs_k = (cos_sin_k.has_value() && cos_sin_k->defined() && cos_sin_k->numel() > 0)
        ? cos_sin_k
        : cos_sin_q;

    torch::Tensor dq_in = empty_t, dw_q = empty_w;
    if (need_q_br) {
        auto qb = ray_attn_per_head_rmsnorm_rope_bwd(
            dq_post, Q_in, head_dim, wq, cos_sin_q, eps,
            /*cs_s_start=*/0, /*s_tot_cs_req=*/s_tot, eff_rope_mode, rope_seq_offset, need_dq, need_dwq
        );
        dq_in = qb[0];
        dw_q  = qb[1];
    }

    torch::Tensor dk_in = empty_t, dw_k = empty_w;
    if (need_k_br) {
        auto kb = ray_attn_per_head_rmsnorm_rope_bwd(
            dk_post, K_in, head_dim, wk, eff_cs_k, eps,
            /*cs_s_start=*/0, /*s_tot_cs_req=*/s_tot, eff_rope_mode, rope_seq_offset, need_dk, need_dwk
        );
        dk_in = kb[0];
        dw_k  = kb[1];
    }

    torch::Tensor dv_in = need_dv ? dv_post.reshape(V_in.sizes()) : empty_t;
    return {dq_in, dk_in, dv_in, dw_q, dw_k, dgate};
}

// ----------------------------------------------------------------------------
// 3. Fused Dual-Stream MMDiT `[Img, Txt]` Joint Backward
// ----------------------------------------------------------------------------
inline std::vector<torch::Tensor> ray_attn_mmdit_joint_bwd(
    torch::Tensor Q_img,
    torch::Tensor K_img,
    torch::Tensor V_img,
    torch::Tensor Q_txt,
    torch::Tensor K_txt,
    torch::Tensor V_txt,
    torch::Tensor O_img,
    c10::optional<torch::Tensor> O_txt,
    torch::Tensor dO_img,
    c10::optional<torch::Tensor> dO_txt,
    torch::Tensor lse_bhs,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    int64_t head_dim,
    c10::optional<torch::Tensor> wq_img = c10::nullopt,
    c10::optional<torch::Tensor> wk_img = c10::nullopt,
    c10::optional<torch::Tensor> wq_txt = c10::nullopt,
    c10::optional<torch::Tensor> wk_txt = c10::nullopt,
    double eps = 1e-6,
    bool need_txt_out = true,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 0,
    int64_t rope_seq_offset = 0,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 0,
    int64_t radius_h = 2,
    int64_t radius_w = 2,
    double sem_margin = 1.4,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = false,
    int64_t mid_mp_slabs = 0,
    int64_t q_win_sb = 128,
    bool need_dqi = true,
    bool need_dki = true,
    bool need_dvi = true,
    bool need_dqt = true,
    bool need_dkt = true,
    bool need_dvt = true,
    bool need_dwqi = true,
    bool need_dwki = true,
    bool need_dwqt = true,
    bool need_dwkt = true,
    bool bwd_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt)
{
    c10::cuda::CUDAGuard device_guard(Q_img.device());
    bwd_fp8 = bwd_fp8 && device_has_fp8_tc(Q_img.device());
    ActiveWorkspaceScope _ws_scope(Q_img.device());
    auto& g_ws = active_ws();
    const auto dt = Q_img.scalar_type();

    torch::Tensor qi = prepare_nhd_view(Q_img, head_dim);
    torch::Tensor ki = prepare_nhd_view(K_img, head_dim);
    torch::Tensor vi = prepare_nhd_view(V_img, head_dim);
    torch::Tensor qt = prepare_nhd_view(Q_txt, head_dim);
    torch::Tensor kt = prepare_nhd_view(K_txt, head_dim);
    torch::Tensor vt = prepare_nhd_view(V_txt, head_dim);

    const int64_t batch_size = qi.size(0);
    const int64_t s_img      = qi.size(1);
    const int64_t s_txt      = qt.size(1);
    const int64_t s_tot      = s_img + s_txt;
    const int64_t h_q_count  = qi.size(2);
    const int64_t h_kv_count = ki.size(2);

    // Phase 1: Joint `[Img, Txt]` prepass. When `need_txt_out == false` (final MMDiT
    // layer where `O_txt` was skipped), passing `s_aux_total = s_txt` zero-fills the
    // `[s_img .. s_tot)` text suffix of `Delta` and `dO_raw` without allocating `O_txt`.
    c10::optional<torch::Tensor> eff_o_txt  = need_txt_out ? O_txt  : c10::nullopt;
    c10::optional<torch::Tensor> eff_do_txt = need_txt_out ? dO_txt : c10::nullopt;
    if (need_txt_out && eff_o_txt.has_value() && eff_o_txt->defined() && eff_o_txt->numel() > 0) {
        if (!eff_do_txt.has_value() || !eff_do_txt->defined() || eff_do_txt->numel() == 0) {
            eff_do_txt = torch::zeros_like(*eff_o_txt);
        }
    }

    auto pre = ray_attn_bwd_prepass(
        dO_img, O_img, c10::nullopt, false, eff_do_txt, eff_o_txt, need_txt_out ? 0 : s_txt, head_dim
    );
    torch::Tensor delta_bhs  = pre[0];
    torch::Tensor do_raw_nhd = pre[1];

    auto empty_t = torch::empty({0}, Q_img.options());
    auto empty_w = torch::empty({0}, Q_img.options().dtype(torch::kFloat32));

    const bool has_wqi = (wq_img.has_value() && wq_img->defined() && wq_img->numel() > 0);
    const bool has_wki = (wk_img.has_value() && wk_img->defined() && wk_img->numel() > 0);
    const bool has_wqt = (wq_txt.has_value() && wq_txt->defined() && wq_txt->numel() > 0);
    const bool has_wkt = (wk_txt.has_value() && wk_txt->defined() && wk_txt->numel() > 0);

    const bool need_qi_br = need_dqi || (need_dwqi && has_wqi);
    const bool need_qt_br = need_txt_out && (need_dqt || (need_dwqt && has_wqt));
    const bool need_ki_br = need_dki || (need_dwki && has_wki);
    const bool need_kt_br = need_dkt || (need_dwkt && has_wkt);

    const bool need_q_any   = need_qi_br || need_qt_br;
    const bool need_kv_kern = need_ki_br || need_kt_br || need_dvi || need_dvt;
    if (!need_q_any && !need_kv_kern) {
        return {empty_t, empty_t, empty_t, empty_t, empty_t, empty_t, empty_w, empty_w, empty_w, empty_w};
    }

    // Phase 2: Replay dual-stream `[Img, Txt]` QKNorm + RoPE pack into `g_ws.joint_Q/K/V`.
    auto q_opts = torch::TensorOptions().device(Q_img.device()).dtype(dt);
    RayAttnWorkspace::ensure_cap(g_ws.joint_Q, batch_size * s_tot * h_q_count  * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.joint_K, batch_size * s_tot * h_kv_count * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.joint_V, batch_size * s_tot * h_kv_count * head_dim, q_opts);
    torch::Tensor jq = g_ws.joint_Q.narrow(0, 0, batch_size * s_tot * h_q_count  * head_dim).view({batch_size, s_tot, h_q_count,  head_dim});
    torch::Tensor jk = g_ws.joint_K.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});
    torch::Tensor jv = g_ws.joint_V.narrow(0, 0, batch_size * s_tot * h_kv_count * head_dim).view({batch_size, s_tot, h_kv_count, head_dim});

    auto prep_w = [&](const c10::optional<torch::Tensor>& w_opt, int64_t h_cnt, torch::Tensor& holder, bool& per_head) -> const void* {
        per_head = false;
        if (!w_opt.has_value() || !w_opt->defined() || w_opt->numel() == 0) return nullptr;
        holder = *w_opt;
        if (holder.scalar_type() != torch::kFloat32 || holder.device() != qi.device()) {
            holder = holder.to(qi.device(), torch::kFloat32);
        }
        if (!holder.is_contiguous()) holder = holder.contiguous();
        per_head = (holder.numel() == h_cnt * head_dim);
        return holder.data_ptr();
    };

    torch::Tensor wqi_c, wki_c, wqt_c, wkt_c;
    bool wqi_ph = false, wki_ph = false, wqt_ph = false, wkt_ph = false;
    const void* wqi_ptr = prep_w(wq_img, h_q_count,  wqi_c, wqi_ph);
    const void* wki_ptr = prep_w(wk_img, h_kv_count, wki_c, wki_ph);
    const void* wqt_ptr = prep_w(wq_txt, h_q_count,  wqt_c, wqt_ph);
    const void* wkt_ptr = prep_w(wk_txt, h_kv_count, wkt_c, wkt_ph);

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = s_tot;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;
    int eff_rope_mode = static_cast<int>(rope_mode);
    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined() && cos_sin_q->numel() > 0) {
        csq_c = *cos_sin_q;
        if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined() && cos_sin_k->numel() > 0) {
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

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_img.device().index()).stream();

    launch_fused_mmdit_qkv_pack_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        qi.data_ptr(), qi.stride(0), qi.stride(1),
        ki.data_ptr(), ki.stride(0), ki.stride(1),
        vi.data_ptr(), vi.stride(0), vi.stride(1),
        qt.data_ptr(), qt.stride(0), qt.stride(1),
        kt.data_ptr(), kt.stride(0), kt.stride(1),
        vt.data_ptr(), vt.stride(0), vt.stride(1),
        wqi_ptr, wqi_ph, wki_ptr, wki_ph, wqt_ptr, wqt_ph, wkt_ptr, wkt_ph,
        csq_ptr, csk_ptr,
        jq.data_ptr(), jk.data_ptr(), jv.data_ptr(),
        /*mu_K=*/nullptr, /*v_scale=*/nullptr,
        static_cast<float>(eps),
        batch_size, s_img, s_txt, h_q_count, h_kv_count,
        eff_rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_kv_rope_count,
        /*smooth_k=*/false
    );

    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, Q_img.device(), batch_size, s_tot,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, /*token_causal_qk=*/c10::nullopt, /*is_varlen=*/false,
        /*in_causal_span=*/0, /*in_causal_prefix=*/0, /*in_causal_vid_end=*/0,
        eff_span, eff_pref, eff_vend
    );

    // Phase 3: Joint attention backward with zero-copy dual `[Img, Txt]` scatter
    // (`out_seq_len_req = s_img`, `aux_seq_len_req = s_txt` directly from kernel epilogues).
    const bool need_mp = need_kv_kern && !dense_mode && use_multipole;
    const bool run_dq  = need_q_any || need_mp;

    torch::Tensor dq_img_post, dq_txt_post;
    c10::optional<torch::Tensor> dk_mp_opt = c10::nullopt;
    c10::optional<torch::Tensor> dv_mp_opt = c10::nullopt;
    if (run_dq) {
        auto dq_res = ray_attn_bwd_dq(
            jq, jk, jv, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            c10::nullopt, c10::nullopt, /*rope_mode=*/0, 0, mid_mp_slabs, q_win_sb,
            s_img, need_txt_out ? s_txt : 0, need_mp,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        dq_img_post = dq_res[0];
        dq_txt_post = dq_res[1];
        if (need_mp && dq_res[2].numel() > 0) {
            dk_mp_opt = dq_res[2];
            dv_mp_opt = dq_res[3];
        }
    }

    torch::Tensor dk_img_post, dv_img_post, dk_txt_post, dv_txt_post;
    if (need_kv_kern) {
        auto dkv_res = ray_attn_bwd_dkv(
            jq, jk, jv, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            dk_mp_opt, dv_mp_opt,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            c10::nullopt, c10::nullopt, /*rope_mode=*/0, 0, mid_mp_slabs,
            s_img, s_txt, /*reuse_bwd_ws=*/run_dq,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        dk_img_post = dkv_res[0];
        dv_img_post = dkv_res[1];
        dk_txt_post = dkv_res[2];
        dv_txt_post = dkv_res[3];
    }

    // Phase 4: Stream-specific inverse-RoPE + per-head RMSNorm backward (`cs_s_start = s_img` for Txt).
    c10::optional<torch::Tensor> eff_cs_k = (cos_sin_k.has_value() && cos_sin_k->defined() && cos_sin_k->numel() > 0)
        ? cos_sin_k
        : cos_sin_q;

    torch::Tensor dq_img = empty_t, dwq_img = empty_w;
    if (need_qi_br) {
        auto r = ray_attn_per_head_rmsnorm_rope_bwd(
            dq_img_post, Q_img, head_dim, wq_img, cos_sin_q, eps,
            /*cs_s_start=*/0, /*s_tot_cs_req=*/s_tot, eff_rope_mode, rope_seq_offset, need_dqi, need_dwqi
        );
        dq_img  = r[0];
        dwq_img = r[1];
    }

    torch::Tensor dk_img = empty_t, dwk_img = empty_w;
    if (need_ki_br) {
        auto r = ray_attn_per_head_rmsnorm_rope_bwd(
            dk_img_post, K_img, head_dim, wk_img, eff_cs_k, eps,
            /*cs_s_start=*/0, /*s_tot_cs_req=*/s_tot, eff_rope_mode, rope_seq_offset, need_dki, need_dwki
        );
        dk_img  = r[0];
        dwk_img = r[1];
    }

    torch::Tensor dq_txt = empty_t, dwq_txt = empty_w;
    if (need_qt_br) {
        auto r = ray_attn_per_head_rmsnorm_rope_bwd(
            dq_txt_post, Q_txt, head_dim, wq_txt, cos_sin_q, eps,
            /*cs_s_start=*/s_img, /*s_tot_cs_req=*/s_tot, eff_rope_mode, rope_seq_offset, need_dqt, need_dwqt
        );
        dq_txt  = r[0];
        dwq_txt = r[1];
    } else if (!need_txt_out) {
        // When `need_txt_out == false`, PyTorch autograd still expects defined zero tensors
        // if `Q_txt` or `wq_txt` had `requires_grad == True`.
        if (need_dqt) dq_txt = torch::zeros_like(Q_txt);
        if (need_dwqt && has_wqt) dwq_txt = torch::zeros_like(*wq_txt);
    }

    torch::Tensor dk_txt = empty_t, dwk_txt = empty_w;
    if (need_kt_br) {
        auto r = ray_attn_per_head_rmsnorm_rope_bwd(
            dk_txt_post, K_txt, head_dim, wk_txt, eff_cs_k, eps,
            /*cs_s_start=*/s_img, /*s_tot_cs_req=*/s_tot, eff_rope_mode, rope_seq_offset, need_dkt, need_dwkt
        );
        dk_txt  = r[0];
        dwk_txt = r[1];
    }

    torch::Tensor dv_img = need_dvi ? dv_img_post.reshape(V_img.sizes()) : empty_t;
    torch::Tensor dv_txt = need_dvt ? dv_txt_post.reshape(V_txt.sizes()) : empty_t;

    return {dq_img, dk_img, dv_img, dq_txt, dk_txt, dv_txt, dwq_img, dwk_img, dwq_txt, dwk_txt};
}

// ----------------------------------------------------------------------------
// 4. Fused LTX Full-Row `[H*D]` QKNorm + 3D RoPE + HeadGate Backward
// ----------------------------------------------------------------------------
inline std::vector<torch::Tensor> ray_attn_ltx_fused_bwd(
    torch::Tensor Q_nhd,
    torch::Tensor K_nhd,
    torch::Tensor V_nhd,
    torch::Tensor wq,
    torch::Tensor wk,
    torch::Tensor O_nhd,
    torch::Tensor dO_nhd,
    torch::Tensor lse_bhs,
    torch::Tensor brick_to_seq,
    torch::Tensor brick_valid_count,
    torch::Tensor brick_coords,
    c10::optional<torch::Tensor> cos_sin_q = c10::nullopt,
    c10::optional<torch::Tensor> cos_sin_k = c10::nullopt,
    int64_t rope_mode = 1,
    int64_t rope_seq_offset = 0,
    double eps = 1e-5,
    c10::optional<torch::Tensor> gate_logits = c10::nullopt,
    double sm_scale = 0.0,
    bool dense_mode = false,
    bool use_multipole = true,
    bool smooth_k = true,
    bool adaptive_heads = true,
    int64_t radius_t = 1,
    int64_t radius_h = 1,
    int64_t radius_w = 1,
    double sem_margin = 1.5,
    int64_t max_active_bricks = 0,
    bool keep_temporal_anchors = true,
    int64_t mid_mp_slabs = 4,
    int64_t q_win_sb = 128,
    bool need_dq = true,
    bool need_dk = true,
    bool need_dv = true,
    bool need_dwq = true,
    bool need_dwk = true,
    bool need_dgate = true,
    int64_t causal_span = 0,
    int64_t causal_prefix = 0,
    int64_t causal_vid_end = 0,
    bool bwd_fp8 = false,
    c10::optional<torch::Tensor> region_ids = c10::nullopt,
    c10::optional<torch::Tensor> region_allow_bits = c10::nullopt,
    c10::optional<torch::Tensor> token_causal_qk = c10::nullopt,
    bool is_varlen = false)
{
    c10::cuda::CUDAGuard device_guard(Q_nhd.device());
    bwd_fp8 = bwd_fp8 && device_has_fp8_tc(Q_nhd.device());
    ActiveWorkspaceScope _ws_scope(Q_nhd.device());
    auto& g_ws = active_ws();
    if (!Q_nhd.is_contiguous()) Q_nhd = Q_nhd.contiguous();
    if (!K_nhd.is_contiguous()) K_nhd = K_nhd.contiguous();
    if (!V_nhd.is_contiguous()) V_nhd = V_nhd.contiguous();

    const auto dt = Q_nhd.scalar_type();
    const int64_t batch_size = Q_nhd.size(0);
    const int64_t seq_len    = Q_nhd.size(1);
    const int64_t h_q_count  = Q_nhd.size(2);
    const int64_t h_kv_count = K_nhd.size(2);
    const int64_t head_dim   = Q_nhd.size(3);

    // Phase 1: Prepass for `Delta`, un-gated `dO_raw`, and LTX head-gate `dGate`.
    auto pre = ray_attn_bwd_prepass(dO_nhd, O_nhd, gate_logits, need_dgate, c10::nullopt, c10::nullopt, 0, head_dim);
    torch::Tensor delta_bhs  = pre[0];
    torch::Tensor do_raw_nhd = pre[1];
    torch::Tensor dgate      = pre[2];

    auto empty_t = torch::empty({0}, Q_nhd.options());
    auto empty_w = torch::empty({0}, Q_nhd.options().dtype(torch::kFloat32));

    const bool need_q_br    = need_dq || need_dwq;
    const bool need_k_br    = need_dk || need_dwk;
    const bool need_kv_kern = need_k_br || need_dv;
    if (!need_q_br && !need_kv_kern) {
        return {empty_t, empty_t, empty_t, empty_w, empty_w, dgate};
    }

    torch::Tensor wq_c = wq.to(Q_nhd.device(), dt).contiguous();
    torch::Tensor wk_c = wk.to(K_nhd.device(), dt).contiguous();

    const void* csq_ptr = nullptr;
    const void* csk_ptr = nullptr;
    int64_t b_rope_count    = 1;
    int64_t rope_seq_len    = seq_len;
    int64_t h_q_rope_count  = 1;
    int64_t h_kv_rope_count = 1;
    torch::Tensor csq_c, csk_c;
    int eff_rope_mode = static_cast<int>(rope_mode);
    if (eff_rope_mode != 0 && cos_sin_q.has_value() && cos_sin_q->defined() && cos_sin_q->numel() > 0) {
        csq_c = *cos_sin_q;
        if (csq_c.scalar_type() != torch::kFloat32) csq_c = csq_c.to(torch::kFloat32);
        if (!csq_c.is_contiguous()) csq_c = csq_c.contiguous();
        csq_ptr        = csq_c.data_ptr();
        b_rope_count   = csq_c.size(0);
        rope_seq_len   = csq_c.size(1);
        h_q_rope_count = csq_c.size(2);
        if (cos_sin_k.has_value() && cos_sin_k->defined() && cos_sin_k->numel() > 0) {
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

    // Phase 2: Replay forward full-row `[H*D]` RMSNorm + 3D RoPE into `g_ws.joint_Q/K`
    // (`V_in=nullptr` skips global stats reduction during replay).
    auto q_opts = torch::TensorOptions().device(Q_nhd.device()).dtype(dt);
    RayAttnWorkspace::ensure_cap(g_ws.joint_Q, batch_size * seq_len * h_q_count  * head_dim, q_opts);
    RayAttnWorkspace::ensure_cap(g_ws.joint_K, batch_size * seq_len * h_kv_count * head_dim, q_opts);
    torch::Tensor q_post = g_ws.joint_Q.narrow(0, 0, batch_size * seq_len * h_q_count  * head_dim).view({batch_size, seq_len, h_q_count,  head_dim});
    torch::Tensor k_post = g_ws.joint_K.narrow(0, 0, batch_size * seq_len * h_kv_count * head_dim).view({batch_size, seq_len, h_kv_count, head_dim});

    int scalar_code = (dt == torch::kFloat16) ? 0 : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Q_nhd.device().index()).stream();

    launch_fused_rmsnorm_rope_qk_stats(
        reinterpret_cast<void*>(stream),
        scalar_code,
        static_cast<int>(head_dim),
        Q_nhd.data_ptr(), K_nhd.data_ptr(), /*V_in=*/nullptr,
        wq_c.data_ptr(), wk_c.data_ptr(),
        csq_ptr, csk_ptr, 2, 2,
        q_post.data_ptr(), k_post.data_ptr(),
        /*mu_K=*/nullptr, /*v_scale=*/nullptr,
        static_cast<float>(eps),
        batch_size, seq_len, h_q_count, h_kv_count,
        eff_rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_kv_rope_count,
        /*smooth_k=*/false
    );

    int64_t eff_span = 0, eff_pref = 0, eff_vend = 0;
    prepare_runtime_mask_args(
        g_ws, stream, Q_nhd.device(), batch_size, seq_len,
        brick_to_seq, brick_valid_count,
        region_ids, region_allow_bits, token_causal_qk, is_varlen,
        causal_span, causal_prefix, causal_vid_end,
        eff_span, eff_pref, eff_vend
    );

    // Phase 3: Attention backward (`dQ` + `dKV`) on post-RoPE `(q_post, k_post, V_nhd)`.
    const bool need_mp = need_kv_kern && !dense_mode && use_multipole;
    const bool run_dq  = need_q_br || need_mp;

    torch::Tensor dq_post;
    c10::optional<torch::Tensor> dk_mp_opt = c10::nullopt;
    c10::optional<torch::Tensor> dv_mp_opt = c10::nullopt;
    if (run_dq) {
        auto dq_res = ray_attn_bwd_dq(
            q_post, k_post, V_nhd, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            c10::nullopt, c10::nullopt, /*rope_mode=*/0, 0, mid_mp_slabs, q_win_sb,
            0, 0, need_mp,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        dq_post = dq_res[0];
        if (need_mp && dq_res[2].numel() > 0) {
            dk_mp_opt = dq_res[2];
            dv_mp_opt = dq_res[3];
        }
    }

    torch::Tensor dk_post, dv_out = empty_t;
    if (need_kv_kern) {
        auto dkv_res = ray_attn_bwd_dkv(
            q_post, k_post, V_nhd, do_raw_nhd, lse_bhs, delta_bhs,
            brick_to_seq, brick_valid_count, brick_coords,
            dk_mp_opt, dv_mp_opt,
            sm_scale, dense_mode, use_multipole, smooth_k, adaptive_heads,
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors,
            c10::nullopt, c10::nullopt, /*rope_mode=*/0, 0, mid_mp_slabs,
            0, 0, /*reuse_bwd_ws=*/run_dq,
            eff_span, eff_pref, eff_vend, bwd_fp8
        );
        dk_post = dkv_res[0];
        if (need_dv) dv_out = dkv_res[1];
    }

    // Phase 4: Full-row `[H*D]` inverse-RoPE + RMSNorm backward `(dq_in, dw_q)` and `(dk_in, dw_k)`.
    c10::optional<torch::Tensor> eff_cs_k = (cos_sin_k.has_value() && cos_sin_k->defined() && cos_sin_k->numel() > 0)
        ? cos_sin_k
        : cos_sin_q;

    torch::Tensor dq_in = empty_t, dw_q = empty_w;
    if (need_q_br) {
        auto qb = ray_attn_full_row_rmsnorm_rope_bwd(
            dq_post, Q_nhd, wq, cos_sin_q, eps, eff_rope_mode, rope_seq_offset, need_dq, need_dwq
        );
        dq_in = qb[0];
        dw_q  = qb[1];
    }

    torch::Tensor dk_in = empty_t, dw_k = empty_w;
    if (need_k_br) {
        auto kb = ray_attn_full_row_rmsnorm_rope_bwd(
            dk_post, K_nhd, wk, eff_cs_k, eps, eff_rope_mode, rope_seq_offset, need_dk, need_dwk
        );
        dk_in = kb[0];
        dw_k  = kb[1];
    }

    return {dq_in, dk_in, dv_out, dw_q, dw_k, dgate};
}

} // namespace host
} // namespace ray_attn
