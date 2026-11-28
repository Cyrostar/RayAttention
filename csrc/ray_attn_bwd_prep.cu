// ============================================================================
// Parallel CUDA Translation Unit: Backward Prepass, CSR Transpose, & Orchestration
//
// Owns host launchers and end-to-end pipeline sequencing for `csrc/cuda/ray_attn_bwd_prep.cuh`:
//   1. `launch_ray_attn_bwd_prepass` : computes `Delta_i = sum_d(dO * O)`, un-gated `dO_raw`, and `dGate`.
//   2. `launch_ray_attn_bwd_dq`      : gathers `Q, dO, K, V` bricks (+ Tier-1/Tier-2 multipoles),
//                                      routes active vs skipped lists, dispatches `bwd_dq` MMA
//                                      (`BF16` or `WHT+FP8`), and pulls back Tier-2 macro gradients.
//   3. `launch_ray_attn_bwd_dkv`     : reuses `bwd_dq` workspace when valid, builds deterministic
//                                      bitonic-sorted transposed CSR `(h_q, m_sb)` edges per KV brick,
//                                      and dispatches symmetric 8-warp `bwd_dkv` MMA (`BF16` or `WHT+FP8`).
//   4. `launch_per_head_rmsnorm_inv_rope_bwd` / `launch_full_row_rmsnorm_inv_rope_bwd`
//                                    : fused inverse-RoPE + RMSNorm parameter/input backward.
// ============================================================================

#include "ray_attn_kernels.h"
#include "cuda/ray_attn_cu_internal.h"
#include "cuda/ray_attn_bwd_prep.cuh"

using namespace ray_attn;

namespace {

template <typename data_t, int D>
void dispatch_ray_attn_bwd_dq_pipeline(
    cudaStream_t stream,
    int scalar_type_code,
    const void* Q_nhd,
    const void* K_nhd,
    const void* V_nhd,
    const void* dO_raw_nhd,
    const float* lse_bhs,
    const float* delta_bhs,
    const void* cos_sin_q,
    const void* cos_sin_k,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    float* mu_K,
    float* v_scale,
    void* Q_sb,
    void* dO_sb,
    float* lse_sb,
    float* delta_sb,
    void* K_brk,
    void* V_brk,
    void* Q_bar,
    void* K_bar,
    void* K_mp_t,
    void* V_mp_t,
    float* mp_log2w,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    void* dq_pri_nhd,
    void* dq_aux_nhd,
    float* dK_mp_f32,
    float* dV_mp_f32,
    float sm_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t out_seq_len,
    int64_t aux_seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_q_sb,
    int64_t q_win_sb,
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks,
    int64_t active_stride,
    int64_t skipped_stride,
    bool dense_mode,
    bool use_multipole,
    bool use_macro,
    int mid_mp_slabs,
    bool smooth_k,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    float* q_fp8_sc,
    float* kv_fp8_sc,
    bool bwd_fp8)
{
    constexpr int KV_THREADS = 2 * D;

    const int64_t total_hq  = batch_size * h_q_count;
    const int64_t total_hkv = batch_size * h_kv_count;
    const bool causal_dense    = (dense_mode && causal_span != 0);
    const bool need_centroids  = !dense_mode;
    const bool need_multipoles = (!dense_mode && use_multipole);
    const bool need_mu_k       = (need_centroids || bwd_fp8) && smooth_k && (mu_K != nullptr);

    if (need_mu_k) {
        cu::launch_head_stats_1d_bwd(
            stream, scalar_type_code, D, K_nhd, V_nhd, cos_sin_k, mu_K, v_scale,
            total_hkv, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride, smooth_k,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
        );
    }

    uint8_t* kw_ptr    = static_cast<uint8_t*>(K_brk);
    uint8_t* kt_ptr    = kw_ptr + total_hkv * num_kv_bricks * BLOCK_N * D;
    uint8_t* vw_ptr    = static_cast<uint8_t*>(V_brk);
    float*   kw_sc_ptr = kv_fp8_sc;
    float*   vw_sc_ptr = bwd_fp8 ? (kw_sc_ptr + total_hkv * num_kv_bricks * BLOCK_N) : nullptr;
    float*   kb_sc_ptr = bwd_fp8 ? (vw_sc_ptr + total_hkv * num_kv_bricks * BLOCK_N) : nullptr;

    dim3 kv_grid(static_cast<unsigned int>(num_kv_bricks), static_cast<unsigned int>(total_hkv));
    if (bwd_fp8) {
        cu::launch_bwd_gather_kv_fp8(
            stream, scalar_type_code, D, kv_grid,
            K_nhd, V_nhd, cos_sin_k, brick_to_seq, brick_valid, need_mu_k ? mu_K : nullptr,
            kw_ptr, kt_ptr, vw_ptr, kw_sc_ptr, vw_sc_ptr, kb_sc_ptr,
            K_bar, K_mp_t, V_mp_t, mp_log2w,
            sm_scale, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride,
            num_kv_bricks, mp_stride_bricks, need_centroids, need_multipoles,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
        );
    } else {
        gather_bwd_kv_bricks_nhd_kernel<data_t, D><<<kv_grid, KV_THREADS, 0, stream>>>(
            static_cast<const data_t*>(K_nhd),
            static_cast<const data_t*>(V_nhd),
            static_cast<const float*>(cos_sin_k),
            brick_to_seq, brick_valid,
            (need_centroids && smooth_k) ? mu_K : nullptr,
            static_cast<data_t*>(K_brk), static_cast<data_t*>(V_brk),
            static_cast<__half*>(K_bar),
            static_cast<data_t*>(K_mp_t), static_cast<data_t*>(V_mp_t), mp_log2w,
            sm_scale, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride,
            num_kv_bricks, mp_stride_bricks, need_centroids, need_multipoles,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
        );
    }

    const bool eff_macro = (need_multipoles && use_macro && num_macro_groups > 0 && mid_mp_slabs > 0);
    if (eff_macro) {
        dim3 m_grid(static_cast<unsigned int>(num_macro_groups), static_cast<unsigned int>(total_hkv));
        build_bwd_macro_multipoles_kernel<data_t, D><<<m_grid, D, 0, stream>>>(
            static_cast<data_t*>(K_mp_t), static_cast<data_t*>(V_mp_t), mp_log2w,
            num_kv_bricks, num_macro_groups, mp_stride_bricks
        );
    }

    if (need_multipoles && dK_mp_f32 != nullptr && dV_mp_f32 != nullptr) {
        size_t mp_bytes = static_cast<size_t>(total_hkv * mp_stride_bricks * 4 * D) * sizeof(float);
        cudaMemsetAsync(dK_mp_f32, 0, mp_bytes, stream);
        cudaMemsetAsync(dV_mp_f32, 0, mp_bytes, stream);
    }

    if (bwd_fp8) {
        cu::ensure_bwd_dq_fp8_smem(scalar_type_code, D);
    } else {
        cu::ensure_bwd_dq_bf16_smem(scalar_type_code, D);
    }

    const int64_t step_q_sb = (q_win_sb > 0 && q_win_sb < num_q_sb) ? q_win_sb : num_q_sb;

    for (int64_t m_sb_start = 0; m_sb_start < num_q_sb; m_sb_start += step_q_sb) {
        const int64_t cur_q_sb = (m_sb_start + step_q_sb <= num_q_sb) ? step_q_sb : (num_q_sb - m_sb_start);

        uint8_t* qw_ptr    = static_cast<uint8_t*>(Q_sb);
        uint8_t* qt_ptr    = qw_ptr + total_hq * cur_q_sb * BLOCK_M * D;
        uint8_t* dow_ptr   = static_cast<uint8_t*>(dO_sb);
        uint8_t* dot_ptr   = dow_ptr + total_hq * cur_q_sb * BLOCK_M * D;
        float*   qw_sc_ptr = q_fp8_sc;
        float*   dw_sc_ptr = bwd_fp8 ? (qw_sc_ptr + total_hq * cur_q_sb * BLOCK_M) : nullptr;
        float*   qs_sc_ptr = bwd_fp8 ? (dw_sc_ptr + total_hq * cur_q_sb * BLOCK_M) : nullptr;
        float*   ds_sc_ptr = bwd_fp8 ? (qs_sc_ptr + total_hq * cur_q_sb * 2)       : nullptr;

        dim3 q_grid(static_cast<unsigned int>(cur_q_sb), static_cast<unsigned int>(total_hq));
        if (bwd_fp8) {
            cu::launch_bwd_gather_q_do_fp8(
                stream, scalar_type_code, D, q_grid,
                Q_nhd, dO_raw_nhd, cos_sin_q, lse_bhs, delta_bhs, brick_to_seq, need_mu_k ? mu_K : nullptr,
                qw_ptr, qt_ptr, dow_ptr, dot_ptr, qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr,
                lse_sb, delta_sb, Q_bar,
                sm_scale, seq_len, lse_seq_len, h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride,
                m_sb_start, cur_q_sb, need_centroids,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start
            );
        } else {
            gather_bwd_q_do_superbricks_nhd_kernel<data_t, D><<<q_grid, CTA_THREADS, 0, stream>>>(
                static_cast<const data_t*>(Q_nhd),
                static_cast<const data_t*>(dO_raw_nhd),
                static_cast<const float*>(cos_sin_q),
                lse_bhs, delta_bhs, brick_to_seq,
                static_cast<data_t*>(Q_sb), static_cast<data_t*>(dO_sb),
                lse_sb, delta_sb, static_cast<__half*>(Q_bar),
                sm_scale, seq_len, lse_seq_len, h_q_count, h_q_stride,
                m_sb_start, cur_q_sb, need_centroids,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start
            );
        }

        cu::route_q_window_bwd(
            stream, D, Q_bar, K_bar, brick_coords, brick_valid, brick_to_seq,
            S_coarse, head_importance, active_indices, skipped_indices, brick_counts,
            batch_size, h_q_count, h_kv_count, m_sb_start, cur_q_sb, num_kv_bricks,
            active_stride, skipped_stride, causal_dense, dense_mode, adaptive_heads,
            eff_macro ? mid_mp_slabs : 0, radius_t, radius_h, radius_w,
            sem_margin, max_active_bricks, keep_temporal_anchors,
            causal_span, causal_prefix, causal_vid_end
        );

        const bool is_pure_dense = (dense_mode && !causal_dense);
        const bool eff_mp        = (!causal_dense && use_multipole);

        if (bwd_fp8) {
            cu::launch_bwd_dq_fp8_step(
                stream, scalar_type_code, D, q_grid,
                qw_ptr, qt_ptr, dow_ptr, dot_ptr, qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr,
                lse_sb, delta_sb, kw_ptr, kt_ptr, vw_ptr, kw_sc_ptr, vw_sc_ptr, kb_sc_ptr,
                K_mp_t, V_mp_t, mp_log2w, brick_to_seq, brick_valid,
                active_indices, skipped_indices, brick_counts, cos_sin_q,
                dq_pri_nhd, dq_aux_nhd, dK_mp_f32, dV_mp_f32, sm_scale,
                static_cast<int32_t>(seq_len), static_cast<int32_t>(out_seq_len), static_cast<int32_t>(aux_seq_len),
                static_cast<int32_t>(h_q_count), static_cast<int32_t>(h_q_stride), static_cast<int32_t>(h_kv_count),
                static_cast<int32_t>(m_sb_start), static_cast<int32_t>(cur_q_sb),
                static_cast<int32_t>(num_kv_bricks), static_cast<int32_t>(mp_stride_bricks),
                static_cast<int32_t>(active_stride), static_cast<int32_t>(skipped_stride),
                static_cast<int32_t>(rope_mode), static_cast<int32_t>(b_rope_count),
                static_cast<int32_t>(rope_seq_offset), static_cast<int32_t>(rope_seq_len),
                static_cast<int32_t>(h_q_rope_count), static_cast<int32_t>(h_q_rope_start),
                causal_span, causal_prefix, causal_vid_end,
                is_pure_dense, eff_mp
            );
        } else {
            cu::launch_bwd_dq_bf16_step(
                stream, scalar_type_code, D, q_grid,
                Q_sb, dO_sb, lse_sb, delta_sb, K_brk, V_brk, K_mp_t, V_mp_t, mp_log2w,
                brick_to_seq, brick_valid, active_indices, skipped_indices, brick_counts, cos_sin_q,
                dq_pri_nhd, dq_aux_nhd, dK_mp_f32, dV_mp_f32, sm_scale,
                static_cast<int32_t>(seq_len), static_cast<int32_t>(out_seq_len), static_cast<int32_t>(aux_seq_len),
                static_cast<int32_t>(h_q_count), static_cast<int32_t>(h_q_stride), static_cast<int32_t>(h_kv_count),
                static_cast<int32_t>(m_sb_start), static_cast<int32_t>(cur_q_sb),
                static_cast<int32_t>(num_kv_bricks), static_cast<int32_t>(mp_stride_bricks),
                static_cast<int32_t>(active_stride), static_cast<int32_t>(skipped_stride),
                static_cast<int32_t>(rope_mode), static_cast<int32_t>(b_rope_count),
                static_cast<int32_t>(rope_seq_offset), static_cast<int32_t>(rope_seq_len),
                static_cast<int32_t>(h_q_rope_count), static_cast<int32_t>(h_q_rope_start),
                causal_span, causal_prefix, causal_vid_end,
                is_pure_dense, eff_mp
            );
        }
    }

    if (eff_macro && dK_mp_f32 != nullptr && dV_mp_f32 != nullptr) {
        dim3 m_grid(static_cast<unsigned int>(num_macro_groups), static_cast<unsigned int>(total_hkv));
        pullback_bwd_macro_multipoles_kernel<D><<<m_grid, D, 0, stream>>>(
            dK_mp_f32, dV_mp_f32, mp_log2w, num_kv_bricks, num_macro_groups, mp_stride_bricks
        );
    }

    if (bwd_fp8 && need_multipoles && dK_mp_f32 != nullptr && dV_mp_f32 != nullptr) {
        cu::launch_bwd_unwht_multipoles(stream, D, dK_mp_f32, dV_mp_f32, total_hkv, num_kv_bricks * 4, mp_stride_bricks * 4);
    }
}

template <typename data_t, int D>
void dispatch_ray_attn_bwd_dkv_pipeline(
    cudaStream_t stream,
    int scalar_type_code,
    const void* Q_nhd,
    const void* K_nhd,
    const void* V_nhd,
    const void* dO_raw_nhd,
    const float* lse_bhs,
    const float* delta_bhs,
    const void* cos_sin_q,
    const void* cos_sin_k,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    const float* dK_mp_f32,
    const float* dV_mp_f32,
    float* mu_K,
    float* v_scale,
    void* Q_sb,
    void* dO_sb,
    float* lse_sb,
    float* delta_sb,
    void* K_brk,
    void* V_brk,
    void* Q_bar,
    void* K_bar,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    int32_t* kv_csr_counts,
    int32_t* kv_csr_offsets,
    int32_t* kv_csr_cursors,
    void* kv_csr_edges,
    void* dk_pri_nhd,
    void* dv_pri_nhd,
    void* dk_aux_nhd,
    void* dv_aux_nhd,
    float sm_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t kv_pri_seq_len,
    int64_t kv_aux_seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_q_sb,
    int64_t num_kv_bricks,
    int64_t mp_head_poles,
    int64_t active_stride,
    int64_t skipped_stride,
    int64_t max_edges_per_hkv,
    bool dense_mode,
    bool use_multipole,
    bool reuse_bwd_ws,
    int mid_mp_slabs,
    bool smooth_k,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    float* q_fp8_sc,
    float* kv_fp8_sc,
    bool bwd_fp8)
{
    constexpr int KV_THREADS = 2 * D;

    const int64_t total_hq  = batch_size * h_q_count;
    const int64_t total_hkv = batch_size * h_kv_count;
    const bool causal_dense   = (dense_mode && causal_span != 0);
    const bool need_centroids = !dense_mode;

    uint8_t* kw_ptr    = static_cast<uint8_t*>(K_brk);
    uint8_t* kt_ptr    = kw_ptr + total_hkv * num_kv_bricks * BLOCK_N * D;
    uint8_t* vw_ptr    = static_cast<uint8_t*>(V_brk);
    float*   kw_sc_ptr = kv_fp8_sc;
    float*   vw_sc_ptr = bwd_fp8 ? (kw_sc_ptr + total_hkv * num_kv_bricks * BLOCK_N) : nullptr;
    float*   kb_sc_ptr = bwd_fp8 ? (vw_sc_ptr + total_hkv * num_kv_bricks * BLOCK_N) : nullptr;

    uint8_t* qw_ptr    = static_cast<uint8_t*>(Q_sb);
    uint8_t* qt_ptr    = qw_ptr + total_hq * num_q_sb * BLOCK_M * D;
    uint8_t* dow_ptr   = static_cast<uint8_t*>(dO_sb);
    uint8_t* dot_ptr   = dow_ptr + total_hq * num_q_sb * BLOCK_M * D;
    float*   qw_sc_ptr = q_fp8_sc;
    float*   dw_sc_ptr = bwd_fp8 ? (qw_sc_ptr + total_hq * num_q_sb * BLOCK_M) : nullptr;
    float*   qs_sc_ptr = bwd_fp8 ? (dw_sc_ptr + total_hq * num_q_sb * BLOCK_M) : nullptr;
    float*   ds_sc_ptr = bwd_fp8 ? (qs_sc_ptr + total_hq * num_q_sb * 2)       : nullptr;

    dim3 kv_grid(static_cast<unsigned int>(num_kv_bricks), static_cast<unsigned int>(total_hkv));
    dim3 q_grid(static_cast<unsigned int>(num_q_sb), static_cast<unsigned int>(total_hq));

    if (!reuse_bwd_ws) {
        const bool need_mu_k = (need_centroids || bwd_fp8) && smooth_k && (mu_K != nullptr);
        if (need_mu_k) {
            cu::launch_head_stats_1d_bwd(
                stream, scalar_type_code, D, K_nhd, V_nhd, cos_sin_k, mu_K, v_scale,
                total_hkv, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride, smooth_k,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
            );
        }

        if (bwd_fp8) {
            cu::launch_bwd_gather_kv_fp8(
                stream, scalar_type_code, D, kv_grid,
                K_nhd, V_nhd, cos_sin_k, brick_to_seq, brick_valid, need_mu_k ? mu_K : nullptr,
                kw_ptr, kt_ptr, vw_ptr, kw_sc_ptr, vw_sc_ptr, kb_sc_ptr,
                K_bar, nullptr, nullptr, nullptr,
                sm_scale, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride,
                num_kv_bricks, num_kv_bricks, need_centroids, false,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
            );

            cu::launch_bwd_gather_q_do_fp8(
                stream, scalar_type_code, D, q_grid,
                Q_nhd, dO_raw_nhd, cos_sin_q, lse_bhs, delta_bhs, brick_to_seq, need_mu_k ? mu_K : nullptr,
                qw_ptr, qt_ptr, dow_ptr, dot_ptr, qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr,
                lse_sb, delta_sb, Q_bar,
                sm_scale, seq_len, lse_seq_len, h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride,
                0, num_q_sb, need_centroids,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start
            );
        } else {
            gather_bwd_kv_bricks_nhd_kernel<data_t, D><<<kv_grid, KV_THREADS, 0, stream>>>(
                static_cast<const data_t*>(K_nhd),
                static_cast<const data_t*>(V_nhd),
                static_cast<const float*>(cos_sin_k),
                brick_to_seq, brick_valid,
                (need_centroids && smooth_k) ? mu_K : nullptr,
                static_cast<data_t*>(K_brk), static_cast<data_t*>(V_brk),
                static_cast<__half*>(K_bar),
                nullptr, nullptr, nullptr,
                sm_scale, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride,
                num_kv_bricks, num_kv_bricks, need_centroids, false,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
            );

            gather_bwd_q_do_superbricks_nhd_kernel<data_t, D><<<q_grid, CTA_THREADS, 0, stream>>>(
                static_cast<const data_t*>(Q_nhd),
                static_cast<const data_t*>(dO_raw_nhd),
                static_cast<const float*>(cos_sin_q),
                lse_bhs, delta_bhs, brick_to_seq,
                static_cast<data_t*>(Q_sb), static_cast<data_t*>(dO_sb),
                lse_sb, delta_sb, static_cast<__half*>(Q_bar),
                sm_scale, seq_len, lse_seq_len, h_q_count, h_q_stride,
                0, num_q_sb, need_centroids,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start
            );
        }

        const bool eff_macro = (!dense_mode && use_multipole && num_kv_bricks >= 384 && mid_mp_slabs > 0);
        cu::route_q_window_bwd(
            stream, D, Q_bar, K_bar, brick_coords, brick_valid, brick_to_seq,
            S_coarse, head_importance, active_indices, skipped_indices, brick_counts,
            batch_size, h_q_count, h_kv_count, 0, num_q_sb, num_kv_bricks,
            active_stride, skipped_stride, causal_dense, dense_mode, adaptive_heads,
            eff_macro ? mid_mp_slabs : 0, radius_t, radius_h, radius_w,
            sem_margin, max_active_bricks, keep_temporal_anchors,
            causal_span, causal_prefix, causal_vid_end
        );
    }

    if (!dense_mode || causal_dense) {
        size_t cnt_bytes = static_cast<size_t>(total_hkv * num_kv_bricks) * sizeof(int32_t);
        cudaMemsetAsync(kv_csr_counts, 0, cnt_bytes, stream);

        csr_transpose_count_kernel<<<q_grid, 128, 0, stream>>>(
            active_indices, static_cast<const int4*>(brick_counts), kv_csr_counts,
            static_cast<int32_t>(num_q_sb), static_cast<int32_t>(num_kv_bricks),
            static_cast<int32_t>(active_stride), static_cast<int32_t>(h_q_count), static_cast<int32_t>(h_kv_count)
        );

        csr_transpose_prefix_sum_kernel<<<static_cast<unsigned int>(total_hkv), 256, 0, stream>>>(
            kv_csr_counts, kv_csr_offsets, kv_csr_cursors,
            static_cast<int32_t>(num_kv_bricks), static_cast<int32_t>(max_edges_per_hkv)
        );

        csr_transpose_scatter_kernel<<<q_grid, 128, 0, stream>>>(
            active_indices, static_cast<const int4*>(brick_counts), kv_csr_cursors,
            static_cast<int2*>(kv_csr_edges),
            static_cast<int32_t>(num_q_sb), static_cast<int32_t>(num_kv_bricks),
            static_cast<int32_t>(active_stride), static_cast<int32_t>(h_q_count), static_cast<int32_t>(h_kv_count)
        );

        csr_sort_edges_kernel<<<kv_grid, 256, 0, stream>>>(
            kv_csr_offsets, static_cast<int2*>(kv_csr_edges),
            static_cast<int32_t>(num_kv_bricks), static_cast<int32_t>(h_q_count), static_cast<int32_t>(num_q_sb)
        );
    }

    const bool is_pure_dense = (dense_mode && !causal_dense);
    const bool eff_mp        = (!causal_dense && use_multipole);

    if (bwd_fp8) {
        cu::launch_bwd_dkv_fp8_step(
            stream, scalar_type_code, D, kv_grid,
            qw_ptr, qt_ptr, dow_ptr, dot_ptr, qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr,
            lse_sb, delta_sb, kw_ptr, vw_ptr, kw_sc_ptr, vw_sc_ptr,
            brick_to_seq, brick_valid, kv_csr_offsets, kv_csr_edges, dK_mp_f32, dV_mp_f32, cos_sin_k,
            dk_pri_nhd, dv_pri_nhd, dk_aux_nhd, dv_aux_nhd, sm_scale,
            static_cast<int32_t>(seq_len), static_cast<int32_t>(kv_pri_seq_len), static_cast<int32_t>(kv_aux_seq_len),
            static_cast<int32_t>(h_q_count), static_cast<int32_t>(h_kv_count), static_cast<int32_t>(h_kv_stride),
            static_cast<int32_t>(num_q_sb), static_cast<int32_t>(num_kv_bricks), static_cast<int32_t>(mp_head_poles),
            static_cast<int32_t>(rope_mode), static_cast<int32_t>(b_rope_count),
            static_cast<int32_t>(rope_seq_offset), static_cast<int32_t>(rope_seq_len),
            static_cast<int32_t>(h_kv_rope_count), static_cast<int32_t>(h_kv_rope_start),
            causal_span, causal_prefix, causal_vid_end,
            is_pure_dense, eff_mp
        );
    } else {
        cu::launch_bwd_dkv_bf16_step(
            stream, scalar_type_code, D, kv_grid,
            Q_sb, dO_sb, lse_sb, delta_sb, K_brk, V_brk,
            brick_to_seq, brick_valid, kv_csr_offsets, kv_csr_edges, dK_mp_f32, dV_mp_f32, cos_sin_k,
            dk_pri_nhd, dv_pri_nhd, dk_aux_nhd, dv_aux_nhd, sm_scale,
            static_cast<int32_t>(seq_len), static_cast<int32_t>(kv_pri_seq_len), static_cast<int32_t>(kv_aux_seq_len),
            static_cast<int32_t>(h_q_count), static_cast<int32_t>(h_kv_count), static_cast<int32_t>(h_kv_stride),
            static_cast<int32_t>(num_q_sb), static_cast<int32_t>(num_kv_bricks), static_cast<int32_t>(mp_head_poles),
            static_cast<int32_t>(rope_mode), static_cast<int32_t>(b_rope_count),
            static_cast<int32_t>(rope_seq_offset), static_cast<int32_t>(rope_seq_len),
            static_cast<int32_t>(h_kv_rope_count), static_cast<int32_t>(h_kv_rope_start),
            causal_span, causal_prefix, causal_vid_end,
            is_pure_dense, eff_mp
        );
    }
}

template <typename data_t, int D>
void dispatch_per_head_rmsnorm_inv_rope_bwd(
    cudaStream_t stream,
    const void* dz_nhd,
    const void* x_in,
    int64_t x_b_stride,
    int64_t x_s_stride,
    const float* w_f32,
    bool w_per_head,
    const float* cos_sin,
    void* dx_out,
    float* dw_f32,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t cs_s_start,
    int64_t s_tot_cs,
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count)
{
    if (batch_size <= 0 || seq_len <= 0 || h_count <= 0) return;
    if (w_f32 != nullptr && dw_f32 != nullptr) {
        size_t dw_bytes = static_cast<size_t>((w_per_head ? (h_count * D) : D)) * sizeof(float);
        cudaMemsetAsync(dw_f32, 0, dw_bytes, stream);
    }
    constexpr int S_WORKERS = 256 / (D / 8);
    int64_t blocks_x = (seq_len + S_WORKERS - 1) / S_WORKERS;
    if (blocks_x > 256) blocks_x = 256;
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(batch_size * h_count));

    per_head_rmsnorm_inv_rope_bwd_kernel<data_t, D><<<grid, 256, 0, stream>>>(
        static_cast<const data_t*>(dz_nhd), static_cast<const data_t*>(x_in),
        x_b_stride, x_s_stride, w_f32, w_per_head, cos_sin,
        static_cast<data_t*>(dx_out), dw_f32, eps, seq_len, cs_s_start, s_tot_cs, h_count,
        rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count
    );
}

template <typename data_t, int D>
void dispatch_full_row_rmsnorm_inv_rope_bwd(
    cudaStream_t stream,
    const void* dz_nhd,
    const void* x_nhd,
    const void* w_hd,
    const float* cos_sin,
    void* dx_out,
    float* dw_f32,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count)
{
    if (batch_size <= 0 || seq_len <= 0 || h_count <= 0) return;
    if (w_hd != nullptr && dw_f32 != nullptr) {
        cudaMemsetAsync(dw_f32, 0, static_cast<size_t>(h_count * D) * sizeof(float), stream);
    }
    constexpr int HEADS_PER_GROUP = 256 / subwarp_lanes<D>();
    int64_t blocks_x = (seq_len < 256) ? seq_len : 256;
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(batch_size));

    if (h_count <= HEADS_PER_GROUP) {
        full_row_rmsnorm_inv_rope_bwd_kernel<data_t, 1, D><<<grid, 256, 0, stream>>>(
            static_cast<const data_t*>(dz_nhd), static_cast<const data_t*>(x_nhd),
            static_cast<const data_t*>(w_hd), cos_sin, static_cast<data_t*>(dx_out), dw_f32,
            eps, seq_len, h_count, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
    } else if (h_count <= 2 * HEADS_PER_GROUP) {
        full_row_rmsnorm_inv_rope_bwd_kernel<data_t, 2, D><<<grid, 256, 0, stream>>>(
            static_cast<const data_t*>(dz_nhd), static_cast<const data_t*>(x_nhd),
            static_cast<const data_t*>(w_hd), cos_sin, static_cast<data_t*>(dx_out), dw_f32,
            eps, seq_len, h_count, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
    } else {
        full_row_rmsnorm_inv_rope_bwd_kernel<data_t, 4, D><<<grid, 256, 0, stream>>>(
            static_cast<const data_t*>(dz_nhd), static_cast<const data_t*>(x_nhd),
            static_cast<const data_t*>(w_hd), cos_sin, static_cast<data_t*>(dx_out), dw_f32,
            eps, seq_len, h_count, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
    }
}

} // anonymous namespace

extern "C" {

void launch_ray_attn_bwd_prepass(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* dO_pri, int64_t do_pri_b_stride, int64_t do_pri_s_stride,
    const void* O_pri,  int64_t o_pri_b_stride,  int64_t o_pri_s_stride,
    const void* dO_aux, int64_t do_aux_b_stride, int64_t do_aux_s_stride,
    const void* O_aux,  int64_t o_aux_b_stride,  int64_t o_aux_s_stride,
    const void* gate_bsh,
    float* delta_bhs,
    void* do_raw_nhd,
    void* dgate_out,
    bool dgate_fp32,
    int gate_mode,
    int64_t batch_size,
    int64_t s_pri,
    int64_t s_aux,
    int64_t s_delta,
    int64_t h_q_count)
{
    const int64_t total_sh = (s_pri + s_aux) * h_q_count;
    if (batch_size <= 0 || total_sh <= 0) return;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (head_dim == 64) {
        constexpr int64_t ROWS_PER_CTA = 256 / 8;
        dim3 grid(static_cast<unsigned int>((total_sh + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                  static_cast<unsigned int>(batch_size));
        if (scalar_type_code == 0) {
            ray_attn_bwd_prepass_kernel<__half, 64><<<grid, 256, 0, stream>>>(
                static_cast<const __half*>(dO_pri), do_pri_b_stride, do_pri_s_stride,
                static_cast<const __half*>(O_pri),  o_pri_b_stride,  o_pri_s_stride,
                static_cast<const __half*>(dO_aux), do_aux_b_stride, do_aux_s_stride,
                static_cast<const __half*>(O_aux),  o_aux_b_stride,  o_aux_s_stride,
                static_cast<const __half*>(gate_bsh),
                delta_bhs, static_cast<__half*>(do_raw_nhd), dgate_out, dgate_fp32,
                gate_mode, s_pri, s_aux, s_delta, h_q_count);
        } else {
            ray_attn_bwd_prepass_kernel<__nv_bfloat16, 64><<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dO_pri), do_pri_b_stride, do_pri_s_stride,
                static_cast<const __nv_bfloat16*>(O_pri),  o_pri_b_stride,  o_pri_s_stride,
                static_cast<const __nv_bfloat16*>(dO_aux), do_aux_b_stride, do_aux_s_stride,
                static_cast<const __nv_bfloat16*>(O_aux),  o_aux_b_stride,  o_aux_s_stride,
                static_cast<const __nv_bfloat16*>(gate_bsh),
                delta_bhs, static_cast<__nv_bfloat16*>(do_raw_nhd), dgate_out, dgate_fp32,
                gate_mode, s_pri, s_aux, s_delta, h_q_count);
        }
    } else {
        constexpr int64_t ROWS_PER_CTA = 256 / 16;
        dim3 grid(static_cast<unsigned int>((total_sh + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                  static_cast<unsigned int>(batch_size));
        if (scalar_type_code == 0) {
            ray_attn_bwd_prepass_kernel<__half, 128><<<grid, 256, 0, stream>>>(
                static_cast<const __half*>(dO_pri), do_pri_b_stride, do_pri_s_stride,
                static_cast<const __half*>(O_pri),  o_pri_b_stride,  o_pri_s_stride,
                static_cast<const __half*>(dO_aux), do_aux_b_stride, do_aux_s_stride,
                static_cast<const __half*>(O_aux),  o_aux_b_stride,  o_aux_s_stride,
                static_cast<const __half*>(gate_bsh),
                delta_bhs, static_cast<__half*>(do_raw_nhd), dgate_out, dgate_fp32,
                gate_mode, s_pri, s_aux, s_delta, h_q_count);
        } else {
            ray_attn_bwd_prepass_kernel<__nv_bfloat16, 128><<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dO_pri), do_pri_b_stride, do_pri_s_stride,
                static_cast<const __nv_bfloat16*>(O_pri),  o_pri_b_stride,  o_pri_s_stride,
                static_cast<const __nv_bfloat16*>(dO_aux), do_aux_b_stride, do_aux_s_stride,
                static_cast<const __nv_bfloat16*>(O_aux),  o_aux_b_stride,  o_aux_s_stride,
                static_cast<const __nv_bfloat16*>(gate_bsh),
                delta_bhs, static_cast<__nv_bfloat16*>(do_raw_nhd), dgate_out, dgate_fp32,
                gate_mode, s_pri, s_aux, s_delta, h_q_count);
        }
    }
}

void launch_ray_attn_bwd_dq(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_nhd,
    const void* K_nhd,
    const void* V_nhd,
    const void* dO_raw_nhd,
    const float* lse_bhs,
    const float* delta_bhs,
    const void* cos_sin_q,
    const void* cos_sin_k,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    float* mu_K,
    float* v_scale,
    void* Q_sb,
    void* dO_sb,
    float* lse_sb,
    float* delta_sb,
    void* K_brk,
    void* V_brk,
    void* Q_bar,
    void* K_bar,
    void* K_mp_t,
    void* V_mp_t,
    float* mp_log2w,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    void* dq_pri_nhd,
    void* dq_aux_nhd,
    float* dK_mp_f32,
    float* dV_mp_f32,
    float sm_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t out_seq_len,
    int64_t aux_seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_q_sb,
    int64_t q_win_sb,
    int64_t num_kv_bricks,
    int64_t num_macro_groups,
    int64_t mp_stride_bricks,
    int64_t active_stride,
    int64_t skipped_stride,
    bool dense_mode,
    bool use_multipole,
    bool use_macro,
    int mid_mp_slabs,
    bool smooth_k,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    float* q_fp8_sc,
    float* kv_fp8_sc,
    bool bwd_fp8)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define CALL_BWD_DQ_PIPE(T, D_CONST) \
        dispatch_ray_attn_bwd_dq_pipeline<T, D_CONST>( \
            stream, scalar_type_code, Q_nhd, K_nhd, V_nhd, dO_raw_nhd, lse_bhs, delta_bhs, cos_sin_q, cos_sin_k, \
            brick_to_seq, brick_valid, brick_coords, mu_K, v_scale, \
            Q_sb, dO_sb, lse_sb, delta_sb, K_brk, V_brk, Q_bar, K_bar, K_mp_t, V_mp_t, mp_log2w, \
            S_coarse, head_importance, active_indices, skipped_indices, brick_counts, \
            dq_pri_nhd, dq_aux_nhd, dK_mp_f32, dV_mp_f32, \
            sm_scale, batch_size, seq_len, out_seq_len, aux_seq_len, lse_seq_len, \
            h_q_count, h_q_stride, h_kv_count, h_kv_stride, h_kv_stats_stride, \
            num_q_sb, q_win_sb, num_kv_bricks, num_macro_groups, mp_stride_bricks, \
            active_stride, skipped_stride, \
            dense_mode, use_multipole, use_macro, mid_mp_slabs, smooth_k, adaptive_heads, \
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors, \
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, \
            h_q_rope_count, h_q_rope_start, h_kv_rope_count, h_kv_rope_start, \
            causal_span, causal_prefix, causal_vid_end, q_fp8_sc, kv_fp8_sc, bwd_fp8)
    if (head_dim == 64) {
        if (scalar_type_code == 0) CALL_BWD_DQ_PIPE(__half, 64);
        else                       CALL_BWD_DQ_PIPE(__nv_bfloat16, 64);
    } else {
        if (scalar_type_code == 0) CALL_BWD_DQ_PIPE(__half, 128);
        else                       CALL_BWD_DQ_PIPE(__nv_bfloat16, 128);
    }
    #undef CALL_BWD_DQ_PIPE
}

void launch_ray_attn_bwd_dkv(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* Q_nhd,
    const void* K_nhd,
    const void* V_nhd,
    const void* dO_raw_nhd,
    const float* lse_bhs,
    const float* delta_bhs,
    const void* cos_sin_q,
    const void* cos_sin_k,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const void* brick_coords,
    const float* dK_mp_f32,
    const float* dV_mp_f32,
    float* mu_K,
    float* v_scale,
    void* Q_sb,
    void* dO_sb,
    float* lse_sb,
    float* delta_sb,
    void* K_brk,
    void* V_brk,
    void* Q_bar,
    void* K_bar,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    int32_t* kv_csr_counts,
    int32_t* kv_csr_offsets,
    int32_t* kv_csr_cursors,
    void* kv_csr_edges,
    void* dk_pri_nhd,
    void* dv_pri_nhd,
    void* dk_aux_nhd,
    void* dv_aux_nhd,
    float sm_scale,
    int64_t batch_size,
    int64_t seq_len,
    int64_t kv_pri_seq_len,
    int64_t kv_aux_seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_q_sb,
    int64_t num_kv_bricks,
    int64_t mp_head_poles,
    int64_t active_stride,
    int64_t skipped_stride,
    int64_t max_edges_per_hkv,
    bool dense_mode,
    bool use_multipole,
    bool reuse_bwd_ws,
    int mid_mp_slabs,
    bool smooth_k,
    bool adaptive_heads,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    float* q_fp8_sc,
    float* kv_fp8_sc,
    bool bwd_fp8)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define CALL_BWD_DKV_PIPE(T, D_CONST) \
        dispatch_ray_attn_bwd_dkv_pipeline<T, D_CONST>( \
            stream, scalar_type_code, Q_nhd, K_nhd, V_nhd, dO_raw_nhd, lse_bhs, delta_bhs, cos_sin_q, cos_sin_k, \
            brick_to_seq, brick_valid, brick_coords, dK_mp_f32, dV_mp_f32, \
            mu_K, v_scale, Q_sb, dO_sb, lse_sb, delta_sb, K_brk, V_brk, Q_bar, K_bar, \
            S_coarse, head_importance, active_indices, skipped_indices, brick_counts, \
            kv_csr_counts, kv_csr_offsets, kv_csr_cursors, kv_csr_edges, \
            dk_pri_nhd, dv_pri_nhd, dk_aux_nhd, dv_aux_nhd, \
            sm_scale, batch_size, seq_len, kv_pri_seq_len, kv_aux_seq_len, lse_seq_len, \
            h_q_count, h_q_stride, h_kv_count, h_kv_stride, h_kv_stats_stride, \
            num_q_sb, num_kv_bricks, mp_head_poles, active_stride, skipped_stride, max_edges_per_hkv, \
            dense_mode, use_multipole, reuse_bwd_ws, mid_mp_slabs, smooth_k, adaptive_heads, \
            radius_t, radius_h, radius_w, sem_margin, max_active_bricks, keep_temporal_anchors, \
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, \
            h_q_rope_count, h_q_rope_start, h_kv_rope_count, h_kv_rope_start, \
            causal_span, causal_prefix, causal_vid_end, q_fp8_sc, kv_fp8_sc, bwd_fp8)
    if (head_dim == 64) {
        if (scalar_type_code == 0) CALL_BWD_DKV_PIPE(__half, 64);
        else                       CALL_BWD_DKV_PIPE(__nv_bfloat16, 64);
    } else {
        if (scalar_type_code == 0) CALL_BWD_DKV_PIPE(__half, 128);
        else                       CALL_BWD_DKV_PIPE(__nv_bfloat16, 128);
    }
    #undef CALL_BWD_DKV_PIPE
}

void launch_per_head_rmsnorm_inv_rope_bwd(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* dz_nhd,
    const void* x_in,
    int64_t x_b_stride,
    int64_t x_s_stride,
    const float* w_f32,
    bool w_per_head,
    const float* cos_sin,
    void* dx_out,
    float* dw_f32,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t cs_s_start,
    int64_t s_tot_cs,
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (head_dim == 64) {
        if (scalar_type_code == 0) {
            dispatch_per_head_rmsnorm_inv_rope_bwd<__half, 64>(
                stream, dz_nhd, x_in, x_b_stride, x_s_stride, w_f32, w_per_head, cos_sin,
                dx_out, dw_f32, eps, batch_size, seq_len, cs_s_start, s_tot_cs, h_count,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        } else {
            dispatch_per_head_rmsnorm_inv_rope_bwd<__nv_bfloat16, 64>(
                stream, dz_nhd, x_in, x_b_stride, x_s_stride, w_f32, w_per_head, cos_sin,
                dx_out, dw_f32, eps, batch_size, seq_len, cs_s_start, s_tot_cs, h_count,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        }
    } else {
        if (scalar_type_code == 0) {
            dispatch_per_head_rmsnorm_inv_rope_bwd<__half, 128>(
                stream, dz_nhd, x_in, x_b_stride, x_s_stride, w_f32, w_per_head, cos_sin,
                dx_out, dw_f32, eps, batch_size, seq_len, cs_s_start, s_tot_cs, h_count,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        } else {
            dispatch_per_head_rmsnorm_inv_rope_bwd<__nv_bfloat16, 128>(
                stream, dz_nhd, x_in, x_b_stride, x_s_stride, w_f32, w_per_head, cos_sin,
                dx_out, dw_f32, eps, batch_size, seq_len, cs_s_start, s_tot_cs, h_count,
                rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        }
    }
}

void launch_full_row_rmsnorm_inv_rope_bwd(
    void* stream_ptr,
    int scalar_type_code,
    int head_dim,
    const void* dz_nhd,
    const void* x_nhd,
    const void* w_hd,
    const float* cos_sin,
    void* dx_out,
    float* dw_f32,
    float eps,
    int64_t batch_size,
    int64_t seq_len,
    int64_t h_count,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_rope_count)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (head_dim == 64) {
        if (scalar_type_code == 0) {
            dispatch_full_row_rmsnorm_inv_rope_bwd<__half, 64>(
                stream, dz_nhd, x_nhd, w_hd, cos_sin, dx_out, dw_f32, eps,
                batch_size, seq_len, h_count, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        } else {
            dispatch_full_row_rmsnorm_inv_rope_bwd<__nv_bfloat16, 64>(
                stream, dz_nhd, x_nhd, w_hd, cos_sin, dx_out, dw_f32, eps,
                batch_size, seq_len, h_count, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        }
    } else {
        if (scalar_type_code == 0) {
            dispatch_full_row_rmsnorm_inv_rope_bwd<__half, 128>(
                stream, dz_nhd, x_nhd, w_hd, cos_sin, dx_out, dw_f32, eps,
                batch_size, seq_len, h_count, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        } else {
            dispatch_full_row_rmsnorm_inv_rope_bwd<__nv_bfloat16, 128>(
                stream, dz_nhd, x_nhd, w_hd, cos_sin, dx_out, dw_f32, eps,
                batch_size, seq_len, h_count, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_rope_count);
        }
    }
}

} // extern "C"
