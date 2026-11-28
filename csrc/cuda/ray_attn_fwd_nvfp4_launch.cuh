#pragma once

// ============================================================================
// Shared Host Launcher Templates for Forward `NVFP4` Kernels (`SM120a`)
//
// Included by `ray_attn_fwd_nvfp4_d64.cu`, `d96.cu`, `d128.cu`, and `d256.cu`
// so each head dimension compiles its 12 `NVFP4` Tensor-Core kernels in an
// independent parallel `nvcc` translation unit.
// ============================================================================

#include "ray_attn_nvfp4_fwd.cuh"

namespace ray_attn {
namespace cu {

template <typename data_t, int D>
inline void ensure_fwd_nvfp4_smem_attrs_impl() {
    static bool s_attr_set = false;
    if (!s_attr_set) {
        constexpr int smem_pv  = static_cast<int>(fwd_nvfp4_smem_bytes<D, false>());
        constexpr int smem_all = static_cast<int>(fwd_nvfp4_smem_bytes<D, true>());

        cudaFuncSetAttribute(ray_attn_dense_nvfp4_fwd_kernel<data_t, D, false>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_dense_nvfp4_fwd_kernel<data_t, D, true>,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, true, false>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, true, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);

        cudaFuncSetAttribute(ray_attn_dense_nvfp4_fwd_kernel<data_t, D, false>,         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_pv);
        cudaFuncSetAttribute(ray_attn_dense_nvfp4_fwd_kernel<data_t, D, true>,          cudaFuncAttributeMaxDynamicSharedMemorySize, smem_all);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_pv);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, smem_all);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_pv);
        cudaFuncSetAttribute(ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_all);
        s_attr_set = true;
    }
}

template <int D>
inline int query_dense_nvfp4_occ_impl() {
    ensure_fwd_nvfp4_smem_attrs_impl<__nv_bfloat16, D>();
    int nb0 = 0, nb1 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb0, ray_attn_dense_nvfp4_fwd_kernel<__nv_bfloat16, D, false>,
        mma_fwd_threads<D>(), fwd_nvfp4_smem_bytes<D, false>());
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb1, ray_attn_dense_nvfp4_fwd_kernel<__nv_bfloat16, D, true>,
        mma_fwd_threads<D>(), fwd_nvfp4_smem_bytes<D, true>());
    return (nb0 < nb1) ? nb0 : nb1;
}

template <int D>
inline int query_sparse_nvfp4_occ_impl() {
    ensure_fwd_nvfp4_smem_attrs_impl<__nv_bfloat16, D>();
    int nb_mp0 = 0, nb_mp1 = 0, nb_no0 = 0, nb_no1 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb_mp0, ray_attn_sparse_nvfp4_fwd_kernel<__nv_bfloat16, D, true, false>,
        mma_fwd_threads<D>(), fwd_nvfp4_smem_bytes<D, false>());
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb_mp1, ray_attn_sparse_nvfp4_fwd_kernel<__nv_bfloat16, D, true, true>,
        mma_fwd_threads<D>(), fwd_nvfp4_smem_bytes<D, true>());
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb_no0, ray_attn_sparse_nvfp4_fwd_kernel<__nv_bfloat16, D, false, false>,
        mma_fwd_threads<D>(), fwd_nvfp4_smem_bytes<D, false>());
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb_no1, ray_attn_sparse_nvfp4_fwd_kernel<__nv_bfloat16, D, false, true>,
        mma_fwd_threads<D>(), fwd_nvfp4_smem_bytes<D, true>());
    int m0 = (nb_mp0 < nb_mp1) ? nb_mp0 : nb_mp1;
    int m1 = (nb_no0 < nb_no1) ? nb_no0 : nb_no1;
    return (m0 < m1) ? m0 : m1;
}

template <typename data_t, int D>
inline void launch_fwd_nvfp4_typed(
    cudaStream_t stream,
    dim3 q_grid,
    const int8_t* Q_int8,
    const float* Q_scale,
    const int8_t* K_int8,
    const float* K_scale,
    const uint8_t* V_fp8_T,
    const float* v_scale,
    const int8_t* K_mp_int8,
    const uint8_t* V_mp_fp8,
    const void* mp_meta,
    const int32_t* brick_to_seq,
    const int32_t* fine_brick_valid,
    const int32_t* active_indices,
    const int32_t* skipped_indices,
    const void* brick_counts,
    const void* gate_logits_bsh,
    void* output_nhd,
    void* output_aux_nhd,
    float* lse_bhs,
    int32_t seq_len,
    int32_t out_seq_offset,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride_signed,
    int32_t h_kv_count,
    int32_t h_kv_stats_stride,
    int32_t m_sb_start,
    int32_t m_sb_win_count,
    int32_t fine_kv_bricks,
    int32_t mp_stride_bricks,
    int32_t active_stride,
    int32_t skipped_stride,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    int32_t halo_brk_start,
    int32_t halo_brk_len,
    int32_t sun_brk_base,
    bool is_pure_dense,
    bool use_multipole,
    bool qk_fp4,
    float* out_scale_pri,
    float* out_scale_aux)
{
    constexpr int FWD_THREADS   = mma_fwd_threads<D>();
    constexpr size_t SMEM_PV    = fwd_nvfp4_smem_bytes<D, false>();
    constexpr size_t SMEM_ALL   = fwd_nvfp4_smem_bytes<D, true>();

    if (is_pure_dense) {
        if (qk_fp4) {
            ray_attn_dense_nvfp4_fwd_kernel<data_t, D, true><<<q_grid, FWD_THREADS, SMEM_ALL, stream>>>(
                Q_int8, reinterpret_cast<const float2*>(Q_scale), K_int8, K_scale, V_fp8_T, v_scale,
                static_cast<const data_t*>(gate_logits_bsh),
                static_cast<data_t*>(output_nhd), static_cast<data_t*>(output_aux_nhd), lse_bhs,
                seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
                m_sb_start, m_sb_win_count, fine_kv_bricks,
                out_scale_pri, out_scale_aux
            );
        } else {
            ray_attn_dense_nvfp4_fwd_kernel<data_t, D, false><<<q_grid, FWD_THREADS, SMEM_PV, stream>>>(
                Q_int8, reinterpret_cast<const float2*>(Q_scale), K_int8, K_scale, V_fp8_T, v_scale,
                static_cast<const data_t*>(gate_logits_bsh),
                static_cast<data_t*>(output_nhd), static_cast<data_t*>(output_aux_nhd), lse_bhs,
                seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
                m_sb_start, m_sb_win_count, fine_kv_bricks,
                out_scale_pri, out_scale_aux
            );
        }
    } else if (use_multipole) {
        if (qk_fp4) {
            ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, true, true><<<q_grid, FWD_THREADS, SMEM_ALL, stream>>>(
                Q_int8, reinterpret_cast<const float2*>(Q_scale), K_int8, K_scale, V_fp8_T, v_scale,
                K_mp_int8, V_mp_fp8, static_cast<const float4*>(mp_meta),
                brick_to_seq, fine_brick_valid, active_indices, skipped_indices,
                static_cast<const int4*>(brick_counts),
                static_cast<const data_t*>(gate_logits_bsh),
                static_cast<data_t*>(output_nhd), static_cast<data_t*>(output_aux_nhd), lse_bhs,
                seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
                m_sb_start, m_sb_win_count, fine_kv_bricks, mp_stride_bricks,
                active_stride, skipped_stride,
                causal_span, causal_prefix, causal_vid_end,
                halo_brk_start, halo_brk_len, sun_brk_base,
                out_scale_pri, out_scale_aux
            );
        } else {
            ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, true, false><<<q_grid, FWD_THREADS, SMEM_PV, stream>>>(
                Q_int8, reinterpret_cast<const float2*>(Q_scale), K_int8, K_scale, V_fp8_T, v_scale,
                K_mp_int8, V_mp_fp8, static_cast<const float4*>(mp_meta),
                brick_to_seq, fine_brick_valid, active_indices, skipped_indices,
                static_cast<const int4*>(brick_counts),
                static_cast<const data_t*>(gate_logits_bsh),
                static_cast<data_t*>(output_nhd), static_cast<data_t*>(output_aux_nhd), lse_bhs,
                seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
                m_sb_start, m_sb_win_count, fine_kv_bricks, mp_stride_bricks,
                active_stride, skipped_stride,
                causal_span, causal_prefix, causal_vid_end,
                halo_brk_start, halo_brk_len, sun_brk_base,
                out_scale_pri, out_scale_aux
            );
        }
    } else {
        if (qk_fp4) {
            ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, false, true><<<q_grid, FWD_THREADS, SMEM_ALL, stream>>>(
                Q_int8, reinterpret_cast<const float2*>(Q_scale), K_int8, K_scale, V_fp8_T, v_scale,
                nullptr, nullptr, nullptr,
                brick_to_seq, fine_brick_valid, active_indices, skipped_indices,
                static_cast<const int4*>(brick_counts),
                static_cast<const data_t*>(gate_logits_bsh),
                static_cast<data_t*>(output_nhd), static_cast<data_t*>(output_aux_nhd), lse_bhs,
                seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
                m_sb_start, m_sb_win_count, fine_kv_bricks, mp_stride_bricks,
                active_stride, skipped_stride,
                causal_span, causal_prefix, causal_vid_end,
                halo_brk_start, halo_brk_len, sun_brk_base,
                out_scale_pri, out_scale_aux
            );
        } else {
            ray_attn_sparse_nvfp4_fwd_kernel<data_t, D, false, false><<<q_grid, FWD_THREADS, SMEM_PV, stream>>>(
                Q_int8, reinterpret_cast<const float2*>(Q_scale), K_int8, K_scale, V_fp8_T, v_scale,
                nullptr, nullptr, nullptr,
                brick_to_seq, fine_brick_valid, active_indices, skipped_indices,
                static_cast<const int4*>(brick_counts),
                static_cast<const data_t*>(gate_logits_bsh),
                static_cast<data_t*>(output_nhd), static_cast<data_t*>(output_aux_nhd), lse_bhs,
                seq_len, out_seq_offset, out_seq_len, aux_seq_len,
                h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride,
                m_sb_start, m_sb_win_count, fine_kv_bricks, mp_stride_bricks,
                active_stride, skipped_stride,
                causal_span, causal_prefix, causal_vid_end,
                halo_brk_start, halo_brk_len, sun_brk_base,
                out_scale_pri, out_scale_aux
            );
        }
    }
}

} // namespace cu
} // namespace ray_attn
