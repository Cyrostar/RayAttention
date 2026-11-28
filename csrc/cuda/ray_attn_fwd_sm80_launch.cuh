#pragma once

// ============================================================================
// Shared Host Launcher Templates for SM80 (`INT8 QK` + `BF16/FP16 PV`) Kernels
// ============================================================================

#include "ray_attn_sm80_fwd.cuh"

namespace ray_attn {
namespace cu {

template <int D>
constexpr size_t fwd_sm80_smem_bytes() {
    constexpr size_t stages = static_cast<size_t>(sm80_fwd_stages<D>());
    constexpr size_t tail   = (D == 256) ? 6144u : 64u;
    return stages * static_cast<size_t>(BLOCK_N * D + D * BLOCK_N * 2 + BLOCK_N * sizeof(float))
         + static_cast<size_t>(BLOCK_M * D) + tail;
}

template <typename data_t, int D>
inline void ensure_fwd_sm80_smem_attrs_impl() {
    static bool s_attr_set = false;
    if (!s_attr_set) {
        constexpr int smem_sz = static_cast<int>(fwd_sm80_smem_bytes<D>());
        cudaFuncSetAttribute(ray_attn_dense_sm80_fwd_kernel<data_t, D>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_sparse_sm80_fwd_kernel<data_t, D, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_sparse_sm80_fwd_kernel<data_t, D, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

        cudaFuncSetAttribute(ray_attn_dense_sm80_fwd_kernel<data_t, D>,         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_sparse_sm80_fwd_kernel<data_t, D, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_sparse_sm80_fwd_kernel<data_t, D, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaGetLastError();
        s_attr_set = true;
    }
}

template <int D>
inline int query_dense_sm80_occ_impl() {
    ensure_fwd_sm80_smem_attrs_impl<__nv_bfloat16, D>();
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb, ray_attn_dense_sm80_fwd_kernel<__nv_bfloat16, D>,
        sm80_fwd_threads<D>(), fwd_sm80_smem_bytes<D>());
    return nb;
}

template <int D>
inline int query_sparse_sm80_occ_impl() {
    ensure_fwd_sm80_smem_attrs_impl<__nv_bfloat16, D>();
    int nb_mp = 0, nb_no = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb_mp, ray_attn_sparse_sm80_fwd_kernel<__nv_bfloat16, D, true>,
        sm80_fwd_threads<D>(), fwd_sm80_smem_bytes<D>());
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb_no, ray_attn_sparse_sm80_fwd_kernel<__nv_bfloat16, D, false>,
        sm80_fwd_threads<D>(), fwd_sm80_smem_bytes<D>());
    return (nb_mp < nb_no) ? nb_mp : nb_no;
}

template <typename data_t, int D>
inline void launch_fwd_sm80_typed(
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
    bool /*unused_qk_fp8*/,
    float* out_scale_pri,
    float* out_scale_aux)
{
    constexpr int FWD_THREADS   = sm80_fwd_threads<D>();
    constexpr size_t SMEM_BYTES = fwd_sm80_smem_bytes<D>();

    if (is_pure_dense) {
        ray_attn_dense_sm80_fwd_kernel<data_t, D><<<q_grid, FWD_THREADS, SMEM_BYTES, stream>>>(
            Q_int8, reinterpret_cast<const float2*>(Q_scale), K_int8, K_scale, V_fp8_T,
            static_cast<const data_t*>(gate_logits_bsh),
            static_cast<data_t*>(output_nhd), static_cast<data_t*>(output_aux_nhd), lse_bhs,
            seq_len, out_seq_offset, out_seq_len, aux_seq_len,
            h_q_count, h_q_stride_signed, h_kv_count,
            m_sb_start, m_sb_win_count, fine_kv_bricks,
            out_scale_pri, out_scale_aux
        );
    } else if (use_multipole) {
        ray_attn_sparse_sm80_fwd_kernel<data_t, D, true><<<q_grid, FWD_THREADS, SMEM_BYTES, stream>>>(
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
        ray_attn_sparse_sm80_fwd_kernel<data_t, D, false><<<q_grid, FWD_THREADS, SMEM_BYTES, stream>>>(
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

} // namespace cu
} // namespace ray_attn
