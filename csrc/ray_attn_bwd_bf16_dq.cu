// ============================================================================
// Parallel CUDA Translation Unit: Exact BF16/FP16 -> FP32 Backward `dQ` (12 Kernels)
//
// Instantiates `ray_attn_bwd_dq_kernel<data_t, D, DENSE, USE_MP>` (`D in {64, 128}`)
// for query-parallel Tensor-Core `dQ` + far-field multipole `(dK_mp, dV_mp)` gradients.
// ============================================================================

#include "ray_attn_kernels.h"
#include "cuda/ray_attn_cu_internal.h"
#include "cuda/ray_attn_bwd_dq.cuh"

using namespace ray_attn;

namespace {

template <int D>
constexpr size_t bwd_dq_smem_bytes() {
    constexpr size_t stage_bytes = static_cast<size_t>(BLOCK_N * D * 2);
    constexpr size_t meta_offset = (D == 128) ? (4 * stage_bytes) : (2 * stage_bytes + 32768);
    return meta_offset + 1024;
}

template <typename data_t, int D>
void ensure_bwd_dq_smem_attrs_impl() {
    static bool s_attr_set = false;
    if (!s_attr_set) {
        constexpr int smem_sz = static_cast<int>(bwd_dq_smem_bytes<D>());
        cudaFuncSetAttribute(ray_attn_bwd_dq_kernel<data_t, D, true, false>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dq_kernel<data_t, D, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dq_kernel<data_t, D, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dq_kernel<data_t, D, true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_bwd_dq_kernel<data_t, D, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_bwd_dq_kernel<data_t, D, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        s_attr_set = true;
    }
}

template <typename data_t, int D>
void launch_bwd_dq_bf16_typed(
    cudaStream_t stream, dim3 q_grid,
    const void* Q_sb, const void* dO_sb, const float* lse_sb, const float* delta_sb,
    const void* K_brk, const void* V_brk, const void* K_mp_t, const void* V_mp_t, const float* mp_log2w,
    const int32_t* brick_to_seq, const int32_t* brick_valid,
    const int32_t* active_indices, const int32_t* skipped_indices, const void* brick_counts,
    const void* cos_sin_q, void* dq_pri_nhd, void* dq_aux_nhd, float* dK_mp_f32, float* dV_mp_f32,
    float sm_scale, int32_t seq_len, int32_t out_seq_len, int32_t aux_seq_len,
    int32_t h_q_count, int32_t h_q_stride, int32_t h_kv_count,
    int32_t m_sb_start, int32_t cur_q_sb, int32_t num_kv_bricks, int32_t mp_stride_bricks,
    int32_t active_stride, int32_t skipped_stride,
    int32_t rope_mode, int32_t b_rope_count, int32_t rope_seq_offset, int32_t rope_seq_len,
    int32_t h_q_rope_count, int32_t h_q_rope_start,
    int32_t causal_span, int32_t causal_prefix, int32_t causal_vid_end,
    bool is_pure_dense, bool use_multipole)
{
    constexpr size_t SMEM_BYTES = bwd_dq_smem_bytes<D>();
    if (is_pure_dense) {
        ray_attn_bwd_dq_kernel<data_t, D, true, false><<<q_grid, MMA_THREADS, SMEM_BYTES, stream>>>(
            static_cast<const data_t*>(Q_sb), static_cast<const data_t*>(dO_sb), lse_sb, delta_sb,
            static_cast<const data_t*>(K_brk), static_cast<const data_t*>(V_brk),
            nullptr, nullptr, nullptr,
            brick_to_seq, brick_valid, nullptr, nullptr, nullptr,
            static_cast<const float*>(cos_sin_q),
            static_cast<data_t*>(dq_pri_nhd), static_cast<data_t*>(dq_aux_nhd),
            nullptr, nullptr, sm_scale,
            seq_len, out_seq_len, aux_seq_len, h_q_count, h_q_stride, h_kv_count,
            m_sb_start, cur_q_sb, num_kv_bricks, mp_stride_bricks, active_stride, skipped_stride,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start
        );
    } else if (use_multipole) {
        ray_attn_bwd_dq_kernel<data_t, D, false, true><<<q_grid, MMA_THREADS, SMEM_BYTES, stream>>>(
            static_cast<const data_t*>(Q_sb), static_cast<const data_t*>(dO_sb), lse_sb, delta_sb,
            static_cast<const data_t*>(K_brk), static_cast<const data_t*>(V_brk),
            static_cast<const data_t*>(K_mp_t), static_cast<const data_t*>(V_mp_t), mp_log2w,
            brick_to_seq, brick_valid, active_indices, skipped_indices, static_cast<const int4*>(brick_counts),
            static_cast<const float*>(cos_sin_q),
            static_cast<data_t*>(dq_pri_nhd), static_cast<data_t*>(dq_aux_nhd),
            dK_mp_f32, dV_mp_f32, sm_scale,
            seq_len, out_seq_len, aux_seq_len, h_q_count, h_q_stride, h_kv_count,
            m_sb_start, cur_q_sb, num_kv_bricks, mp_stride_bricks, active_stride, skipped_stride,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start,
            causal_span, causal_prefix, causal_vid_end
        );
    } else {
        ray_attn_bwd_dq_kernel<data_t, D, false, false><<<q_grid, MMA_THREADS, SMEM_BYTES, stream>>>(
            static_cast<const data_t*>(Q_sb), static_cast<const data_t*>(dO_sb), lse_sb, delta_sb,
            static_cast<const data_t*>(K_brk), static_cast<const data_t*>(V_brk),
            nullptr, nullptr, nullptr,
            brick_to_seq, brick_valid, active_indices, skipped_indices, static_cast<const int4*>(brick_counts),
            static_cast<const float*>(cos_sin_q),
            static_cast<data_t*>(dq_pri_nhd), static_cast<data_t*>(dq_aux_nhd),
            nullptr, nullptr, sm_scale,
            seq_len, out_seq_len, aux_seq_len, h_q_count, h_q_stride, h_kv_count,
            m_sb_start, cur_q_sb, num_kv_bricks, mp_stride_bricks, active_stride, skipped_stride,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start,
            causal_span, causal_prefix, causal_vid_end
        );
    }
}

} // anonymous namespace

namespace ray_attn {
namespace cu {

void ensure_bwd_dq_bf16_smem(int scalar_type_code, int head_dim) {
    if (head_dim == 64) {
        if (scalar_type_code == 0) ensure_bwd_dq_smem_attrs_impl<__half, 64>();
        else                       ensure_bwd_dq_smem_attrs_impl<__nv_bfloat16, 64>();
    } else {
        if (scalar_type_code == 0) ensure_bwd_dq_smem_attrs_impl<__half, 128>();
        else                       ensure_bwd_dq_smem_attrs_impl<__nv_bfloat16, 128>();
    }
}

void launch_bwd_dq_bf16_step(
    cudaStream_t stream, int scalar_type_code, int head_dim, dim3 q_grid,
    const void* Q_sb, const void* dO_sb, const float* lse_sb, const float* delta_sb,
    const void* K_brk, const void* V_brk, const void* K_mp_t, const void* V_mp_t, const float* mp_log2w,
    const int32_t* brick_to_seq, const int32_t* brick_valid,
    const int32_t* active_indices, const int32_t* skipped_indices, const void* brick_counts,
    const void* cos_sin_q, void* dq_pri_nhd, void* dq_aux_nhd, float* dK_mp_f32, float* dV_mp_f32,
    float sm_scale, int32_t seq_len, int32_t out_seq_len, int32_t aux_seq_len,
    int32_t h_q_count, int32_t h_q_stride, int32_t h_kv_count,
    int32_t m_sb_start, int32_t cur_q_sb, int32_t num_kv_bricks, int32_t mp_stride_bricks,
    int32_t active_stride, int32_t skipped_stride,
    int32_t rope_mode, int32_t b_rope_count, int32_t rope_seq_offset, int32_t rope_seq_len,
    int32_t h_q_rope_count, int32_t h_q_rope_start,
    int32_t causal_span, int32_t causal_prefix, int32_t causal_vid_end,
    bool is_pure_dense, bool use_multipole)
{
    #define CALL_BWD_DQ_BF16(T, D_CONST) \
        launch_bwd_dq_bf16_typed<T, D_CONST>( \
            stream, q_grid, Q_sb, dO_sb, lse_sb, delta_sb, K_brk, V_brk, K_mp_t, V_mp_t, mp_log2w, \
            brick_to_seq, brick_valid, active_indices, skipped_indices, brick_counts, cos_sin_q, \
            dq_pri_nhd, dq_aux_nhd, dK_mp_f32, dV_mp_f32, sm_scale, \
            seq_len, out_seq_len, aux_seq_len, h_q_count, h_q_stride, h_kv_count, \
            m_sb_start, cur_q_sb, num_kv_bricks, mp_stride_bricks, active_stride, skipped_stride, \
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start, \
            causal_span, causal_prefix, causal_vid_end, is_pure_dense, use_multipole)
    if (head_dim == 64) {
        if (scalar_type_code == 0) CALL_BWD_DQ_BF16(__half, 64);
        else                       CALL_BWD_DQ_BF16(__nv_bfloat16, 64);
    } else {
        if (scalar_type_code == 0) CALL_BWD_DQ_BF16(__half, 128);
        else                       CALL_BWD_DQ_BF16(__nv_bfloat16, 128);
    }
    #undef CALL_BWD_DQ_BF16
}

} // namespace cu
} // namespace ray_attn
