// ============================================================================
// Parallel CUDA Translation Unit: Exact BF16/FP16 -> FP32 Backward `dKV` (12 Kernels)
//
// Instantiates `ray_attn_bwd_dkv_kernel<data_t, D, DENSE, USE_MP>` (`D in {64, 128}`)
// for key-parallel transposed-CSR `dK, dV` + multipole pullback + GQA reduction.
// ============================================================================

#include "ray_attn_kernels.h"
#include "cuda/ray_attn_cu_internal.h"
#include "cuda/ray_attn_bwd_dkv.cuh"

using namespace ray_attn;

namespace {

template <int D>
constexpr size_t bwd_dkv_smem_bytes() {
    constexpr size_t stage_bytes = static_cast<size_t>(64 * D * 2);
    return 4 * stage_bytes + 16384 + 1024;
}

template <typename data_t, int D>
void ensure_bwd_dkv_smem_attrs_impl() {
    static bool s_attr_set = false;
    if (!s_attr_set) {
        constexpr int smem_sz = static_cast<int>(bwd_dkv_smem_bytes<D>());
        cudaFuncSetAttribute(ray_attn_bwd_dkv_kernel<data_t, D, true, false>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dkv_kernel<data_t, D, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dkv_kernel<data_t, D, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dkv_kernel<data_t, D, true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_bwd_dkv_kernel<data_t, D, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_bwd_dkv_kernel<data_t, D, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        s_attr_set = true;
    }
}

template <typename data_t, int D>
void launch_bwd_dkv_bf16_typed(
    cudaStream_t stream, dim3 kv_grid,
    const void* Q_sb, const void* dO_sb, const float* lse_sb, const float* delta_sb,
    const void* K_brk, const void* V_brk,
    const int32_t* brick_to_seq, const int32_t* brick_valid,
    const int32_t* kv_csr_offsets, const void* kv_csr_edges,
    const float* dK_mp_f32, const float* dV_mp_f32,
    const void* cos_sin_k, void* dk_pri_nhd, void* dv_pri_nhd, void* dk_aux_nhd, void* dv_aux_nhd,
    float sm_scale, int32_t seq_len, int32_t kv_pri_seq_len, int32_t kv_aux_seq_len,
    int32_t h_q_count, int32_t h_kv_count, int32_t h_kv_stride,
    int32_t num_q_sb, int32_t num_kv_bricks, int32_t mp_head_poles,
    int32_t rope_mode, int32_t b_rope_count, int32_t rope_seq_offset, int32_t rope_seq_len,
    int32_t h_kv_rope_count, int32_t h_kv_rope_start,
    int32_t causal_span, int32_t causal_prefix, int32_t causal_vid_end,
    bool is_pure_dense, bool use_multipole)
{
    ensure_bwd_dkv_smem_attrs_impl<data_t, D>();
    constexpr size_t SMEM_BYTES = bwd_dkv_smem_bytes<D>();
    if (is_pure_dense) {
        ray_attn_bwd_dkv_kernel<data_t, D, true, false><<<kv_grid, MMA_THREADS, SMEM_BYTES, stream>>>(
            static_cast<const data_t*>(Q_sb), static_cast<const data_t*>(dO_sb), lse_sb, delta_sb,
            static_cast<const data_t*>(K_brk), static_cast<const data_t*>(V_brk),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            static_cast<const float*>(cos_sin_k),
            static_cast<data_t*>(dk_pri_nhd), static_cast<data_t*>(dv_pri_nhd),
            static_cast<data_t*>(dk_aux_nhd), static_cast<data_t*>(dv_aux_nhd),
            sm_scale, seq_len, kv_pri_seq_len, kv_aux_seq_len,
            h_q_count, h_kv_count, h_kv_stride, num_q_sb, num_kv_bricks, mp_head_poles,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start
        );
    } else if (use_multipole) {
        ray_attn_bwd_dkv_kernel<data_t, D, false, true><<<kv_grid, MMA_THREADS, SMEM_BYTES, stream>>>(
            static_cast<const data_t*>(Q_sb), static_cast<const data_t*>(dO_sb), lse_sb, delta_sb,
            static_cast<const data_t*>(K_brk), static_cast<const data_t*>(V_brk),
            brick_to_seq, brick_valid, kv_csr_offsets, static_cast<const int2*>(kv_csr_edges),
            dK_mp_f32, dV_mp_f32,
            static_cast<const float*>(cos_sin_k),
            static_cast<data_t*>(dk_pri_nhd), static_cast<data_t*>(dv_pri_nhd),
            static_cast<data_t*>(dk_aux_nhd), static_cast<data_t*>(dv_aux_nhd),
            sm_scale, seq_len, kv_pri_seq_len, kv_aux_seq_len,
            h_q_count, h_kv_count, h_kv_stride, num_q_sb, num_kv_bricks, mp_head_poles,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start,
            causal_span, causal_prefix, causal_vid_end
        );
    } else {
        ray_attn_bwd_dkv_kernel<data_t, D, false, false><<<kv_grid, MMA_THREADS, SMEM_BYTES, stream>>>(
            static_cast<const data_t*>(Q_sb), static_cast<const data_t*>(dO_sb), lse_sb, delta_sb,
            static_cast<const data_t*>(K_brk), static_cast<const data_t*>(V_brk),
            brick_to_seq, brick_valid, kv_csr_offsets, static_cast<const int2*>(kv_csr_edges),
            nullptr, nullptr,
            static_cast<const float*>(cos_sin_k),
            static_cast<data_t*>(dk_pri_nhd), static_cast<data_t*>(dv_pri_nhd),
            static_cast<data_t*>(dk_aux_nhd), static_cast<data_t*>(dv_aux_nhd),
            sm_scale, seq_len, kv_pri_seq_len, kv_aux_seq_len,
            h_q_count, h_kv_count, h_kv_stride, num_q_sb, num_kv_bricks, mp_head_poles,
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start,
            causal_span, causal_prefix, causal_vid_end
        );
    }
}

} // anonymous namespace

namespace ray_attn {
namespace cu {

void launch_bwd_dkv_bf16_step(
    cudaStream_t stream, int scalar_type_code, int head_dim, dim3 kv_grid,
    const void* Q_sb, const void* dO_sb, const float* lse_sb, const float* delta_sb,
    const void* K_brk, const void* V_brk,
    const int32_t* brick_to_seq, const int32_t* brick_valid,
    const int32_t* kv_csr_offsets, const void* kv_csr_edges,
    const float* dK_mp_f32, const float* dV_mp_f32,
    const void* cos_sin_k, void* dk_pri_nhd, void* dv_pri_nhd, void* dk_aux_nhd, void* dv_aux_nhd,
    float sm_scale, int32_t seq_len, int32_t kv_pri_seq_len, int32_t kv_aux_seq_len,
    int32_t h_q_count, int32_t h_kv_count, int32_t h_kv_stride,
    int32_t num_q_sb, int32_t num_kv_bricks, int32_t mp_head_poles,
    int32_t rope_mode, int32_t b_rope_count, int32_t rope_seq_offset, int32_t rope_seq_len,
    int32_t h_kv_rope_count, int32_t h_kv_rope_start,
    int32_t causal_span, int32_t causal_prefix, int32_t causal_vid_end,
    bool is_pure_dense, bool use_multipole)
{
    #define CALL_BWD_DKV_BF16(T, D_CONST) \
        launch_bwd_dkv_bf16_typed<T, D_CONST>( \
            stream, kv_grid, Q_sb, dO_sb, lse_sb, delta_sb, K_brk, V_brk, \
            brick_to_seq, brick_valid, kv_csr_offsets, kv_csr_edges, dK_mp_f32, dV_mp_f32, cos_sin_k, \
            dk_pri_nhd, dv_pri_nhd, dk_aux_nhd, dv_aux_nhd, sm_scale, \
            seq_len, kv_pri_seq_len, kv_aux_seq_len, h_q_count, h_kv_count, h_kv_stride, \
            num_q_sb, num_kv_bricks, mp_head_poles, \
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_kv_rope_count, h_kv_rope_start, \
            causal_span, causal_prefix, causal_vid_end, is_pure_dense, use_multipole)
    if (head_dim == 64) {
        if (scalar_type_code == 0) CALL_BWD_DKV_BF16(__half, 64);
        else                       CALL_BWD_DKV_BF16(__nv_bfloat16, 64);
    } else {
        if (scalar_type_code == 0) CALL_BWD_DKV_BF16(__half, 128);
        else                       CALL_BWD_DKV_BF16(__nv_bfloat16, 128);
    }
    #undef CALL_BWD_DKV_BF16
}

} // namespace cu
} // namespace ray_attn
