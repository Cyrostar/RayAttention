// ============================================================================
// Parallel CUDA Translation Unit: All-WHT FP8 E4M3 Backward Gather & `dQ` (22 Kernels)
//
// Instantiates:
//   - `gather_bwd_kv_bricks_fp8_nhd_kernel` & `gather_bwd_q_do_superbricks_fp8_nhd_kernel`
//   - `unwht_bwd_multipole_grads_kernel`
//   - `ray_attn_bwd_dq_fp8_kernel<data_t, D, DENSE, USE_MP>` (`D in {64, 128}`)
// Separated from `ray_attn_bwd_fp8_dkv.cu` so `ptxas` optimizes `dQ` and `dKV`
// `255`-register FP8 MMA loops concurrently across CPU cores.
// ============================================================================

#include "ray_attn_kernels.h"
#include "cuda/ray_attn_cu_internal.h"
#include "cuda/ray_attn_bwd_fp8_gather.cuh"
#include "cuda/ray_attn_bwd_fp8_dq.cuh"

using namespace ray_attn;

namespace {

template <int D>
constexpr size_t bwd_dq_fp8_smem_bytes() {
    constexpr size_t tile_bytes = static_cast<size_t>(BLOCK_N * D);
    constexpr size_t stage_a    = 3 * tile_bytes + 1536 + 2 * (2 * BLOCK_N * 68 * 2);
    constexpr size_t stage_b    = 10 * tile_bytes + 1024;
    return ((stage_a > stage_b) ? stage_a : stage_b) + 256;
}

template <typename data_t, int D>
void ensure_bwd_dq_fp8_smem_attrs_impl() {
    static bool s_attr_set = false;
    if (!s_attr_set) {
        constexpr int smem_sz = static_cast<int>(bwd_dq_fp8_smem_bytes<D>());
        cudaFuncSetAttribute(ray_attn_bwd_dq_fp8_kernel<data_t, D, true, false>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dq_fp8_kernel<data_t, D, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dq_fp8_kernel<data_t, D, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(ray_attn_bwd_dq_fp8_kernel<data_t, D, true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_bwd_dq_fp8_kernel<data_t, D, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        cudaFuncSetAttribute(ray_attn_bwd_dq_fp8_kernel<data_t, D, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz);
        s_attr_set = true;
    }
}

template <typename data_t, int D>
void launch_bwd_dq_fp8_typed(
    cudaStream_t stream, dim3 q_grid,
    const uint8_t* qw_ptr, const uint8_t* qt_ptr, const uint8_t* dow_ptr, const uint8_t* dot_ptr,
    const float* qw_sc_ptr, const float* dw_sc_ptr, const float* qs_sc_ptr, const float* ds_sc_ptr,
    const float* lse_sb, const float* delta_sb,
    const uint8_t* kw_ptr, const uint8_t* kt_ptr, const uint8_t* vw_ptr,
    const float* kw_sc_ptr, const float* vw_sc_ptr, const float* kb_sc_ptr,
    const void* K_mp_t, const void* V_mp_t, const float* mp_log2w,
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
    constexpr size_t SMEM_FP8_BYTES = bwd_dq_fp8_smem_bytes<D>();
    if (is_pure_dense) {
        ray_attn_bwd_dq_fp8_kernel<data_t, D, true, false><<<q_grid, MMA_THREADS, SMEM_FP8_BYTES, stream>>>(
            qw_ptr, qt_ptr, dow_ptr, dot_ptr,
            qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr,
            lse_sb, delta_sb,
            kw_ptr, kt_ptr, vw_ptr,
            kw_sc_ptr, vw_sc_ptr, kb_sc_ptr,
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
        ray_attn_bwd_dq_fp8_kernel<data_t, D, false, true><<<q_grid, MMA_THREADS, SMEM_FP8_BYTES, stream>>>(
            qw_ptr, qt_ptr, dow_ptr, dot_ptr,
            qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr,
            lse_sb, delta_sb,
            kw_ptr, kt_ptr, vw_ptr,
            kw_sc_ptr, vw_sc_ptr, kb_sc_ptr,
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
        ray_attn_bwd_dq_fp8_kernel<data_t, D, false, false><<<q_grid, MMA_THREADS, SMEM_FP8_BYTES, stream>>>(
            qw_ptr, qt_ptr, dow_ptr, dot_ptr,
            qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr,
            lse_sb, delta_sb,
            kw_ptr, kt_ptr, vw_ptr,
            kw_sc_ptr, vw_sc_ptr, kb_sc_ptr,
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

void ensure_bwd_dq_fp8_smem(int scalar_type_code, int head_dim) {
    if (head_dim == 64) {
        if (scalar_type_code == 0) ensure_bwd_dq_fp8_smem_attrs_impl<__half, 64>();
        else                       ensure_bwd_dq_fp8_smem_attrs_impl<__nv_bfloat16, 64>();
    } else {
        if (scalar_type_code == 0) ensure_bwd_dq_fp8_smem_attrs_impl<__half, 128>();
        else                       ensure_bwd_dq_fp8_smem_attrs_impl<__nv_bfloat16, 128>();
    }
}

void launch_bwd_gather_kv_fp8(
    cudaStream_t stream, int scalar_type_code, int head_dim, dim3 kv_grid,
    const void* K_nhd, const void* V_nhd, const void* cos_sin_k,
    const int32_t* brick_to_seq, const int32_t* brick_valid, const float* mu_K,
    uint8_t* kw_ptr, uint8_t* kt_ptr, uint8_t* vw_ptr,
    float* kw_sc_ptr, float* vw_sc_ptr, float* kb_sc_ptr,
    void* K_bar, void* K_mp_t, void* V_mp_t, float* mp_log2w,
    float sm_scale, int64_t seq_len, int64_t h_kv_count, int64_t h_kv_stride, int64_t h_kv_stats_stride,
    int64_t num_kv_bricks, int64_t mp_stride_bricks,
    bool need_centroids, bool emit_multipoles,
    int rope_mode, int64_t b_rope_count, int64_t rope_seq_offset, int64_t rope_seq_len,
    int64_t h_kv_rope_count, int64_t h_kv_rope_start)
{
    int kv_threads = 2 * head_dim;
    #define CALL_GATHER_KV_FP8(T, D_CONST) \
        gather_bwd_kv_bricks_fp8_nhd_kernel<T, D_CONST><<<kv_grid, kv_threads, 0, stream>>>( \
            static_cast<const T*>(K_nhd), static_cast<const T*>(V_nhd), static_cast<const float*>(cos_sin_k), \
            brick_to_seq, brick_valid, mu_K, kw_ptr, kt_ptr, vw_ptr, kw_sc_ptr, vw_sc_ptr, kb_sc_ptr, \
            static_cast<__half*>(K_bar), static_cast<T*>(K_mp_t), static_cast<T*>(V_mp_t), mp_log2w, \
            sm_scale, seq_len, h_kv_count, h_kv_stride, h_kv_stats_stride, num_kv_bricks, mp_stride_bricks, \
            need_centroids, emit_multipoles, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, \
            h_kv_rope_count, h_kv_rope_start)
    if (head_dim == 64) {
        if (scalar_type_code == 0) CALL_GATHER_KV_FP8(__half, 64);
        else                       CALL_GATHER_KV_FP8(__nv_bfloat16, 64);
    } else {
        if (scalar_type_code == 0) CALL_GATHER_KV_FP8(__half, 128);
        else                       CALL_GATHER_KV_FP8(__nv_bfloat16, 128);
    }
    #undef CALL_GATHER_KV_FP8
}

void launch_bwd_gather_q_do_fp8(
    cudaStream_t stream, int scalar_type_code, int head_dim, dim3 q_grid,
    const void* Q_nhd, const void* dO_raw_nhd, const void* cos_sin_q,
    const float* lse_bhs, const float* delta_bhs, const int32_t* brick_to_seq, const float* mu_K,
    uint8_t* qw_ptr, uint8_t* qt_ptr, uint8_t* dow_ptr, uint8_t* dot_ptr,
    float* qw_sc_ptr, float* dw_sc_ptr, float* qs_sc_ptr, float* ds_sc_ptr,
    float* lse_sb, float* delta_sb, void* Q_bar,
    float sm_scale, int64_t seq_len, int64_t lse_seq_len,
    int64_t h_q_count, int64_t h_q_stride, int64_t h_kv_count, int64_t h_kv_stats_stride,
    int64_t m_sb_start, int64_t cur_q_sb, bool need_centroids,
    int rope_mode, int64_t b_rope_count, int64_t rope_seq_offset, int64_t rope_seq_len,
    int64_t h_q_rope_count, int64_t h_q_rope_start)
{
    int kv_threads = 2 * head_dim;
    #define CALL_GATHER_QDO_FP8(T, D_CONST) \
        gather_bwd_q_do_superbricks_fp8_nhd_kernel<T, D_CONST><<<q_grid, kv_threads, 0, stream>>>( \
            static_cast<const T*>(Q_nhd), static_cast<const T*>(dO_raw_nhd), static_cast<const float*>(cos_sin_q), \
            lse_bhs, delta_bhs, brick_to_seq, mu_K, qw_ptr, qt_ptr, dow_ptr, dot_ptr, \
            qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr, lse_sb, delta_sb, static_cast<__half*>(Q_bar), \
            sm_scale, seq_len, lse_seq_len, h_q_count, h_q_stride, h_kv_count, h_kv_stats_stride, \
            m_sb_start, cur_q_sb, need_centroids, rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, \
            h_q_rope_count, h_q_rope_start)
    if (head_dim == 64) {
        if (scalar_type_code == 0) CALL_GATHER_QDO_FP8(__half, 64);
        else                       CALL_GATHER_QDO_FP8(__nv_bfloat16, 64);
    } else {
        if (scalar_type_code == 0) CALL_GATHER_QDO_FP8(__half, 128);
        else                       CALL_GATHER_QDO_FP8(__nv_bfloat16, 128);
    }
    #undef CALL_GATHER_QDO_FP8
}

void launch_bwd_unwht_multipoles(
    cudaStream_t stream,
    int head_dim,
    float* dK_mp_f32,
    float* dV_mp_f32,
    int64_t total_hkv,
    int64_t fine_poles,
    int64_t head_poles_stride)
{
    if (head_dim == 64) {
        constexpr int64_t ROWS_PER_CTA = 256 / 8;
        dim3 uw_grid(static_cast<unsigned int>((fine_poles + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                     static_cast<unsigned int>(total_hkv));
        unwht_bwd_multipole_grads_kernel<64><<<uw_grid, 256, 0, stream>>>(
            dK_mp_f32, dV_mp_f32, fine_poles, head_poles_stride);
    } else {
        constexpr int64_t ROWS_PER_CTA = 256 / 16;
        dim3 uw_grid(static_cast<unsigned int>((fine_poles + ROWS_PER_CTA - 1) / ROWS_PER_CTA),
                     static_cast<unsigned int>(total_hkv));
        unwht_bwd_multipole_grads_kernel<128><<<uw_grid, 256, 0, stream>>>(
            dK_mp_f32, dV_mp_f32, fine_poles, head_poles_stride);
    }
}

void launch_bwd_dq_fp8_step(
    cudaStream_t stream, int scalar_type_code, int head_dim, dim3 q_grid,
    const uint8_t* qw_ptr, const uint8_t* qt_ptr, const uint8_t* dow_ptr, const uint8_t* dot_ptr,
    const float* qw_sc_ptr, const float* dw_sc_ptr, const float* qs_sc_ptr, const float* ds_sc_ptr,
    const float* lse_sb, const float* delta_sb,
    const uint8_t* kw_ptr, const uint8_t* kt_ptr, const uint8_t* vw_ptr,
    const float* kw_sc_ptr, const float* vw_sc_ptr, const float* kb_sc_ptr,
    const void* K_mp_t, const void* V_mp_t, const float* mp_log2w,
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
    #define CALL_BWD_DQ_FP8(T, D_CONST) \
        launch_bwd_dq_fp8_typed<T, D_CONST>( \
            stream, q_grid, qw_ptr, qt_ptr, dow_ptr, dot_ptr, qw_sc_ptr, dw_sc_ptr, qs_sc_ptr, ds_sc_ptr, \
            lse_sb, delta_sb, kw_ptr, kt_ptr, vw_ptr, kw_sc_ptr, vw_sc_ptr, kb_sc_ptr, \
            K_mp_t, V_mp_t, mp_log2w, brick_to_seq, brick_valid, active_indices, skipped_indices, brick_counts, \
            cos_sin_q, dq_pri_nhd, dq_aux_nhd, dK_mp_f32, dV_mp_f32, sm_scale, \
            seq_len, out_seq_len, aux_seq_len, h_q_count, h_q_stride, h_kv_count, \
            m_sb_start, cur_q_sb, num_kv_bricks, mp_stride_bricks, active_stride, skipped_stride, \
            rope_mode, b_rope_count, rope_seq_offset, rope_seq_len, h_q_rope_count, h_q_rope_start, \
            causal_span, causal_prefix, causal_vid_end, is_pure_dense, use_multipole)
    if (head_dim == 64) {
        if (scalar_type_code == 0) CALL_BWD_DQ_FP8(__half, 64);
        else                       CALL_BWD_DQ_FP8(__nv_bfloat16, 64);
    } else {
        if (scalar_type_code == 0) CALL_BWD_DQ_FP8(__half, 128);
        else                       CALL_BWD_DQ_FP8(__nv_bfloat16, 128);
    }
    #undef CALL_BWD_DQ_FP8
}

} // namespace cu
} // namespace ray_attn
