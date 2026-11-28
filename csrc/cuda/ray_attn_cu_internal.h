#pragma once

// ============================================================================
// Internal Cross-TU Declarations Between Parallel `.cu` Translation Units
//
// Why this header exists:
//   Each heavy Tensor-Core MMA kernel family (`fwd_mma_d64`, `d96`, `d128`, `d256`,
//   `bwd_bf16_dq`, `bwd_bf16_dkv`, `bwd_fp8_dq`, `bwd_fp8_dkv`) lives in its own
//   `.cu` file so Ninja + `nvcc`/`ptxas` compile all register-intensive kernels
//   concurrently across CPU cores. Pipeline orchestrators (`ray_attn_bricks_router.cu`
//   and `ray_attn_bwd_prep.cu`) call into those per-TU launchers via `ray_attn::cu::*`.
//
//   Header-isolation rule: never include PyTorch/ATen headers here.
// ============================================================================

#include <cuda_runtime.h>
#include <cstdint>

namespace ray_attn {
namespace cu {

// Dispatch helper mapping runtime `(head_dim, scalar_type_code)` to `<T, D>` templates
// across all 4 supported forward head dimensions (`64, 96, 128, 256`) and `{FP16, BF16}`.
#define RAY_DISPATCH_D_2TYPE(HEAD_DIM, SCALAR_CODE, FN_CALL) \
    do {                                                     \
        if ((HEAD_DIM) == 64) {                              \
            if ((SCALAR_CODE) == 0) { FN_CALL(__half, 64); } \
            else { FN_CALL(__nv_bfloat16, 64); }             \
        } else if ((HEAD_DIM) == 96) {                       \
            if ((SCALAR_CODE) == 0) { FN_CALL(__half, 96); } \
            else { FN_CALL(__nv_bfloat16, 96); }             \
        } else if ((HEAD_DIM) == 256) {                      \
            if ((SCALAR_CODE) == 0) { FN_CALL(__half, 256); }\
            else { FN_CALL(__nv_bfloat16, 256); }            \
        } else {                                             \
            if ((SCALAR_CODE) == 0) { FN_CALL(__half, 128); }\
            else { FN_CALL(__nv_bfloat16, 128); }            \
        }                                                    \
    } while (0)

template <int V>
struct IntTag {
    static constexpr int value = V;
};

// ----------------------------------------------------------------------------
// Shared Stat & Router Helpers
//   - `launch_finalize_mu_k_i64` : implemented in `ray_attn_rope_norm.cu`
//   - `launch_head_stats_1d_bwd` : implemented in `ray_attn_bricks_router.cu`
//   - `route_q_window_bwd`       : implemented in `ray_attn_bricks_router.cu`
// ----------------------------------------------------------------------------

void launch_finalize_mu_k_i64(
    cudaStream_t stream,
    const unsigned long long* mu_i64,
    float* mu_K,
    int64_t total_elems);

void launch_head_stats_1d_bwd(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    const void* K_nhd,
    const void* V_nhd,
    const void* cos_sin_k,
    float* mu_K,
    float* v_scale,
    int64_t total_hkv,
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    bool smooth_k,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start);

void route_q_window_bwd(
    cudaStream_t stream,
    int head_dim,
    const void* Q_bar,
    const void* K_bar,
    const void* brick_coords,
    const int32_t* brick_valid,
    const int32_t* brick_to_seq,
    float* S_coarse,
    float* head_importance,
    int32_t* active_indices,
    int32_t* skipped_indices,
    void* brick_counts,
    int64_t batch_size,
    int64_t h_q_count,
    int64_t h_kv_count,
    int64_t m_sb_start,
    int64_t cur_q_sb,
    int64_t num_kv_bricks,
    int64_t active_stride,
    int64_t skipped_stride,
    bool causal_dense,
    bool dense_mode,
    bool adaptive_heads,
    int eff_mid_mp_slabs,
    int radius_t,
    int radius_h,
    int radius_w,
    float sem_margin,
    int max_active_bricks,
    bool keep_temporal_anchors,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end);

// ----------------------------------------------------------------------------
// Per-Head-Dim Forward Tensor-Core MMA Launchers
//   Implemented in: `ray_attn_fwd_mma_d64.cu`, `d96.cu`, `d128.cu`, `d256.cu`
// ----------------------------------------------------------------------------

int query_dense_mma_occ_d64();
int query_sparse_mma_occ_d64();
int query_dense_mma_occ_d96();
int query_sparse_mma_occ_d96();
int query_dense_mma_occ_d128();
int query_sparse_mma_occ_d128();
int query_dense_mma_occ_d256();
int query_sparse_mma_occ_d256();

void ensure_fwd_mma_smem_d64(int scalar_type_code);
void ensure_fwd_mma_smem_d96(int scalar_type_code);
void ensure_fwd_mma_smem_d128(int scalar_type_code);
void ensure_fwd_mma_smem_d256(int scalar_type_code);

#define RAY_FWD_MMA_STEP_PARAMS \
    cudaStream_t stream, \
    int scalar_type_code, \
    dim3 q_grid, \
    const int8_t* Q_int8, \
    const float* Q_scale, \
    const int8_t* K_int8, \
    const float* K_scale, \
    const uint8_t* V_fp8_T, \
    const float* v_scale, \
    const int8_t* K_mp_int8, \
    const uint8_t* V_mp_fp8, \
    const void* mp_meta, \
    const int32_t* brick_to_seq, \
    const int32_t* fine_brick_valid, \
    const int32_t* active_indices, \
    const int32_t* skipped_indices, \
    const void* brick_counts, \
    const void* gate_logits_bsh, \
    void* output_nhd, \
    void* output_aux_nhd, \
    float* lse_bhs, \
    int32_t seq_len, \
    int32_t out_seq_offset, \
    int32_t out_seq_len, \
    int32_t aux_seq_len, \
    int32_t h_q_count, \
    int32_t h_q_stride_signed, \
    int32_t h_kv_count, \
    int32_t h_kv_stats_stride, \
    int32_t m_sb_start, \
    int32_t m_sb_win_count, \
    int32_t fine_kv_bricks, \
    int32_t mp_stride_bricks, \
    int32_t active_stride, \
    int32_t skipped_stride, \
    int32_t causal_span, \
    int32_t causal_prefix, \
    int32_t causal_vid_end, \
    int32_t halo_brk_start, \
    int32_t halo_brk_len, \
    int32_t sun_brk_base, \
    bool is_pure_dense, \
    bool use_multipole, \
    bool qk_fp8, \
    float* out_scale_pri, \
    float* out_scale_aux

void launch_fwd_mma_step_d64(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_mma_step_d96(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_mma_step_d128(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_mma_step_d256(RAY_FWD_MMA_STEP_PARAMS);

int query_dense_nvfp4_occ_d64();
int query_sparse_nvfp4_occ_d64();
int query_dense_nvfp4_occ_d96();
int query_sparse_nvfp4_occ_d96();
int query_dense_nvfp4_occ_d128();
int query_sparse_nvfp4_occ_d128();
int query_dense_nvfp4_occ_d256();
int query_sparse_nvfp4_occ_d256();

void ensure_fwd_nvfp4_smem_d64(int scalar_type_code);
void ensure_fwd_nvfp4_smem_d96(int scalar_type_code);
void ensure_fwd_nvfp4_smem_d128(int scalar_type_code);
void ensure_fwd_nvfp4_smem_d256(int scalar_type_code);

void launch_fwd_nvfp4_step_d64(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_nvfp4_step_d96(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_nvfp4_step_d128(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_nvfp4_step_d256(RAY_FWD_MMA_STEP_PARAMS);

int query_dense_sm80_occ_d64();
int query_sparse_sm80_occ_d64();
int query_dense_sm80_occ_d96();
int query_sparse_sm80_occ_d96();
int query_dense_sm80_occ_d128();
int query_sparse_sm80_occ_d128();
int query_dense_sm80_occ_d256();
int query_sparse_sm80_occ_d256();

void ensure_fwd_sm80_smem_d64(int scalar_type_code);
void ensure_fwd_sm80_smem_d96(int scalar_type_code);
void ensure_fwd_sm80_smem_d128(int scalar_type_code);
void ensure_fwd_sm80_smem_d256(int scalar_type_code);

void launch_fwd_sm80_step_d64(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_sm80_step_d96(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_sm80_step_d128(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_sm80_step_d256(RAY_FWD_MMA_STEP_PARAMS);

int query_dense_sm100_occ_d64();
int query_sparse_sm100_occ_d64();
int query_dense_sm100_occ_d96();
int query_sparse_sm100_occ_d96();
int query_dense_sm100_occ_d128();
int query_sparse_sm100_occ_d128();
int query_dense_sm100_occ_d256();
int query_sparse_sm100_occ_d256();

void ensure_fwd_sm100_smem_d64(int scalar_type_code);
void ensure_fwd_sm100_smem_d96(int scalar_type_code);
void ensure_fwd_sm100_smem_d128(int scalar_type_code);
void ensure_fwd_sm100_smem_d256(int scalar_type_code);

void launch_fwd_sm100_step_d64(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_sm100_step_d96(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_sm100_step_d128(RAY_FWD_MMA_STEP_PARAMS);
void launch_fwd_sm100_step_d256(RAY_FWD_MMA_STEP_PARAMS);

inline void ensure_fwd_mma_smem_any(int scalar_type_code, int head_dim, int quant_mode = 0) {
    if (quant_mode == 2 || quant_mode == 3) {
        if (head_dim == 64)       ensure_fwd_nvfp4_smem_d64(scalar_type_code);
        else if (head_dim == 96)  ensure_fwd_nvfp4_smem_d96(scalar_type_code);
        else if (head_dim == 256) ensure_fwd_nvfp4_smem_d256(scalar_type_code);
        else                      ensure_fwd_nvfp4_smem_d128(scalar_type_code);
    } else if (quant_mode == 4) {
        if (head_dim == 64)       ensure_fwd_sm80_smem_d64(scalar_type_code);
        else if (head_dim == 96)  ensure_fwd_sm80_smem_d96(scalar_type_code);
        else if (head_dim == 256) ensure_fwd_sm80_smem_d256(scalar_type_code);
        else                      ensure_fwd_sm80_smem_d128(scalar_type_code);
    } else if (quant_mode == 5 || quant_mode == 6) {
        if (head_dim == 64)       ensure_fwd_sm100_smem_d64(scalar_type_code);
        else if (head_dim == 96)  ensure_fwd_sm100_smem_d96(scalar_type_code);
        else if (head_dim == 256) ensure_fwd_sm100_smem_d256(scalar_type_code);
        else                      ensure_fwd_sm100_smem_d128(scalar_type_code);
    } else {
        if (head_dim == 64)       ensure_fwd_mma_smem_d64(scalar_type_code);
        else if (head_dim == 96)  ensure_fwd_mma_smem_d96(scalar_type_code);
        else if (head_dim == 256) ensure_fwd_mma_smem_d256(scalar_type_code);
        else                      ensure_fwd_mma_smem_d128(scalar_type_code);
    }
}

inline void launch_fwd_mma_any(
    cudaStream_t stream, int scalar_type_code, int head_dim, dim3 q_grid,
    const int8_t* Q_int8, const float* Q_scale, const int8_t* K_int8, const float* K_scale,
    const uint8_t* V_fp8_T, const float* v_scale, const int8_t* K_mp_int8, const uint8_t* V_mp_fp8,
    const void* mp_meta, const int32_t* brick_to_seq, const int32_t* fine_brick_valid,
    const int32_t* active_indices, const int32_t* skipped_indices, const void* brick_counts,
    const void* gate_logits_bsh, void* output_nhd, void* output_aux_nhd, float* lse_bhs,
    int32_t seq_len, int32_t out_seq_offset, int32_t out_seq_len, int32_t aux_seq_len,
    int32_t h_q_count, int32_t h_q_stride_signed, int32_t h_kv_count, int32_t h_kv_stats_stride,
    int32_t m_sb_start, int32_t m_sb_win_count, int32_t fine_kv_bricks, int32_t mp_stride_bricks,
    int32_t active_stride, int32_t skipped_stride,
    int32_t causal_span, int32_t causal_prefix, int32_t causal_vid_end,
    int32_t halo_brk_start, int32_t halo_brk_len, int32_t sun_brk_base,
    bool is_pure_dense, bool use_multipole, int quant_mode,
    float* out_scale_pri, float* out_scale_aux)
{
    const bool sub_flag = (quant_mode == 1 || quant_mode == 3 || quant_mode == 6);
    #define CALL_FWD_ANY(FN) \
        FN(stream, scalar_type_code, q_grid, \
           Q_int8, Q_scale, K_int8, K_scale, V_fp8_T, v_scale, K_mp_int8, V_mp_fp8, \
           mp_meta, brick_to_seq, fine_brick_valid, active_indices, skipped_indices, brick_counts, \
           gate_logits_bsh, output_nhd, output_aux_nhd, lse_bhs, \
           seq_len, out_seq_offset, out_seq_len, aux_seq_len, \
           h_q_count, h_q_stride_signed, h_kv_count, h_kv_stats_stride, \
           m_sb_start, m_sb_win_count, fine_kv_bricks, mp_stride_bricks, \
           active_stride, skipped_stride, causal_span, causal_prefix, causal_vid_end, \
           halo_brk_start, halo_brk_len, sun_brk_base, \
           is_pure_dense, use_multipole, sub_flag, out_scale_pri, out_scale_aux)
    if (quant_mode == 2 || quant_mode == 3) {
        if (head_dim == 64)       CALL_FWD_ANY(launch_fwd_nvfp4_step_d64);
        else if (head_dim == 96)  CALL_FWD_ANY(launch_fwd_nvfp4_step_d96);
        else if (head_dim == 256) CALL_FWD_ANY(launch_fwd_nvfp4_step_d256);
        else                      CALL_FWD_ANY(launch_fwd_nvfp4_step_d128);
    } else if (quant_mode == 4) {
        if (head_dim == 64)       CALL_FWD_ANY(launch_fwd_sm80_step_d64);
        else if (head_dim == 96)  CALL_FWD_ANY(launch_fwd_sm80_step_d96);
        else if (head_dim == 256) CALL_FWD_ANY(launch_fwd_sm80_step_d256);
        else                      CALL_FWD_ANY(launch_fwd_sm80_step_d128);
    } else if (quant_mode == 5 || quant_mode == 6) {
        if (head_dim == 64)       CALL_FWD_ANY(launch_fwd_sm100_step_d64);
        else if (head_dim == 96)  CALL_FWD_ANY(launch_fwd_sm100_step_d96);
        else if (head_dim == 256) CALL_FWD_ANY(launch_fwd_sm100_step_d256);
        else                      CALL_FWD_ANY(launch_fwd_sm100_step_d128);
    } else {
        if (head_dim == 64)       CALL_FWD_ANY(launch_fwd_mma_step_d64);
        else if (head_dim == 96)  CALL_FWD_ANY(launch_fwd_mma_step_d96);
        else if (head_dim == 256) CALL_FWD_ANY(launch_fwd_mma_step_d256);
        else                      CALL_FWD_ANY(launch_fwd_mma_step_d128);
    }
    #undef CALL_FWD_ANY
}

// ----------------------------------------------------------------------------
// Exact BF16/FP16 -> FP32 Backward MMA Launchers
//   - `ensure_bwd_dq_bf16_smem` / `launch_bwd_dq_bf16_step`  : `ray_attn_bwd_bf16_dq.cu`
//   - `launch_bwd_dkv_bf16_step`                             : `ray_attn_bwd_bf16_dkv.cu`
// ----------------------------------------------------------------------------

void ensure_bwd_dq_bf16_smem(int scalar_type_code, int head_dim);

void launch_bwd_dq_bf16_step(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    dim3 q_grid,
    const void* Q_sb,
    const void* dO_sb,
    const float* lse_sb,
    const float* delta_sb,
    const void* K_brk,
    const void* V_brk,
    const void* K_mp_t,
    const void* V_mp_t,
    const float* mp_log2w,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const int32_t* active_indices,
    const int32_t* skipped_indices,
    const void* brick_counts,
    const void* cos_sin_q,
    void* dq_pri_nhd,
    void* dq_aux_nhd,
    float* dK_mp_f32,
    float* dV_mp_f32,
    float sm_scale,
    int32_t seq_len,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride,
    int32_t h_kv_count,
    int32_t m_sb_start,
    int32_t cur_q_sb,
    int32_t num_kv_bricks,
    int32_t mp_stride_bricks,
    int32_t active_stride,
    int32_t skipped_stride,
    int32_t rope_mode,
    int32_t b_rope_count,
    int32_t rope_seq_offset,
    int32_t rope_seq_len,
    int32_t h_q_rope_count,
    int32_t h_q_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    bool is_pure_dense,
    bool use_multipole);

void launch_bwd_dkv_bf16_step(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    dim3 kv_grid,
    const void* Q_sb,
    const void* dO_sb,
    const float* lse_sb,
    const float* delta_sb,
    const void* K_brk,
    const void* V_brk,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const int32_t* kv_csr_offsets,
    const void* kv_csr_edges,
    const float* dK_mp_f32,
    const float* dV_mp_f32,
    const void* cos_sin_k,
    void* dk_pri_nhd,
    void* dv_pri_nhd,
    void* dk_aux_nhd,
    void* dv_aux_nhd,
    float sm_scale,
    int32_t seq_len,
    int32_t kv_pri_seq_len,
    int32_t kv_aux_seq_len,
    int32_t h_q_count,
    int32_t h_kv_count,
    int32_t h_kv_stride,
    int32_t num_q_sb,
    int32_t num_kv_bricks,
    int32_t mp_head_poles,
    int32_t rope_mode,
    int32_t b_rope_count,
    int32_t rope_seq_offset,
    int32_t rope_seq_len,
    int32_t h_kv_rope_count,
    int32_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    bool is_pure_dense,
    bool use_multipole);

// ----------------------------------------------------------------------------
// All-WHT FP8 E4M3 Backward Gather & MMA Launchers
//   - Gather, Multipole Un-WHT, & `dQ` MMA : `ray_attn_bwd_fp8_dq.cu`
//   - `dKV` MMA                            : `ray_attn_bwd_fp8_dkv.cu`
// ----------------------------------------------------------------------------

void ensure_bwd_dq_fp8_smem(int scalar_type_code, int head_dim);

void launch_bwd_gather_kv_fp8(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    dim3 kv_grid,
    const void* K_nhd,
    const void* V_nhd,
    const void* cos_sin_k,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const float* mu_K,
    uint8_t* kw_ptr,
    uint8_t* kt_ptr,
    uint8_t* vw_ptr,
    float* kw_sc_ptr,
    float* vw_sc_ptr,
    float* kb_sc_ptr,
    void* K_bar,
    void* K_mp_t,
    void* V_mp_t,
    float* mp_log2w,
    float sm_scale,
    int64_t seq_len,
    int64_t h_kv_count,
    int64_t h_kv_stride,
    int64_t h_kv_stats_stride,
    int64_t num_kv_bricks,
    int64_t mp_stride_bricks,
    bool need_centroids,
    bool emit_multipoles,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_kv_rope_count,
    int64_t h_kv_rope_start);

void launch_bwd_gather_q_do_fp8(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    dim3 q_grid,
    const void* Q_nhd,
    const void* dO_raw_nhd,
    const void* cos_sin_q,
    const float* lse_bhs,
    const float* delta_bhs,
    const int32_t* brick_to_seq,
    const float* mu_K,
    uint8_t* qw_ptr,
    uint8_t* qt_ptr,
    uint8_t* dow_ptr,
    uint8_t* dot_ptr,
    float* qw_sc_ptr,
    float* dw_sc_ptr,
    float* qs_sc_ptr,
    float* ds_sc_ptr,
    float* lse_sb,
    float* delta_sb,
    void* Q_bar,
    float sm_scale,
    int64_t seq_len,
    int64_t lse_seq_len,
    int64_t h_q_count,
    int64_t h_q_stride,
    int64_t h_kv_count,
    int64_t h_kv_stats_stride,
    int64_t m_sb_start,
    int64_t cur_q_sb,
    bool need_centroids,
    int rope_mode,
    int64_t b_rope_count,
    int64_t rope_seq_offset,
    int64_t rope_seq_len,
    int64_t h_q_rope_count,
    int64_t h_q_rope_start);

void launch_bwd_unwht_multipoles(
    cudaStream_t stream,
    int head_dim,
    float* dK_mp_f32,
    float* dV_mp_f32,
    int64_t total_hkv,
    int64_t fine_poles,
    int64_t head_poles_stride);

void launch_bwd_dq_fp8_step(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    dim3 q_grid,
    const uint8_t* qw_ptr,
    const uint8_t* qt_ptr,
    const uint8_t* dow_ptr,
    const uint8_t* dot_ptr,
    const float* qw_sc_ptr,
    const float* dw_sc_ptr,
    const float* qs_sc_ptr,
    const float* ds_sc_ptr,
    const float* lse_sb,
    const float* delta_sb,
    const uint8_t* kw_ptr,
    const uint8_t* kt_ptr,
    const uint8_t* vw_ptr,
    const float* kw_sc_ptr,
    const float* vw_sc_ptr,
    const float* kb_sc_ptr,
    const void* K_mp_t,
    const void* V_mp_t,
    const float* mp_log2w,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const int32_t* active_indices,
    const int32_t* skipped_indices,
    const void* brick_counts,
    const void* cos_sin_q,
    void* dq_pri_nhd,
    void* dq_aux_nhd,
    float* dK_mp_f32,
    float* dV_mp_f32,
    float sm_scale,
    int32_t seq_len,
    int32_t out_seq_len,
    int32_t aux_seq_len,
    int32_t h_q_count,
    int32_t h_q_stride,
    int32_t h_kv_count,
    int32_t m_sb_start,
    int32_t cur_q_sb,
    int32_t num_kv_bricks,
    int32_t mp_stride_bricks,
    int32_t active_stride,
    int32_t skipped_stride,
    int32_t rope_mode,
    int32_t b_rope_count,
    int32_t rope_seq_offset,
    int32_t rope_seq_len,
    int32_t h_q_rope_count,
    int32_t h_q_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    bool is_pure_dense,
    bool use_multipole);

void launch_bwd_dkv_fp8_step(
    cudaStream_t stream,
    int scalar_type_code,
    int head_dim,
    dim3 kv_grid,
    const uint8_t* qw_ptr,
    const uint8_t* qt_ptr,
    const uint8_t* dow_ptr,
    const uint8_t* dot_ptr,
    const float* qw_sc_ptr,
    const float* dw_sc_ptr,
    const float* qs_sc_ptr,
    const float* ds_sc_ptr,
    const float* lse_sb,
    const float* delta_sb,
    const uint8_t* kw_ptr,
    const uint8_t* vw_ptr,
    const float* kw_sc_ptr,
    const float* vw_sc_ptr,
    const int32_t* brick_to_seq,
    const int32_t* brick_valid,
    const int32_t* kv_csr_offsets,
    const void* kv_csr_edges,
    const float* dK_mp_f32,
    const float* dV_mp_f32,
    const void* cos_sin_k,
    void* dk_pri_nhd,
    void* dv_pri_nhd,
    void* dk_aux_nhd,
    void* dv_aux_nhd,
    float sm_scale,
    int32_t seq_len,
    int32_t kv_pri_seq_len,
    int32_t kv_aux_seq_len,
    int32_t h_q_count,
    int32_t h_kv_count,
    int32_t h_kv_stride,
    int32_t num_q_sb,
    int32_t num_kv_bricks,
    int32_t mp_head_poles,
    int32_t rope_mode,
    int32_t b_rope_count,
    int32_t rope_seq_offset,
    int32_t rope_seq_len,
    int32_t h_kv_rope_count,
    int32_t h_kv_rope_start,
    int32_t causal_span,
    int32_t causal_prefix,
    int32_t causal_vid_end,
    bool is_pure_dense,
    bool use_multipole);

} // namespace cu
} // namespace ray_attn
