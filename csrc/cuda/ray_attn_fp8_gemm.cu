// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): Zero-Unpack Small-M `FP8` GEMV
// & `128x128` Block-Scaled Tensor-Core MMA (`SM89` / `SM90` / `SM120a`)
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_FP8_TU_GEMM 1
#include "ray_attn_kernels.h"
#include "cuda/ray_attn_fp8_linear.cuh"

extern "C" {

int launch_fp8_small_m_gemv(
    void* stream_ptr,
    const uint8_t* x_fp8,
    const uint8_t* w_fp8,
    bool x_is_e5m2,
    bool w_is_e5m2,
    const float* x_scale,
    int x_scale_mode,
    const float* w_scale,
    int w_scale_mode,
    int block_n,
    int block_k,
    int64_t x_sb_k,
    int64_t w_sb_k,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int out_type_code,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim)
{
    return ray_attn::fp8_lin::launch_fp8_small_m_gemv_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        x_fp8,
        w_fp8,
        x_is_e5m2,
        w_is_e5m2,
        x_scale,
        x_scale_mode,
        w_scale,
        w_scale_mode,
        block_n,
        block_k,
        x_sb_k,
        w_sb_k,
        bias_ptr,
        bias_type_code,
        out_ptr,
        out_type_code,
        m_rows,
        n_cols,
        k_dim
    );
}

int launch_fp8_block128_mma(
    void* stream_ptr,
    const uint8_t* x_fp8,
    const uint8_t* w_fp8,
    const float* x_scale,
    int x_scale_mode,
    const float* w_scale,
    int w_scale_mode,
    int block_n,
    int block_k,
    int64_t x_sb_k,
    int64_t w_sb_k,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int out_type_code,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim)
{
    return ray_attn::fp8_lin::launch_fp8_block128_mma_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        x_fp8,
        w_fp8,
        x_scale,
        x_scale_mode,
        w_scale,
        w_scale_mode,
        block_n,
        block_k,
        x_sb_k,
        w_sb_k,
        bias_ptr,
        bias_type_code,
        out_ptr,
        out_type_code,
        m_rows,
        n_cols,
        k_dim
    );
}

} // extern "C"
