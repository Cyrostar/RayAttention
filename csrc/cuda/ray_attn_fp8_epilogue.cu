// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): `FP8` Factorized Rescaling
// Epilogue & Stage-C (`return_fp8=True`) Zero-`BF16` Bridge Kernels
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_FP8_TU_EPILOGUE 1
#include "ray_attn_kernels.h"
#include "cuda/ray_attn_fp8_linear.cuh"

extern "C" {

int launch_fp8_rescale_epilogue(
    void* stream_ptr,
    int mm_type_code,
    int out_type_code,
    const void* mm_out,
    const float* x_scale,
    bool x_per_row,
    const float* w_scale,
    int w_scale_mode,
    float global_scale,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t rows,
    int64_t cols)
{
    return ray_attn::fp8_lin::launch_fp8_rescale_epilogue_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        mm_type_code,
        out_type_code,
        mm_out,
        x_scale,
        x_per_row,
        w_scale,
        w_scale_mode,
        global_scale,
        bias_ptr,
        bias_type_code,
        out_ptr,
        rows,
        cols
    );
}

int launch_fp8_stage_c_to_row(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_row_out,
    float* row_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    return ray_attn::fp8_lin::launch_fp8_stage_c_to_row_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        stage_c_fp8,
        stage_c_scale,
        fp8_row_out,
        row_scale_out,
        rows,
        num_heads,
        head_dim
    );
}

int launch_fp8_stage_c_to_static(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    const float* input_scale,
    uint8_t* fp8_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    return ray_attn::fp8_lin::launch_fp8_stage_c_to_static_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        stage_c_fp8,
        stage_c_scale,
        input_scale,
        fp8_out,
        rows,
        num_heads,
        head_dim
    );
}

int launch_fp8_stage_c_to_block128(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_blk_out,
    float* blk_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    return ray_attn::fp8_lin::launch_fp8_stage_c_to_block128_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        stage_c_fp8,
        stage_c_scale,
        fp8_blk_out,
        blk_scale_out,
        rows,
        num_heads,
        head_dim
    );
}

} // extern "C"
