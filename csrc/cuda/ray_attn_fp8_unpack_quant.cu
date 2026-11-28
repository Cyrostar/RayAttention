// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): Zero-Spill `FP8` Weight Unpack,
// Weight Quantize (`unscaled`/`tensorwise`/`channelwise`/`blockwise`), and
// Dynamic / Static / `1x128` Block Activation Quantizer Kernels
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_FP8_TU_UNPACK_QUANT 1
#include "ray_attn_kernels.h"
#include "cuda/ray_attn_fp8_linear.cuh"

extern "C" {

int launch_fp8_dequant_weight(
    void* stream_ptr,
    const uint8_t* qweight,
    bool is_e5m2,
    const float* w_scale,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t w_sb_k,
    void* out_ptr,
    int out_type_code,
    int64_t rows,
    int64_t cols)
{
    return ray_attn::fp8_lin::launch_fp8_dequant_weight_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        qweight,
        is_e5m2,
        w_scale,
        scale_mode,
        block_n,
        block_k,
        w_sb_k,
        out_ptr,
        out_type_code,
        rows,
        cols
    );
}

int launch_fp8_quant_weight(
    void* stream_ptr,
    int in_type_code,
    const void* w_in,
    uint8_t* fp8_out,
    float* scale_out,
    int scale_mode,
    int block_n,
    int block_k,
    int64_t rows,
    int64_t cols,
    bool is_e5m2)
{
    return ray_attn::fp8_lin::launch_fp8_quant_weight_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        in_type_code,
        w_in,
        fp8_out,
        scale_out,
        scale_mode,
        block_n,
        block_k,
        rows,
        cols,
        is_e5m2
    );
}

int launch_fp8_quant_act_dynamic(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* row_scale_out,
    int64_t rows,
    int64_t cols,
    bool is_e5m2)
{
    return ray_attn::fp8_lin::launch_fp8_quant_act_dynamic_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        in_type_code,
        x_in,
        fp8_out,
        row_scale_out,
        rows,
        cols,
        is_e5m2
    );
}

int launch_fp8_quant_act_static(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    const float* input_scale,
    uint8_t* fp8_out,
    int64_t total_elems,
    bool is_e5m2)
{
    return ray_attn::fp8_lin::launch_fp8_quant_act_static_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        in_type_code,
        x_in,
        input_scale,
        fp8_out,
        total_elems,
        is_e5m2
    );
}

int launch_fp8_quant_act_block128(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* blk_scale_out,
    int64_t rows,
    int64_t cols,
    bool is_e5m2)
{
    return ray_attn::fp8_lin::launch_fp8_quant_act_block128_impl(
        reinterpret_cast<cudaStream_t>(stream_ptr),
        in_type_code,
        x_in,
        fp8_out,
        blk_scale_out,
        rows,
        cols,
        is_e5m2
    );
}

} // extern "C"
