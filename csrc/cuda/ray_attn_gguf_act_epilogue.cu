// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): `RayGGUFLinear` Activation
// Quantizers (`FP8` / `MXFP8`), Fused Rescaling Epilogue, & Stage-C Bridges
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_GGUF_TU_ACT_EPILOGUE 1
#include "cuda/ray_attn_gguf.cuh"
#include "ray_attn_kernels.h"

extern "C" {

int launch_gguf_quant_act_fp8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    float* row_amax_out,
    int64_t rows,
    int64_t cols)
{
    using namespace ray_attn::gguf_cu;
    if (rows == 0 || cols == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint32_t grid = static_cast<uint32_t>(rows);
    if (in_type_code == 0) {
        gguf_quant_act_fp8_kernel<0><<<grid, 256, 0, stream>>>(x_in, fp8_out, row_amax_out, rows, cols);
        return 0;
    }
    if (in_type_code == 1) {
        gguf_quant_act_fp8_kernel<1><<<grid, 256, 0, stream>>>(x_in, fp8_out, row_amax_out, rows, cols);
        return 0;
    }
    if (in_type_code == 2) {
        gguf_quant_act_fp8_kernel<2><<<grid, 256, 0, stream>>>(x_in, fp8_out, row_amax_out, rows, cols);
        return 0;
    }
    return -4;
}

int launch_gguf_quant_act_mxfp8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    uint8_t* fp8_out,
    uint8_t* ue8m0_scale_out,
    int64_t rows,
    int64_t cols,
    bool swizzled_scales)
{
    using namespace ray_attn::gguf_cu;
    if ((cols % 32) != 0) return -2;
    const int64_t total_elems = rows * cols;
    if (total_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t total_chunks32 = total_elems / 32;
    const uint32_t grid = static_cast<uint32_t>((total_chunks32 + 7) / 8);
    const int64_t k_blocks_swz = swizzled_scales ? (cols / 32) : 0;

    if (in_type_code == 0) {
        gguf_quant_act_mxfp8_kernel<0><<<grid, 256, 0, stream>>>(
            x_in, fp8_out, ue8m0_scale_out, total_elems, k_blocks_swz
        );
        return 0;
    }
    if (in_type_code == 1) {
        gguf_quant_act_mxfp8_kernel<1><<<grid, 256, 0, stream>>>(
            x_in, fp8_out, ue8m0_scale_out, total_elems, k_blocks_swz
        );
        return 0;
    }
    if (in_type_code == 2) {
        gguf_quant_act_mxfp8_kernel<2><<<grid, 256, 0, stream>>>(
            x_in, fp8_out, ue8m0_scale_out, total_elems, k_blocks_swz
        );
        return 0;
    }
    return -4;
}

int launch_gguf_fp8_rescale_epilogue(
    void* stream_ptr,
    int mm_type_code,
    int out_type_code,
    const void* mm_out,
    const float* x_row_amax,
    const float* w_row_amax,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t rows,
    int64_t cols)
{
    using namespace ray_attn::gguf_cu;
    const int64_t total_elems = rows * cols;
    if (total_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint32_t grid = ((cols & 3) == 0)
        ? static_cast<uint32_t>((total_elems + 1023) / 1024)
        : static_cast<uint32_t>((total_elems + 255) / 256);

#define RAY_LAUNCH_EPIL(MMC, OUTC)                                                                       \
    gguf_fp8_rescale_epilogue_kernel<MMC, OUTC><<<grid, 256, 0, stream>>>(                               \
        mm_out, x_row_amax, w_row_amax, bias_ptr, bias_type_code, out_ptr, total_elems, cols)

    if (mm_type_code == 2) {
        if (out_type_code == 0) { RAY_LAUNCH_EPIL(2, 0); return 0; }
        if (out_type_code == 1) { RAY_LAUNCH_EPIL(2, 1); return 0; }
        if (out_type_code == 2) { RAY_LAUNCH_EPIL(2, 2); return 0; }
    } else if (mm_type_code == 1) {
        if (out_type_code == 0) { RAY_LAUNCH_EPIL(1, 0); return 0; }
        if (out_type_code == 1) { RAY_LAUNCH_EPIL(1, 1); return 0; }
        if (out_type_code == 2) { RAY_LAUNCH_EPIL(1, 2); return 0; }
    } else if (mm_type_code == 0) {
        if (out_type_code == 0) { RAY_LAUNCH_EPIL(0, 0); return 0; }
        if (out_type_code == 1) { RAY_LAUNCH_EPIL(0, 1); return 0; }
        if (out_type_code == 2) { RAY_LAUNCH_EPIL(0, 2); return 0; }
    }
#undef RAY_LAUNCH_EPIL
    return -4;
}

int launch_gguf_stage_c_to_fp8_row(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* fp8_row_out,
    float* row_amax_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    using namespace ray_attn::gguf_cu;
    if ((head_dim & 3) != 0 || num_heads <= 0) return -2;
    if (rows == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    gguf_stage_c_to_fp8_row_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
        stage_c_fp8, stage_c_scale, fp8_row_out, row_amax_out, rows, num_heads, head_dim
    );
    return 0;
}

int launch_gguf_stage_c_to_mxfp8(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    uint8_t* mxfp8_out,
    uint8_t* ue8m0_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim,
    bool swizzled_scales)
{
    using namespace ray_attn::gguf_cu;
    if ((head_dim % 32) != 0 || num_heads <= 0) return -2;
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    const int64_t total_elems = rows * cols;
    if (total_elems == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t total_chunks32 = total_elems / 32;
    const uint32_t grid = static_cast<uint32_t>((total_chunks32 + 7) / 8);
    const int64_t k_blocks_swz = swizzled_scales ? (cols / 32) : 0;
    gguf_stage_c_to_mxfp8_kernel<<<grid, 256, 0, stream>>>(
        stage_c_fp8, stage_c_scale, mxfp8_out, ue8m0_scale_out, total_elems, cols, num_heads, head_dim, k_blocks_swz
    );
    return 0;
}

} // extern "C"
