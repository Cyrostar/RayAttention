// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): Zero-Spill `INT8 ConvRot`
// `W8A8` Tensor-Core MMA (`mma.m16n8k32.s32.s8.s8`), `__dp4a` GEMV, & Epilogue
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_CONVROT_TU_GEMM_EPILOGUE 1
#include "cuda/ray_attn_convrot.cuh"
#include "ray_attn_kernels.h"

namespace {

using namespace ray_attn::convrot_cu;

template <int OutDTypeCode>
int launch_convrot_w8a8_mma_typed(
    cudaStream_t stream,
    const int8_t* x_q,
    const int8_t* w_q,
    const float* x_scale,
    const float* w_scale,
    bool w_scale_per_row,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim)
{
    static bool s_attr_init = false;
    if (!s_attr_init) {
        cudaFuncSetAttribute(
            convrot_w8a8_mma_dequant_kernel<OutDTypeCode>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            CR_MMA_DYN_SMEM_BYTES
        );
        s_attr_init = true;
    }
    const int64_t tiles_m = (m_rows + CR_MMA_BM - 1) / CR_MMA_BM;
    const int64_t tiles_n = (n_cols + CR_MMA_BN - 1) / CR_MMA_BN;
    const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
    const dim3 block(256);
    convrot_w8a8_mma_dequant_kernel<OutDTypeCode><<<grid, block, CR_MMA_DYN_SMEM_BYTES, stream>>>(
        x_q, w_q, x_scale, w_scale, w_scale_per_row,
        bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim
    );
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" {

int launch_convrot_int8_rescale_epilogue(
    void* stream_ptr,
    const int32_t* mm_i32,
    const float* x_scale,
    const float* w_scale,
    bool w_scale_per_col,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t rows,
    int64_t cols,
    int out_type_code)
{
    if (rows <= 0 || cols <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int64_t vec_cols = (cols + 3) >> 2;
    const int64_t total_vecs = rows * vec_cols;
    const unsigned int blocks = static_cast<unsigned int>(
        min(static_cast<int64_t>(65535), (total_vecs + 255) / 256));
    const dim3 grid(blocks);
    const dim3 block(256);

    switch (out_type_code) {
        case CR_DTYPE_FP16:
            convrot_int8_rescale_epilogue_kernel<CR_DTYPE_FP16><<<grid, block, 0, stream>>>(
                mm_i32, x_scale, w_scale, w_scale_per_col, bias_ptr, bias_type_code, out_ptr, rows, cols);
            break;
        case CR_DTYPE_BF16:
            convrot_int8_rescale_epilogue_kernel<CR_DTYPE_BF16><<<grid, block, 0, stream>>>(
                mm_i32, x_scale, w_scale, w_scale_per_col, bias_ptr, bias_type_code, out_ptr, rows, cols);
            break;
        case CR_DTYPE_FP32:
            convrot_int8_rescale_epilogue_kernel<CR_DTYPE_FP32><<<grid, block, 0, stream>>>(
                mm_i32, x_scale, w_scale, w_scale_per_col, bias_ptr, bias_type_code, out_ptr, rows, cols);
            break;
        default:
            return -3;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_convrot_int8_gemv_dequant(
    void* stream_ptr,
    const int8_t* x_q,
    const int8_t* w_q,
    const float* x_scale,
    const float* w_scale,
    bool w_scale_per_row,
    const void* bias_ptr,
    int bias_type_code,
    void* out_ptr,
    int64_t m_rows,
    int64_t n_cols,
    int64_t k_dim,
    int out_type_code)
{
    if (m_rows <= 0 || n_cols <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_q) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_q) & 15u) == 0u);
    if (m_rows > 16 && k_dim >= 64 && (k_dim & 63) == 0 && (n_cols & 7) == 0 && aligned16) {
        static int s_cc_maj[16] = {0};
        int dev = 0;
        cudaGetDevice(&dev);
        int cc_maj = (dev >= 0 && dev < 16) ? s_cc_maj[dev] : 0;
        if (cc_maj == 0) {
            cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
            if (dev >= 0 && dev < 16) s_cc_maj[dev] = cc_maj;
        }
        if (cc_maj >= 8) {
            switch (out_type_code) {
                case CR_DTYPE_FP16:
                    return launch_convrot_w8a8_mma_typed<CR_DTYPE_FP16>(
                        stream, x_q, w_q, x_scale, w_scale, w_scale_per_row,
                        bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim);
                case CR_DTYPE_BF16:
                    return launch_convrot_w8a8_mma_typed<CR_DTYPE_BF16>(
                        stream, x_q, w_q, x_scale, w_scale, w_scale_per_row,
                        bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim);
                case CR_DTYPE_FP32:
                    return launch_convrot_w8a8_mma_typed<CR_DTYPE_FP32>(
                        stream, x_q, w_q, x_scale, w_scale, w_scale_per_row,
                        bias_ptr, bias_type_code, out_ptr, m_rows, n_cols, k_dim);
                default:
                    return -3;
            }
        }
    }

    const dim3 grid(
        static_cast<unsigned int>((n_cols + 7) / 8),
        static_cast<unsigned int>((m_rows + 3) / 4));
    const dim3 block(256);
    const size_t smem_bytes = (m_rows == 1 && (k_dim & 15) == 0 && k_dim <= 32768 && aligned16)
        ? static_cast<size_t>(k_dim)
        : 0u;

    switch (out_type_code) {
        case CR_DTYPE_FP16:
            convrot_int8_gemv_dequant_kernel<CR_DTYPE_FP16><<<grid, block, smem_bytes, stream>>>(
                x_q, w_q, x_scale, w_scale, w_scale_per_row, bias_ptr, bias_type_code,
                out_ptr, m_rows, n_cols, k_dim);
            break;
        case CR_DTYPE_BF16:
            convrot_int8_gemv_dequant_kernel<CR_DTYPE_BF16><<<grid, block, smem_bytes, stream>>>(
                x_q, w_q, x_scale, w_scale, w_scale_per_row, bias_ptr, bias_type_code,
                out_ptr, m_rows, n_cols, k_dim);
            break;
        case CR_DTYPE_FP32:
            convrot_int8_gemv_dequant_kernel<CR_DTYPE_FP32><<<grid, block, smem_bytes, stream>>>(
                x_q, w_q, x_scale, w_scale, w_scale_per_row, bias_ptr, bias_type_code,
                out_ptr, m_rows, n_cols, k_dim);
            break;
        default:
            return -3;
    }
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
