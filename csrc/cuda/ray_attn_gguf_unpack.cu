// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): GGUF 35-Format Unpack &
// 1-Pass `FP8 E4M3` / `MXFP8` (`UE8M0`) Pre-Quantization Kernels
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_GGUF_TU_UNPACK 1
#include "cuda/ray_attn_gguf.cuh"
#include "ray_attn_kernels.h"

namespace ray_attn {
namespace gguf_cu {

static inline int plain_elem_bytes_unpack(int qtype) {
    switch (qtype) {
        case QT_F8_E4M3:
        case QT_I8:   return 1;
        case QT_F16:
        case QT_BF16:
        case QT_I16:  return 2;
        case QT_F32:
        case QT_I32:  return 4;
        case QT_F64:
        case QT_I64:  return 8;
        default:      return 0;
    }
}

template <int QTYPE, int OUT_MODE>
static inline int dispatch_quant_unpack(
    cudaStream_t stream,
    const uint8_t* raw_in,
    const float* w_inv_row_scale,
    void* out_ptr,
    uint8_t* ue8m0_out,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    int64_t k_blocks_swz = 0)
{
    using Traits = QuantTraits<QTYPE>;
    if ((cols % Traits::BLOCK_SIZE) != 0) return -2;
    const int64_t blocks_per_row = cols / Traits::BLOCK_SIZE;
    const int64_t total_blocks = rows * blocks_per_row;
    if (total_blocks == 0) return 0;

    int stride_bytes = Traits::TYPE_SIZE;
    if constexpr (QTYPE == QT_Q8_1) {
        if (raw_nbytes == total_blocks * 36) {
            stride_bytes = 36;
        } else if (raw_nbytes == total_blocks * 40) {
            stride_bytes = 40;
        } else {
            return -3;
        }
    } else {
        if (raw_nbytes < total_blocks * static_cast<int64_t>(stride_bytes)) return -3;
    }

    const uint32_t grid = static_cast<uint32_t>((total_blocks + 7) / 8);
    gguf_unpack_blocks_kernel<QTYPE, OUT_MODE><<<grid, 256, 0, stream>>>(
        raw_in, w_inv_row_scale, out_ptr, ue8m0_out, total_blocks, blocks_per_row, stride_bytes, k_blocks_swz
    );
    return 0;
}

template <int OUT_MODE>
static inline int dispatch_by_qtype_unpack(
    cudaStream_t stream,
    const uint8_t* raw_in,
    const float* w_inv_row_scale,
    void* out_ptr,
    uint8_t* ue8m0_out,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    int64_t k_blocks_swz = 0)
{
    const int p_bytes = plain_elem_bytes_unpack(qtype);
    if (p_bytes > 0) {
        const int64_t total_elems = rows * cols;
        if (raw_nbytes < total_elems * p_bytes) return -3;
        if constexpr (OUT_MODE == OUT_MXFP8) {
            if ((cols % 32) != 0) return -2;
            const int64_t total_chunks32 = total_elems / 32;
            const uint32_t grid = static_cast<uint32_t>((total_chunks32 + 7) / 8);
            gguf_plain_unpack_kernel<OUT_MXFP8><<<grid, 256, 0, stream>>>(
                raw_in, nullptr, out_ptr, ue8m0_out, qtype, total_elems, cols, k_blocks_swz
            );
        } else {
            const uint32_t grid = static_cast<uint32_t>((total_elems + 255) / 256);
            gguf_plain_unpack_kernel<OUT_MODE><<<grid, 256, 0, stream>>>(
                raw_in, w_inv_row_scale, out_ptr, nullptr, qtype, total_elems, cols, 0
            );
        }
        return 0;
    }

#define RAY_CASE_UNPACK(QT)                                                                          \
    case QT:                                                                                         \
        return dispatch_quant_unpack<QT, OUT_MODE>(                                                  \
            stream, raw_in, w_inv_row_scale, out_ptr, ue8m0_out, rows, cols, raw_nbytes, k_blocks_swz)

    switch (qtype) {
        RAY_CASE_UNPACK(QT_Q4_0);
        RAY_CASE_UNPACK(QT_Q4_1);
        RAY_CASE_UNPACK(QT_Q5_0);
        RAY_CASE_UNPACK(QT_Q5_1);
        RAY_CASE_UNPACK(QT_Q8_0);
        RAY_CASE_UNPACK(QT_Q8_1);
        RAY_CASE_UNPACK(QT_Q2_K);
        RAY_CASE_UNPACK(QT_Q3_K);
        RAY_CASE_UNPACK(QT_Q4_K);
        RAY_CASE_UNPACK(QT_Q5_K);
        RAY_CASE_UNPACK(QT_Q6_K);
        RAY_CASE_UNPACK(QT_Q8_K);
        RAY_CASE_UNPACK(QT_IQ2_XXS);
        RAY_CASE_UNPACK(QT_IQ2_XS);
        RAY_CASE_UNPACK(QT_IQ3_XXS);
        RAY_CASE_UNPACK(QT_IQ1_S);
        RAY_CASE_UNPACK(QT_IQ4_NL);
        RAY_CASE_UNPACK(QT_IQ3_S);
        RAY_CASE_UNPACK(QT_IQ2_S);
        RAY_CASE_UNPACK(QT_IQ4_XS);
        RAY_CASE_UNPACK(QT_IQ1_M);
        RAY_CASE_UNPACK(QT_TQ1_0);
        RAY_CASE_UNPACK(QT_TQ2_0);
        RAY_CASE_UNPACK(QT_MXFP4);
        RAY_CASE_UNPACK(QT_NVFP4);
        RAY_CASE_UNPACK(QT_Q1_0);
        default: return -1;
    }
#undef RAY_CASE_UNPACK
}

} // namespace gguf_cu
} // namespace ray_attn

extern "C" {

int launch_gguf_dequant(
    void* stream_ptr,
    const uint8_t* raw_in,
    void* out_ptr,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    int out_dtype_code)
{
    using namespace ray_attn::gguf_cu;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (out_dtype_code == 0) {
        return dispatch_by_qtype_unpack<OUT_FP16>(stream, raw_in, nullptr, out_ptr, nullptr, qtype, rows, cols, raw_nbytes);
    }
    if (out_dtype_code == 1) {
        return dispatch_by_qtype_unpack<OUT_BF16>(stream, raw_in, nullptr, out_ptr, nullptr, qtype, rows, cols, raw_nbytes);
    }
    if (out_dtype_code == 2) {
        return dispatch_by_qtype_unpack<OUT_FP32>(stream, raw_in, nullptr, out_ptr, nullptr, qtype, rows, cols, raw_nbytes);
    }
    return -4;
}

int launch_gguf_dequant_to_fp8(
    void* stream_ptr,
    const uint8_t* raw_in,
    const float* w_inv_row_scale,
    uint8_t* fp8_out,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes)
{
    using namespace ray_attn::gguf_cu;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return dispatch_by_qtype_unpack<OUT_FP8_ROW>(
        stream, raw_in, w_inv_row_scale, fp8_out, nullptr, qtype, rows, cols, raw_nbytes
    );
}

int launch_gguf_dequant_to_mxfp8(
    void* stream_ptr,
    const uint8_t* raw_in,
    uint8_t* fp8_out,
    uint8_t* ue8m0_scale_out,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    bool swizzled_scales)
{
    using namespace ray_attn::gguf_cu;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int64_t k_blocks_swz = swizzled_scales ? (cols / 32) : 0;
    return dispatch_by_qtype_unpack<OUT_MXFP8>(
        stream, raw_in, nullptr, fp8_out, ue8m0_scale_out, qtype, rows, cols, raw_nbytes, k_blocks_swz
    );
}

} // extern "C"
