// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): GGUF Load-Time Clip-Free
// Scale-Header & Exact `w_row_amax` Extraction Kernels
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_GGUF_TU_AMAX 1
#include "cuda/ray_attn_gguf.cuh"
#include "ray_attn_kernels.h"

namespace ray_attn {
namespace gguf_cu {

static inline int plain_elem_bytes_amax(int qtype) {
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

template <int QTYPE>
static inline int dispatch_quant_row_amax(
    cudaStream_t stream,
    const uint8_t* raw_in,
    float* row_amax_out,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    bool exact)
{
    using Traits = QuantTraits<QTYPE>;
    if ((cols % Traits::BLOCK_SIZE) != 0) return -2;
    const int64_t blocks_per_row = cols / Traits::BLOCK_SIZE;
    const int64_t total_blocks = rows * blocks_per_row;
    int stride_bytes = Traits::TYPE_SIZE;
    if constexpr (QTYPE == QT_Q8_1) {
        if (raw_nbytes == total_blocks * 36) stride_bytes = 36;
        else if (raw_nbytes == total_blocks * 40) stride_bytes = 40;
        else return -3;
    } else {
        if (raw_nbytes < total_blocks * static_cast<int64_t>(stride_bytes)) return -3;
    }

    const uint32_t grid = static_cast<uint32_t>(rows);
    if (exact) {
        gguf_row_amax_blocks_kernel<QTYPE, true><<<grid, 256, 0, stream>>>(
            raw_in, row_amax_out, rows, blocks_per_row, stride_bytes
        );
    } else {
        gguf_row_amax_blocks_kernel<QTYPE, false><<<grid, 256, 0, stream>>>(
            raw_in, row_amax_out, rows, blocks_per_row, stride_bytes
        );
    }
    return 0;
}

} // namespace gguf_cu
} // namespace ray_attn

extern "C" {

int launch_gguf_extract_row_amax(
    void* stream_ptr,
    const uint8_t* raw_in,
    float* row_amax_out,
    int qtype,
    int64_t rows,
    int64_t cols,
    int64_t raw_nbytes,
    bool exact)
{
    using namespace ray_attn::gguf_cu;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int p_bytes = plain_elem_bytes_amax(qtype);
    if (p_bytes > 0) {
        if (raw_nbytes < rows * cols * p_bytes) return -3;
        const uint32_t grid = static_cast<uint32_t>(rows);
        gguf_plain_row_amax_kernel<<<grid, 256, 0, stream>>>(raw_in, row_amax_out, qtype, rows, cols);
        return 0;
    }

#define RAY_CASE_AMAX(QT)                                                               \
    case QT:                                                                            \
        return dispatch_quant_row_amax<QT>(                                             \
            stream, raw_in, row_amax_out, rows, cols, raw_nbytes, exact)

    switch (qtype) {
        RAY_CASE_AMAX(QT_Q4_0);
        RAY_CASE_AMAX(QT_Q4_1);
        RAY_CASE_AMAX(QT_Q5_0);
        RAY_CASE_AMAX(QT_Q5_1);
        RAY_CASE_AMAX(QT_Q8_0);
        RAY_CASE_AMAX(QT_Q8_1);
        RAY_CASE_AMAX(QT_Q2_K);
        RAY_CASE_AMAX(QT_Q3_K);
        RAY_CASE_AMAX(QT_Q4_K);
        RAY_CASE_AMAX(QT_Q5_K);
        RAY_CASE_AMAX(QT_Q6_K);
        RAY_CASE_AMAX(QT_Q8_K);
        RAY_CASE_AMAX(QT_IQ2_XXS);
        RAY_CASE_AMAX(QT_IQ2_XS);
        RAY_CASE_AMAX(QT_IQ3_XXS);
        RAY_CASE_AMAX(QT_IQ1_S);
        RAY_CASE_AMAX(QT_IQ4_NL);
        RAY_CASE_AMAX(QT_IQ3_S);
        RAY_CASE_AMAX(QT_IQ2_S);
        RAY_CASE_AMAX(QT_IQ4_XS);
        RAY_CASE_AMAX(QT_IQ1_M);
        RAY_CASE_AMAX(QT_TQ1_0);
        RAY_CASE_AMAX(QT_TQ2_0);
        RAY_CASE_AMAX(QT_MXFP4);
        RAY_CASE_AMAX(QT_NVFP4);
        RAY_CASE_AMAX(QT_Q1_0);
        default: return -1;
    }
#undef RAY_CASE_AMAX
}

} // extern "C"
