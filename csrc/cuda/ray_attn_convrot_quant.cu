// ============================================================================
// Parallel CUDA Translation Unit (`csrc/cuda/`): Zero-Spill `INT8 ConvRot`
// Rowwise / Tensorwise / Stage-C Quantizers & Inverse Weight Dequantizer
//
// Strict Hardware Invariants:
//   - Zero `<torch/...>` or `<ATen/...>` includes (`100%` pure CUDA C++20).
//   - `0 B` stack, `0 B` spill stores, `0 B` spill loads across all kernels.
// ============================================================================

#define RAY_CONVROT_TU_QUANT 1
#include "cuda/ray_attn_convrot.cuh"
#include "ray_attn_kernels.h"

namespace {

using namespace ray_attn::convrot_cu;

template <int DTypeCode, int GroupSize>
int dispatch_convrot_quant_iters(
    cudaStream_t stream,
    const void* x_in,
    int8_t* q_out,
    float* scale_out,
    int64_t rows,
    int64_t cols)
{
    if (rows <= 0 || cols <= 0) return 0;
    const dim3 grid(static_cast<unsigned int>(rows));

    if (cols <= 2048) {
        convrot_quant_rowwise_reg_kernel<DTypeCode, GroupSize, 8, 1><<<grid, dim3(256), 0, stream>>>(
            x_in, q_out, scale_out, rows, cols);
    } else if (cols <= 4096) {
        convrot_quant_rowwise_reg_kernel<DTypeCode, GroupSize, 8, 2><<<grid, dim3(256), 0, stream>>>(
            x_in, q_out, scale_out, rows, cols);
    } else {
        convrot_quant_rowwise_stream_kernel<DTypeCode, GroupSize><<<grid, dim3(256), 0, stream>>>(
            x_in, q_out, scale_out, rows, cols);
    }
    return static_cast<int>(cudaGetLastError());
}

template <int DTypeCode>
int dispatch_convrot_quant_group(
    cudaStream_t stream,
    const void* x_in,
    int8_t* q_out,
    float* scale_out,
    int64_t rows,
    int64_t cols,
    bool convrot,
    int group_size)
{
    if (!convrot || group_size == 0) {
        return dispatch_convrot_quant_iters<DTypeCode, 0>(stream, x_in, q_out, scale_out, rows, cols);
    }
    if ((cols % group_size) != 0) {
        return -2;
    }
    switch (group_size) {
        case 4:   return dispatch_convrot_quant_iters<DTypeCode, 4>(stream, x_in, q_out, scale_out, rows, cols);
        case 16:  return dispatch_convrot_quant_iters<DTypeCode, 16>(stream, x_in, q_out, scale_out, rows, cols);
        case 32:  return dispatch_convrot_quant_iters<DTypeCode, 32>(stream, x_in, q_out, scale_out, rows, cols);
        case 64:  return dispatch_convrot_quant_iters<DTypeCode, 64>(stream, x_in, q_out, scale_out, rows, cols);
        case 128: return dispatch_convrot_quant_iters<DTypeCode, 128>(stream, x_in, q_out, scale_out, rows, cols);
        case 256: return dispatch_convrot_quant_iters<DTypeCode, 256>(stream, x_in, q_out, scale_out, rows, cols);
        default:  return -1;
    }
}

template <int OutDTypeCode>
int dispatch_convrot_dequant_group(
    cudaStream_t stream,
    const int8_t* qweight,
    const float* w_scale,
    bool scale_per_row,
    void* out_ptr,
    int64_t rows,
    int64_t cols,
    bool convrot,
    int group_size)
{
    if (rows <= 0 || cols <= 0) return 0;
    const int64_t tiles_per_row = (cols + 255) / 256;
    const int64_t total_tiles = rows * tiles_per_row;
    const dim3 grid(static_cast<unsigned int>((total_tiles + 7) / 8));
    const dim3 block(256);

    if (!convrot || group_size == 0) {
        convrot_dequant_weight_kernel<OutDTypeCode, 0><<<grid, block, 0, stream>>>(
            qweight, w_scale, scale_per_row, out_ptr, rows, cols);
        return static_cast<int>(cudaGetLastError());
    }
    if ((cols % group_size) != 0) {
        return -2;
    }
    switch (group_size) {
        case 4:
            convrot_dequant_weight_kernel<OutDTypeCode, 4><<<grid, block, 0, stream>>>(
                qweight, w_scale, scale_per_row, out_ptr, rows, cols);
            break;
        case 16:
            convrot_dequant_weight_kernel<OutDTypeCode, 16><<<grid, block, 0, stream>>>(
                qweight, w_scale, scale_per_row, out_ptr, rows, cols);
            break;
        case 32:
            convrot_dequant_weight_kernel<OutDTypeCode, 32><<<grid, block, 0, stream>>>(
                qweight, w_scale, scale_per_row, out_ptr, rows, cols);
            break;
        case 64:
            convrot_dequant_weight_kernel<OutDTypeCode, 64><<<grid, block, 0, stream>>>(
                qweight, w_scale, scale_per_row, out_ptr, rows, cols);
            break;
        case 128:
            convrot_dequant_weight_kernel<OutDTypeCode, 128><<<grid, block, 0, stream>>>(
                qweight, w_scale, scale_per_row, out_ptr, rows, cols);
            break;
        case 256:
            convrot_dequant_weight_kernel<OutDTypeCode, 256><<<grid, block, 0, stream>>>(
                qweight, w_scale, scale_per_row, out_ptr, rows, cols);
            break;
        default:
            return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

template <int GroupSize>
int dispatch_convrot_stage_c_iters(
    cudaStream_t stream,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    int8_t* q_out,
    float* scale_out,
    int64_t rows,
    int num_heads,
    int head_dim)
{
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    if (rows <= 0 || cols <= 0) return 0;
    const dim3 grid(static_cast<unsigned int>(rows));
    if (cols <= 2048) {
        convrot_stage_c_quant_reg_kernel<GroupSize, 8, 1><<<grid, dim3(256), 0, stream>>>(
            stage_c_fp8, stage_c_scale, q_out, scale_out, rows, num_heads, head_dim);
    } else if (cols <= 4096) {
        convrot_stage_c_quant_reg_kernel<GroupSize, 8, 2><<<grid, dim3(256), 0, stream>>>(
            stage_c_fp8, stage_c_scale, q_out, scale_out, rows, num_heads, head_dim);
    } else {
        convrot_stage_c_quant_stream_kernel<GroupSize><<<grid, dim3(256), 0, stream>>>(
            stage_c_fp8, stage_c_scale, q_out, scale_out, rows, num_heads, head_dim);
    }
    return static_cast<int>(cudaGetLastError());
}

template <int DTypeCode>
int dispatch_convrot_tensorwise_typed(
    cudaStream_t stream,
    const void* x_in,
    const float* ext_scale_in,
    int8_t* q_out,
    float* scale_out,
    int64_t total_elems)
{
    if (ext_scale_in == nullptr) {
        cudaError_t m_err = cudaMemsetAsync(scale_out, 0, sizeof(uint32_t), stream);
        if (m_err != cudaSuccess) return static_cast<int>(m_err);
        if (total_elems > 0) {
            const int64_t ctas = (total_elems + 2047) >> 11;
            const uint32_t blocks = static_cast<uint32_t>(ctas < 1 ? 1 : (ctas > 1024 ? 1024 : ctas));
            convrot_tensor_amax_atomic_kernel<DTypeCode><<<blocks, 256, 0, stream>>>(
                x_in, reinterpret_cast<uint32_t*>(scale_out), total_elems
            );
        }
    }
    convrot_finalize_tensor_scale_kernel<<<1, 32, 0, stream>>>(scale_out, ext_scale_in);
    if (total_elems > 0) {
        const int64_t ctas = (total_elems + 2047) >> 11;
        const uint32_t blocks = static_cast<uint32_t>(ctas < 1 ? 1 : (ctas > 65535 ? 65535 : ctas));
        convrot_quant_tensorwise_s8_kernel<DTypeCode><<<blocks, 256, 0, stream>>>(
            x_in, scale_out, q_out, total_elems
        );
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" {

int launch_convrot_quant_act_int8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    int8_t* q_out,
    float* row_scale_out,
    int64_t rows,
    int64_t cols,
    bool convrot,
    int group_size)
{
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    switch (in_type_code) {
        case CR_DTYPE_FP16:
            return dispatch_convrot_quant_group<CR_DTYPE_FP16>(
                stream, x_in, q_out, row_scale_out, rows, cols, convrot, group_size);
        case CR_DTYPE_BF16:
            return dispatch_convrot_quant_group<CR_DTYPE_BF16>(
                stream, x_in, q_out, row_scale_out, rows, cols, convrot, group_size);
        case CR_DTYPE_FP32:
            return dispatch_convrot_quant_group<CR_DTYPE_FP32>(
                stream, x_in, q_out, row_scale_out, rows, cols, convrot, group_size);
        default:
            return -3;
    }
}

int launch_convrot_dequant_weight(
    void* stream_ptr,
    const int8_t* qweight,
    const float* w_scale,
    bool scale_per_row,
    void* out_ptr,
    int64_t rows,
    int64_t cols,
    bool convrot,
    int group_size,
    int out_type_code)
{
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    switch (out_type_code) {
        case CR_DTYPE_FP16:
            return dispatch_convrot_dequant_group<CR_DTYPE_FP16>(
                stream, qweight, w_scale, scale_per_row, out_ptr, rows, cols, convrot, group_size);
        case CR_DTYPE_BF16:
            return dispatch_convrot_dequant_group<CR_DTYPE_BF16>(
                stream, qweight, w_scale, scale_per_row, out_ptr, rows, cols, convrot, group_size);
        case CR_DTYPE_FP32:
            return dispatch_convrot_dequant_group<CR_DTYPE_FP32>(
                stream, qweight, w_scale, scale_per_row, out_ptr, rows, cols, convrot, group_size);
        default:
            return -3;
    }
}

int launch_convrot_stage_c_quant_int8(
    void* stream_ptr,
    const uint8_t* stage_c_fp8,
    const float* stage_c_scale,
    int8_t* q_out,
    float* row_scale_out,
    int64_t rows,
    int num_heads,
    int head_dim,
    bool convrot,
    int group_size)
{
    if (rows <= 0 || num_heads <= 0 || head_dim <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    if (!convrot || group_size == 0) {
        return dispatch_convrot_stage_c_iters<0>(
            stream, stage_c_fp8, stage_c_scale, q_out, row_scale_out, rows, num_heads, head_dim);
    }
    if ((cols % group_size) != 0) {
        return -2;
    }
    switch (group_size) {
        case 4:
            return dispatch_convrot_stage_c_iters<4>(
                stream, stage_c_fp8, stage_c_scale, q_out, row_scale_out, rows, num_heads, head_dim);
        case 16:
            return dispatch_convrot_stage_c_iters<16>(
                stream, stage_c_fp8, stage_c_scale, q_out, row_scale_out, rows, num_heads, head_dim);
        case 32:
            return dispatch_convrot_stage_c_iters<32>(
                stream, stage_c_fp8, stage_c_scale, q_out, row_scale_out, rows, num_heads, head_dim);
        case 64:
            return dispatch_convrot_stage_c_iters<64>(
                stream, stage_c_fp8, stage_c_scale, q_out, row_scale_out, rows, num_heads, head_dim);
        case 128:
            return dispatch_convrot_stage_c_iters<128>(
                stream, stage_c_fp8, stage_c_scale, q_out, row_scale_out, rows, num_heads, head_dim);
        case 256:
            return dispatch_convrot_stage_c_iters<256>(
                stream, stage_c_fp8, stage_c_scale, q_out, row_scale_out, rows, num_heads, head_dim);
        default:
            return -1;
    }
}

int launch_convrot_quant_tensorwise_int8(
    void* stream_ptr,
    int in_type_code,
    const void* x_in,
    const float* ext_scale_in,
    int8_t* q_out,
    float* scale_out,
    int64_t total_elems)
{
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    switch (in_type_code) {
        case CR_DTYPE_FP16:
            return dispatch_convrot_tensorwise_typed<CR_DTYPE_FP16>(
                stream, x_in, ext_scale_in, q_out, scale_out, total_elems);
        case CR_DTYPE_BF16:
            return dispatch_convrot_tensorwise_typed<CR_DTYPE_BF16>(
                stream, x_in, ext_scale_in, q_out, scale_out, total_elems);
        case CR_DTYPE_FP32:
            return dispatch_convrot_tensorwise_typed<CR_DTYPE_FP32>(
                stream, x_in, ext_scale_in, q_out, scale_out, total_elems);
        default:
            return -3;
    }
}

} // extern "C"
