#pragma once

// ============================================================================
// Host C++ Orchestration: Zero-Spill `INT8 ConvRot` Activation/Weight Quantizer,
// Inverse Dequantizer, `__dp4a` GEMV, & `W8A8` Rescaling Epilogue
// ============================================================================

#include "ray_attn_workspace.h"

namespace ray_attn {
namespace host {

inline int convrot_dtype_code(at::ScalarType st) {
    switch (st) {
        case torch::kFloat16:  return 0;
        case torch::kBFloat16: return 1;
        case torch::kFloat32:  return 2;
        default:
            TORCH_CHECK(false, "Expected float16, bfloat16, or float32 tensor, got ", st);
            return -1;
    }
}

inline at::ScalarType convrot_scalar_type_from_code(int64_t code) {
    switch (code) {
        case 0:  return torch::kFloat16;
        case 1:  return torch::kBFloat16;
        case 2:  return torch::kFloat32;
        default:
            TORCH_CHECK(false, "Unsupported out_dtype_code=", code, " (expected 0=FP16, 1=BF16, 2=FP32)");
            return torch::kBFloat16;
    }
}

inline void validate_convrot_group(bool convrot, int64_t group_size, int64_t cols) {
    if (!convrot || group_size == 0) return;
    TORCH_CHECK(
        group_size == 4 || group_size == 16 || group_size == 32 ||
        group_size == 64 || group_size == 128 || group_size == 256,
        "Unsupported convrot_groupsize=", group_size, " (expected one of {4, 16, 32, 64, 128, 256})"
    );
    TORCH_CHECK(
        (cols % group_size) == 0,
        "Inner dimension K=", cols, " must be divisible by convrot_groupsize=", group_size
    );
}

inline std::vector<torch::Tensor> convrot_quant_act_int8(
    torch::Tensor x,
    bool convrot = true,
    int64_t group_size = 256)
{
    TORCH_CHECK(x.is_cuda(), "convrot_quant_act_int8 requires a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "convrot_quant_act_int8 expects 2D [M, K] tensor, got dim=", x.dim());
    c10::cuda::CUDAGuard device_guard(x.device());
    if (!x.is_contiguous()) x = x.contiguous();

    const int in_code = convrot_dtype_code(x.scalar_type());
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    validate_convrot_group(convrot, group_size, cols);

    auto q_out = torch::empty({rows, cols}, x.options().dtype(torch::kInt8));
    auto scale_out = torch::empty({rows, 1}, x.options().dtype(torch::kFloat32));
    if (rows == 0) {
        return {q_out, scale_out};
    }
    if (cols == 0) {
        scale_out.fill_(1.0e-30f);
        return {q_out, scale_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    int rc = launch_convrot_quant_act_int8(
        reinterpret_cast<void*>(stream),
        in_code,
        x.data_ptr(),
        q_out.data_ptr<int8_t>(),
        scale_out.data_ptr<float>(),
        rows,
        cols,
        convrot,
        static_cast<int>(group_size)
    );
    TORCH_CHECK(
        rc == 0,
        "convrot_quant_act_int8 failed (rc=", rc, ") for shape=[", rows, ", ", cols,
        "], convrot=", convrot, ", group_size=", group_size
    );
    return {q_out, scale_out};
}

inline torch::Tensor convrot_dequant_weight(
    torch::Tensor qweight,
    torch::Tensor weight_scale,
    bool convrot = true,
    int64_t group_size = 256,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(qweight.is_cuda(), "convrot_dequant_weight requires CUDA qweight");
    TORCH_CHECK(qweight.scalar_type() == torch::kInt8, "qweight must have dtype int8");
    TORCH_CHECK(qweight.dim() == 2, "qweight must be 2D [N, K]");
    TORCH_CHECK(weight_scale.is_cuda(), "weight_scale must reside on CUDA");
    c10::cuda::CUDAGuard device_guard(qweight.device());

    if (!qweight.is_contiguous()) qweight = qweight.contiguous();
    if (weight_scale.scalar_type() != torch::kFloat32 || !weight_scale.is_contiguous()) {
        weight_scale = weight_scale.to(torch::kFloat32).contiguous();
    }

    const int64_t rows = qweight.size(0);
    const int64_t cols = qweight.size(1);
    validate_convrot_group(convrot, group_size, cols);

    const int64_t s_numel = weight_scale.numel();
    TORCH_CHECK(
        s_numel == 1 || s_numel == rows,
        "weight_scale must be scalar (1) or per-output-channel (", rows, "), got ", s_numel
    );
    const bool scale_per_row = (s_numel == rows && rows > 1);
    const at::ScalarType out_st = convrot_scalar_type_from_code(out_dtype_code);

    auto out = torch::empty({rows, cols}, qweight.options().dtype(out_st));
    if (rows == 0 || cols == 0) {
        return out;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
    int rc = launch_convrot_dequant_weight(
        reinterpret_cast<void*>(stream),
        qweight.data_ptr<int8_t>(),
        weight_scale.data_ptr<float>(),
        scale_per_row,
        out.data_ptr(),
        rows,
        cols,
        convrot,
        static_cast<int>(group_size),
        static_cast<int>(out_dtype_code)
    );
    TORCH_CHECK(
        rc == 0,
        "convrot_dequant_weight failed (rc=", rc, ") for shape=[", rows, ", ", cols,
        "], convrot=", convrot, ", group_size=", group_size
    );
    return out;
}

inline torch::Tensor convrot_int8_rescale_epilogue(
    torch::Tensor mm_i32,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(mm_i32.is_cuda(), "mm_i32 must reside on CUDA");
    TORCH_CHECK(mm_i32.scalar_type() == torch::kInt32 && mm_i32.dim() == 2, "mm_i32 must be 2D int32 [M, N]");
    TORCH_CHECK(x_scale.is_cuda() && w_scale.is_cuda(), "x_scale and w_scale must reside on CUDA");
    c10::cuda::CUDAGuard device_guard(mm_i32.device());

    if (!mm_i32.is_contiguous()) mm_i32 = mm_i32.contiguous();
    if (x_scale.scalar_type() != torch::kFloat32 || !x_scale.is_contiguous()) {
        x_scale = x_scale.to(torch::kFloat32).contiguous();
    }
    if (w_scale.scalar_type() != torch::kFloat32 || !w_scale.is_contiguous()) {
        w_scale = w_scale.to(torch::kFloat32).contiguous();
    }

    const int64_t rows = mm_i32.size(0);
    const int64_t cols = mm_i32.size(1);
    TORCH_CHECK(x_scale.numel() == rows, "x_scale numel (", x_scale.numel(), ") != rows (", rows, ")");
    TORCH_CHECK(
        w_scale.numel() == 1 || w_scale.numel() == cols,
        "w_scale numel (", w_scale.numel(), ") must be 1 or cols (", cols, ")"
    );
    const bool w_scale_per_col = (w_scale.numel() == cols && cols > 1);

    const void* bias_ptr = nullptr;
    int bias_code = 1;
    torch::Tensor bias_contig;
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        TORCH_CHECK(bias->is_cuda() && bias->numel() == cols, "bias must be on CUDA with numel == cols (", cols, ")");
        bias_contig = bias->is_contiguous() ? *bias : bias->contiguous();
        bias_code = convrot_dtype_code(bias_contig.scalar_type());
        bias_ptr = bias_contig.data_ptr();
    }

    const at::ScalarType out_st = convrot_scalar_type_from_code(out_dtype_code);
    auto out = torch::empty({rows, cols}, mm_i32.options().dtype(out_st));
    if (rows == 0 || cols == 0) {
        return out;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(mm_i32.device().index()).stream();
    int rc = launch_convrot_int8_rescale_epilogue(
        reinterpret_cast<void*>(stream),
        mm_i32.data_ptr<int32_t>(),
        x_scale.data_ptr<float>(),
        w_scale.data_ptr<float>(),
        w_scale_per_col,
        bias_ptr,
        bias_code,
        out.data_ptr(),
        rows,
        cols,
        static_cast<int>(out_dtype_code)
    );
    TORCH_CHECK(rc == 0, "convrot_int8_rescale_epilogue failed (rc=", rc, ")");
    return out;
}

inline torch::Tensor convrot_int8_gemv_dequant(
    torch::Tensor x_q,
    torch::Tensor w_q,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(x_q.is_cuda() && w_q.is_cuda(), "x_q and w_q must reside on CUDA");
    TORCH_CHECK(x_q.scalar_type() == torch::kInt8 && w_q.scalar_type() == torch::kInt8, "x_q and w_q must be int8");
    TORCH_CHECK(x_q.dim() == 2 && w_q.dim() == 2, "x_q [M, K] and w_q [N, K] must be 2D");
    TORCH_CHECK(x_q.size(1) == w_q.size(1), "Inner K mismatch: ", x_q.size(1), " vs ", w_q.size(1));
    c10::cuda::CUDAGuard device_guard(x_q.device());

    if (!x_q.is_contiguous()) x_q = x_q.contiguous();
    if (!w_q.is_contiguous()) w_q = w_q.contiguous();
    if (x_scale.scalar_type() != torch::kFloat32 || !x_scale.is_contiguous()) {
        x_scale = x_scale.to(torch::kFloat32).contiguous();
    }
    if (w_scale.scalar_type() != torch::kFloat32 || !w_scale.is_contiguous()) {
        w_scale = w_scale.to(torch::kFloat32).contiguous();
    }

    const int64_t m_rows = x_q.size(0);
    const int64_t n_cols = w_q.size(0);
    const int64_t k_dim = x_q.size(1);
    TORCH_CHECK(x_scale.numel() == m_rows, "x_scale numel (", x_scale.numel(), ") != M (", m_rows, ")");
    TORCH_CHECK(w_scale.numel() == 1 || w_scale.numel() == n_cols, "w_scale numel must be 1 or N (", n_cols, ")");
    const bool w_scale_per_row = (w_scale.numel() == n_cols && n_cols > 1);

    const void* bias_ptr = nullptr;
    int bias_code = 1;
    torch::Tensor bias_contig;
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        TORCH_CHECK(bias->is_cuda() && bias->numel() == n_cols, "bias numel != N (", n_cols, ")");
        bias_contig = bias->is_contiguous() ? *bias : bias->contiguous();
        bias_code = convrot_dtype_code(bias_contig.scalar_type());
        bias_ptr = bias_contig.data_ptr();
    }

    const at::ScalarType out_st = convrot_scalar_type_from_code(out_dtype_code);
    auto out = torch::empty({m_rows, n_cols}, x_q.options().dtype(out_st));
    if (m_rows == 0 || n_cols == 0) {
        return out;
    }
    if (k_dim == 0) {
        out.zero_();
        if (bias_ptr != nullptr) {
            out.add_(bias_contig.to(out_st).view({1, n_cols}));
        }
        return out;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_q.device().index()).stream();
    int rc = launch_convrot_int8_gemv_dequant(
        reinterpret_cast<void*>(stream),
        x_q.data_ptr<int8_t>(),
        w_q.data_ptr<int8_t>(),
        x_scale.data_ptr<float>(),
        w_scale.data_ptr<float>(),
        w_scale_per_row,
        bias_ptr,
        bias_code,
        out.data_ptr(),
        m_rows,
        n_cols,
        k_dim,
        static_cast<int>(out_dtype_code)
    );
    TORCH_CHECK(rc == 0, "convrot_int8_gemv_dequant failed (rc=", rc, ")");
    return out;
}

inline std::vector<torch::Tensor> convrot_stage_c_quant_int8(
    torch::Tensor stage_c_fp8,
    torch::Tensor stage_c_scale,
    int64_t head_dim,
    bool convrot = true,
    int64_t group_size = 256)
{
    TORCH_CHECK(stage_c_fp8.is_cuda() && stage_c_scale.is_cuda(), "convrot_stage_c_quant_int8 requires CUDA tensors");
    TORCH_CHECK(
        stage_c_fp8.scalar_type() == torch::kFloat8_e4m3fn || stage_c_fp8.scalar_type() == torch::kByte,
        "stage_c_fp8 must be float8_e4m3fn or uint8, got ", stage_c_fp8.scalar_type()
    );
    TORCH_CHECK(stage_c_scale.dim() >= 2, "stage_c_scale must have shape [..., H]");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0, got ", head_dim);
    c10::cuda::CUDAGuard device_guard(stage_c_fp8.device());

    if (!stage_c_fp8.is_contiguous()) stage_c_fp8 = stage_c_fp8.contiguous();
    if (stage_c_scale.scalar_type() != torch::kFloat32 || !stage_c_scale.is_contiguous()) {
        stage_c_scale = stage_c_scale.to(torch::kFloat32).contiguous();
    }

    const int64_t num_heads = stage_c_scale.size(-1);
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0, got ", num_heads);
    const int64_t rows = stage_c_scale.numel() / num_heads;
    const int64_t cols = num_heads * head_dim;
    TORCH_CHECK(
        stage_c_fp8.numel() == rows * cols,
        "stage_c_fp8 numel (", stage_c_fp8.numel(), ") != rows*H*D (", rows, "*", num_heads, "*", head_dim, ")"
    );
    validate_convrot_group(convrot, group_size, cols);

    auto q_out = torch::empty({rows, cols}, stage_c_fp8.options().dtype(torch::kInt8));
    auto scale_out = torch::empty({rows, 1}, stage_c_fp8.options().dtype(torch::kFloat32));
    if (rows == 0) {
        return {q_out, scale_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(stage_c_fp8.device().index()).stream();
    int rc = launch_convrot_stage_c_quant_int8(
        reinterpret_cast<void*>(stream),
        static_cast<const uint8_t*>(stage_c_fp8.data_ptr()),
        stage_c_scale.data_ptr<float>(),
        q_out.data_ptr<int8_t>(),
        scale_out.data_ptr<float>(),
        rows,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim),
        convrot,
        static_cast<int>(group_size)
    );
    TORCH_CHECK(
        rc == 0,
        "convrot_stage_c_quant_int8 failed (rc=", rc, ") for rows=", rows,
        ", H=", num_heads, ", D=", head_dim, ", convrot=", convrot, ", group_size=", group_size
    );
    return {q_out, scale_out};
}

inline std::vector<torch::Tensor> convrot_quant_tensorwise_int8(
    torch::Tensor x,
    c10::optional<torch::Tensor> scale = c10::nullopt)
{
    TORCH_CHECK(x.is_cuda(), "convrot_quant_tensorwise_int8 requires a CUDA tensor");
    c10::cuda::CUDAGuard device_guard(x.device());
    if (!x.is_contiguous()) x = x.contiguous();

    const int in_code = convrot_dtype_code(x.scalar_type());
    const int64_t total_elems = x.numel();

    auto q_out = torch::empty(x.sizes(), x.options().dtype(torch::kInt8));
    auto scale_out = torch::empty({}, x.options().dtype(torch::kFloat32));

    const float* ext_scale_ptr = nullptr;
    torch::Tensor scale_contig;
    if (scale.has_value() && scale->defined() && scale->numel() > 0) {
        TORCH_CHECK(scale->numel() == 1, "scale must be scalar (numel == 1), got ", scale->numel());
        scale_contig = scale->is_cuda() && scale->device() == x.device()
            ? *scale
            : scale->to(x.device());
        if (scale_contig.scalar_type() != torch::kFloat32 || !scale_contig.is_contiguous()) {
            scale_contig = scale_contig.to(torch::kFloat32).contiguous();
        }
        ext_scale_ptr = scale_contig.data_ptr<float>();
    }

    if (total_elems == 0 && ext_scale_ptr == nullptr) {
        scale_out.fill_(1.0e-30f);
        return {q_out, scale_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    int rc = launch_convrot_quant_tensorwise_int8(
        reinterpret_cast<void*>(stream),
        in_code,
        x.data_ptr(),
        ext_scale_ptr,
        q_out.data_ptr<int8_t>(),
        scale_out.data_ptr<float>(),
        total_elems
    );
    TORCH_CHECK(rc == 0, "convrot_quant_tensorwise_int8 failed (rc=", rc, ")");
    return {q_out, scale_out};
}

void register_convrot_ops(torch::Library& m);

} // namespace host
} // namespace ray_attn
