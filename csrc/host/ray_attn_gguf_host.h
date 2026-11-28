#pragma once

// ============================================================================
// GGUF Host Orchestration & Validation (`host/ray_attn_gguf_host.h`)
//
// Bridges `TORCH_LIBRARY` (`cp310-abi3`) tensor checks to pure-CUDA launchers
// in `csrc/ray_attn_gguf.cu` with zero `<ATen/...>` leakage into `.cu` files:
//   - `gguf_dequant`          : Any GGUF `qtype` -> `FP16` / `BF16` / `FP32`
//   - `gguf_extract_row_amax` : Load-time `[N]` clip-free `FP32` row `amax`
//   - `gguf_dequant_to_fp8`   : 1-pass GGUF -> row-scaled `float8_e4m3fn`
//   - `gguf_dequant_to_mxfp8` : 1-pass GGUF -> `float8_e4m3fn` + `UE8M0` `[N, K/32]`
// ============================================================================

#include "ray_attn_workspace.h"

namespace ray_attn {
namespace host {

// Special internal code `-1` denotes native 1-byte `float8_e4m3fn` (`F8_E4M3`) plain weights.
constexpr int GGUF_QTYPE_F8_E4M3 = -1;

inline torch::ScalarType scalar_type_from_code_3way(int64_t code) {
    if (code == 0) return torch::kFloat16;
    if (code == 1) return torch::kBFloat16;
    if (code == 2) return torch::kFloat32;
    TORCH_CHECK(false, "Invalid out_dtype_code ", code, " (expected 0=FP16, 1=BF16, 2=FP32)");
}

inline int code_from_scalar_type_3way(torch::ScalarType st) {
    if (st == torch::kFloat16) return 0;
    if (st == torch::kBFloat16) return 1;
    if (st == torch::kFloat32) return 2;
    TORCH_CHECK(false, "Expected FP16, BF16, or FP32 tensor, got ", st);
}

inline int64_t cublas_blocked_ue8m0_numel(int64_t rows, int64_t cols) {
    const int64_t n_row_tiles = (rows + 127) / 128;
    const int64_t n_k_tiles = ((cols / 32) + 3) / 4;
    return n_row_tiles * n_k_tiles * 512;
}

inline torch::Tensor as_contiguous_u8_cuda(const torch::Tensor& raw) {
    TORCH_CHECK(raw.is_cuda(), "GGUF raw tensor must reside on CUDA");
    torch::Tensor t = raw.is_contiguous() ? raw : raw.contiguous();
    if (t.scalar_type() == torch::kByte) {
        return t.reshape({-1});
    }
    auto byte_opts = t.options().dtype(torch::kByte);
    int64_t nbytes = t.numel() * static_cast<int64_t>(t.element_size());
    return torch::from_blob(t.data_ptr(), {nbytes}, byte_opts);
}

inline torch::Tensor gguf_dequant(
    torch::Tensor qweight,
    int64_t qtype,
    int64_t rows,
    int64_t cols,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(rows >= 0 && cols >= 0, "rows and cols must be non-negative");
    c10::cuda::CUDAGuard device_guard(qweight.device());
    torch::ScalarType out_st = scalar_type_from_code_3way(out_dtype_code);
    auto out = torch::empty({rows, cols}, qweight.options().dtype(out_st));
    if (rows == 0 || cols == 0) {
        return out;
    }

    torch::Tensor u8 = as_contiguous_u8_cuda(qweight);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
    int rc = launch_gguf_dequant(
        reinterpret_cast<void*>(stream),
        u8.data_ptr<uint8_t>(),
        out.data_ptr(),
        static_cast<int>(qtype),
        rows,
        cols,
        u8.numel(),
        static_cast<int>(out_dtype_code)
    );
    TORCH_CHECK(
        rc == 0,
        "gguf_dequant failed (rc=", rc, ") for qtype=", qtype,
        ", shape=[", rows, ", ", cols, "], raw_nbytes=", u8.numel()
    );
    return out;
}

inline torch::Tensor gguf_extract_row_amax(
    torch::Tensor qweight,
    int64_t qtype,
    int64_t rows,
    int64_t cols,
    bool exact = false)
{
    TORCH_CHECK(rows >= 0 && cols >= 0, "rows and cols must be non-negative");
    c10::cuda::CUDAGuard device_guard(qweight.device());
    auto amax_out = torch::empty({rows}, qweight.options().dtype(torch::kFloat32));
    if (rows == 0) {
        return amax_out;
    }
    if (cols == 0) {
        amax_out.fill_(1e-12f);
        return amax_out;
    }

    torch::Tensor u8 = as_contiguous_u8_cuda(qweight);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
    int rc = launch_gguf_extract_row_amax(
        reinterpret_cast<void*>(stream),
        u8.data_ptr<uint8_t>(),
        amax_out.data_ptr<float>(),
        static_cast<int>(qtype),
        rows,
        cols,
        u8.numel(),
        exact
    );
    TORCH_CHECK(
        rc == 0,
        "gguf_extract_row_amax failed (rc=", rc, ") for qtype=", qtype,
        ", shape=[", rows, ", ", cols, "], raw_nbytes=", u8.numel()
    );
    return amax_out;
}

inline torch::Tensor gguf_dequant_to_fp8(
    torch::Tensor qweight,
    torch::Tensor w_inv_row_scale,
    int64_t qtype,
    int64_t rows,
    int64_t cols)
{
    TORCH_CHECK(rows >= 0 && cols >= 0, "rows and cols must be non-negative");
    TORCH_CHECK(w_inv_row_scale.is_cuda(), "w_inv_row_scale must reside on CUDA");
    TORCH_CHECK(
        w_inv_row_scale.scalar_type() == torch::kFloat32 && w_inv_row_scale.numel() == rows,
        "w_inv_row_scale must be float32 of length rows (", rows, ")"
    );
    c10::cuda::CUDAGuard device_guard(qweight.device());
    if (!w_inv_row_scale.is_contiguous()) {
        w_inv_row_scale = w_inv_row_scale.contiguous();
    }

    auto fp8_out = torch::empty({rows, cols}, qweight.options().dtype(torch::kFloat8_e4m3fn));
    if (rows == 0 || cols == 0) {
        return fp8_out;
    }

    torch::Tensor u8 = as_contiguous_u8_cuda(qweight);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
    int rc = launch_gguf_dequant_to_fp8(
        reinterpret_cast<void*>(stream),
        u8.data_ptr<uint8_t>(),
        w_inv_row_scale.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(fp8_out.data_ptr()),
        static_cast<int>(qtype),
        rows,
        cols,
        u8.numel()
    );
    TORCH_CHECK(
        rc == 0,
        "gguf_dequant_to_fp8 failed (rc=", rc, ") for qtype=", qtype,
        ", shape=[", rows, ", ", cols, "], raw_nbytes=", u8.numel()
    );
    return fp8_out;
}

inline std::vector<torch::Tensor> gguf_dequant_to_mxfp8(
    torch::Tensor qweight,
    int64_t qtype,
    int64_t rows,
    int64_t cols,
    bool swizzled_scales = false)
{
    TORCH_CHECK(rows >= 0 && cols >= 0, "rows and cols must be non-negative");
    TORCH_CHECK((cols % 32) == 0, "gguf_dequant_to_mxfp8 requires cols (", cols, ") divisible by 32");
    c10::cuda::CUDAGuard device_guard(qweight.device());

    auto fp8_out = torch::empty({rows, cols}, qweight.options().dtype(torch::kFloat8_e4m3fn));
    auto sf_out = swizzled_scales
        ? torch::zeros({cublas_blocked_ue8m0_numel(rows, cols)}, qweight.options().dtype(torch::kByte))
        : torch::empty({rows, cols / 32}, qweight.options().dtype(torch::kByte));
    if (rows == 0 || cols == 0) {
        return {fp8_out, sf_out};
    }

    torch::Tensor u8 = as_contiguous_u8_cuda(qweight);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
    int rc = launch_gguf_dequant_to_mxfp8(
        reinterpret_cast<void*>(stream),
        u8.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(fp8_out.data_ptr()),
        sf_out.data_ptr<uint8_t>(),
        static_cast<int>(qtype),
        rows,
        cols,
        u8.numel(),
        swizzled_scales
    );
    TORCH_CHECK(
        rc == 0,
        "gguf_dequant_to_mxfp8 failed (rc=", rc, ") for qtype=", qtype,
        ", shape=[", rows, ", ", cols, "], raw_nbytes=", u8.numel()
    );
    return {fp8_out, sf_out};
}

inline std::vector<torch::Tensor> gguf_quant_act_fp8(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gguf_quant_act_fp8 requires CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "gguf_quant_act_fp8 expects 2D [M, K] tensor");
    c10::cuda::CUDAGuard device_guard(x.device());
    if (!x.is_contiguous()) x = x.contiguous();
    const int in_code = code_from_scalar_type_3way(x.scalar_type());
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);

    auto fp8_out = torch::empty({rows, cols}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto amax_out = torch::empty({rows}, x.options().dtype(torch::kFloat32));
    if (rows == 0) return {fp8_out, amax_out};
    if (cols == 0) {
        amax_out.fill_(1e-12f);
        return {fp8_out, amax_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    int rc = launch_gguf_quant_act_fp8(
        reinterpret_cast<void*>(stream),
        in_code,
        x.data_ptr(),
        reinterpret_cast<uint8_t*>(fp8_out.data_ptr()),
        amax_out.data_ptr<float>(),
        rows,
        cols
    );
    TORCH_CHECK(rc == 0, "gguf_quant_act_fp8 failed (rc=", rc, ")");
    return {fp8_out, amax_out};
}

inline std::vector<torch::Tensor> gguf_quant_act_mxfp8(torch::Tensor x, bool swizzled_scales = true) {
    TORCH_CHECK(x.is_cuda(), "gguf_quant_act_mxfp8 requires CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "gguf_quant_act_mxfp8 expects 2D [M, K] tensor");
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    TORCH_CHECK((cols % 32) == 0, "gguf_quant_act_mxfp8 requires cols (", cols, ") divisible by 32");
    c10::cuda::CUDAGuard device_guard(x.device());
    if (!x.is_contiguous()) x = x.contiguous();
    const int in_code = code_from_scalar_type_3way(x.scalar_type());

    auto fp8_out = torch::empty({rows, cols}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto sf_out = swizzled_scales
        ? torch::zeros({cublas_blocked_ue8m0_numel(rows, cols)}, x.options().dtype(torch::kByte))
        : torch::empty({rows, cols / 32}, x.options().dtype(torch::kByte));
    if (rows == 0 || cols == 0) return {fp8_out, sf_out};

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    int rc = launch_gguf_quant_act_mxfp8(
        reinterpret_cast<void*>(stream),
        in_code,
        x.data_ptr(),
        reinterpret_cast<uint8_t*>(fp8_out.data_ptr()),
        sf_out.data_ptr<uint8_t>(),
        rows,
        cols,
        swizzled_scales
    );
    TORCH_CHECK(rc == 0, "gguf_quant_act_mxfp8 failed (rc=", rc, ")");
    return {fp8_out, sf_out};
}

inline torch::Tensor gguf_fp8_rescale_epilogue(
    torch::Tensor mm_out,
    torch::Tensor x_row_amax,
    torch::Tensor w_row_amax,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(mm_out.is_cuda() && x_row_amax.is_cuda() && w_row_amax.is_cuda(),
                "gguf_fp8_rescale_epilogue inputs must reside on CUDA");
    TORCH_CHECK(mm_out.dim() == 2, "mm_out must be 2D [M, N]");
    const int64_t rows = mm_out.size(0);
    const int64_t cols = mm_out.size(1);
    TORCH_CHECK(x_row_amax.scalar_type() == torch::kFloat32 && x_row_amax.numel() == rows,
                "x_row_amax must be float32 of length ", rows);
    TORCH_CHECK(w_row_amax.scalar_type() == torch::kFloat32 && w_row_amax.numel() == cols,
                "w_row_amax must be float32 of length ", cols);

    c10::cuda::CUDAGuard device_guard(mm_out.device());
    if (!mm_out.is_contiguous()) mm_out = mm_out.contiguous();
    if (!x_row_amax.is_contiguous()) x_row_amax = x_row_amax.contiguous();
    if (!w_row_amax.is_contiguous()) w_row_amax = w_row_amax.contiguous();

    const int mm_code = code_from_scalar_type_3way(mm_out.scalar_type());
    const torch::ScalarType out_st = scalar_type_from_code_3way(out_dtype_code);

    const void* bias_ptr = nullptr;
    int bias_code = -1;
    torch::Tensor bias_contig;
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        TORCH_CHECK(bias->is_cuda() && bias->numel() == cols,
                    "bias must reside on CUDA with numel == ", cols);
        bias_contig = bias->is_contiguous() ? *bias : bias->contiguous();
        bias_code = code_from_scalar_type_3way(bias_contig.scalar_type());
        bias_ptr = bias_contig.data_ptr();
    }

    auto out = torch::empty({rows, cols}, mm_out.options().dtype(out_st));
    if (rows == 0 || cols == 0) return out;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(mm_out.device().index()).stream();
    int rc = launch_gguf_fp8_rescale_epilogue(
        reinterpret_cast<void*>(stream),
        mm_code,
        static_cast<int>(out_dtype_code),
        mm_out.data_ptr(),
        x_row_amax.data_ptr<float>(),
        w_row_amax.data_ptr<float>(),
        bias_ptr,
        bias_code,
        out.data_ptr(),
        rows,
        cols
    );
    TORCH_CHECK(rc == 0, "gguf_fp8_rescale_epilogue failed (rc=", rc, ")");
    return out;
}

inline std::vector<torch::Tensor> gguf_stage_c_to_fp8_row(
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    int64_t head_dim)
{
    TORCH_CHECK(out_fp8.is_cuda() && out_scale.is_cuda(), "Stage-C tensors must reside on CUDA");
    TORCH_CHECK(out_fp8.scalar_type() == torch::kFloat8_e4m3fn, "out_fp8 must be float8_e4m3fn");
    TORCH_CHECK(out_scale.scalar_type() == torch::kFloat32, "out_scale must be float32");
    TORCH_CHECK(head_dim > 0 && (head_dim % 4) == 0, "head_dim must be positive and divisible by 4");

    c10::cuda::CUDAGuard device_guard(out_fp8.device());
    if (!out_fp8.is_contiguous()) out_fp8 = out_fp8.contiguous();
    if (!out_scale.is_contiguous()) out_scale = out_scale.contiguous();

    const int64_t cols = out_fp8.size(-1) == head_dim && out_fp8.dim() >= 2
        ? out_fp8.size(-2) * head_dim
        : out_fp8.size(-1);
    TORCH_CHECK((cols % head_dim) == 0, "Total feature width (", cols, ") must be divisible by head_dim (", head_dim, ")");
    const int64_t num_heads = cols / head_dim;
    const int64_t rows = out_fp8.numel() / cols;
    TORCH_CHECK(out_scale.numel() == rows * num_heads,
                "out_scale numel (", out_scale.numel(), ") != rows * num_heads (", rows * num_heads, ")");

    auto fp8_row = torch::empty({rows, cols}, out_fp8.options().dtype(torch::kFloat8_e4m3fn));
    auto amax_out = torch::empty({rows}, out_scale.options().dtype(torch::kFloat32));
    if (rows == 0) return {fp8_row, amax_out};

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(out_fp8.device().index()).stream();
    int rc = launch_gguf_stage_c_to_fp8_row(
        reinterpret_cast<void*>(stream),
        reinterpret_cast<const uint8_t*>(out_fp8.data_ptr()),
        out_scale.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(fp8_row.data_ptr()),
        amax_out.data_ptr<float>(),
        rows,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim)
    );
    TORCH_CHECK(rc == 0, "gguf_stage_c_to_fp8_row failed (rc=", rc, ")");
    return {fp8_row, amax_out};
}

inline std::vector<torch::Tensor> gguf_stage_c_to_mxfp8(
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    int64_t head_dim,
    bool swizzled_scales = true)
{
    TORCH_CHECK(out_fp8.is_cuda() && out_scale.is_cuda(), "Stage-C tensors must reside on CUDA");
    TORCH_CHECK(out_fp8.scalar_type() == torch::kFloat8_e4m3fn, "out_fp8 must be float8_e4m3fn");
    TORCH_CHECK(out_scale.scalar_type() == torch::kFloat32, "out_scale must be float32");
    TORCH_CHECK(head_dim > 0 && (head_dim % 32) == 0, "head_dim must be positive and divisible by 32");

    c10::cuda::CUDAGuard device_guard(out_fp8.device());
    if (!out_fp8.is_contiguous()) out_fp8 = out_fp8.contiguous();
    if (!out_scale.is_contiguous()) out_scale = out_scale.contiguous();

    const int64_t cols = out_fp8.size(-1) == head_dim && out_fp8.dim() >= 2
        ? out_fp8.size(-2) * head_dim
        : out_fp8.size(-1);
    TORCH_CHECK((cols % head_dim) == 0, "Total feature width (", cols, ") must be divisible by head_dim (", head_dim, ")");
    const int64_t num_heads = cols / head_dim;
    const int64_t rows = out_fp8.numel() / cols;
    TORCH_CHECK(out_scale.numel() == rows * num_heads,
                "out_scale numel (", out_scale.numel(), ") != rows * num_heads (", rows * num_heads, ")");

    auto mxfp8_out = torch::empty({rows, cols}, out_fp8.options().dtype(torch::kFloat8_e4m3fn));
    auto sf_out = swizzled_scales
        ? torch::zeros({cublas_blocked_ue8m0_numel(rows, cols)}, out_fp8.options().dtype(torch::kByte))
        : torch::empty({rows, cols / 32}, out_fp8.options().dtype(torch::kByte));
    if (rows == 0) return {mxfp8_out, sf_out};

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(out_fp8.device().index()).stream();
    int rc = launch_gguf_stage_c_to_mxfp8(
        reinterpret_cast<void*>(stream),
        reinterpret_cast<const uint8_t*>(out_fp8.data_ptr()),
        out_scale.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(mxfp8_out.data_ptr()),
        sf_out.data_ptr<uint8_t>(),
        rows,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim),
        swizzled_scales
    );
    TORCH_CHECK(rc == 0, "gguf_stage_c_to_mxfp8 failed (rc=", rc, ")");
    return {mxfp8_out, sf_out};
}

void register_gguf_ops(torch::Library& m);

} // namespace host
} // namespace ray_attn
