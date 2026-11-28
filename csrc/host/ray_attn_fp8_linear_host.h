#pragma once

// ============================================================================
// Host C++ Orchestration: Zero-Unpack `FP8` Linear Activation Quantizers,
// Factorized Rescaling Epilogue, Small-M GEMV, & `128x128` Block-Scaled MMA
// ============================================================================

#include "ray_attn_workspace.h"

namespace ray_attn {
namespace host {

inline int fp8_lin_float_code(at::ScalarType st) {
    switch (st) {
        case torch::kFloat16:  return 0;
        case torch::kBFloat16: return 1;
        case torch::kFloat32:  return 2;
        default:
            TORCH_CHECK(false, "Expected float16, bfloat16, or float32 tensor, got ", st);
            return -1;
    }
}

inline at::ScalarType fp8_lin_scalar_from_code(int64_t code) {
    switch (code) {
        case 0:  return torch::kFloat16;
        case 1:  return torch::kBFloat16;
        case 2:  return torch::kFloat32;
        default:
            TORCH_CHECK(false, "Unsupported out_dtype_code=", code, " (expected 0=FP16, 1=BF16, 2=FP32)");
            return torch::kBFloat16;
    }
}

inline bool fp8_lin_is_e5m2_dtype(at::ScalarType st) {
    if (st == torch::kFloat8_e4m3fn || st == torch::kByte) return false;
    if (st == torch::kFloat8_e5m2) return true;
    TORCH_CHECK(false, "Expected float8_e4m3fn or float8_e5m2 tensor, got ", st);
    return false;
}

inline std::vector<torch::Tensor> fp8_quant_act_dynamic(
    torch::Tensor x,
    bool is_e5m2 = false)
{
    TORCH_CHECK(x.is_cuda(), "fp8_quant_act_dynamic requires a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "fp8_quant_act_dynamic expects 2D [M, K] tensor, got dim=", x.dim());
    c10::cuda::CUDAGuard device_guard(x.device());
    if (!x.is_contiguous()) x = x.contiguous();

    const int in_code = fp8_lin_float_code(x.scalar_type());
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    const at::ScalarType fp8_st = is_e5m2 ? torch::kFloat8_e5m2 : torch::kFloat8_e4m3fn;

    auto fp8_out = torch::empty({rows, cols}, x.options().dtype(fp8_st));
    auto scale_out = torch::empty({rows, 1}, x.options().dtype(torch::kFloat32));
    if (rows == 0) {
        return {fp8_out, scale_out};
    }
    if (cols == 0) {
        scale_out.fill_(1.0f);
        return {fp8_out, scale_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    int rc = launch_fp8_quant_act_dynamic(
        reinterpret_cast<void*>(stream),
        in_code,
        x.data_ptr(),
        static_cast<uint8_t*>(fp8_out.data_ptr()),
        scale_out.data_ptr<float>(),
        rows,
        cols,
        is_e5m2
    );
    TORCH_CHECK(rc == 0, "fp8_quant_act_dynamic failed (rc=", rc, ") for shape=[", rows, ", ", cols, "]");
    return {fp8_out, scale_out};
}

inline torch::Tensor fp8_quant_act_static(
    torch::Tensor x,
    torch::Tensor input_scale,
    bool is_e5m2 = false)
{
    TORCH_CHECK(x.is_cuda() && input_scale.is_cuda(), "fp8_quant_act_static requires CUDA tensors");
    TORCH_CHECK(x.dim() == 2, "fp8_quant_act_static expects 2D [M, K] tensor, got dim=", x.dim());
    TORCH_CHECK(input_scale.numel() == 1, "input_scale must have numel == 1, got ", input_scale.numel());
    c10::cuda::CUDAGuard device_guard(x.device());
    if (!x.is_contiguous()) x = x.contiguous();
    if (input_scale.scalar_type() != torch::kFloat32 || !input_scale.is_contiguous()) {
        input_scale = input_scale.to(torch::kFloat32).contiguous();
    }

    const int in_code = fp8_lin_float_code(x.scalar_type());
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    const at::ScalarType fp8_st = is_e5m2 ? torch::kFloat8_e5m2 : torch::kFloat8_e4m3fn;
    auto fp8_out = torch::empty({rows, cols}, x.options().dtype(fp8_st));
    const int64_t total = rows * cols;
    if (total == 0) {
        return fp8_out;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    int rc = launch_fp8_quant_act_static(
        reinterpret_cast<void*>(stream),
        in_code,
        x.data_ptr(),
        input_scale.data_ptr<float>(),
        static_cast<uint8_t*>(fp8_out.data_ptr()),
        total,
        is_e5m2
    );
    TORCH_CHECK(rc == 0, "fp8_quant_act_static failed (rc=", rc, ")");
    return fp8_out;
}

inline std::vector<torch::Tensor> fp8_quant_act_block128(
    torch::Tensor x,
    bool is_e5m2 = false)
{
    TORCH_CHECK(x.is_cuda(), "fp8_quant_act_block128 requires a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "fp8_quant_act_block128 expects 2D [M, K] tensor, got dim=", x.dim());
    c10::cuda::CUDAGuard device_guard(x.device());
    if (!x.is_contiguous()) x = x.contiguous();

    const int in_code = fp8_lin_float_code(x.scalar_type());
    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    const int64_t sb_k = (cols + 127) / 128;
    const at::ScalarType fp8_st = is_e5m2 ? torch::kFloat8_e5m2 : torch::kFloat8_e4m3fn;

    auto fp8_out = torch::empty({rows, cols}, x.options().dtype(fp8_st));
    auto scale_out = torch::empty({rows, sb_k}, x.options().dtype(torch::kFloat32));
    if (rows == 0 || cols == 0) {
        return {fp8_out, scale_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    int rc = launch_fp8_quant_act_block128(
        reinterpret_cast<void*>(stream),
        in_code,
        x.data_ptr(),
        static_cast<uint8_t*>(fp8_out.data_ptr()),
        scale_out.data_ptr<float>(),
        rows,
        cols,
        is_e5m2
    );
    TORCH_CHECK(rc == 0, "fp8_quant_act_block128 failed (rc=", rc, ") for shape=[", rows, ", ", cols, "]");
    return {fp8_out, scale_out};
}

inline torch::Tensor fp8_rescale_epilogue(
    torch::Tensor mm_out,
    torch::Tensor x_scale,
    c10::optional<torch::Tensor> w_scale = c10::nullopt,
    double global_scale = 1.0,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(mm_out.is_cuda() && x_scale.is_cuda(), "mm_out and x_scale must reside on CUDA");
    TORCH_CHECK(mm_out.dim() == 2, "mm_out must be 2D [M, N]");
    c10::cuda::CUDAGuard device_guard(mm_out.device());

    if (!mm_out.is_contiguous()) mm_out = mm_out.contiguous();
    if (x_scale.scalar_type() != torch::kFloat32 || !x_scale.is_contiguous()) {
        x_scale = x_scale.to(torch::kFloat32).contiguous();
    }

    const int mm_code = fp8_lin_float_code(mm_out.scalar_type());
    const int64_t rows = mm_out.size(0);
    const int64_t cols = mm_out.size(1);
    TORCH_CHECK(
        x_scale.numel() == 1 || x_scale.numel() == rows,
        "x_scale numel (", x_scale.numel(), ") must be 1 or rows (", rows, ")"
    );
    const bool x_per_row = (x_scale.numel() == rows && rows > 1);

    const float* w_ptr = nullptr;
    int w_mode = 0;
    torch::Tensor w_contig;
    if (w_scale.has_value() && w_scale->defined() && w_scale->numel() > 0) {
        TORCH_CHECK(w_scale->is_cuda(), "w_scale must reside on CUDA");
        w_contig = (w_scale->scalar_type() == torch::kFloat32 && w_scale->is_contiguous())
            ? *w_scale
            : w_scale->to(torch::kFloat32).contiguous();
        const int64_t wn = w_contig.numel();
        TORCH_CHECK(wn == 1 || wn == cols, "w_scale numel (", wn, ") must be 1 or cols (", cols, ")");
        w_mode = (wn == cols && cols > 1) ? 2 : 1;
        w_ptr = w_contig.data_ptr<float>();
    }

    const void* bias_ptr = nullptr;
    int bias_code = 1;
    torch::Tensor bias_contig;
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        TORCH_CHECK(bias->is_cuda() && bias->numel() == cols, "bias numel != cols (", cols, ")");
        bias_contig = bias->is_contiguous() ? *bias : bias->contiguous();
        bias_code = fp8_lin_float_code(bias_contig.scalar_type());
        bias_ptr = bias_contig.data_ptr();
    }

    const at::ScalarType out_st = fp8_lin_scalar_from_code(out_dtype_code);
    auto out = torch::empty({rows, cols}, mm_out.options().dtype(out_st));
    if (rows == 0 || cols == 0) {
        return out;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(mm_out.device().index()).stream();
    int rc = launch_fp8_rescale_epilogue(
        reinterpret_cast<void*>(stream),
        mm_code,
        static_cast<int>(out_dtype_code),
        mm_out.data_ptr(),
        x_scale.data_ptr<float>(),
        x_per_row,
        w_ptr,
        w_mode,
        static_cast<float>(global_scale),
        bias_ptr,
        bias_code,
        out.data_ptr(),
        rows,
        cols
    );
    TORCH_CHECK(rc == 0, "fp8_rescale_epilogue failed (rc=", rc, ")");
    return out;
}

inline void resolve_fp8_scale_arg(
    const c10::optional<torch::Tensor>& sc_opt,
    int64_t outer_dim,
    int64_t k_dim,
    int64_t block_outer,
    int64_t block_k,
    torch::Tensor& sc_contig,
    const float*& sc_ptr,
    int& sc_mode,
    int64_t& sb_k)
{
    sc_ptr = nullptr;
    sc_mode = 0;
    sb_k = 1;
    if (!sc_opt.has_value() || !sc_opt->defined() || sc_opt->numel() == 0) {
        return;
    }
    TORCH_CHECK(sc_opt->is_cuda(), "scale tensor must reside on CUDA");
    sc_contig = (sc_opt->scalar_type() == torch::kFloat32 && sc_opt->is_contiguous())
        ? *sc_opt
        : sc_opt->to(torch::kFloat32).contiguous();

    const int64_t numel = sc_contig.numel();
    sc_ptr = sc_contig.data_ptr<float>();

    if (block_k > 0 && sc_contig.dim() == 2 && sc_contig.size(1) == (k_dim + block_k - 1) / block_k) {
        const int64_t expected_r = (outer_dim + block_outer - 1) / block_outer;
        if (sc_contig.size(0) == expected_r && (sc_contig.size(1) > 1 || block_k <= k_dim)) {
            sc_mode = 3;
            sb_k = sc_contig.size(1);
            return;
        }
    }
    if (numel == 1) {
        sc_mode = 1;
        return;
    }
    if (numel == outer_dim) {
        sc_mode = 2;
        return;
    }
    TORCH_CHECK(
        false,
        "Invalid FP8 scale shape=", sc_contig.sizes(), " for outer_dim=", outer_dim,
        ", k_dim=", k_dim, ", block=(", block_outer, ", ", block_k, ")"
    );
}

inline torch::Tensor fp8_small_m_gemv(
    torch::Tensor x_fp8,
    torch::Tensor w_fp8,
    c10::optional<torch::Tensor> x_scale = c10::nullopt,
    c10::optional<torch::Tensor> w_scale = c10::nullopt,
    int64_t block_n = 128,
    int64_t block_k = 128,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(x_fp8.is_cuda() && w_fp8.is_cuda(), "x_fp8 and w_fp8 must reside on CUDA");
    TORCH_CHECK(x_fp8.dim() == 2 && w_fp8.dim() == 2, "x_fp8 [M, K] and w_fp8 [N, K] must be 2D");
    TORCH_CHECK(x_fp8.size(1) == w_fp8.size(1), "Inner K mismatch: ", x_fp8.size(1), " vs ", w_fp8.size(1));
    c10::cuda::CUDAGuard device_guard(x_fp8.device());

    if (!x_fp8.is_contiguous()) x_fp8 = x_fp8.contiguous();
    if (!w_fp8.is_contiguous()) w_fp8 = w_fp8.contiguous();

    const bool x_e5m2 = fp8_lin_is_e5m2_dtype(x_fp8.scalar_type());
    const bool w_e5m2 = fp8_lin_is_e5m2_dtype(w_fp8.scalar_type());
    const int64_t m_rows = x_fp8.size(0);
    const int64_t n_cols = w_fp8.size(0);
    const int64_t k_dim  = x_fp8.size(1);

    torch::Tensor xs_c, ws_c;
    const float* xs_ptr = nullptr;
    const float* ws_ptr = nullptr;
    int xs_mode = 0, ws_mode = 0;
    int64_t x_sb_k = 1, w_sb_k = 1;
    const int64_t eff_bn = block_n > 0 ? block_n : 128;
    const int64_t eff_bk = block_k > 0 ? block_k : 128;
    resolve_fp8_scale_arg(x_scale, m_rows, k_dim, 1, eff_bk, xs_c, xs_ptr, xs_mode, x_sb_k);
    resolve_fp8_scale_arg(w_scale, n_cols, k_dim, eff_bn, eff_bk, ws_c, ws_ptr, ws_mode, w_sb_k);

    const void* bias_ptr = nullptr;
    int bias_code = 1;
    torch::Tensor bias_contig;
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        TORCH_CHECK(bias->is_cuda() && bias->numel() == n_cols, "bias numel != N (", n_cols, ")");
        bias_contig = bias->is_contiguous() ? *bias : bias->contiguous();
        bias_code = fp8_lin_float_code(bias_contig.scalar_type());
        bias_ptr = bias_contig.data_ptr();
    }

    const at::ScalarType out_st = fp8_lin_scalar_from_code(out_dtype_code);
    auto out = torch::empty({m_rows, n_cols}, x_fp8.options().dtype(out_st));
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

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_fp8.device().index()).stream();
    int rc = launch_fp8_small_m_gemv(
        reinterpret_cast<void*>(stream),
        static_cast<const uint8_t*>(x_fp8.data_ptr()),
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        x_e5m2,
        w_e5m2,
        xs_ptr,
        xs_mode,
        ws_ptr,
        ws_mode,
        static_cast<int>(eff_bn),
        static_cast<int>(eff_bk),
        x_sb_k,
        w_sb_k,
        bias_ptr,
        bias_code,
        out.data_ptr(),
        static_cast<int>(out_dtype_code),
        m_rows,
        n_cols,
        k_dim
    );
    TORCH_CHECK(rc == 0, "fp8_small_m_gemv failed (rc=", rc, ")");
    return out;
}

inline torch::Tensor fp8_block128_mma(
    torch::Tensor x_fp8,
    torch::Tensor w_fp8,
    c10::optional<torch::Tensor> x_scale = c10::nullopt,
    c10::optional<torch::Tensor> w_scale = c10::nullopt,
    int64_t block_n = 128,
    int64_t block_k = 128,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(x_fp8.is_cuda() && w_fp8.is_cuda(), "x_fp8 and w_fp8 must reside on CUDA");
    TORCH_CHECK(x_fp8.dim() == 2 && w_fp8.dim() == 2, "x_fp8 [M, K] and w_fp8 [N, K] must be 2D");
    TORCH_CHECK(x_fp8.size(1) == w_fp8.size(1), "Inner K mismatch: ", x_fp8.size(1), " vs ", w_fp8.size(1));
    TORCH_CHECK(
        !fp8_lin_is_e5m2_dtype(x_fp8.scalar_type()) && !fp8_lin_is_e5m2_dtype(w_fp8.scalar_type()),
        "fp8_block128_mma requires float8_e4m3fn x_fp8 and w_fp8"
    );
    TORCH_CHECK(device_has_fp8_tc(x_fp8.device()), "fp8_block128_mma requires SM89+ FP8 Tensor Cores");
    c10::cuda::CUDAGuard device_guard(x_fp8.device());

    if (!x_fp8.is_contiguous()) x_fp8 = x_fp8.contiguous();
    if (!w_fp8.is_contiguous()) w_fp8 = w_fp8.contiguous();

    const int64_t m_rows = x_fp8.size(0);
    const int64_t n_cols = w_fp8.size(0);
    const int64_t k_dim  = x_fp8.size(1);

    const int64_t eff_bn = block_n > 0 ? block_n : 128;
    const int64_t eff_bk = block_k > 0 ? block_k : 128;
    TORCH_CHECK((eff_bk % 64) == 0, "fp8_block128_mma requires block_k divisible by 64, got ", eff_bk);

    torch::Tensor xs_c, ws_c;
    const float* xs_ptr = nullptr;
    const float* ws_ptr = nullptr;
    int xs_mode = 0, ws_mode = 0;
    int64_t x_sb_k = 1, w_sb_k = 1;
    resolve_fp8_scale_arg(x_scale, m_rows, k_dim, 1, eff_bk, xs_c, xs_ptr, xs_mode, x_sb_k);
    resolve_fp8_scale_arg(w_scale, n_cols, k_dim, eff_bn, eff_bk, ws_c, ws_ptr, ws_mode, w_sb_k);

    const void* bias_ptr = nullptr;
    int bias_code = 1;
    torch::Tensor bias_contig;
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        TORCH_CHECK(bias->is_cuda() && bias->numel() == n_cols, "bias numel != N (", n_cols, ")");
        bias_contig = bias->is_contiguous() ? *bias : bias->contiguous();
        bias_code = fp8_lin_float_code(bias_contig.scalar_type());
        bias_ptr = bias_contig.data_ptr();
    }

    const at::ScalarType out_st = fp8_lin_scalar_from_code(out_dtype_code);
    auto out = torch::empty({m_rows, n_cols}, x_fp8.options().dtype(out_st));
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

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_fp8.device().index()).stream();
    int rc = launch_fp8_block128_mma(
        reinterpret_cast<void*>(stream),
        static_cast<const uint8_t*>(x_fp8.data_ptr()),
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        xs_ptr,
        xs_mode,
        ws_ptr,
        ws_mode,
        static_cast<int>(eff_bn),
        static_cast<int>(eff_bk),
        x_sb_k,
        w_sb_k,
        bias_ptr,
        bias_code,
        out.data_ptr(),
        static_cast<int>(out_dtype_code),
        m_rows,
        n_cols,
        k_dim
    );
    TORCH_CHECK(rc == 0, "fp8_block128_mma failed (rc=", rc, ")");
    return out;
}

inline void validate_fp8_stage_c_inputs(
    torch::Tensor& stage_c_fp8,
    torch::Tensor& stage_c_scale,
    int64_t head_dim,
    int64_t& rows,
    int64_t& num_heads,
    int64_t& cols)
{
    TORCH_CHECK(stage_c_fp8.is_cuda() && stage_c_scale.is_cuda(), "Stage-C FP8 inputs must reside on CUDA");
    TORCH_CHECK(
        stage_c_fp8.scalar_type() == torch::kFloat8_e4m3fn || stage_c_fp8.scalar_type() == torch::kByte,
        "stage_c_fp8 must be float8_e4m3fn or uint8, got ", stage_c_fp8.scalar_type()
    );
    TORCH_CHECK(stage_c_scale.dim() >= 2, "stage_c_scale must have shape [..., H]");
    TORCH_CHECK(head_dim > 0, "head_dim must be > 0, got ", head_dim);
    if (!stage_c_fp8.is_contiguous()) stage_c_fp8 = stage_c_fp8.contiguous();
    if (stage_c_scale.scalar_type() != torch::kFloat32 || !stage_c_scale.is_contiguous()) {
        stage_c_scale = stage_c_scale.to(torch::kFloat32).contiguous();
    }
    num_heads = stage_c_scale.size(-1);
    TORCH_CHECK(num_heads > 0, "num_heads must be > 0");
    rows = stage_c_scale.numel() / num_heads;
    cols = num_heads * head_dim;
    TORCH_CHECK(
        stage_c_fp8.numel() == rows * cols,
        "stage_c_fp8 numel (", stage_c_fp8.numel(), ") != rows*H*D (", rows, "*", num_heads, "*", head_dim, ")"
    );
}

inline std::vector<torch::Tensor> fp8_stage_c_to_row(
    torch::Tensor stage_c_fp8,
    torch::Tensor stage_c_scale,
    int64_t head_dim)
{
    c10::cuda::CUDAGuard device_guard(stage_c_fp8.device());
    int64_t rows = 0, num_heads = 0, cols = 0;
    validate_fp8_stage_c_inputs(stage_c_fp8, stage_c_scale, head_dim, rows, num_heads, cols);

    auto q_out = torch::empty({rows, cols}, stage_c_fp8.options().dtype(torch::kFloat8_e4m3fn));
    auto s_out = torch::empty({rows, 1}, stage_c_fp8.options().dtype(torch::kFloat32));
    if (rows == 0) {
        return {q_out, s_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(stage_c_fp8.device().index()).stream();
    int rc = launch_fp8_stage_c_to_row(
        reinterpret_cast<void*>(stream),
        static_cast<const uint8_t*>(stage_c_fp8.data_ptr()),
        stage_c_scale.data_ptr<float>(),
        static_cast<uint8_t*>(q_out.data_ptr()),
        s_out.data_ptr<float>(),
        rows,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim)
    );
    TORCH_CHECK(rc == 0, "fp8_stage_c_to_row failed (rc=", rc, ")");
    return {q_out, s_out};
}

inline torch::Tensor fp8_stage_c_to_static(
    torch::Tensor stage_c_fp8,
    torch::Tensor stage_c_scale,
    torch::Tensor input_scale,
    int64_t head_dim)
{
    TORCH_CHECK(input_scale.is_cuda() && input_scale.numel() == 1, "input_scale must be CUDA [1] tensor");
    c10::cuda::CUDAGuard device_guard(stage_c_fp8.device());
    int64_t rows = 0, num_heads = 0, cols = 0;
    validate_fp8_stage_c_inputs(stage_c_fp8, stage_c_scale, head_dim, rows, num_heads, cols);
    if (input_scale.scalar_type() != torch::kFloat32 || !input_scale.is_contiguous()) {
        input_scale = input_scale.to(torch::kFloat32).contiguous();
    }

    auto q_out = torch::empty({rows, cols}, stage_c_fp8.options().dtype(torch::kFloat8_e4m3fn));
    if (rows == 0) {
        return q_out;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(stage_c_fp8.device().index()).stream();
    int rc = launch_fp8_stage_c_to_static(
        reinterpret_cast<void*>(stream),
        static_cast<const uint8_t*>(stage_c_fp8.data_ptr()),
        stage_c_scale.data_ptr<float>(),
        input_scale.data_ptr<float>(),
        static_cast<uint8_t*>(q_out.data_ptr()),
        rows,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim)
    );
    TORCH_CHECK(rc == 0, "fp8_stage_c_to_static failed (rc=", rc, ")");
    return q_out;
}

inline std::vector<torch::Tensor> fp8_stage_c_to_block128(
    torch::Tensor stage_c_fp8,
    torch::Tensor stage_c_scale,
    int64_t head_dim)
{
    c10::cuda::CUDAGuard device_guard(stage_c_fp8.device());
    int64_t rows = 0, num_heads = 0, cols = 0;
    validate_fp8_stage_c_inputs(stage_c_fp8, stage_c_scale, head_dim, rows, num_heads, cols);
    const int64_t sb_k = (cols + 127) / 128;

    auto q_out = torch::empty({rows, cols}, stage_c_fp8.options().dtype(torch::kFloat8_e4m3fn));
    auto s_out = torch::empty({rows, sb_k}, stage_c_fp8.options().dtype(torch::kFloat32));
    if (rows == 0) {
        return {q_out, s_out};
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(stage_c_fp8.device().index()).stream();
    int rc = launch_fp8_stage_c_to_block128(
        reinterpret_cast<void*>(stream),
        static_cast<const uint8_t*>(stage_c_fp8.data_ptr()),
        stage_c_scale.data_ptr<float>(),
        static_cast<uint8_t*>(q_out.data_ptr()),
        s_out.data_ptr<float>(),
        rows,
        static_cast<int>(num_heads),
        static_cast<int>(head_dim)
    );
    TORCH_CHECK(rc == 0, "fp8_stage_c_to_block128 failed (rc=", rc, ")");
    return {q_out, s_out};
}

inline torch::Tensor fp8_dequant_weight(
    torch::Tensor qweight,
    c10::optional<torch::Tensor> weight_scale = c10::nullopt,
    int64_t scale_mode = 0,
    int64_t block_n = 128,
    int64_t block_k = 128,
    int64_t out_dtype_code = 1)
{
    TORCH_CHECK(qweight.is_cuda(), "fp8_dequant_weight requires a CUDA qweight tensor");
    TORCH_CHECK(qweight.dim() == 2, "fp8_dequant_weight expects 2D [N, K] qweight, got dim=", qweight.dim());
    c10::cuda::CUDAGuard device_guard(qweight.device());

    const bool is_e5m2 = fp8_lin_is_e5m2_dtype(qweight.scalar_type());
    const at::ScalarType out_st = fp8_lin_scalar_from_code(out_dtype_code);
    if (!qweight.is_contiguous()) qweight = qweight.contiguous();

    const int64_t rows = qweight.size(0);
    const int64_t cols = qweight.size(1);
    auto out = torch::empty({rows, cols}, qweight.options().dtype(out_st));
    if (rows == 0 || cols == 0) {
        return out;
    }

    int eff_mode = static_cast<int>(scale_mode);
    const float* ws_ptr = nullptr;
    int64_t w_sb_k = 0;
    torch::Tensor ws_contig;

    if (eff_mode == 0 || !weight_scale.has_value() || !weight_scale->defined()) {
        eff_mode = 0;
    } else {
        ws_contig = weight_scale->device() == qweight.device()
            ? *weight_scale
            : weight_scale->to(qweight.device());
        if (ws_contig.scalar_type() != torch::kFloat32 || !ws_contig.is_contiguous()) {
            ws_contig = ws_contig.to(torch::kFloat32).contiguous();
        }
        if (eff_mode == 1) {
            TORCH_CHECK(ws_contig.numel() == 1, "tensorwise weight_scale must have numel == 1, got ", ws_contig.numel());
        } else if (eff_mode == 2) {
            TORCH_CHECK(ws_contig.numel() == rows, "channelwise weight_scale must have numel == rows (", rows, "), got ", ws_contig.numel());
        } else if (eff_mode == 3) {
            TORCH_CHECK(block_n > 0 && block_k > 0, "block_n and block_k must be > 0 for blockwise dequant");
            if (ws_contig.dim() != 2) {
                ws_contig = ws_contig.reshape({ws_contig.size(0), -1}).contiguous();
            }
            const int64_t expected_sb_n = (rows + block_n - 1) / block_n;
            const int64_t expected_sb_k = (cols + block_k - 1) / block_k;
            TORCH_CHECK(
                ws_contig.size(0) >= expected_sb_n && ws_contig.size(1) >= expected_sb_k,
                "blockwise weight_scale shape [", ws_contig.size(0), ", ", ws_contig.size(1),
                "] too small for [", rows, ", ", cols, "] at block=(", block_n, ", ", block_k, ")"
            );
            w_sb_k = ws_contig.size(1);
        } else {
            TORCH_CHECK(false, "Unsupported fp8_dequant_weight scale_mode=", eff_mode);
        }
        ws_ptr = ws_contig.data_ptr<float>();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qweight.device().index()).stream();
    int rc = launch_fp8_dequant_weight(
        reinterpret_cast<void*>(stream),
        static_cast<const uint8_t*>(qweight.data_ptr()),
        is_e5m2,
        ws_ptr,
        eff_mode,
        static_cast<int>(block_n),
        static_cast<int>(block_k),
        w_sb_k,
        out.data_ptr(),
        static_cast<int>(out_dtype_code),
        rows,
        cols
    );
    TORCH_CHECK(rc == 0, "fp8_dequant_weight failed (rc=", rc, ")");
    return out;
}

inline std::vector<torch::Tensor> fp8_quant_weight(
    torch::Tensor weight,
    int64_t scale_mode = 2,
    int64_t block_n = 128,
    int64_t block_k = 128,
    bool is_e5m2 = false)
{
    TORCH_CHECK(weight.is_cuda(), "fp8_quant_weight requires a CUDA weight tensor");
    TORCH_CHECK(weight.dim() == 2, "fp8_quant_weight expects 2D [N, K] tensor, got dim=", weight.dim());
    TORCH_CHECK(scale_mode >= 0 && scale_mode <= 3, "Unsupported fp8_quant_weight scale_mode=", scale_mode);
    c10::cuda::CUDAGuard device_guard(weight.device());
    if (!weight.is_contiguous()) weight = weight.contiguous();

    const int in_code = fp8_lin_float_code(weight.scalar_type());
    const int64_t rows = weight.size(0);
    const int64_t cols = weight.size(1);
    const at::ScalarType fp8_st = is_e5m2 ? torch::kFloat8_e5m2 : torch::kFloat8_e4m3fn;

    auto qw_out = torch::empty({rows, cols}, weight.options().dtype(fp8_st));
    torch::Tensor ws_out;

    if (scale_mode == 0) {
        ws_out = torch::empty({0}, weight.options().dtype(torch::kFloat32));
        if (rows == 0 || cols == 0) {
            return {qw_out, ws_out};
        }
    } else if (scale_mode == 1) {
        ws_out = torch::empty({1}, weight.options().dtype(torch::kFloat32));
        if (rows == 0 || cols == 0) {
            ws_out.fill_(1.0f);
            return {qw_out, ws_out};
        }
    } else if (scale_mode == 2) {
        ws_out = torch::empty({rows, 1}, weight.options().dtype(torch::kFloat32));
        if (rows == 0) {
            return {qw_out, ws_out};
        }
        if (cols == 0) {
            ws_out.fill_(1.0f);
            return {qw_out, ws_out};
        }
    } else {
        TORCH_CHECK(block_n > 0 && block_k > 0, "Invalid block_size=(", block_n, ", ", block_k, ")");
        const int64_t sb_n = (rows + block_n - 1) / block_n;
        const int64_t sb_k = (cols + block_k - 1) / block_k;
        ws_out = torch::empty({sb_n, sb_k}, weight.options().dtype(torch::kFloat32));
        if (rows == 0 || cols == 0) {
            if (ws_out.numel() > 0) ws_out.fill_(1.0f);
            return {qw_out, ws_out};
        }
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(weight.device().index()).stream();
    int rc = launch_fp8_quant_weight(
        reinterpret_cast<void*>(stream),
        in_code,
        weight.data_ptr(),
        static_cast<uint8_t*>(qw_out.data_ptr()),
        ws_out.data_ptr<float>(),
        static_cast<int>(scale_mode),
        static_cast<int>(block_n),
        static_cast<int>(block_k),
        rows,
        cols,
        is_e5m2
    );
    TORCH_CHECK(rc == 0, "fp8_quant_weight failed (rc=", rc, ")");
    return {qw_out, ws_out};
}

void register_fp8_linear_ops(torch::Library& m);

} // namespace host
} // namespace ray_attn
