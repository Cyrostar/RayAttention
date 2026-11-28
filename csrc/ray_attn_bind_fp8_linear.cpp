// ============================================================================
// Parallel Host C++ Translation Unit: Zero-Unpack `FP8` Linear Ops
//
// Registers `TORCH_LIBRARY` (`cp310-abi3`) schemas & C++ implementations for
// `host/ray_attn_fp8_linear_host.h` with zero `pybind11` / `libtorch_python` coupling.
// ============================================================================

#include "host/ray_attn_fp8_linear_host.h"

namespace ray_attn {
namespace host {

void register_fp8_linear_ops(torch::Library& m) {
    m.def(
        "fp8_quant_act_dynamic(Tensor x, bool is_e5m2=False) -> Tensor[]",
        &fp8_quant_act_dynamic);
    m.def(
        "fp8_quant_act_static(Tensor x, Tensor input_scale, bool is_e5m2=False) -> Tensor",
        &fp8_quant_act_static);
    m.def(
        "fp8_quant_act_block128(Tensor x, bool is_e5m2=False) -> Tensor[]",
        &fp8_quant_act_block128);
    m.def(
        "fp8_rescale_epilogue(Tensor mm_out, Tensor x_scale, Tensor? w_scale=None, float global_scale=1.0, Tensor? bias=None, int out_dtype_code=1) -> Tensor",
        &fp8_rescale_epilogue);
    m.def(
        "fp8_small_m_gemv(Tensor x_fp8, Tensor w_fp8, Tensor? x_scale=None, Tensor? w_scale=None, int block_n=128, int block_k=128, Tensor? bias=None, int out_dtype_code=1) -> Tensor",
        &fp8_small_m_gemv);
    m.def(
        "fp8_block128_mma(Tensor x_fp8, Tensor w_fp8, Tensor? x_scale=None, Tensor? w_scale=None, int block_n=128, int block_k=128, Tensor? bias=None, int out_dtype_code=1) -> Tensor",
        &fp8_block128_mma);
    m.def(
        "fp8_stage_c_to_row(Tensor stage_c_fp8, Tensor stage_c_scale, int head_dim) -> Tensor[]",
        &fp8_stage_c_to_row);
    m.def(
        "fp8_stage_c_to_static(Tensor stage_c_fp8, Tensor stage_c_scale, Tensor input_scale, int head_dim) -> Tensor",
        &fp8_stage_c_to_static);
    m.def(
        "fp8_stage_c_to_block128(Tensor stage_c_fp8, Tensor stage_c_scale, int head_dim) -> Tensor[]",
        &fp8_stage_c_to_block128);
    m.def(
        "fp8_dequant_weight(Tensor qweight, Tensor? weight_scale=None, int scale_mode=0, int block_n=128, int block_k=128, int out_dtype_code=1) -> Tensor",
        &fp8_dequant_weight);
    m.def(
        "fp8_quant_weight(Tensor weight, int scale_mode=2, int block_n=128, int block_k=128, bool is_e5m2=False) -> Tensor[]",
        &fp8_quant_weight);
}

} // namespace host
} // namespace ray_attn
