// ============================================================================
// Parallel Host C++ Translation Unit: Zero-Spill `INT8 ConvRot` & `W8A8` Ops
//
// Registers `TORCH_LIBRARY` (`cp310-abi3`) schemas & C++ implementations for
// `host/ray_attn_convrot_host.h` with zero `pybind11` / `libtorch_python` coupling.
// ============================================================================

#include "host/ray_attn_convrot_host.h"

namespace ray_attn {
namespace host {

void register_convrot_ops(torch::Library& m) {
    m.def(
        "convrot_quant_act_int8(Tensor x, bool convrot=True, int group_size=256) -> Tensor[]",
        &convrot_quant_act_int8);
    m.def(
        "convrot_dequant_weight(Tensor qweight, Tensor weight_scale, bool convrot=True, int group_size=256, int out_dtype_code=1) -> Tensor",
        &convrot_dequant_weight);
    m.def(
        "convrot_int8_rescale_epilogue(Tensor mm_i32, Tensor x_scale, Tensor w_scale, Tensor? bias=None, int out_dtype_code=1) -> Tensor",
        &convrot_int8_rescale_epilogue);
    m.def(
        "convrot_int8_gemv_dequant(Tensor x_q, Tensor w_q, Tensor x_scale, Tensor w_scale, Tensor? bias=None, int out_dtype_code=1) -> Tensor",
        &convrot_int8_gemv_dequant);
    m.def(
        "convrot_stage_c_quant_int8(Tensor stage_c_fp8, Tensor stage_c_scale, int head_dim, bool convrot=True, int group_size=256) -> Tensor[]",
        &convrot_stage_c_quant_int8);
    m.def(
        "convrot_quant_tensorwise_int8(Tensor x, Tensor? scale=None) -> Tensor[]",
        &convrot_quant_tensorwise_int8);
}

} // namespace host
} // namespace ray_attn
