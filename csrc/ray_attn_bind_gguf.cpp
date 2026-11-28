// ============================================================================
// Parallel Host C++ Translation Unit: GGUF Unpack, Row-Amax, & FP8 / MXFP8 Ops
//
// Registers `TORCH_LIBRARY` (`cp310-abi3`) schemas & C++ implementations for
// `host/ray_attn_gguf_host.h` with zero `pybind11` / `libtorch_python` coupling.
// ============================================================================

#include "host/ray_attn_gguf_host.h"

namespace ray_attn {
namespace host {

void register_gguf_ops(torch::Library& m) {
    m.def(
        "gguf_dequant(Tensor qweight, int qtype, int rows, int cols, int out_dtype_code=1) -> Tensor",
        &gguf_dequant);
    m.def(
        "gguf_extract_row_amax(Tensor qweight, int qtype, int rows, int cols, bool exact=False) -> Tensor",
        &gguf_extract_row_amax);
    m.def(
        "gguf_dequant_to_fp8(Tensor qweight, Tensor w_inv_row_scale, int qtype, int rows, int cols) -> Tensor",
        &gguf_dequant_to_fp8);
    m.def(
        "gguf_dequant_to_mxfp8(Tensor qweight, int qtype, int rows, int cols, bool swizzled_scales=False) -> Tensor[]",
        &gguf_dequant_to_mxfp8);
    m.def(
        "gguf_quant_act_fp8(Tensor x) -> Tensor[]",
        &gguf_quant_act_fp8);
    m.def(
        "gguf_quant_act_mxfp8(Tensor x, bool swizzled_scales=True) -> Tensor[]",
        &gguf_quant_act_mxfp8);
    m.def(
        "gguf_fp8_rescale_epilogue(Tensor mm_out, Tensor x_row_amax, Tensor w_row_amax, Tensor? bias=None, int out_dtype_code=1) -> Tensor",
        &gguf_fp8_rescale_epilogue);
    m.def(
        "gguf_stage_c_to_fp8_row(Tensor out_fp8, Tensor out_scale, int head_dim) -> Tensor[]",
        &gguf_stage_c_to_fp8_row);
    m.def(
        "gguf_stage_c_to_mxfp8(Tensor out_fp8, Tensor out_scale, int head_dim, bool swizzled_scales=True) -> Tensor[]",
        &gguf_stage_c_to_mxfp8);
}

} // namespace host
} // namespace ray_attn
