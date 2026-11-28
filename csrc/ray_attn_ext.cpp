// ============================================================================
// Ray Attention — Stable-ABI (`cp310-abi3`) `TORCH_LIBRARY` Entrypoint & Map
//
// `csrc/` is organized into modular headers (`csrc/host/*.h` & `csrc/cuda/*.cuh`)
// paired with parallel C++ (`.cpp`) and CUDA (`.cu`) translation units. Host
// entrypoints bind through PyTorch's native `TORCH_LIBRARY` C++ dispatcher +
// PEP-384 `Py_LIMITED_API` (`0x030A0000`), avoiding `pybind11` and
// `libtorch_python` completely so a single `cp310-abi3` wheel runs across
// Python 3.10, 3.11, 3.12, 3.13, and 3.14+:
//
//   1. `csrc/host/*.h` (Host C++ Orchestration & Workspace Management)
//      - `host/ray_attn_workspace.h`     : Persistent GPU scratch arena (`eager_ws()`),
//                                          CUDA-Graph pool scope (`ActiveWorkspaceScope`),
//                                          zero-copy strided NHD views, & `RayMaskDesc` setup
//      - `host/ray_attn_topology_rope.h` : 2D/3D brick LUT builders, ragged `cu_seqlens`
//                                          varlen topology/causal builders, & FP32 RoPE packers
//      - `host/ray_attn_fwd_host.h`      : Core windowed forward engine (`run_ray_attn_core`)
//                                          + NHD, LTX, MMDiT joint, & Single-Stream DiT ops
//      - `host/ray_attn_stream_host.h`   : Out-of-core slab-streaming stats, multipole
//                                          ingestion, & halo-windowed attention wrappers
//      - `host/ray_attn_bwd_core_host.h` : Backward prepass, query-parallel `bwd_dq`,
//                                          transposed-CSR `bwd_dkv`, & RMSNorm+RoPE backward
//      - `host/ray_attn_bwd_fused_host.h`: Zero-saved-VRAM fused autograd orchestrators
//                                          replaying `QKNorm + RoPE` on the fly
//      - `host/ray_attn_gguf_host.h`     : 35-format GGUF unpack, clip-free `row_amax`,
//                                          & 1-pass `FP8 E4M3` / `MXFP8` host wrappers
//
//   2. `csrc/*.cpp` (6 Parallel `TORCH_LIBRARY` Host Translation Units)
//      - `ray_attn_ext.cpp`              : Singleton workspace storage, `TORCH_LIBRARY` root,
//                                          & minimal PEP-384 `PyInit_*` module stub
//      - `ray_attn_bind_topo_stream.cpp` : Topology, RoPE, & slab-streaming dispatcher ops
//      - `ray_attn_bind_fwd.cpp`         : Forward NHD, LTX, MMDiT, & Single-Stream ops
//      - `ray_attn_bind_bwd_core.cpp`    : Low-level backward primitive ops
//      - `ray_attn_bind_bwd_fused.cpp`   : End-to-end fused backward autograd ops
//      - `ray_attn_bind_gguf.cpp`        : GGUF unpack, `row_amax`, & `FP8` / `MXFP8` ops
//
//   3. `csrc/ray_attn_kernels.h`
//      - Pure C/C++ `extern "C"` ABI contract bridging `csrc/host/*.h` (MSVC/GCC)
//        to the 24 CUDA translation units (`nvcc`).
//
//   4. `csrc/*.cu` (24 Parallel `nvcc` / `ptxas` Translation Units)
//      - `ray_attn_rope_norm.cu`         : RoPE packers + full-row / per-head RMSNorm + stats
//      - `ray_attn_bricks_router.cu`     : Brick LUTs, WHT/FP8/NVFP4 quantization, multipoles,
//                                          Tensor-Core coarse router, & streaming kernels
//      - `ray_attn_fwd_mma_d{64,96,128,256}.cu`   : Forward Brick-MMA (`INT8 WHT` + `FP8 QK`)
//      - `ray_attn_fwd_nvfp4_d{64,96,128,256}.cu` : Blackwell `SM120a` `WHT-NVFP4` (`OMMA.SF.16864`)
//      - `ray_attn_fwd_sm100_d{64,96,128,256}.cu` : Data-Center Blackwell `SM100a` `tcgen05` + `TMEM`
//      - `ray_attn_fwd_sm80_d{64,96,128,256}.cu`  : Ampere `SM80` `WHT-INT8 QK + BF16/FP16 PV`
//      - `ray_attn_bwd_prep.cu`          : Backward prepass, CSR transpose, & norm+RoPE bwd
//      - `ray_attn_bwd_bf16_{dq,dkv}.cu` : Exact `BF16 -> FP32` backward (`D = 64, 128`)
//      - `ray_attn_bwd_fp8_{dq,dkv}.cu`  : Fast `FP8 E4M3 -> FP32` backward (`D = 64, 128`)
//      - `ray_attn_gguf.cu`              : 35-format zero-spill GGUF unpack & `FP8` / `MXFP8`
//
//   5. `csrc/cuda/*.cuh` & `*.h` (Device Kernel & PTX Microarchitecture Headers)
//      - Single-responsibility device headers (`common`, `transforms`, `rope`, `bricks`,
//        `router`, `windowed`, `mma_fwd`, `fwd_mma_launch`, `nvfp4_fwd`, `fwd_nvfp4_launch`,
//        `bwd_prep`, `bwd_dq`, `bwd_dkv`, `bwd_fp8_gather`, `bwd_fp8_dq`, `bwd_fp8_dkv`,
//        and `ray_attn_cu_internal.h`).
// ============================================================================

#ifdef TORCH_EXTENSION_NAME
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030A0000
#endif
#include <Python.h>
#endif

#include "host/ray_attn_workspace.h"
#include "host/ray_attn_gguf_host.h"
#include "host/ray_attn_convrot_host.h"
#include "host/ray_attn_fp8_linear_host.h"

#ifndef RAY_ATTN_TORCH_NS
#define RAY_ATTN_TORCH_NS _ray_attn_c
#endif

namespace ray_attn {
namespace host {

RayAttnWorkspace& eager_ws() {
    static RayAttnWorkspace ws;
    return ws;
}

RayAttnWorkspace*& tls_active_ws_ptr() {
    static thread_local RayAttnWorkspace* ptr = nullptr;
    return ptr;
}

int64_t& arch_dispatch_override_ref() {
    static int64_t s_override_cc = 0;
    return s_override_cc;
}

} // namespace host
} // namespace ray_attn

TORCH_LIBRARY(RAY_ATTN_TORCH_NS, m) {
    using namespace ray_attn::host;

    register_topo_stream_ops(m);
    register_fwd_ops(m);
    register_bwd_core_ops(m);
    register_bwd_fused_ops(m);
    register_gguf_ops(m);
    register_convrot_ops(m);
    register_fp8_linear_ops(m);

    m.def("get_last_lse() -> Tensor", &get_last_ray_attn_lse);
    m.def("release_workspace() -> ()", &release_ray_attn_workspace);
    m.def("get_dense_mma_occupancy(int head_dim=128) -> int", &get_dense_mma_occupancy_i64);
    m.def("get_sparse_mma_occupancy(int head_dim=128) -> int", &get_sparse_mma_occupancy_i64);
    m.def("get_dense_nvfp4_occupancy(int head_dim=128) -> int", &get_dense_nvfp4_occupancy_i64);
    m.def("get_sparse_nvfp4_occupancy(int head_dim=128) -> int", &get_sparse_nvfp4_occupancy_i64);
    m.def("get_dense_sm80_occupancy(int head_dim=128) -> int", &get_dense_sm80_occupancy_i64);
    m.def("get_sparse_sm80_occupancy(int head_dim=128) -> int", &get_sparse_sm80_occupancy_i64);
    m.def("get_dense_sm100_occupancy(int head_dim=128) -> int", &get_dense_sm100_occupancy_i64);
    m.def("get_sparse_sm100_occupancy(int head_dim=128) -> int", &get_sparse_sm100_occupancy_i64);
    m.def("resolve_quant_mode(int dev_index=0, bool qk_fp8=False, bool pv_fp4=False, bool nvfp4=False) -> int", &resolve_quant_mode_i64);
    m.def("set_arch_dispatch_override(int cc=0) -> ()", &set_arch_dispatch_override);
    m.def("get_arch_dispatch_override() -> int", &get_arch_dispatch_override);
    m.def("set_router_policy(int router_mode=0, int imp_mode=1) -> ()", &set_router_policy_i64);
    m.def("get_router_mode() -> int", &get_router_mode_i64);
    m.def("get_imp_mode() -> int", &get_imp_mode_i64);
}

#ifdef TORCH_EXTENSION_NAME
#define RAY_ATTN_CAT_INNER(a, b) a##b
#define RAY_ATTN_CAT(a, b) RAY_ATTN_CAT_INNER(a, b)
#define RAY_ATTN_STR_INNER(x) #x
#define RAY_ATTN_STR(x) RAY_ATTN_STR_INNER(x)

extern "C" PyMODINIT_FUNC RAY_ATTN_CAT(PyInit_, TORCH_EXTENSION_NAME)(void) {
    static struct PyModuleDef module_def = {
        PyModuleDef_HEAD_INIT,
        RAY_ATTN_STR(TORCH_EXTENSION_NAME),
        "Ray Attention Stable-ABI (cp310-abi3) C++/CUDA Dispatcher Library",
        -1,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };
    return PyModule_Create(&module_def);
}
#endif
