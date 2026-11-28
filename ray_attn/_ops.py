"""
Low-level Stable-ABI (`cp310-abi3`) `TORCH_LIBRARY` loader and cross-platform JIT builder for `ray_attn`.

Resolution order:
  1. Installed `cp310-abi3` wheel binary (`ray_attn._C` -> `torch.ops._ray_attn_c`) if present and up-to-date.
  2. Cached local `abi3` binary inside `ray_attn/_bin/` matching OS + GPU SM capability (`_ray_attn_ops_abi3_<sm>`).
  3. Automatic JIT compilation from `csrc/` (`is_python_module=False`, `Py_LIMITED_API=0x030A0000`) using
     auto-discovered `CUDA_HOME` / `CUDA_PATH` / `nvcc` and standard system C++20 compiler toolchains.
"""

import importlib
import importlib.util
import os
import re
import shutil
import sys
from typing import List, Optional

import torch

EXT_MODULE_NAME = "_ray_attn_ops"
TORCH_OPS_NS = "_ray_attn_c"
_OPS_MOD = None


class _OpsNamespaceHandle:
    """Module-like handle around `torch.ops.<namespace>` preserving `__file__` binary metadata."""

    def __init__(self, ns_name: str, lib_path: Optional[str]) -> None:
        self._ns = getattr(torch.ops, ns_name)
        self.__name__ = ns_name
        self.__file__ = lib_path

    def __getattr__(self, name: str):
        return getattr(self._ns, name)


def _resolve_cuda_home() -> Optional[str]:
    """Auto-discovers the CUDA Toolkit root via `CUDA_HOME`, `CUDA_PATH`, `nvcc` on `PATH`, or OS defaults."""
    nvcc_name = "nvcc.exe" if sys.platform == "win32" else "nvcc"
    for env_k in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_k, "").strip().rstrip("\\/")
        if val and os.path.isfile(os.path.join(val, "bin", nvcc_name)):
            return os.path.abspath(val)

    nvcc_on_path = shutil.which("nvcc")
    if nvcc_on_path:
        cand = os.path.dirname(os.path.dirname(os.path.abspath(nvcc_on_path)))
        if os.path.isfile(os.path.join(cand, "bin", nvcc_name)):
            return cand

    if sys.platform == "win32":
        prog_files = os.environ.get("ProgramFiles", "")
        if prog_files:
            tk_root = os.path.join(prog_files, "NVIDIA GPU Computing Toolkit", "CUDA")
            if os.path.isdir(tk_root):
                vers = sorted(
                    (
                        os.path.join(tk_root, d)
                        for d in os.listdir(tk_root)
                        if os.path.isfile(os.path.join(tk_root, d, "bin", "nvcc.exe"))
                    ),
                    reverse=True,
                )
                if vers:
                    return vers[0]
    elif os.path.isfile("/usr/local/cuda/bin/nvcc"):
        return "/usr/local/cuda"
    return None


def _python_script_dirs() -> List[str]:
    script_sub = "Scripts" if sys.platform == "win32" else "bin"
    dirs: List[str] = [
        os.path.dirname(os.path.abspath(sys.executable)),
        os.path.join(os.path.abspath(sys.prefix), script_sub),
    ]
    for sp in list(sys.path):
        if sp and os.path.basename(sp.rstrip("\\/")).lower() == "site-packages":
            env_root = os.path.dirname(os.path.dirname(os.path.abspath(sp)))
            dirs.append(os.path.join(env_root, script_sub))
    return dirs


def configure_build_toolchain(repo_root: str, build_dir: str) -> Optional[str]:
    """Configures `CUDA_HOME` / `CUDA_PATH` and Python `Scripts`/`bin` (`ninja`) on `PATH`."""
    del repo_root
    os.makedirs(build_dir, exist_ok=True)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", build_dir)
    if sys.platform == "win32" and ("VSCMD_ARG_TGT_ARCH" in os.environ or "VCINSTALLDIR" in os.environ):
        os.environ.setdefault("DISTUTILS_USE_SDK", "1")
        os.environ.setdefault("MSSdk", "1")

    cuda_dir = _resolve_cuda_home()
    extra_bins: List[str] = _python_script_dirs()
    if cuda_dir:
        os.environ["CUDA_HOME"] = cuda_dir
        os.environ["CUDA_PATH"] = cuda_dir
        extra_bins = [
            os.path.join(cuda_dir, "bin"),
            os.path.join(cuda_dir, "bin", "x64"),
            os.path.join(cuda_dir, "nvvm", "bin"),
            os.path.join(cuda_dir, "nvvm", "bin", "x64"),
        ] + extra_bins
        if "torch.utils.cpp_extension" in sys.modules:
            sys.modules["torch.utils.cpp_extension"].CUDA_HOME = cuda_dir

    cur_path = os.environ.get("PATH", "")
    for p in reversed(extra_bins):
        if os.path.isdir(p) and p.lower() not in cur_path.lower():
            cur_path = p + os.pathsep + cur_path
    os.environ["PATH"] = cur_path
    return cuda_dir


def _load_shared_lib(ns_name: str, lib_path: str) -> _OpsNamespaceHandle:
    torch.ops.load_library(lib_path)
    return _OpsNamespaceHandle(ns_name, lib_path)


def _find_newest_built_lib(build_dir: str, prefix: str, ext_suffix: str) -> Optional[str]:
    if not os.path.isdir(build_dir):
        return None
    cands = [
        os.path.join(build_dir, fn)
        for fn in os.listdir(build_dir)
        if fn.endswith(ext_suffix) and (fn.startswith(prefix) or fn.startswith(f"lib{prefix}"))
    ]
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def _validate_ops_module(mod) -> bool:
    return (
        mod is not None
        and hasattr(mod, "ray_attn_nhd_forward")
        and hasattr(mod, "ray_attn_mmdit_joint_forward")
        and hasattr(mod, "ray_attn_single_stream_fused_forward")
        and hasattr(mod, "ray_attn_nhd_bwd")
        and hasattr(mod, "ray_attn_single_stream_fused_bwd")
        and hasattr(mod, "get_sparse_mma_occupancy")
        and hasattr(mod, "get_dense_nvfp4_occupancy")
        and hasattr(mod, "get_dense_sm80_occupancy")
        and hasattr(mod, "get_dense_sm100_occupancy")
        and hasattr(mod, "resolve_quant_mode")
        and hasattr(mod, "moss_situ_ffn_act")
        and hasattr(mod, "build_varlen_brick_lut")
        and hasattr(mod, "gguf_dequant")
        and hasattr(mod, "gguf_dequant_to_mxfp8")
        and hasattr(mod, "gguf_fp8_rescale_epilogue")
        and hasattr(mod, "convrot_quant_act_int8")
        and hasattr(mod, "convrot_quant_tensorwise_int8")
        and hasattr(mod, "convrot_int8_rescale_epilogue")
        and hasattr(mod, "convrot_stage_c_quant_int8")
        and hasattr(mod, "fp8_dequant_weight")
        and hasattr(mod, "fp8_quant_weight")
        and hasattr(mod, "fp8_quant_act_dynamic")
        and hasattr(mod, "fp8_quant_act_static")
        and hasattr(mod, "fp8_quant_act_block128")
        and hasattr(mod, "fp8_rescale_epilogue")
        and hasattr(mod, "fp8_small_m_gemv")
        and hasattr(mod, "fp8_block128_mma")
        and hasattr(mod, "fp8_stage_c_to_row")
        and hasattr(mod, "fp8_stage_c_to_static")
        and hasattr(mod, "fp8_stage_c_to_block128")
    )


def _check_gpu_arch_supported() -> None:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 0):
            raise RuntimeError(
                f"Ray Attention requires NVIDIA SM80+ (Ampere / Ada / Hopper / Blackwell), "
                f"but detected SM{major}{minor} ({torch.cuda.get_device_name()})."
            )


def _discover_cpp_sources(csrc_dir: str) -> List[str]:
    if not os.path.isdir(csrc_dir):
        return []
    return [
        os.path.join(csrc_dir, fn)
        for fn in sorted(os.listdir(csrc_dir))
        if fn.endswith(".cpp") and os.path.isfile(os.path.join(csrc_dir, fn))
    ]


def _discover_cu_sources(csrc_dir: str) -> List[str]:
    if not os.path.isdir(csrc_dir):
        return []
    found: List[str] = []
    seen_stems = {}
    for sub_dir in (csrc_dir, os.path.join(csrc_dir, "cuda")):
        if not os.path.isdir(sub_dir):
            continue
        for fn in sorted(os.listdir(sub_dir)):
            full = os.path.join(sub_dir, fn)
            if fn.endswith(".cu") and os.path.isfile(full):
                stem = os.path.splitext(fn)[0]
                if stem in seen_stems:
                    raise RuntimeError(
                        f"Duplicate CUDA TU basename '{fn}' across '{seen_stems[stem]}' and '{full}'"
                    )
                seen_stems[stem] = full
                found.append(full)
    return found


def _transitive_header_mtime(src_file: str, csrc_dir: str) -> float:
    re_inc = re.compile(r'^\s*#\s*include\s*"([^"]+)"')
    visited = set()
    stack = [os.path.abspath(src_file)]
    max_mtime = 0.0
    while stack:
        cur = stack.pop()
        if cur in visited or not os.path.isfile(cur):
            continue
        visited.add(cur)
        max_mtime = max(max_mtime, os.path.getmtime(cur))
        cur_dir = os.path.dirname(cur)
        try:
            with open(cur, "r", encoding="utf-8") as f:
                for line in f:
                    m = re_inc.match(line)
                    if m:
                        rel_inc = m.group(1)
                        for base in (cur_dir, csrc_dir):
                            cand = os.path.abspath(os.path.join(base, rel_inc))
                            if os.path.isfile(cand) and cand not in visited:
                                stack.append(cand)
                                break
        except OSError:
            pass
    return max_mtime


def get_ray_ops(verbose: bool = False):
    """Returns the compiled `_ray_attn_c` (`cp310-abi3`) dispatcher namespace handle (compiling on first use if needed)."""
    global _OPS_MOD
    if _OPS_MOD is not None:
        return _OPS_MOD

    _check_gpu_arch_supported()

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(pkg_dir, ".."))
    csrc_dir = os.path.join(repo_root, "csrc")

    watched_files: List[str] = []
    if os.path.isdir(csrc_dir):
        cpp_paths = _discover_cpp_sources(csrc_dir)
        cu_paths = _discover_cu_sources(csrc_dir)
        for root, _, files in os.walk(csrc_dir):
            for fn in files:
                if fn.endswith((".cpp", ".cu", ".cuh", ".h")):
                    watched_files.append(os.path.join(root, fn))
    else:
        cpp_paths = []
        cu_paths = []

    newest_src_mtime = max((os.path.getmtime(p) for p in watched_files if os.path.exists(p)), default=0.0)

    # 1. Try installed `cp310-abi3` wheel extension `ray_attn._C` (checking file mtime BEFORE loading shared library)
    try:
        spec = importlib.util.find_spec("ray_attn._C")
        wheel_file = getattr(spec, "origin", None) if spec is not None else None
        if wheel_file and os.path.isfile(wheel_file) and (
            not watched_files or os.path.getmtime(wheel_file) >= newest_src_mtime
        ):
            importlib.import_module("ray_attn._C")
            cand = _OpsNamespaceHandle(TORCH_OPS_NS, wheel_file)
            if _validate_ops_module(cand):
                _OPS_MOD = cand
                return _OPS_MOD
    except Exception:
        pass

    # 2. Try cached local `abi3` drop-in binary inside `ray_attn/_bin/`
    ext_suffix = ".pyd" if sys.platform == "win32" else ".so"
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    sm_tag = "cpu"
    if torch.cuda.is_available():
        maj, minr = torch.cuda.get_device_capability()
        sm_tag = f"sm{maj}{minr}"
    bin_dir = os.path.join(pkg_dir, "_bin")
    cached_bin = os.path.join(bin_dir, f"_ray_attn_ops_abi3_{sm_tag}{ext_suffix}")

    if os.path.isfile(cached_bin) and os.path.getmtime(cached_bin) >= newest_src_mtime:
        try:
            mod = _load_shared_lib(TORCH_OPS_NS, cached_bin)
            if _validate_ops_module(mod):
                _OPS_MOD = mod
                return _OPS_MOD
        except Exception:
            pass

    # 3. JIT-compile from `csrc/` (`is_python_module=False` + `Py_LIMITED_API=0x030A0000`)
    all_src_paths = cpp_paths + cu_paths
    if not (len(cpp_paths) > 0 and len(cu_paths) > 0):
        raise FileNotFoundError(
            f"Ray Attention C++/CUDA sources not found at '{csrc_dir}' and no prebuilt binary matched abi3/{sm_tag}."
        )

    for src_f in all_src_paths:
        hdr_mtime = _transitive_header_mtime(src_f, csrc_dir)
        if os.path.getmtime(src_f) < hdr_mtime:
            try:
                os.utime(src_f, (hdr_mtime, hdr_mtime))
            except OSError:
                pass

    build_dir = os.path.join(pkg_dir, "_build", f"{py_tag}_{sm_tag}")
    configure_build_toolchain(repo_root, build_dir)

    import torch.utils.cpp_extension as _cpp_ext
    _cpp_ext.CUDA_HOME = os.environ.get("CUDA_HOME", _cpp_ext.CUDA_HOME)
    from torch.utils.cpp_extension import load

    if sys.platform == "win32":
        extra_cflags = [
            "/O2",
            "/Zc:preprocessor",
            f"-DRAY_ATTN_TORCH_NS={TORCH_OPS_NS}",
            "-DPy_LIMITED_API=0x030A0000",
        ]
        extra_cuda_cflags = ["-O3", "--use_fast_math", "-Xcompiler", "/Zc:preprocessor"]
    else:
        extra_cflags = [
            "-O3",
            "-std=c++20",
            "-fvisibility=hidden",
            f"-DRAY_ATTN_TORCH_NS={TORCH_OPS_NS}",
            "-DPy_LIMITED_API=0x030A0000",
        ]
        extra_cuda_cflags = ["-O3", "--use_fast_math", "-std=c++20", "-Xcompiler", "-fvisibility=hidden"]

    prev_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    prev_temp = os.environ.get("TEMP")
    prev_tmp = os.environ.get("TMP")
    tmp_build_dir = os.path.join(build_dir, "_tmp")
    os.makedirs(tmp_build_dir, exist_ok=True)
    os.environ["TEMP"] = tmp_build_dir
    os.environ["TMP"] = tmp_build_dir

    if torch.cuda.is_available():
        maj, minr = torch.cuda.get_device_capability()
        if maj == 12:
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{minr}a"
            extra_cuda_cflags = extra_cuda_cflags + ["-DRAY_ATTN_SM120A_MXFP8=1"]
        elif maj == 10:
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{minr}a"
        elif not prev_arch_list:
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{minr}"

    load_ret = None
    try:
        load_ret = load(
            name=EXT_MODULE_NAME,
            sources=all_src_paths,
            extra_include_paths=[csrc_dir],
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            build_directory=build_dir,
            verbose=verbose,
            is_python_module=False,
        )
    finally:
        if prev_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch_list
        if prev_temp is not None:
            os.environ["TEMP"] = prev_temp
        if prev_tmp is not None:
            os.environ["TMP"] = prev_tmp

    built_file = (
        load_ret
        if isinstance(load_ret, str) and os.path.isfile(load_ret)
        else _find_newest_built_lib(build_dir, EXT_MODULE_NAME, ext_suffix)
    )
    final_lib_path = built_file
    try:
        os.makedirs(bin_dir, exist_ok=True)
        if built_file and os.path.isfile(built_file) and os.path.abspath(built_file) != os.path.abspath(cached_bin):
            shutil.copy2(built_file, cached_bin)
            t_now = max(newest_src_mtime + 1.0, os.path.getmtime(built_file))
            os.utime(cached_bin, (t_now, t_now))
            final_lib_path = cached_bin
    except OSError:
        pass

    _OPS_MOD = _OpsNamespaceHandle(TORCH_OPS_NS, final_lib_path)
    if not _validate_ops_module(_OPS_MOD):
        raise RuntimeError(f"Loaded {final_lib_path}, but expected ops were not registered in torch.ops.{TORCH_OPS_NS}")
    return _OPS_MOD


def release_loaded_workspace() -> None:
    """Frees C++ CUDA workspace buffers ONLY if the native extension is already loaded in this process."""
    if not torch.cuda.is_available():
        return
    if _OPS_MOD is not None:
        _OPS_MOD.release_workspace()
        return
    ns = getattr(torch.ops, TORCH_OPS_NS, None)
    if ns is not None and hasattr(ns, "release_workspace"):
        ns.release_workspace()


def is_available() -> bool:
    """Returns True if a compatible SM80+ CUDA GPU is available."""
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major, minor) >= (8, 0)
