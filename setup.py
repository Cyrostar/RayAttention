import os
import re
import sys
from setuptools import find_packages, setup

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

BASE_VERSION = "1.0.0"


def _resolve_version_and_extensions():
    if os.environ.get("RAY_ATTN_SKIP_CUDA_BUILD", "0") == "1":
        return BASE_VERSION, [], {}, {}

    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    from ray_attn._ops import configure_build_toolchain

    cuda_dir = configure_build_toolchain(REPO_ROOT, os.path.join(REPO_ROOT, "build"))

    if sys.platform == "win32":
        cxx_flags = ["/O2", "/Zc:preprocessor", "-DRAY_ATTN_TORCH_NS=_ray_attn_c"]
        nvcc_flags = ["-O3", "--use_fast_math", "--threads", "2", "-Xcompiler", "/Zc:preprocessor"]
    else:
        cxx_flags = ["-O3", "-std=c++20", "-fvisibility=hidden", "-DRAY_ATTN_TORCH_NS=_ray_attn_c"]
        nvcc_flags = ["-O3", "--use_fast_math", "--threads", "2", "-std=c++20", "-Xcompiler", "-fvisibility=hidden"]

    if not os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.is_available():
        maj, minr = torch.cuda.get_device_capability()
        if maj == 12:
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{minr}a"
            nvcc_flags = nvcc_flags + ["-DRAY_ATTN_SM120A_MXFP8=1"]
        elif maj == 10:
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{minr}a"
        elif (maj, minr) >= (8, 0):
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{minr}"
    elif "12.0a" in os.environ.get("TORCH_CUDA_ARCH_LIST", "") or "12.1a" in os.environ.get("TORCH_CUDA_ARCH_LIST", ""):
        nvcc_flags = nvcc_flags + ["-DRAY_ATTN_SM120A_MXFP8=1"]

    csrc_dir = os.path.join(REPO_ROOT, "csrc")
    cpp_rel_sources = [
        os.path.join("csrc", fn)
        for fn in sorted(os.listdir(csrc_dir))
        if fn.endswith(".cpp") and os.path.isfile(os.path.join(csrc_dir, fn))
    ]
    cu_rel_sources = []
    seen_cu_stems = {}
    for rel_sub in ("csrc", os.path.join("csrc", "cuda")):
        abs_sub = os.path.join(REPO_ROOT, rel_sub)
        if not os.path.isdir(abs_sub):
            continue
        for fn in sorted(os.listdir(abs_sub)):
            abs_fn = os.path.join(abs_sub, fn)
            if fn.endswith(".cu") and os.path.isfile(abs_fn):
                stem = os.path.splitext(fn)[0]
                if stem in seen_cu_stems:
                    raise RuntimeError(
                        f"Duplicate CUDA TU basename '{fn}' across '{seen_cu_stems[stem]}' and '{rel_sub}'"
                    )
                seen_cu_stems[stem] = rel_sub
                cu_rel_sources.append(os.path.join(rel_sub, fn))
    include_dirs = [csrc_dir]
    if cuda_dir:
        cccl_inc = os.path.join(cuda_dir, "include", "cccl")
        if os.path.isdir(cccl_inc):
            include_dirs.append(cccl_inc)

    ext = CUDAExtension(
        name="ray_attn._C",
        sources=cpp_rel_sources + cu_rel_sources,
        include_dirs=include_dirs,
        py_limited_api=True,
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
    )

    version = BASE_VERSION
    if os.environ.get("RAY_ATTN_NO_LOCAL_VERSION", "0") != "1":
        cu_ver = (torch.version.cuda or "").replace(".", "")
        torch_raw = (torch.__version__ or "").split("+")[0]
        m_tv = re.match(r"^\d+\.\d+", torch_raw)
        torch_ver = m_tv.group(0) if m_tv else torch_raw
        if cu_ver and torch_ver:
            version = f"{BASE_VERSION}+cu{cu_ver}torch{torch_ver}"

    options = {"bdist_wheel": {"py_limited_api": "cp310"}}
    return version, [ext], {"build_ext": BuildExtension}, options


pkg_version, ext_modules, cmdclass, setup_options = _resolve_version_and_extensions()

with open(os.path.join(REPO_ROOT, "README.md"), "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ray-attn",
    version=pkg_version,
    description="Spatiotemporal Block-Multipole Tensor-Core Attention for 2D Image & 3D Video DiTs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(include=["ray_attn", "ray_attn.*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    options=setup_options,
    zip_safe=False,
)
