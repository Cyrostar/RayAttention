#!/usr/bin/env python3
"""
Portable Windows CUDA Toolkit Installer from Official NVIDIA Redistributable Archives.

Downloads and extracts the exact compiler, header, and import-library `.zip` packages from
`https://developer.download.nvidia.com/compute/cuda/redist/redistrib_<version>.json` directly
into a user-writable directory (such as `RUNNER_TEMP/cuda`), verifying SHA-256 checksums and
exporting `CUDA_PATH`, `CUDA_HOME`, and `PATH` to GitHub Actions (`GITHUB_ENV` / `GITHUB_PATH`).

Why this exists:
  - Avoids Windows GUI/NSIS CUDA `.exe` silent-installer failures (`0xE0DF0019` / `3772776473`)
    when subpackage identifiers change across CUDA 12.8, 13.0, and 13.2+.
  - Extracts directly onto `RUNNER_TEMP` (`D:` on GitHub Actions Windows runners) with zero
    writes to `Program Files` and zero system-drive disk exhaustion.
  - Uses strictly Python 3.10+ standard library modules (`0` third-party dependencies).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

REDIST_BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist"

# Complete compiler + header + stub-library component set across CUDA 12.x and CUDA 13.x+.
# Components absent from a given release (e.g. `cuda_crt`/`libnvvm` in 12.8, `cuda_tileiras` in 13.0)
# are skipped automatically after consulting `redistrib_<version>.json`.
CUDA_REDIST_COMPONENTS: Tuple[str, ...] = (
    "cuda_nvcc",
    "cuda_crt",
    "cuda_cccl",
    "cuda_cudart",
    "cuda_ctadvisor",
    "cuda_cuobjdump",
    "cuda_cuxxfilt",
    "cuda_nvdisasm",
    "cuda_nvml_dev",
    "cuda_nvprune",
    "cuda_nvrtc",
    "cuda_nvtx",
    "cuda_profiler_api",
    "cuda_tileiras",
    "libnvvm",
    "libnvptxcompiler",
    "libnvfatbin",
    "libnvjitlink",
    "libcublas",
    "libcurand",
    "libcusparse",
    "libcusolver",
    "libcufft",
)

REQUIRED_TOOLKIT_FILES: Tuple[Tuple[str, ...], ...] = (
    ("bin", "nvcc.exe"),
    ("include", "cuda.h"),
    ("include", "cuda_runtime.h"),
    ("include", "cublas_v2.h"),
    ("lib", "x64", "cudart.lib"),
    ("lib", "x64", "cublas.lib"),
)


def fetch_redist_manifest(version: str) -> Dict[str, object]:
    url = f"{REDIST_BASE_URL}/redistrib_{version}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "ray-attn-ci-cuda-installer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def resolve_component_archives(
    manifest: Dict[str, object],
    arch_key: str = "windows-x86_64",
    components: Sequence[str] = CUDA_REDIST_COMPONENTS,
) -> List[Tuple[str, str, str, int]]:
    resolved: List[Tuple[str, str, str, int]] = []
    for comp in components:
        entry = manifest.get(comp)
        if not isinstance(entry, dict):
            continue
        plat = entry.get(arch_key)
        if not isinstance(plat, dict):
            continue
        rel_path = str(plat.get("relative_path", "")).strip()
        sha256 = str(plat.get("sha256", "")).strip().lower()
        size = int(plat.get("size", 0) or 0)
        if rel_path:
            resolved.append((comp, f"{REDIST_BASE_URL}/{rel_path}", sha256, size))
    return resolved


def _download_and_verify(item: Tuple[str, str, str, int], dl_dir: str) -> Tuple[str, str]:
    comp, url, expected_sha256, _size = item
    out_path = os.path.join(dl_dir, f"{comp}.zip")
    req = urllib.request.Request(url, headers={"User-Agent": "ray-attn-ci-cuda-installer/1.0"})
    hasher = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=300) as resp, open(out_path, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            hasher.update(chunk)
    actual_sha256 = hasher.hexdigest().lower()
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for {comp} ({url}): expected {expected_sha256}, got {actual_sha256}"
        )
    return comp, out_path


def _extract_strip_first_component(zip_path: str, dest_dir: str) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            parts = norm.split("/", 1)
            if len(parts) < 2 or not parts[1]:
                continue
            rel_target = parts[1].lstrip("/")
            if not rel_target:
                continue
            target_path = os.path.normpath(os.path.join(dest_dir, rel_target))
            if not target_path.startswith(os.path.normpath(dest_dir) + os.sep) and target_path != os.path.normpath(dest_dir):
                raise RuntimeError(f"Unsafe zip member path in {zip_path}: {info.filename!r}")
            if info.is_dir() or norm.endswith("/"):
                os.makedirs(target_path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                with zf.open(info, "r") as src_f, open(target_path, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)


def setup_msvc_x64_env(gh_env: str, gh_path: str) -> List[str]:
    """Activates Visual Studio x64 C++ build tools via `vswhere.exe` + `vcvars64.bat` without Node.js actions."""
    pf86 = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles") or ""
    vswhere = os.path.join(pf86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not os.path.isfile(vswhere):
        raise RuntimeError(f"vswhere.exe not found at {vswhere}")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    pr_vs = subprocess.run(
        [
            vswhere,
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    vs_path = pr_vs.stdout.strip()
    if pr_vs.returncode != 0 or not vs_path:
        raise RuntimeError(f"vswhere.exe failed to locate MSVC x64 tools (rc={pr_vs.returncode}): {pr_vs.stderr}")

    vcvars = os.path.join(vs_path, "VC", "Auxiliary", "Build", "vcvars64.bat")
    if not os.path.isfile(vcvars):
        raise RuntimeError(f"vcvars64.bat not found at {vcvars}")

    tmp_bat = os.path.join(tempfile.gettempdir(), f"ray_setup_msvc_{os.getpid()}.bat")
    try:
        with open(tmp_bat, "w", encoding="utf-8") as bf:
            bf.write("@echo off\n")
            bf.write(f'call "{vcvars}" >nul\n')
            bf.write("if errorlevel 1 exit /b %errorlevel%\n")
            bf.write(
                f'"{sys.executable}" -c '
                "\"import json, os; print('__MSVC_ENV_JSON__' + json.dumps(dict(os.environ)))\"\n"
            )
        pr_vc = subprocess.run(
            ["cmd.exe", "/d", "/c", tmp_bat],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    finally:
        if os.path.isfile(tmp_bat):
            os.remove(tmp_bat)
    if pr_vc.returncode != 0:
        raise RuntimeError(f"vcvars64.bat failed (rc={pr_vc.returncode}): {pr_vc.stdout}\n{pr_vc.stderr}")

    marker = "__MSVC_ENV_JSON__"
    json_line = ""
    for ln in pr_vc.stdout.splitlines():
        if marker in ln:
            json_line = ln.split(marker, 1)[1].strip()
            break
    if not json_line:
        raise RuntimeError("Failed to capture environment JSON after vcvars64.bat")

    after_env: Dict[str, str] = json.loads(json_line)
    before_upper = {k.upper(): v for k, v in os.environ.items()}
    before_path_lower = {p.strip().lower() for p in os.environ.get("PATH", "").split(os.pathsep) if p.strip()}

    after_path_Key = next((k for k in after_env if k.upper() == "PATH"), "PATH")
    msvc_path_dirs: List[str] = []
    seen_lower = set()
    for p in after_env.get(after_path_Key, "").split(os.pathsep):
        ps = p.strip()
        pl = ps.lower()
        if ps and pl not in before_path_lower and pl not in seen_lower:
            seen_lower.add(pl)
            msvc_path_dirs.append(ps)

    cl_exe = shutil.which("cl.exe", path=os.pathsep.join(msvc_path_dirs + [os.environ.get("PATH", "")]))
    if not cl_exe:
        raise RuntimeError("MSVC cl.exe not found on PATH after activating vcvars64.bat")

    if gh_env:
        with open(gh_env, "a", encoding="utf-8") as fh:
            for k, v in sorted(after_env.items()):
                ku = k.upper()
                if ku in ("PATH", "PWD", "OLDPWD") or "\n" in v or "\r" in v:
                    continue
                if before_upper.get(ku) != v:
                    fh.write(f"{k}={v}\n")
            fh.write("DISTUTILS_USE_SDK=1\n")
            fh.write("MSSdk=1\n")

    if gh_path and msvc_path_dirs:
        # GitHub Actions prepends each line added to GITHUB_PATH; write in reverse to preserve order.
        with open(gh_path, "a", encoding="utf-8") as fh:
            for p in reversed(msvc_path_dirs):
                fh.write(f"{p}\n")

    print(f"[install_cuda_windows] Configured MSVC x64 toolchain: cl.exe={cl_exe}", flush=True)
    return msvc_path_dirs


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_base = os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
    parser = argparse.ArgumentParser(
        description="Install portable NVIDIA CUDA Toolkit on Windows from official redistrib JSON archives."
    )
    parser.add_argument("--version", required=True, help="CUDA Toolkit SemVer (e.g. 12.8.1, 13.0.2, 13.2.2).")
    parser.add_argument(
        "--dest",
        default="",
        help="Destination directory for extracted CUDA Toolkit (defaults to <RUNNER_TEMP>/cuda-<version>).",
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel download worker threads (default: 6).")
    parser.add_argument(
        "--setup-msvc",
        action="store_true",
        help="Also activate Visual Studio x64 C++ build tools via vswhere.exe + vcvars64.bat and export to GITHUB_ENV.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Resolve manifest and print archive plan without downloading.")
    args = parser.parse_args(argv)

    gh_env = os.environ.get("GITHUB_ENV", "").strip()
    gh_path = os.environ.get("GITHUB_PATH", "").strip()
    msvc_bins: List[str] = []
    if args.setup_msvc and not args.dry_run:
        msvc_bins = setup_msvc_x64_env(gh_env, gh_path)

    dest_dir = os.path.abspath(args.dest or os.path.join(default_base, f"cuda-{args.version}"))
    manifest = fetch_redist_manifest(args.version)
    archives = resolve_component_archives(manifest)
    if not archives:
        raise RuntimeError(f"No windows-x86_64 components resolved for CUDA {args.version}")

    total_mb = sum(sz for _c, _u, _h, sz in archives) / (1024.0 * 1024.0)
    print(
        f"[install_cuda_windows] CUDA {args.version} -> {len(archives)} archives ({total_mb:.1f} MB compressed) -> {dest_dir}",
        flush=True,
    )
    if args.dry_run:
        for comp, url, sha, sz in archives:
            print(f"  - {comp:20s} | {sz / (1024.0 * 1024.0):6.1f} MB | sha256={sha[:12]}... | {url}")
        return 0

    os.makedirs(dest_dir, exist_ok=True)
    dl_dir = tempfile.mkdtemp(prefix=f"cuda_dl_{args.version}_", dir=os.path.dirname(dest_dir))
    try:
        downloaded: List[Tuple[str, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_download_and_verify, item, dl_dir) for item in archives]
            for fut in concurrent.futures.as_completed(futs):
                comp, zpath = fut.result()
                downloaded.append((comp, zpath))
                print(f"  [downloaded] {comp}", flush=True)

        for comp, zpath in sorted(downloaded):
            _extract_strip_first_component(zpath, dest_dir)
            os.remove(zpath)
            print(f"  [extracted]  {comp}", flush=True)
    finally:
        shutil.rmtree(dl_dir, ignore_errors=True)

    missing = [
        "/".join(rel_parts)
        for rel_parts in REQUIRED_TOOLKIT_FILES
        if not os.path.isfile(os.path.join(dest_dir, *rel_parts))
    ]
    if missing:
        raise RuntimeError(f"Incomplete CUDA {args.version} extraction in {dest_dir}; missing: {missing}")

    bin_dirs = [
        p
        for p in (
            os.path.join(dest_dir, "bin"),
            os.path.join(dest_dir, "bin", "x64"),
            os.path.join(dest_dir, "nvvm", "bin"),
            os.path.join(dest_dir, "nvvm", "bin", "x64"),
        )
        if os.path.isdir(p)
    ]

    if gh_env:
        with open(gh_env, "a", encoding="utf-8") as fh:
            fh.write(f"CUDA_PATH={dest_dir}\n")
            fh.write(f"CUDA_HOME={dest_dir}\n")

    if gh_path:
        with open(gh_path, "a", encoding="utf-8") as fh:
            for bd in reversed(bin_dirs):
                fh.write(f"{bd}\n")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["CUDA_PATH"] = dest_dir
    env["CUDA_HOME"] = dest_dir
    env["PATH"] = os.pathsep.join(bin_dirs + msvc_bins + [env.get("PATH", "")])

    nvcc_exe = os.path.join(dest_dir, "bin", "nvcc.exe")
    pr = subprocess.run(
        [nvcc_exe, "--version"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    print(pr.stdout, flush=True)
    if pr.returncode != 0:
        print(pr.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"nvcc --version failed with exit code {pr.returncode}")

    print(f"[install_cuda_windows] Ready: CUDA_HOME={dest_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
