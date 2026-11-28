#!/usr/bin/env python3
"""
Standalone Repository Hygiene & Python 3.10+ AST Import Purity Auditor (`scripts/audit_standalone.py`).

Pure Python `3.10+` `stdlib` utility (`0` external imports — runs prior to `pip install torch` in CI).
Verifies:
  1. Every `.py` module under `ray_attn/`, `tests/`, and `scripts/` imports EXCLUSIVELY from Python `3.10`
     `stdlib` + `torch` + `ray_attn` (forbidding Python 3.11+ `tomllib` and all 3rd-party / host packages).
  2. `pyproject.toml` declares `requires-python = ">=3.10"` and `dependencies = ["torch>=2.2.0"]`.
  3. Zero `<ATen/...>`, `<torch/...>`, or `<c10/...>` includes in `csrc/**/*.cu` and `csrc/**/*.cuh`.
  4. Canonical root Markdown policy (`README.md`).
  5. Zero prohibited binary or model-checkpoint artifacts tracked in Git (`git ls-files`, when available).
  6. Zero host-workspace identifiers, hardcoded machine drive paths, or parent-directory climbs escaping
     `REPO_ROOT` across all tracked source text files.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# Standard-library modules introduced AFTER Python 3.10 (must not be imported while `requires-python = ">=3.10"`)
POST_PY310_STDLIB_MODULES: Set[str] = {"tomllib"}

CANONICAL_MARKDOWN_FILES: Tuple[str, ...] = ("README.md",)

SKIP_WALK_DIRS: Set[str] = {
    ".git",
    "__pycache__",
    "_bin",
    "_build",
    "build",
    "dev",
    "dist",
    "models",
    "outputs",
    "ray_attn.egg-info",
}

TEXT_SCAN_EXTENSIONS: Tuple[str, ...] = (
    ".py",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".ps1",
    ".sh",
    ".bat",
    ".yml",
    ".yaml",
    ".toml",
    ".md",
)

# Character-class patterns prevent self-matching when scanning `scripts/audit_standalone.py` itself.
COUPLING_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("host_env", re.compile(r"\b[A]RTHA_[A-Z0-9_]*")),
    (
        "host_ident",
        re.compile(
            r"(?<![A-Za-z0-9_])[w]ui(?![A-Za-z0-9_])"
            r"|\b[S]TUDIO_(?:ROOT|WUI)\b"
            r"|\b[s]tudio_(?:root|models)\b"
            r"|\b[n]vcuda\b"
            r"|\b[v]cmsvc\b"
            r"|bin[/\\]github"
            r"|bat[/\\]paths"
        ),
    ),
    (
        "drive_path",
        re.compile(
            r"(?<![A-Za-z0-9_])[A-Za-z][:]\\[A-Za-z0-9_.\-]"
            r"|(?<![A-Za-z0-9_/:])[A-Za-z][:]/[A-Za-z0-9_.\-]"
        ),
    ),
    (
        "parent_climb",
        re.compile(
            r"(?:[.]\.[/\\]){3,}"
            r"|(?:\"[.]\.\"\s*,\s*){2,}\"[.]\.\""
            r"|REPO_(?:ROOT|DIR)\s*,\s*\"[.]\.\""
        ),
    ),
)


def parse_pyproject_project_fields(pyproject_path: str) -> Dict[str, object]:
    """Pure Python `3.10+` `stdlib` parser extracting `requires-python` and `dependencies` from `[project]`."""
    with open(pyproject_path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    in_project = False
    section_buf: List[str] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]") and not stripped.startswith("[["):
            sec_name = stripped[1:-1].strip()
            if sec_name == "project":
                in_project = True
                continue
            if in_project:
                break
        if in_project and not stripped.startswith("#"):
            section_buf.append(raw)

    proj_text = "".join(section_buf)
    req_py_m = re.search(r'requires-python\s*=\s*"([^"]+)"', proj_text)
    deps_m = re.search(r"dependencies\s*=\s*(\[[^\]]*\])", proj_text, flags=re.DOTALL)
    deps_val: List[str] = []
    if deps_m is not None:
        arr_txt = re.sub(r"#[^\n]*", "", deps_m.group(1))
        arr_txt = re.sub(r",\s*\]", "]", arr_txt)
        deps_val = list(json.loads(arr_txt))
    return {
        "requires-python": req_py_m.group(1) if req_py_m else None,
        "dependencies": deps_val,
    }


def audit_ast_imports(
    repo_root: str,
    rel_dirs: Sequence[str] = ("ray_attn", "tests", "scripts"),
    *,
    extra_allowed: Sequence[str] = (),
    forbid_post_py310: bool = True,
) -> Tuple[int, List[str]]:
    """Checks every `.py` file under `rel_dirs` for strict Python `3.10+` `stdlib + torch + ray_attn` purity."""
    base_stdlib = set(sys.stdlib_module_names)
    if forbid_post_py310:
        base_stdlib = base_stdlib - POST_PY310_STDLIB_MODULES
    allowed = base_stdlib | {"torch", "__future__", "ray_attn", *extra_allowed}

    checked_files = 0
    violations: List[str] = []
    for rel_d in rel_dirs:
        abs_d = os.path.join(repo_root, rel_d)
        if not os.path.isdir(abs_d):
            continue
        for root, dirs, files in os.walk(abs_d):
            dirs[:] = [d for d in dirs if d not in SKIP_WALK_DIRS and not d.endswith(".egg-info")]
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                fp = os.path.join(root, fn)
                rel_fp = os.path.relpath(fp, repo_root).replace("\\", "/")
                checked_files += 1
                with open(fp, "r", encoding="utf-8") as fh:
                    src = fh.read()
                tree = ast.parse(src, filename=fp)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            if top not in allowed:
                                violations.append(f"{rel_fp}:{node.lineno} forbidden import {alias.name!r}")
                    elif isinstance(node, ast.ImportFrom):
                        if node.level == 0 and node.module:
                            top = node.module.split(".")[0]
                            if top not in allowed:
                                violations.append(f"{rel_fp}:{node.lineno} forbidden from-import {node.module!r}")
                    elif isinstance(node, ast.Call):
                        if (
                            isinstance(node.func, ast.Name)
                            and node.func.id == "__import__"
                            and node.args
                            and isinstance(node.args[0], ast.Constant)
                            and isinstance(node.args[0].value, str)
                        ):
                            top = node.args[0].value.split(".")[0]
                            if top not in allowed:
                                violations.append(f"{rel_fp}:{node.lineno} forbidden __import__({node.args[0].value!r})")
    return checked_files, violations


def audit_cuda_header_isolation(repo_root: str) -> Tuple[int, List[str]]:
    """Verifies zero `<ATen/...>`, `<torch/...>`, or `<c10/...>` includes across `.cu` and `.cuh` files."""
    checked = 0
    violations: List[str] = []
    abs_csrc = os.path.join(repo_root, "csrc")
    if os.path.isdir(abs_csrc):
        for root, dirs, files in os.walk(abs_csrc):
            dirs[:] = [d for d in dirs if d not in SKIP_WALK_DIRS]
            for fn in sorted(files):
                if not fn.endswith((".cu", ".cuh")):
                    continue
                fp = os.path.join(root, fn)
                rel_fp = os.path.relpath(fp, repo_root).replace("\\", "/")
                checked += 1
                with open(fp, "r", encoding="utf-8") as fh:
                    for lno, ln in enumerate(fh, start=1):
                        s = ln.strip()
                        if s.startswith("#include") and ("ATen/" in s or "torch/" in s or "c10/" in s):
                            violations.append(f"{rel_fp}:{lno} forbidden PyTorch C++ include in CUDA TU: {s}")
    return checked, violations


def audit_markdown_policy(repo_root: str) -> Tuple[List[str], List[str]]:
    md_found: List[str] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in SKIP_WALK_DIRS and not d.endswith(".egg-info")]
        for fn in sorted(files):
            if fn.lower().endswith(".md"):
                md_found.append(os.path.relpath(os.path.join(root, fn), repo_root).replace("\\", "/"))
    md_sorted = sorted(md_found)
    violations: List[str] = []
    if tuple(md_sorted) != CANONICAL_MARKDOWN_FILES:
        violations.append(f"Expected strictly {list(CANONICAL_MARKDOWN_FILES)}, found {md_sorted}")
    return md_sorted, violations


def audit_workspace_coupling(repo_root: str) -> Tuple[int, List[str]]:
    scanned = 0
    violations: List[str] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in SKIP_WALK_DIRS and not d.endswith(".egg-info")]
        for fn in sorted(files):
            if not fn.lower().endswith(TEXT_SCAN_EXTENSIONS):
                continue
            fp = os.path.join(root, fn)
            rel_fp = os.path.relpath(fp, repo_root).replace("\\", "/")
            scanned += 1
            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                for lno, ln in enumerate(fh, start=1):
                    for tag, rx in COUPLING_PATTERNS:
                        m = rx.search(ln)
                        if m is not None:
                            violations.append(f"{rel_fp}:{lno} [{tag}] -> {m.group(0)!r}")
    return scanned, violations


def audit_git_tracked_binaries(repo_root: str) -> List[str]:
    if not os.path.exists(os.path.join(repo_root, ".git")):
        return []
    git_exe = os.environ.get("GIT_EXECUTABLE") or shutil.which("git")
    if not git_exe:
        return []
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    pr = subprocess.run(
        [
            git_exe,
            "-C",
            repo_root,
            "ls-files",
            "*.whl",
            "*.pyd",
            "*.so",
            "*.dll",
            "*.exe",
            "*.o",
            "*.obj",
            "*.safetensors",
            "*.pt",
            "*.ckpt",
            "*.gguf",
            "*.onnx",
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if pr.returncode != 0:
        return []
    return [ln.strip() for ln in pr.stdout.splitlines() if ln.strip()]


def run_standalone_audit(repo_root: Optional[str] = None) -> Dict[str, object]:
    root = os.path.abspath(repo_root or REPO_ROOT)
    ast_files, ast_violations = audit_ast_imports(root, ("ray_attn", "tests", "scripts"))

    pyproject_path = os.path.join(root, "pyproject.toml")
    pyproject_violations: List[str] = []
    requires_python: Optional[str] = None
    dependencies: List[str] = []
    if os.path.isfile(pyproject_path):
        fields = parse_pyproject_project_fields(pyproject_path)
        requires_python = fields["requires-python"]  # type: ignore[assignment]
        dependencies = list(fields["dependencies"])  # type: ignore[arg-type]
        if requires_python != ">=3.10":
            pyproject_violations.append(f"Expected requires-python == '>=3.10', got {requires_python!r}")
        if dependencies != ["torch>=2.2.0"]:
            pyproject_violations.append(f"Expected dependencies == ['torch>=2.2.0'], got {dependencies!r}")

    cu_files, cu_violations = audit_cuda_header_isolation(root)
    md_files, md_violations = audit_markdown_policy(root)
    scanned_files, coupling_violations = audit_workspace_coupling(root)
    tracked_binaries = audit_git_tracked_binaries(root)

    all_violations = (
        ast_violations
        + pyproject_violations
        + cu_violations
        + md_violations
        + coupling_violations
        + [f"tracked_binary: {b}" for b in tracked_binaries]
    )
    return {
        "ok": len(all_violations) == 0,
        "repo_root": root,
        "ast_checked_files": ast_files,
        "requires_python": requires_python,
        "dependencies": dependencies,
        "cuda_checked_files": cu_files,
        "markdown_files": md_files,
        "scanned_text_files": scanned_files,
        "tracked_binaries": tracked_binaries,
        "violations": all_violations,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit ray_attn standalone repository hygiene & AST import purity.")
    parser.add_argument("--repo-root", default=REPO_ROOT, help="Path to ray_attn repository root.")
    parser.add_argument("--json", action="store_true", help="Emit JSON audit report.")
    args = parser.parse_args(argv)

    report = run_standalone_audit(args.repo_root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"[audit_standalone] {status} | py_ast={report['ast_checked_files']} | "
            f"deps={report['dependencies']} (py{report['requires_python']}) | cu/cuh={report['cuda_checked_files']} | "
            f"md={len(report['markdown_files'])} | scanned={report['scanned_text_files']} | "
            f"violations={len(report['violations'])}"
        )
        for v in report["violations"]:  # type: ignore[union-attr]
            print(f"  - {v}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
