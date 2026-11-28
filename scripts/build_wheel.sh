#!/usr/bin/env bash
# ============================================================================
# Reproducible Linux / WSL Stable-ABI (`cp310-abi3`) CUDA Wheel Builder
#   Produces: `ray_attn-<ver>+cu<CUDA>torch<TORCH>-cp310-abi3-linux_x86_64.whl`
#   Usage:
#     ./scripts/build_wheel.sh [--output-dir dist] [--python python3] [--arch-list "8.0;8.9;9.0;10.0a;12.0a"] [--no-local-version]
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUTPUT_DIR="${REPO_ROOT}/dist"
PYTHON_EXE="${PYTHON_EXE:-python3}"
ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-}"
NO_LOCAL_VERSION=0
WRITE_METADATA=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output-dir|-w)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --python|-p)
            PYTHON_EXE="$2"
            shift 2
            ;;
        --arch-list|-a)
            ARCH_LIST="$2"
            shift 2
            ;;
        --no-local-version)
            NO_LOCAL_VERSION=1
            shift
            ;;
        --no-metadata)
            WRITE_METADATA=0
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
if [[ -n "${ARCH_LIST}" ]]; then
    export TORCH_CUDA_ARCH_LIST="${ARCH_LIST}"
fi
if [[ "${NO_LOCAL_VERSION}" -eq 1 ]]; then
    export RAY_ATTN_NO_LOCAL_VERSION=1
fi

echo "[ray_attn] Building cp310-abi3 wheel from ${REPO_ROOT} -> ${OUTPUT_DIR}"
echo "[ray_attn] Python: ${PYTHON_EXE} | TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-auto}"

"${PYTHON_EXE}" -m pip wheel "${REPO_ROOT}" --no-build-isolation --no-deps -w "${OUTPUT_DIR}"

rm -rf "${REPO_ROOT}/build" "${REPO_ROOT}/ray_attn.egg-info"

if [[ "${WRITE_METADATA}" -eq 1 ]]; then
    (
        cd "${OUTPUT_DIR}"
        sha256sum ray_attn-*.whl > SHA256SUMS.txt
    )
    PY_INFO="$("${PYTHON_EXE}" -c "import platform, torch; print(f'Python={platform.python_version()} (ABI=cp310-abi3) | Torch={torch.__version__} | CUDA={torch.version.cuda}')")"
    GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
    WHEEL_NAMES="$(cd "${OUTPUT_DIR}" && ls ray_attn-*.whl | tr '\n' ' ')"
    cat > "${OUTPUT_DIR}/BUILD_INFO.txt" <<EOF
Package             : ray-attn
Artifacts           : ${WHEEL_NAMES}
Git Commit          : ${GIT_SHA}
Toolchain           : ${PY_INFO}
TORCH_CUDA_ARCH_LIST: ${TORCH_CUDA_ARCH_LIST:-auto-detected native SM}
Built At (UTC)      : $(date -u +"%Y-%m-%dT%H:%M:%SZ")
EOF
    echo "[ray_attn] Wrote ${OUTPUT_DIR}/SHA256SUMS.txt and ${OUTPUT_DIR}/BUILD_INFO.txt"
fi

echo "[ray_attn] Wheel build completed successfully."
