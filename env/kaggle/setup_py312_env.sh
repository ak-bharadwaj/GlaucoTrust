#!/usr/bin/env bash
# GlaucoTrust reproducible Kaggle environment setup (Python 3.12 via uv)
# Corrective v2:
# - Uses isolated Python 3.12 venv at /opt/glaucotrust-py312 (base 3.13 untouched).
# - Investigates OpenCV duplication via `uv pip tree` and package metadata.
# - Retains ONLY `opencv-python-headless` (no GUI `opencv-python` wheel).
# - Installs `grad-cam` with `--no-deps` after its real non-GUI runtime deps so
#   `opencv-python` is never installed into the venv.
# - Captures BOTH stdout and stderr for `uv pip check`.
# - Does NOT download datasets, pretrained weights, or train models.

set -euo pipefail

VENV_DIR="${GLAUCOTRUST_VENV_DIR:-/opt/glaucotrust-py312}"
PYTHON_SPEC="${GLAUCOTRUST_PYTHON_VERSION:-3.12}"
TORCH_VERSION="${GLAUCOTRUST_TORCH_VERSION:-2.11.0}"
TORCHVISION_VERSION="${GLAUCOTRUST_TORCHVISION_VERSION:-0.26.0}"
TORCH_INDEX_URL="${GLAUCOTRUST_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
KERNEL_NAME="${GLAUCOTRUST_KERNEL_NAME:-glaucotrust-py312}"
KERNEL_DISPLAY="${GLAUCOTRUST_KERNEL_DISPLAY:-Python 3.12 (GlaucoTrust uv)}"
OUT_DIR="${GLAUCOTRUST_OUT_DIR:-/kaggle/working}"
CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

mkdir -p "${OUT_DIR}" "${CACHE_DIR}"
export UV_CACHE_DIR="${CACHE_DIR}"

echo "=== [1/9] Host & base environment inspection ==="
echo "Date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Base python3: $(which python3) -> $(python3 --version)"
df -h / /opt /tmp /kaggle/working 2>/dev/null || df -h
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
else
    echo "ERROR: nvidia-smi not found. Enable a Tesla T4 GPU accelerator first." >&2
    exit 1
fi

echo "=== [2/9] Check uv availability ==="
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv not found on PATH." >&2
    exit 1
fi
echo "uv path: $(which uv)"
uv --version

echo "=== [3/9] Install Python ${PYTHON_SPEC} via uv (isolated) ==="
uv python install "${PYTHON_SPEC}"
PY312_BIN="$(uv python find "${PYTHON_SPEC}")"
echo "Managed Python: ${PY312_BIN} -> $(${PY312_BIN} --version)"

echo "=== [4/9] Create isolated venv at ${VENV_DIR} ==="
if [ -d "${VENV_DIR}" ]; then
    echo "Removing existing ${VENV_DIR} for clean reproducibility"
    rm -rf "${VENV_DIR}"
fi
uv venv --python "${PY312_BIN}" "${VENV_DIR}"
VENV_PY="${VENV_DIR}/bin/python"
echo "Venv Python: ${VENV_PY} -> $(${VENV_PY} --version)"

echo "=== [5/9] Install PyTorch ${TORCH_VERSION} + torchvision ${TORCHVISION_VERSION} (cu130) ==="
uv pip install --python "${VENV_PY}" \
    --index-url "${TORCH_INDEX_URL}" \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}"

CONSTRAINT_FILE="${OUT_DIR}/torch_constraints.txt"
"${VENV_PY}" -c "
import torch, torchvision
print(f'torch=={torch.__version__}')
print(f'torchvision=={torchvision.__version__}')
" > "${CONSTRAINT_FILE}"
echo "Pinned constraints:"
cat "${CONSTRAINT_FILE}"

echo "=== [6/9] Install remaining Master Plan §8 packages (headless OpenCV only) + grad-cam deps ==="
# Note: segmentation-models-pytorch pulls opencv-python-headless; grad-cam declares opencv-python.
# We install opencv-python-headless explicitly and install grad-cam with --no-deps after its
# other runtime dependencies (matplotlib, ttach, tqdm, scipy, scikit-learn, numpy, pillow, torch, torchvision).
uv pip install --python "${VENV_PY}" \
    --constraint "${CONSTRAINT_FILE}" \
    timm \
    segmentation-models-pytorch \
    opencv-python-headless \
    Pillow \
    numpy \
    scikit-learn \
    scipy \
    matplotlib \
    ttach \
    tqdm \
    imagehash \
    safetensors \
    pydantic \
    Flask \
    pytest \
    ruff \
    ipykernel

echo "=== [7/9] Install grad-cam (--no-deps to prevent GUI opencv-python) & audit OpenCV metadata ==="
uv pip install --python "${VENV_PY}" --no-deps "grad-cam==1.5.7"

# Record full dependency tree + Requires-Dist metadata for OpenCV audit
{
    echo "--- reverse tree: opencv-python-headless ---"
    uv pip tree --python "${VENV_PY}" --invert --package opencv-python-headless 2>&1 || true
    echo "--- reverse tree: opencv-python ---"
    uv pip tree --python "${VENV_PY}" --invert --package opencv-python 2>&1 || true
    echo "--- grad-cam Requires-Dist ---"
    "${VENV_PY}" -c "
import importlib.metadata as m
for p in ('grad-cam', 'segmentation-models-pytorch', 'albumentations', 'timm', 'imagehash'):
    try:
        dist = m.distribution(p)
        print(f'[{p}=={dist.version}]')
        for req in (dist.requires or []):
            if 'opencv' in req.lower() or p == 'grad-cam':
                print('  ', req)
    except m.PackageNotFoundError:
        pass
"
    echo "--- installed opencv dists ---"
    uv pip list --python "${VENV_PY}" | grep -i opencv || echo "(none)"
} | tee "${OUT_DIR}/opencv_dependency_audit.txt"

echo "=== [8/9] Check dependency consistency (capturing stderr!) and export lock file ==="
set +e
uv pip check --python "${VENV_PY}" > "${OUT_DIR}/uv_pip_check.txt" 2>&1
PIP_CHECK_RC=$?
set -e
echo "${PIP_CHECK_RC}" > "${OUT_DIR}/uv_pip_check_exit_code.txt"
echo "uv pip check exit code: ${PIP_CHECK_RC}"
cat "${OUT_DIR}/uv_pip_check.txt"

uv pip freeze --python "${VENV_PY}" > "${OUT_DIR}/requirements-kaggle-py312.lock"
echo "Lock file written to ${OUT_DIR}/requirements-kaggle-py312.lock ($(wc -l < "${OUT_DIR}/requirements-kaggle-py312.lock") lines)"

echo "=== [9/9] Register Jupyter kernelspec '${KERNEL_NAME}' ==="
"${VENV_PY}" -m ipykernel install --user \
    --name "${KERNEL_NAME}" \
    --display-name "${KERNEL_DISPLAY}"
echo "Registered kernelspecs:"
jupyter kernelspec list 2>/dev/null || ls -la "${HOME}/.local/share/jupyter/kernels/"

echo "=== Setup complete ==="
echo "Use '${VENV_PY}' (or run_py312.sh) for all GlaucoTrust execution."
