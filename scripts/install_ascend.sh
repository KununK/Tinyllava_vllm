#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${TINYLLAVA_ASCEND_VENV:-${ROOT}/.venv-ascend}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${ROOT}/.uv-cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${UV_CACHE_DIR}/pip}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
CONSTRAINTS="${ROOT}/scripts/ascend-constraints.txt"

if [[ "$(uname -m)" != aarch64 ]]; then
    echo "This profile requires aarch64 and an Ascend 910B with CANN 8.5.1." >&2
    exit 1
fi

command -v uv >/dev/null || { echo "Install uv and add it to PATH first." >&2; exit 1; }
if [[ ! -x "${VENV}/bin/python" ]]; then
    uv venv --python "${ASCEND_PYTHON:-3.11}" "${VENV}"
fi
PYTHON="${VENV}/bin/python"
"${PYTHON}" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 required"'

uv pip install --python "${PYTHON}" --constraint "${CONSTRAINTS}" --index https://download.pytorch.org/whl/cpu \
    torch==2.9.0+cpu torchvision==0.24.0 torchaudio==2.9.0
uv pip install --python "${PYTHON}" --constraint "${CONSTRAINTS}" \
    pip==26.1.2 'setuptools>=77,<81' 'setuptools-scm>=8,<11' wheel packaging pyyaml

build_dir="$(mktemp -d)"
trap 'rm -rf -- "${build_dir}"' EXIT
archive="${build_dir}/vllm-0.18.0.tar.gz"
curl -fLsS --retry 2 -o "${archive}" \
    https://files.pythonhosted.org/packages/39/a9/ed48c497572a41552cc71b5ede15291d882c546a01df27ed42944eb3b3ad/vllm-0.18.0.tar.gz
printf '%s  %s\n' 9a1bee091db8dbb4664a2a09cd9c61912e9912a44af1ce12b8593a231d05971c "${archive}" | sha256sum -c -
tar -xf "${archive}" -C "${build_dir}"

# This profile serves text and still images, not vLLM's OpenCV video decoder.
"${PYTHON}" - "${build_dir}/vllm-0.18.0/requirements/common.txt" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
original = "opencv-python-headless >= 4.13.0"
if text.count(original) != 1:
    raise RuntimeError("Unexpected upstream vLLM OpenCV dependency")
path.write_text(text.replace(original, "opencv-python-headless == 4.11.0.86"))
PY

TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.18.0 \
    "${PYTHON}" -m pip wheel --no-build-isolation --no-deps --wheel-dir "${build_dir}" \
    "${build_dir}/vllm-0.18.0"
uv pip install --python "${PYTHON}" --constraint "${CONSTRAINTS}" -r "${ROOT}/scripts/requirements-ascend.txt" \
    "${build_dir}/vllm-0.18.0-py3-none-any.whl"
uv pip check --python "${PYTHON}"
printf 'Ascend environment: %s\n' "${VENV}"
