#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${XINFERENCE_BIN_DIR:-${ROOT}/.venv/bin}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${ROOT}/.uv-cache}"
export XINFERENCE_HOME="${XINFERENCE_HOME:-${ROOT}/.xinference}"
export HF_HOME="${HF_HOME:-${ROOT}/.hf-home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export PATH="${BIN_DIR}:${PATH}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost"
export TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-error}"

mkdir -p "${UV_CACHE_DIR}" "${XINFERENCE_HOME}" "${HF_HOME}" "${TRANSFORMERS_CACHE}"

"${BIN_DIR}/python" "${ROOT}/scripts/patch_xinference_tinyllava_qwen.py"

exec "${BIN_DIR}/xinference-local" \
  --host "${XINFERENCE_HOST:-0.0.0.0}" \
  --port "${XINFERENCE_PORT:-10003}" \
  "$@"
