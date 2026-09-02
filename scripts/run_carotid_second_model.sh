#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="${DEEPBRIDGE_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"

if [[ $# -ne 6 ]]; then
  echo "Usage: $0 CASE_UID SOURCE_NIFTI EXPECTED_SOURCE_SHA256 TOTALSEG_PRIVATE_ROOT WEIGHTS_PATH OUTPUT_ROOT" >&2
  exit 2
fi

if [[ ! -x "${PYTHON_EXECUTABLE}" ]]; then
  echo "DeepBridge Python is unavailable. Set DEEPBRIDGE_PYTHON explicitly." >&2
  exit 2
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Second-model inference refused: NVIDIA runtime unavailable." >&2
  exit 2
fi

exec "${PYTHON_EXECUTABLE}" -m deepbridge.segmentation.second_model.runner \
  --case-uid "$1" \
  --source "$2" \
  --expected-source-sha256 "$3" \
  --totalseg-private-root "$4" \
  --weights "$5" \
  --output-root "$6" \
  --device cuda
