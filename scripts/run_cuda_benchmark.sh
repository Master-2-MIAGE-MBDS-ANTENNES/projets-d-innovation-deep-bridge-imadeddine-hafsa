#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo "Usage: $0 CASE_UID /path/to/input.nii.gz EXPECTED_SHA256 [output_directory] [--private-previews]" >&2
  exit 2
fi

CASE_UID="$1"
SOURCE_NIFTI="$2"
EXPECTED_SHA256="$3"
OUTPUT_DIRECTORY="${4:-${PROJECT_ROOT}/cuda_results/${CASE_UID}}"
PREVIEW_OPTION="${5:-}"
PYTHON_EXECUTABLE="${DEEPBRIDGE_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"

if [[ -n "${PREVIEW_OPTION}" && "${PREVIEW_OPTION}" != "--private-previews" ]]; then
  echo "Unknown fourth argument: ${PREVIEW_OPTION}" >&2
  exit 2
fi

if [[ ! -x "${PYTHON_EXECUTABLE}" ]]; then
  echo "Python environment not found: ${PYTHON_EXECUTABLE}" >&2
  echo "Set DEEPBRIDGE_PYTHON to the workstation virtualenv Python." >&2
  exit 2
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "CUDA benchmark refused: nvidia-smi is unavailable." >&2
  exit 2
fi

export DEEPBRIDGE_DEVICE=auto
COMMAND=("${PYTHON_EXECUTABLE}" -m deepbridge.cli cuda-case \
  --case-uid "${CASE_UID}" \
  --nifti "${SOURCE_NIFTI}" \
  --expected-sha256 "${EXPECTED_SHA256}" \
  --output-dir "${OUTPUT_DIRECTORY}")
if [[ -n "${PREVIEW_OPTION}" ]]; then
  COMMAND+=("${PREVIEW_OPTION}")
fi
exec "${COMMAND[@]}"
