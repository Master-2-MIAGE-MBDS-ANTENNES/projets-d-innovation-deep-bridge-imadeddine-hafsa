#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 SECOND_MODEL_PRIVATE_ZIP TOTALSEGMENTATOR_PRIVATE_ZIP OUTPUT_DIRECTORY [left|right|both]" >&2
  exit 64
fi

SECOND_MODEL_PRIVATE_ZIP="$1"
TOTALSEGMENTATOR_PRIVATE_ZIP="$2"
OUTPUT_DIRECTORY="$3"
SIDE="${4:-both}"

if [[ "$SIDE" != "left" && "$SIDE" != "right" && "$SIDE" != "both" ]]; then
  echo "REFUSED: side must be left, right, or both." >&2
  exit 64
fi

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "REFUSED: VMTK geometry runner requires Linux; native Apple-Silicon execution is not supported." >&2
  exit 78
fi

python -c 'import importlib.metadata as m; assert m.version("vmtk") == "1.5.0"'
python src/deepbridge/geometry/vmtk_runner.py \
  --second-model-private "$SECOND_MODEL_PRIVATE_ZIP" \
  --totalsegmentator-private "$TOTALSEGMENTATOR_PRIVATE_ZIP" \
  --output-root "$OUTPUT_DIRECTORY" \
  --side "$SIDE"
