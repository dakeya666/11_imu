#!/usr/bin/env bash
# Preprocess DogMove CSV export (dog/data/csv) -> collar npz
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
CSV_DIR="${1:-dog/data/csv}"
TARGET_HZ="${2:-50}"

if [[ ! -d "$CSV_DIR" ]]; then
  echo "ERROR: $CSV_DIR not found"
  exit 1
fi

python dog/src/data/preprocess_vxhx_export.py \
  --export-dir "$CSV_DIR" --sensor collar --target-hz "$TARGET_HZ"
