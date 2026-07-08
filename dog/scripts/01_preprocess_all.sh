#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

python dog/src/data/preprocess_mendeley_posture.py --sensor neck_6 --target-hz 50 --four-class "$@" || true

if [[ -d dog/data/csv ]] && [[ -n "$(find dog/data/csv -maxdepth 1 -name '*.csv' 2>/dev/null)" ]]; then
  bash dog/scripts/02_preprocess_vxhx.sh dog/data/csv 50
fi
