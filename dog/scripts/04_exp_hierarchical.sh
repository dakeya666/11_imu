#!/usr/bin/env bash
# Phase 1: 6-axis 4-class hierarchical pipeline (smoke test by default)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="dog/outputs/hierarchical"
mkdir -p "$OUT"

RAW="../01_AnimalActivityRecognition/dog/data/MendeleyData/df_raw.csv"
if [[ ! -f dog/data/MendeleyData/df_raw.csv ]] && [[ -f "$RAW" ]]; then
  mkdir -p dog/data/MendeleyData
  ln -sf "$(cd "$(dirname "$RAW")" && pwd)/df_raw.csv" dog/data/MendeleyData/df_raw.csv
fi

echo "=== [1/2] Preprocess neck_6 @ 50Hz 4-class ==="
python dog/src/data/preprocess_mendeley_posture.py \
  --sensor neck_6 --target-hz 50 --four-class

DATA="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz"
echo "=== [2/2] Hierarchical smoke test (holdout) ==="
python -u dog/src/train_hierarchical.py \
  --data "$DATA" --smoke-test --output "$OUT"

echo "Done. Full LOSO (manual): python dog/src/train_hierarchical.py --data $DATA --loso --output $OUT"
