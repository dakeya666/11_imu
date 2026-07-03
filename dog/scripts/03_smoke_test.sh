#!/usr/bin/env bash
# Smoke test only — verifies preprocess + train pipeline without full 42-fold LOSO.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="dog/outputs/smoke_test"
mkdir -p "$OUT"

echo "=== [1/3] Synthetic smoke ==="
python -u dog/src/train_baseline.py \
  --synthetic --smoke-test \
  --model rf,cnn1d,cnn_lstm \
  --output "$OUT/synthetic"

DATA="dog/data/processed/mendeley_posture/neck_acc_25hz.npz"
if [[ ! -f "$DATA" ]]; then
  echo "=== [2/3] Preprocess real data (subset will be used in smoke) ==="
  python dog/src/data/preprocess_mendeley_posture.py --sensor neck_acc
fi

if [[ -f "$DATA" ]]; then
  echo "=== [3/3] Real-data smoke (holdout, 3 dogs, RF=10 trees, DL=2 epochs) ==="
  python -u dog/src/train_baseline.py \
    --data "$DATA" --smoke-test \
    --model rf,cnn1d,cnn_lstm \
    --output "$OUT/real_posture"
else
  echo "Skip real-data smoke: $DATA not found"
fi

echo "=== Smoke test complete. Results in $OUT ==="
