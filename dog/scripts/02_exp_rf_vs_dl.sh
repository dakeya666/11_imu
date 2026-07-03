#!/usr/bin/env bash
# Phase A experiment — defaults to smoke test if no processed data.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="${1:-dog/outputs/phase_a}"
mkdir -p "$OUT"

DATA="dog/data/processed/mendeley_posture/neck_acc_25hz.npz"
if [[ -f "$DATA" ]]; then
  echo "Running smoke test on real data (NOT full 42-fold). For full run see run_real_data.sh"
  python -u dog/src/train_baseline.py \
    --data "$DATA" --smoke-test \
    --model rf,cnn1d,cnn_lstm \
    --output "$OUT/smoke"
else
  echo "No processed data; synthetic smoke test."
  python -u dog/src/train_baseline.py \
    --synthetic --smoke-test \
    --model rf,cnn1d,cnn_lstm \
    --output "$OUT/smoke"
fi
