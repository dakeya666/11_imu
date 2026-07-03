#!/usr/bin/env bash
# FULL training — expect 30–120+ min on CPU. Do NOT run from Agent unless explicitly requested.
# Prefer: bash dog/scripts/03_smoke_test.sh  (~15 sec)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

echo "WARNING: Full 42-fold LOSO training. Estimated 30-120+ minutes on CPU."
echo "For pipeline check only, use: bash dog/scripts/03_smoke_test.sh"
read -r -p "Continue full training? [y/N] " ans
[[ "${ans:-N}" == [yY] ]] || { echo "Aborted."; exit 0; }

OUT="${1:-dog/outputs/real_data}"
MODELS="${2:-rf,cnn1d,cnn_lstm}"
mkdir -p "$OUT/posture_neck_acc" "$OUT/posture_neck_6"

python dog/src/data/preprocess_mendeley_posture.py --sensor neck_acc
python dog/src/data/preprocess_mendeley_posture.py --sensor neck_6 || true

python -u dog/src/train_baseline.py \
  --data dog/data/processed/mendeley_posture/neck_acc_25hz.npz \
  --model "$MODELS" --loso --output "$OUT/posture_neck_acc"

if [[ -f dog/data/processed/mendeley_posture/neck_6_25hz.npz ]]; then
  python -u dog/src/train_baseline.py \
    --data dog/data/processed/mendeley_posture/neck_6_25hz.npz \
    --model "$MODELS" --loso --output "$OUT/posture_neck_6"
fi

echo "Done. Results in $OUT"
