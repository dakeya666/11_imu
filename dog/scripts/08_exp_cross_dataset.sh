#!/usr/bin/env bash
# Cross-dataset: train posture neck_6, test vxhx collar (Core-4 mapped)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p dog/outputs/cross_dataset

TRAIN="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz"
TEST="dog/data/processed/mendeley_behavior/collar_25hz.npz"

if [[ ! -f "$TRAIN" ]]; then
  echo "Missing train npz: $TRAIN"
  echo "Run: python dog/src/data/preprocess_mendeley_posture.py --sensor neck_6 --target-hz 50 --four-class"
  exit 1
fi

if [[ ! -f "$TEST" ]]; then
  echo "Missing test npz: $TEST — building smoke export from posture df_raw"
  python dog/src/data/build_vxhx_smoke_export.py --output dog/data/vxhx934tbn/export_smoke
  python dog/src/data/preprocess_vxhx_export.py \
    --export-dir dog/data/vxhx934tbn/export_smoke --sensor collar
  TEST="dog/data/processed/mendeley_behavior/collar_25hz.npz"
fi

python -u dog/src/train_cross_dataset.py \
  --train "$TRAIN" \
  --test "$TEST" \
  --output dog/outputs/cross_dataset

echo "Cross-dataset done -> dog/outputs/cross_dataset/"
