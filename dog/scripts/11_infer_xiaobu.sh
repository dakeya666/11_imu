#!/usr/bin/env bash
# Infer posture on private xiaobu JSON + save visualization
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p dog/outputs/xiaobu_infer

INPUT="${1:-xiaobu_2.json}"
MODEL="${2:-}"

if [[ -n "$MODEL" ]]; then
  python dog/src/infer_xiaobu.py --input "$INPUT" --model "$MODEL" --output dog/outputs/xiaobu_infer
elif [[ -f dog/outputs/combined_baseline/merged_core4_50hz/hierarchical_rf.joblib ]]; then
  python dog/src/infer_xiaobu.py \
    --input "$INPUT" \
    --model dog/outputs/combined_baseline/merged_core4_50hz/hierarchical_rf.joblib \
    --output dog/outputs/xiaobu_infer
else
  python dog/src/infer_xiaobu.py \
    --input "$INPUT" \
    --train-npz dog/data/processed/merged_core4_50hz.npz \
    --output dog/outputs/xiaobu_infer
fi

echo "Results -> dog/outputs/xiaobu_infer/"
echo "  predictions.json"
echo "  xiaobu_posture_timeline.png"
