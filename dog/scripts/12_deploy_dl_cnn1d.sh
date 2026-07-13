#!/usr/bin/env bash
# After LOSO eval: train full CNN1D for deployment + optional xiaobu infer
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

DATA="dog/data/processed/merged_core4_50hz.npz"
OUT="dog/outputs/combined_dl_flat"

echo "=== [1] Train full-data CNN1D (save .pt) ==="
python dog/src/train_deploy_dl.py \
  --data "$DATA" \
  --model cnn1d \
  --output "$OUT"

CKPT="$OUT/merged_core4_50hz/cnn1d_deploy.pt"
echo ""
echo "=== Checkpoint: $CKPT ==="
echo "Download this file to local machine for inference."
echo ""
echo "=== [2] Optional: infer on xiaobu JSON (server) ==="
if [[ -f xiaobu_2.json ]]; then
  python dog/src/infer_xiaobu.py \
    --input xiaobu_2.json \
    --dl-model "$CKPT" \
    --output dog/outputs/xiaobu_infer_dl
fi
