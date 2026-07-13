#!/usr/bin/env bash
# Strategy A: pooled Core-4 + hierarchical LOSO (87 dogs after real vxhx export)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

if [[ ! -f dog/data/processed/mendeley_behavior/collar_50hz.npz ]]; then
  echo "Building from export (run 00_export_dogmove.sh first for real vxhx)"
  bash dog/scripts/00_export_dogmove.sh || true
fi

python dog/src/data/merge_datasets.py \
  --posture dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz \
  --behavior dog/data/processed/mendeley_behavior/collar_50hz.npz \
  --output dog/data/processed/merged_core4_50hz.npz

python -u dog/src/train_fusion.py \
  --strategy pooled_hier \
  --merged dog/data/processed/merged_core4_50hz.npz \
  --loso \
  --output dog/outputs/fusion_A

echo "Strategy A LOSO -> dog/outputs/fusion_A/pooled_hier/"
