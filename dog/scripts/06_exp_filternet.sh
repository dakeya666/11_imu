#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p dog/outputs/filternet

python -u dog/src/train_filternet.py \
  --data dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz \
  --smoke-test --output dog/outputs/filternet

echo "Full LOSO (manual): python dog/src/train_filternet.py --loso --data ..."
