#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p dog/outputs/onnx

python dog/src/export_deploy.py \
  --data dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz \
  --output dog/outputs/onnx

echo "Deploy artifacts -> dog/outputs/onnx/"
