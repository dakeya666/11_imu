#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

python dog/src/data/preprocess_mendeley_posture.py --sensor neck_acc "$@" || true

if [[ -d dog/data/vxhx934tbn ]]; then
  python dog/src/data/preprocess_mendeley_behavior.py --sensor collar_acc "$@"
fi
