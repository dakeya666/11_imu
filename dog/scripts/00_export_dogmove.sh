#!/usr/bin/env bash
# Export DogMoveData.mat (vxhx934tbn) -> CSV -> collar npz @ 50Hz
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

RAW="${DOGMOVE_MAT:-}"
if [[ -z "$RAW" ]]; then
  for c in \
    "$ROOT/dog/data/DogMoveData/vxhx934tbn-1/DogMoveData.mat" \
    "$ROOT/../01_AnimalActivityRecognition/dog/data/DogMoveData/vxhx934tbn-1/DogMoveData.mat"
  do
    [[ -f "$c" ]] && RAW="$c" && break
  done
fi

if [[ -z "$RAW" || ! -f "$RAW" ]]; then
  echo "ERROR: DogMoveData.mat not found."
  echo "Download vxhx934tbn to dog/data/DogMoveData/vxhx934tbn-1/ or sibling project."
  exit 1
fi

mkdir -p dog/data/DogMoveData/vxhx934tbn-1
if [[ ! -f dog/data/DogMoveData/vxhx934tbn-1/DogMoveData.mat ]]; then
  ln -sf "$(cd "$(dirname "$RAW")" && pwd)/DogMoveData.mat" \
    dog/data/DogMoveData/vxhx934tbn-1/DogMoveData.mat
  echo "Linked raw mat -> dog/data/DogMoveData/vxhx934tbn-1/"
fi

EXPORT_DIR="dog/data/vxhx934tbn/export"
mkdir -p "$EXPORT_DIR"

run_matlab_export() {
  local runner="$1"
  echo "=== Export via $runner ==="
  "$runner" -batch "run('dog/scripts/export_dogmove_mat.m')" 2>/dev/null \
    || "$runner" --eval "run('dog/scripts/export_dogmove_mat.m')"
}

if [[ -f "$EXPORT_DIR/manifest.json" ]] && [[ $(find "$EXPORT_DIR" -name '*.csv' | wc -l) -gt 10 ]]; then
  echo "Export already present ($EXPORT_DIR), skipping MATLAB step."
else
  if command -v matlab >/dev/null 2>&1; then
    run_matlab_export matlab
  elif command -v octave >/dev/null 2>&1; then
    run_matlab_export octave
  else
    cat <<'EOF'
ERROR: MATLAB/Octave not found on this machine.

Run on a machine with MATLAB (one-time):

  cd /path/to/01_AdvancingAnimalBehaviorRecognition
  matlab -batch "run('dog/scripts/export_dogmove_mat.m')"

Or in MATLAB GUI:
  >> run('dog/scripts/export_dogmove_mat.m')

Expected output:
  dog/data/vxhx934tbn/export/manifest.json
  dog/data/vxhx934tbn/export/dog_{id}_test_{n}_neck.csv  (one per session)

Then re-run:
  bash dog/scripts/00_export_dogmove.sh
EOF
    exit 1
  fi
fi

echo "=== Preprocess collar @ 50Hz ==="
python dog/src/data/preprocess_vxhx_export.py --export-dir "$EXPORT_DIR" --sensor collar --target-hz 50

echo "=== Preprocess collar @ 25Hz (ablation) ==="
python dog/src/data/preprocess_vxhx_export.py --export-dir "$EXPORT_DIR" --sensor collar --target-hz 25

echo "=== Merge Core-4 preview ==="
python dog/src/data/merge_datasets.py \
  --posture dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz \
  --behavior dog/data/processed/mendeley_behavior/collar_50hz.npz \
  --output dog/data/processed/merged_core4_50hz.npz

echo "Done. Next: bash dog/scripts/09_exp_fusion.sh holdout"
