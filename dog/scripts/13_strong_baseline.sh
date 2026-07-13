#!/usr/bin/env bash
# Strong baseline pipeline: preprocess -> merge -> RF/DL/FilterNet LOSO
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source dog/scripts/_resolve_csv_dir.sh
mkdir -p dog/outputs/combined_baseline dog/outputs/filternet dog/outputs/strong_baseline

SPLIT="${1:-smoke}"
LOSO=""
SMOKE=""
MAX_FOLDS=""
AUG="none"
FN_EXTRA=""
case "$SPLIT" in
  loso)
    LOSO="--loso"
    AUG="A2"
    FN_EXTRA="--class-weight"
    ;;
  smoke) SMOKE="--smoke-test"; MAX_FOLDS="--max-folds 3" ;;
esac

POSTURE_NPZ="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz"
BEHAVIOR_EXPORT="$(resolve_csv_dir)"
MERGED_NPZ="dog/data/processed/merged_core4_50hz.npz"
SEGMENTS="dog/data/processed/segments_core4_50hz.npz"

echo "=== [1/7] Preprocess posture neck_6 @ 50Hz ==="
if [[ ! -f "$POSTURE_NPZ" ]]; then
  python dog/src/data/preprocess_mendeley_posture.py --sensor neck_6 --target-hz 50 --four-class
fi

echo "=== [2/7] Preprocess DogMove CSV -> collar_50hz.npz ($BEHAVIOR_EXPORT) ==="
python dog/src/data/preprocess_vxhx_export.py \
  --export-dir "$BEHAVIOR_EXPORT" --sensor collar --target-hz 50

echo "=== [3/7] Merge -> Core-4 ==="
python dog/src/data/merge_datasets.py \
  --posture "$POSTURE_NPZ" \
  --behavior dog/data/processed/mendeley_behavior/collar_50hz.npz \
  --output "$MERGED_NPZ"

echo "=== [4/7] Validate data contract ==="
python dog/src/validate_data_contract.py --merged "$MERGED_NPZ"

echo "=== [5/7] Build frame-level segments for FilterNet ==="
python dog/src/data/segment_dataset.py \
  --posture-raw dog/data/MendeleyData/df_raw.csv \
  --behavior-export "$BEHAVIOR_EXPORT" \
  --output "$SEGMENTS"

echo "=== [6/7] Train RF + hierarchical baseline ==="
python -u dog/src/train_combined.py \
  --data "$MERGED_NPZ" --model both \
  --output dog/outputs/combined_baseline \
  $LOSO $SMOKE

echo "=== [7/7] Train CNN1D + FilterNet ms-C/L ==="
python -u dog/src/train_baseline.py \
  --data "$MERGED_NPZ" --model cnn1d \
  --output dog/outputs/strong_baseline \
  --augment "$AUG" \
  $LOSO $SMOKE $MAX_FOLDS

python -u dog/src/train_filternet_core4.py \
  --segments "$SEGMENTS" \
  --output dog/outputs/filternet \
  --augment "$AUG" \
  $FN_EXTRA \
  $LOSO $SMOKE $MAX_FOLDS

if [[ "$SPLIT" == "loso" ]]; then
  python dog/src/train_deploy_dl.py --data "$MERGED_NPZ" --output dog/outputs/strong_baseline
  python dog/src/train_filternet_core4.py \
    --segments "$SEGMENTS" --deploy --epochs 15 --augment A2 --class-weight
fi

echo "Done -> dog/outputs/combined_baseline/ + dog/outputs/strong_baseline/ + dog/outputs/filternet/"
