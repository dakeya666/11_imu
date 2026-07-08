#!/usr/bin/env bash
# Combined baseline: mpph posture + DogMove CSV (vxhx) -> merge -> train
#
# Usage:
#   bash dog/scripts/10_combined_baseline.sh           # holdout (fast)
#   bash dog/scripts/10_combined_baseline.sh loso     # full LOSO (slow)
#   bash dog/scripts/10_combined_baseline.sh smoke     # 5-dog smoke test
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p dog/outputs/combined_baseline dog/data/processed/mendeley_behavior

SPLIT="${1:-holdout}"
LOSO_FLAG=""
SMOKE_FLAG=""
case "$SPLIT" in
  loso)  LOSO_FLAG="--loso" ;;
  smoke) SMOKE_FLAG="--smoke-test" ;;
esac

CSV_DIR="dog/data/csv"
POSTURE_NPZ="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz"
BEHAVIOR_NPZ="dog/data/processed/mendeley_behavior/collar_50hz.npz"
MERGED_NPZ="dog/data/processed/merged_core4_50hz.npz"

# --- link posture raw if needed ---
RAW="../01_AnimalActivityRecognition/dog/data/MendeleyData/df_raw.csv"
if [[ ! -f dog/data/MendeleyData/df_raw.csv ]] && [[ -f "$RAW" ]]; then
  mkdir -p dog/data/MendeleyData
  ln -sf "$(cd "$(dirname "$RAW")" && pwd)/df_raw.csv" dog/data/MendeleyData/df_raw.csv
fi

echo "=== [1/4] Preprocess posture neck_6 @ 50Hz 4-class ==="
if [[ ! -f "$POSTURE_NPZ" ]]; then
  python dog/src/data/preprocess_mendeley_posture.py \
    --sensor neck_6 --target-hz 50 --four-class
else
  echo "Exists: $POSTURE_NPZ"
fi

echo "=== [2/4] Preprocess DogMove CSV -> collar_50hz.npz ==="
if [[ ! -d "$CSV_DIR" ]]; then
  echo "ERROR: Missing $CSV_DIR (place MATLAB-exported dog_*_neck.csv here)"
  exit 1
fi
NCSV=$(find "$CSV_DIR" -maxdepth 1 -name '*.csv' | wc -l | tr -d ' ')
if [[ "$NCSV" -eq 0 ]]; then
  echo "ERROR: No CSV files in $CSV_DIR"
  exit 1
fi
echo "Found $NCSV CSV files in $CSV_DIR"
python dog/src/data/preprocess_vxhx_export.py \
  --export-dir "$CSV_DIR" --sensor collar --target-hz 50

echo "=== [3/4] Merge posture + DogMove -> Core-4 ==="
python dog/src/data/merge_datasets.py \
  --posture "$POSTURE_NPZ" \
  --behavior "$BEHAVIOR_NPZ" \
  --output "$MERGED_NPZ" \
  --target-t 100

echo "=== [4/4] Train combined baselines (RF + hierarchical) ==="
python -u dog/src/train_combined.py \
  --data "$MERGED_NPZ" \
  --model both \
  --output dog/outputs/combined_baseline \
  $LOSO_FLAG $SMOKE_FLAG

echo ""
echo "=== Single-dataset reference (posture-only hierarchical) ==="
python -u dog/src/train_hierarchical.py \
  --data "$POSTURE_NPZ" \
  --output dog/outputs/combined_baseline/posture_only_ref \
  $LOSO_FLAG $SMOKE_FLAG

echo ""
echo "=== Cross-dataset: posture train -> DogMove test ==="
python -u dog/src/train_fusion.py \
  --strategy cross_a2b \
  --posture "$POSTURE_NPZ" \
  --behavior "$BEHAVIOR_NPZ" \
  --output dog/outputs/combined_baseline/cross_a2b \
  $LOSO_FLAG || true

python3 - <<'PY'
import json
from pathlib import Path
root = Path("dog/outputs/combined_baseline")
rows = []
for p in sorted(root.rglob("summary.json")):
    d = json.loads(p.read_text())
    row = {"path": str(p.parent.relative_to(root))}
    if "models" in d:
        if "rf" in d["models"]:
            row["rf_macro_f1"] = d["models"]["rf"].get("macro_f1")
        if "hierarchical" in d["models"]:
            row["hier_e2e_f1"] = d["models"]["hierarchical"].get("end_to_end", {}).get("macro_f1")
    elif "metrics" in d:
        row["macro_f1"] = d["metrics"].get("macro_f1")
    rows.append(row)
out = root / "baseline_summary.json"
out.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
print(f"Wrote {out}")
PY

echo "Done -> dog/outputs/combined_baseline/"
