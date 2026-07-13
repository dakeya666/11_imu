#!/usr/bin/env bash
# Experiment matrix E0-E5 + augment ablations A0-A3
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source dog/scripts/_resolve_csv_dir.sh
mkdir -p dog/outputs/experiment_matrix

MERGED="dog/data/processed/merged_core4_50hz.npz"
SEGMENTS="dog/data/processed/segments_core4_50hz.npz"
SMOKE="${1:-}"

FLAGS=""
MAX_FOLDS=""
if [[ "$SMOKE" == "smoke" ]]; then
  FLAGS="--smoke-test"
  MAX_FOLDS="--max-folds 2"
fi

if [[ ! -f "$MERGED" ]]; then
  bash dog/scripts/13_strong_baseline.sh smoke
fi
if [[ ! -f "$SEGMENTS" ]]; then
  python dog/src/data/segment_dataset.py \
    --posture-raw dog/data/MendeleyData/df_raw.csv \
    --behavior-export "$(resolve_csv_dir)" \
    --output "$SEGMENTS"
fi

run_exp() {
  local id="$1" model="$2" augment="$3" extra="${4:-}"
  local out="dog/outputs/experiment_matrix/${id}"
  echo "=== $id model=$model augment=$augment ==="
  case "$model" in
    rf)
      python -u dog/src/train_combined.py --data "$MERGED" --model hierarchical \
        --output "$out" --loso $FLAGS $extra
      ;;
    cnn1d)
      python -u dog/src/train_baseline.py --data "$MERGED" --model cnn1d \
        --output "$out" --loso $FLAGS $MAX_FOLDS --augment "$augment" $extra
      ;;
    filternet)
      python -u dog/src/train_filternet_core4.py --segments "$SEGMENTS" \
        --output "$out" --augment "$augment" --loso $FLAGS $MAX_FOLDS $extra
      ;;
  esac
}

run_exp E0 rf none
run_exp E1 cnn1d none
run_exp E2 cnn1d A2
run_exp E3 filternet none
run_exp E4 filternet A2
run_exp E5 filternet A2 "--class-weight"

python3 - <<'PY'
import json
from pathlib import Path
root = Path("dog/outputs/experiment_matrix")
rows = []
for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    row = {"experiment": d.name}
    for p in d.rglob("loso_summary.json"):
        row.update(json.loads(p.read_text()))
    for p in d.rglob("summary.json"):
        data = json.loads(p.read_text())
        if "models" in data:
            for k, v in data["models"].items():
                if isinstance(v, dict) and "macro_f1" in v:
                    row[f"{k}_macro_f1"] = v["macro_f1"]
        elif "results" in data:
            for k, v in data["results"].items():
                if isinstance(v, dict) and "macro_f1" in v:
                    row[f"{k}_macro_f1"] = v["macro_f1"]
    rows.append(row)
out = root / "matrix_summary.json"
out.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
PY

echo "Wrote dog/outputs/experiment_matrix/matrix_summary.json"
