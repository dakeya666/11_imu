#!/usr/bin/env bash
# E1–E4 ablation matrix (holdout by default; use --loso for full 42-fold)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="dog/outputs/ablation"
mkdir -p "$OUT"
SPLIT="${1:-holdout}"  # holdout | loso
LOSO_FLAG=""
[[ "$SPLIT" == "loso" ]] && LOSO_FLAG="--loso"

DATA6="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz"
DATA3="dog/data/processed/mendeley_posture/neck_acc_50hz_4cls.npz"

echo "=== E1: neck_acc vs neck_6 (flat RF) ==="
python -u dog/src/train_baseline.py --model rf $LOSO_FLAG \
  --data "$DATA3" --output "$OUT/E1_neck_acc"
python -u dog/src/train_baseline.py --model rf $LOSO_FLAG \
  --data "$DATA6" --output "$OUT/E1_neck_6"

echo "=== E3: hierarchical vs flat neck_6 ==="
python -u dog/src/train_hierarchical.py $LOSO_FLAG \
  --data "$DATA6" --output "$OUT/E3_hierarchical"
python -u dog/src/train_baseline.py --model rf $LOSO_FLAG \
  --data "$DATA6" --output "$OUT/E3_flat_rf"

echo "=== E4: hierarchical + class_weight ==="
python -u dog/src/train_hierarchical.py $LOSO_FLAG \
  --data "$DATA6" --class-weight balanced --output "$OUT/E4_hier_balanced"

python3 - <<'PY'
import json
from pathlib import Path
root = Path("dog/outputs/ablation")
rows = []
for d in sorted(root.iterdir()):
    s = d / "summary.json"
    if not s.exists():
        # hierarchical nested
        for f in d.rglob("summary.json"):
            s = f
            break
    if not s.exists():
        continue
    data = json.loads(s.read_text())
    m = data.get("results", data.get("metrics", {}))
    if isinstance(m, dict) and "rf" in m:
        m = m["rf"]
    if isinstance(m, dict) and "end_to_end" in m:
        m = m["end_to_end"]
    rows.append({"run": d.name, "macro_f1": m.get("macro_f1"), "lie_recall": m.get("per_class", {}).get("2", {}).get("recall")})
print(json.dumps(rows, indent=2))
(root / "ablation_summary.json").write_text(json.dumps(rows, indent=2))
print("Wrote dog/outputs/ablation/ablation_summary.json")
PY

echo "Ablation done -> $OUT"
