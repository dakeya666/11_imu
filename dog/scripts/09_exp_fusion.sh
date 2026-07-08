#!/usr/bin/env bash
# Compare fusion strategies (requires real vxhx export for meaningful cross-dataset runs)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p dog/outputs/fusion
SPLIT="${1:-holdout}"
LOSO=""
[[ "$SPLIT" == "loso" ]] && LOSO="--loso"

STRATEGIES=(cross_a2b cross_b2a pooled_flat pooled_hier pooled_hier_zscore cascade_merged)
for s in "${STRATEGIES[@]}"; do
  echo "=== $s ==="
  python -u dog/src/train_fusion.py --strategy "$s" $LOSO || echo "WARN: $s failed"
done

python3 - <<'PY'
import json
from pathlib import Path
rows = []
for p in sorted(Path("dog/outputs/fusion").glob("*/summary.json")):
    d = json.loads(p.read_text())
    rows.append({"strategy": d["strategy"], "macro_f1": d.get("macro_f1"), "lie_recall": d.get("lie_recall")})
print(json.dumps(rows, indent=2))
Path("dog/outputs/fusion/fusion_summary.json").write_text(json.dumps(rows, indent=2))
PY

echo "Fusion summary -> dog/outputs/fusion/fusion_summary.json"
