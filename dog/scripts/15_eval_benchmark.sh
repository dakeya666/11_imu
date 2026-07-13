#!/usr/bin/env bash
# Unified Core-4 benchmark evaluation (RF reference line)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p dog/outputs/benchmark

MERGED="dog/data/processed/merged_core4_50hz.npz"
SMOKE="${1:-}"

FLAGS=""
if [[ "$SMOKE" == "smoke" ]]; then
  FLAGS="--smoke-test"
fi

python -u dog/src/train_combined.py --data "$MERGED" --model both \
  --output dog/outputs/benchmark --loso $FLAGS

python -u dog/src/train_baseline.py --data "$MERGED" --model cnn1d \
  --output dog/outputs/benchmark --loso $FLAGS

python3 - <<'PY'
import json
from pathlib import Path
from shared.src.evaluate import lie_recall

root = Path("dog/outputs/benchmark")
rows = []
for p in sorted(root.rglob("summary.json")):
    d = json.loads(p.read_text())
    row = {"path": str(p.parent.relative_to(root))}
    if "models" in d:
        for name, m in d["models"].items():
            if isinstance(m, dict):
                if "macro_f1" in m:
                    row[f"{name}_macro_f1"] = m["macro_f1"]
                e2e = m.get("end_to_end") or m.get("e2e")
                if isinstance(e2e, dict) and "macro_f1" in e2e:
                    row[f"{name}_e2e_f1"] = e2e["macro_f1"]
                    row[f"{name}_lie_recall"] = lie_recall(e2e, 2)
    elif "results" in d:
        for k, v in d["results"].items():
            row[f"{k}_macro_f1"] = v.get("macro_f1")
            row[f"{k}_lie_recall"] = lie_recall(v, 2)
    rows.append(row)
out = root / "benchmark_summary.json"
out.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
PY
