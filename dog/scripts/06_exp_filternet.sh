#!/usr/bin/env bash
# FilterNet ms-C/L Core-4 pipeline
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source dog/scripts/_resolve_csv_dir.sh
mkdir -p dog/outputs/filternet

SEGMENTS="dog/data/processed/segments_core4_50hz.npz"
CSV_DIR="$(resolve_csv_dir)"
if [[ ! -f "$SEGMENTS" ]]; then
  python dog/src/data/segment_dataset.py \
    --posture-raw dog/data/MendeleyData/df_raw.csv \
    --behavior-export "$CSV_DIR" \
    --output "$SEGMENTS"
fi

MODE="${1:-smoke}"
case "$MODE" in
  smoke)
    python -u dog/src/train_filternet_core4.py --segments "$SEGMENTS" --smoke-test --max-folds 2
    ;;
  loso)
    python -u dog/src/train_filternet_core4.py \
      --segments "$SEGMENTS" --loso --augment A2 --class-weight --deploy --epochs 15
    ;;
  deploy)
    python -u dog/src/train_filternet_core4.py \
      --segments "$SEGMENTS" --deploy --epochs 15 --augment A2 --class-weight
    ;;
  *)
    echo "Usage: $0 [smoke|loso|deploy]"
    exit 1
    ;;
esac
