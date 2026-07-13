#!/usr/bin/env bash
# Server one-shot: strong baseline (RF + CNN1D + FilterNet ms-C/L) on merged Core-4
#
# Usage:
#   bash dog/scripts/16_server_train.sh smoke    # quick sanity check
#   bash dog/scripts/16_server_train.sh loso     # full 87-dog LOSO + deploy weights
#
# Prerequisites on server:
#   - dog/data/MendeleyData/df_raw.csv
#   - dog/data/csv/dog_*_neck.csv  (or dog/data/DogMoveData/csv)
#   - pip install -r requirements.txt
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source dog/scripts/_resolve_csv_dir.sh

MODE="${1:-loso}"
export DOG_CSV_DIR="$(resolve_csv_dir)"
echo "Using DogMove CSV: $DOG_CSV_DIR"

case "$MODE" in
  smoke)
    bash dog/scripts/13_strong_baseline.sh smoke
    ;;
  loso)
    bash dog/scripts/13_strong_baseline.sh loso
    bash dog/scripts/14_exp_matrix.sh
  ;;
  filternet-only)
    bash dog/scripts/06_exp_filternet.sh loso
    ;;
  *)
    echo "Usage: $0 [smoke|loso|filternet-only]"
    exit 1
    ;;
esac

echo ""
echo "=== Outputs ==="
echo "  RF/hierarchical: dog/outputs/combined_baseline/"
echo "  CNN1D:           dog/outputs/strong_baseline/"
echo "  FilterNet:       dog/outputs/filternet/"
echo "  Matrix summary:  dog/outputs/experiment_matrix/matrix_summary.json"
