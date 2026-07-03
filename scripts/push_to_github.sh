#!/usr/bin/env bash
# Push project to GitHub and pull on server.
# Repo: git@github.com:dakeya666/11_imu.git

set -euo pipefail
REPO="git@github.com:dakeya666/11_imu.git"
PROJECT="/Users/kyle/workspace/01_AdvancingAnimalBehaviorRecognition"

cd "$PROJECT"

# --- Local: init & push ---
git init
git branch -M main
git remote remove origin 2>/dev/null || true
git remote add origin "$REPO"

git add \
  requirements.txt README.md .gitignore \
  shared/ dog/configs/ dog/src/ dog/scripts/ dog/docs/ \
  dog/data/processed/ dog/data/MendeleyData/readme.md

git status
git commit -m "$(cat <<'EOF'
Add dog IMU posture/behavior training pipeline.

Includes preprocessors, RF/CNN baselines, holdout/LOSO training scripts,
and processed Mendeley posture npz for server-side training.
EOF
)"

git push -u origin main

echo ""
echo "=== Done. On server run: ==="
echo "git clone $REPO"
echo "cd 11_imu"
echo "pip install -r requirements.txt"
echo "bash dog/scripts/03_smoke_test.sh"
