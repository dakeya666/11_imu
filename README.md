# Advancing Animal Behavior Recognition

Dog IMU posture/behavior recognition research pipeline (Stage 1: public datasets).

## Quick start

```bash
pip install -r requirements.txt   # pins numpy<2 for torch compatibility

# Recommended: smoke test only (~15 sec, no full 42-fold training)
bash dog/scripts/03_smoke_test.sh
```

**Do not run full LOSO from Cursor Agent** — 42-fold × RF/DL takes 30–120+ min on CPU and looks like a hang.

Full training (manual, in your own terminal):

```bash
bash dog/scripts/run_real_data.sh   # prompts for confirmation
```

## Server training (GPU recommended)

Data stays on the server (`dog/data/csv`, `dog/data/MendeleyData/df_raw.csv`). Code only in git.

```bash
cd /path/to/11_imu
git pull origin main
pip install -r requirements.txt

# Quick check (~minutes)
bash dog/scripts/16_server_train.sh smoke

# Full strong baseline: RF + CNN1D + FilterNet ms-C/L, 87-dog LOSO + deploy .pt
nohup bash dog/scripts/16_server_train.sh loso > server_train.log 2>&1 &
tail -f server_train.log
```

See [dog/docs/baseline_report.md](dog/docs/baseline_report.md) for metrics and champion selection.

## Status

- Phase A (RF / 1D-CNN / CNN-LSTM + LOSO): implemented
- Phase B (FilterNet ms-C/L Core-4): implemented — `train_filternet_core4.py`
- Real-data runs: download datasets per `dog/docs/dataset_catalog.md`

## Layout

- `shared/` — LOSO, evaluation, resampling utilities
- `dog/` — dog IMU experiments (Mendeley, Figshare, FilterNet)
- `goat/` — Mao 2025 goat demo (planned)

## Datasets

See [dog/docs/dataset_catalog.md](dog/docs/dataset_catalog.md).

## Citation

When using public datasets, cite the original publications listed in the catalog.
