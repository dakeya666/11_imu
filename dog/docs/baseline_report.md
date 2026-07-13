# Strong Baseline Report — Public Dog IMU Core-4

Last updated: 2026-07-13

## Goal

Pretrain a deployable Core-4 posture baseline on public dog IMU data:

| Class | ID |
|-------|----|
| standing | 0 |
| sitting | 1 |
| lying down | 2 |
| walking | 3 |

**Acceptance (full 87-dog LOSO):** macro-F1 ≥ 0.65, lie recall ≥ 0.65 (vs hierarchical RF ~0.633 / 0.622).

## Data contract

| Source | Dogs | Role |
|--------|------|------|
| mpph6bmn7g posture (`df_raw.csv`) | 42 | Neck 6-axis ActiGraph |
| vxhx934tbn DogMove CSV | 45 | Collar 6-axis |
| **Merged** | **87** | Core-4 |

**Merged windows:** 56,461 @ shape `(N, 100, 6)` = 2 s @ 50 Hz.

| Class | Windows |
|-------|---------|
| standing | 9,122 |
| sitting | 6,650 |
| lying down | 12,424 |
| walking | 28,265 |

**Label mapping (v1):**

- `trotting`, `galloping`, `sniffing` → `walking`
- `lying on chest` → `lying down`
- `body shake` → excluded

Config: [`dog/configs/core4.yaml`](../configs/core4.yaml). Meta: `dog/data/processed/merged_core4_50hz.json`.

Frame-level segments for FilterNet: `dog/data/processed/segments_core4_50hz.npz` (87 dogs).

## Models

| Model | Path | Notes |
|-------|------|-------|
| Hierarchical RF | `train_combined.py` | Current champion on full LOSO (~0.633) |
| CNN1D | `train_baseline.py` | Window-level DL baseline |
| FilterNet ms-C/L | `train_filternet_core4.py` + `filternet_whistle.py` | Many-to-many; falls back to local ms-C/L if Whistle submodule absent |

Optional official FilterNet: see [`third_party/FilterNet/README.md`](../../third_party/FilterNet/README.md).

## Augmentation presets

| Preset | Transforms |
|--------|------------|
| A0 / none | — |
| A1 | Rate jitter 40–50 Hz |
| A2 | Rate jitter + time shift + amplitude + noise + 3D rotation |
| A3 | A2 + class weights |

Implemented in [`dog/src/data/augment_imu.py`](../src/data/augment_imu.py).

## How to run

```bash
# Smoke (fast, few dogs)
bash dog/scripts/13_strong_baseline.sh smoke
bash dog/scripts/14_exp_matrix.sh smoke
bash dog/scripts/15_eval_benchmark.sh smoke

# Full LOSO (server GPU recommended)
bash dog/scripts/13_strong_baseline.sh loso
bash dog/scripts/14_exp_matrix.sh
bash dog/scripts/06_exp_filternet.sh loso

# Deploy FilterNet + stream infer on xiaobu
python dog/src/train_filternet_core4.py --deploy --augment A2 --class-weight --epochs 15
python dog/src/infer_stream_filternet.py \
  --input dataset/xiaobu_2.json \
  --model dog/outputs/filternet/segments_core4_50hz/merged_core4_mscl_deploy.pt
```

## Experiment matrix (E0–E5)

| ID | Model | Augment |
|----|-------|---------|
| E0 | Hierarchical RF | none |
| E1 | CNN1D | none |
| E2 | CNN1D | A2 |
| E3 | FilterNet ms-C/L | none |
| E4 | FilterNet ms-C/L | A2 |
| E5 | FilterNet ms-C/L | A2 + class_weight |

Results: `dog/outputs/experiment_matrix/matrix_summary.json`.

## Product boundary

**Ship with confidence:** static vs dynamic; walking.

**Ship with confidence / smoothing:** standing / sitting / lying down (lab LOSO ~0.6; real collar domain shift expected).

**Do not ship yet:** trot/gallop/sniff as separate classes; eat/excrete; cats.

**Time granularity:** 2 s decision window, 1 s update; FilterNet streams at frame level with 512-sample chunks + 50% overlap Hanning fusion.

## Champion selection rule

1. Prefer highest LOSO macro-F1 among E0–E5.
2. If FilterNet (E4/E5) does not beat RF (E0), keep RF for deployment and use FilterNet for Stage1 static/dynamic streaming only.
