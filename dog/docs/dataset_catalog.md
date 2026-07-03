# Dog IMU Public Dataset Catalog

Last updated: 2026-06-12

## Tier A — Primary (download first)

### 1. Dog Posture Recognition (Mendeley mpph6bmn7g)

| Field | Value |
|-------|-------|
| DOI | [10.17632/mpph6bmn7g.1](https://data.mendeley.com/datasets/mpph6bmn7g/1) |
| Dogs | 42 |
| Sensors | Neck / back / chest ActiGraph GT9X (acc + gyro + mag) |
| Rate | 100 Hz |
| Labels | Standing, Sitting, Lying down, Walking, Body shake (+ static/dynamic) |
| Local path | `dog/data/MendeleyData/df_raw.csv` |
| Cite | Mendeley dataset page + associated UCC publications |

**Download**: Mendeley → Download All → extract `df_raw.csv` (~GB scale). Verify file is complete (not `.crdownload`).

**Reference code**: [mmarcato/dog_posture](https://github.com/mmarcato/dog_posture)

### 2. Movement Sensor Dog Behavior (Mendeley vxhx934tbn)

| Field | Value |
|-------|-------|
| DOI | [10.17632/vxhx934tbn.3](https://data.mendeley.com/datasets/vxhx934tbn/3) |
| Dogs | 45 |
| Sensors | Collar + harness (acc + gyro) |
| Rate | 100 Hz |
| Labels | galloping, lying on chest, sitting, sniffing, standing, trotting, walking |
| Local path | `dog/data/vxhx934tbn/` |
| Cite | Vehkaoja et al., Data in Brief 2022; Kumpulainen et al., Applied Animal Behaviour Science 2021 |

Includes MATLAB baseline scripts (LDA, QDA, SVM, decision tree, LOSO).

---

## Tier B — Supplementary (collar-aligned)

### 3. Assistance Dog Tricks (Figshare 20459367)

| Field | Value |
|-------|-------|
| DOI | [10.6084/m9.figshare.20459367](https://doi.org/10.6084/m9.figshare.20459367) |
| Dogs | 11 |
| Sensor | Neck collar AX3 (acc only) |
| Rate | 12.5 Hz |
| Labels | sit, stand, spin cw/ccw, jump, rollover, etc. |
| Local path | `dog/data/figshare/tricks/` |

### 4. Spin Alert Collar (Figshare 30022441)

| Field | Value |
|-------|-------|
| DOI | [10.6084/m9.figshare.30022441](https://doi.org/10.6084/m9.figshare.30022441) |
| Dogs | 6 |
| Sensor | Smart collar IMU (acc + gyro) |
| Rate | **50 Hz** (FilterNet-aligned) |
| Labels | spin events (135 instances) |
| Local path | `dog/data/figshare/spin/` |

---

## Tier N — Not public

| Dataset | Notes |
|---------|-------|
| Whistle / Pet Insight | Chambers et al. Animals 2021 training data; 2217+ dogs; **not released** |
| Uijl et al. 2018 | Referenced by Whistle work; difficult to obtain |

---

## Harmonized Core-5 labels

| Unified | mpph6bmn7g | vxhx934tbn (collar) | figshare tricks | figshare spin |
|---------|------------|---------------------|-----------------|---------------|
| stand | Standing | standing | stand | — |
| sit | Sitting | sitting | sit | — |
| lie | Lying down | lying on chest | — | — |
| walk | Walking | walking | — | — |
| shake_spin | Body shake | — | spin_* | spin |

Extended: trot, gallop, sniff (vxhx934tbn only).

---

## Manual download checklist

- [ ] `dog/data/MendeleyData/df_raw.csv` — full file, not partial download
- [ ] `dog/data/vxhx934tbn/` — full Mendeley archive
- [ ] `dog/data/figshare/tricks/` — optional
- [ ] `dog/data/figshare/spin/` — optional (recommended for FilterNet 50 Hz)

After download, run preprocess scripts (once implemented):

```bash
bash dog/scripts/01_preprocess_all.sh
```
