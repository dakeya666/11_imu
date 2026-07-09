# Private 6-axis collar data collection protocol (Stage 4)

## Goal

Close the gap for **lying down** recall and future **eat / sniff / excrete** behaviors not covered by public lab datasets.

## Hardware

- Collar-mounted **6-axis IMU** (acc + gyro), **50 Hz**
- Optional: phone video for label alignment (720p, synced clock)

## Subjects

- Start: **5 dogs**, ≥30 min/session each
- Breeds/sizes: mix small/medium/large when possible

## Priority labels (v1)

| Level | Labels |
|-------|--------|
| L0 | static / dynamic |
| L1-static | stand / sit / lie (include side-lie, chest-lie) |
| L1-dynamic | walk / run / sniff |

## Session protocol

1. Fit collar, verify 50 Hz stream and orientation (forward = +X documented per device).
2. Record 10 min **home routine** (unscripted).
3. Script blocks (2 min each): stand, sit, lie (multiple postures), walk, sniff treat.
4. Mark timestamps in app/CSV: `dog_id, t_start, t_end, label_l0, label_l1`.

## File layout

```
dog/data/private/{dog_id}/
  imu_50hz.csv      # timestamp_ms, ax,ay,az,gx,gy,gz
  labels.csv        # t_start, t_end, label_l0, label_l1
  video.mp4         # optional
```

## Quality checks

- No segment < 2 s for static labels
- Trim 1 s around transitions (match public pipeline)
- Minimum per class: **50 windows** before including in training

## Ethics

- Owner consent; no distress procedures
- Follow local animal ethics if institutional

## Integration

```bash
python dog/src/data/preprocess_private.py --raw-dir dog/data/private/{dog_id}
python dog/src/train_hierarchical.py --data dog/data/processed/private_merged.npz --loso
```
