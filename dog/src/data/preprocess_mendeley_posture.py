"""Preprocess Mendeley Dog Posture dataset (mpph6bmn7g / df_raw.csv)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))

from shared.src.data.base_preprocess import split_contiguous_segments, windowize_labeled_stream

POSTURE_CLASSES_5 = [
    "standing",
    "sitting",
    "lying down",
    "walking",
    "body shake",
]

POSTURE_CLASSES_4 = [
    "standing",
    "sitting",
    "lying down",
    "walking",
]

SENSOR_PRESETS = {
    "neck_acc": ["Neck_Acc_X", "Neck_Acc_Y", "Neck_Acc_Z"],
    "neck_6": [
        "Neck_Acc_X", "Neck_Acc_Y", "Neck_Acc_Z",
        "Neck_Gyr_X", "Neck_Gyr_Y", "Neck_Gyr_Z",
    ],
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        c = col.strip()
        cl = c.lower().replace(" ", "_")
        if cl in ("subject", "dog"):
            mapping[col] = "Subject"
        elif cl in ("posture", "position", "label"):
            mapping[col] = "Posture"
        else:
            m = re.match(r"(back|chest|neck)_(acc|gyr|mag)_(x|y|z)", cl)
            if m:
                pos, sensor, axis = m.groups()
                mapping[col] = f"{pos.capitalize()}_{sensor.capitalize()}_{axis.upper()}"
            else:
                m_dot = re.match(r"(back|chest|neck)\.(acc|gyr|mag)\.(x|y|z)", cl)
                if m_dot:
                    pos, sensor, axis = m_dot.groups()
                    mapping[col] = f"{pos.capitalize()}_{sensor.capitalize()}_{axis.upper()}"
    return df.rename(columns=mapping)


def _resolve_data_root(cfg: dict) -> Path:
    return (ROOT / cfg["data_root"]).resolve()


def _dataset_cfg(cfg: dict, name: str) -> dict:
    root = _resolve_data_root(cfg)
    out = dict(cfg[name])
    for k, v in out.items():
        if isinstance(v, str):
            out[k] = v.format(data_root=root)
    return out


def preprocess_posture(
    raw_path: Path,
    sensor_cols: list[str],
    source_hz: int,
    target_hz: int,
    window_sec: float,
    stride_sec: float,
    transition_trim_sec: float,
    class_names: list[str] | None = None,
    exclude_classes: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    class_names = class_names or POSTURE_CLASSES_5
    label_to_id = {n: i for i, n in enumerate(class_names)}
    exclude = {c.strip().lower() for c in (exclude_classes or [])}

    df = pd.read_csv(raw_path, low_memory=False)
    df = _normalize_columns(df)
    missing = [c for c in sensor_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns {missing}; have {list(df.columns)[:15]}...")

    df["Posture"] = df["Posture"].astype(str).str.strip().str.lower()
    df = df[df["Posture"].isin(label_to_id)].copy()
    if exclude:
        df = df[~df["Posture"].isin(exclude)].copy()

    subjects = sorted(df["Subject"].unique())
    subj_to_id = {s: i for i, s in enumerate(subjects)}
    trim = int(transition_trim_sec * source_hz)
    min_seg = int(source_hz * window_sec * 0.5)

    all_x, all_y, all_subj = [], [], []
    for subject in subjects:
        sub_df = df[df["Subject"] == subject].reset_index(drop=True)
        signal = sub_df[sensor_cols].to_numpy(dtype=np.float32)
        labels = sub_df["Posture"].to_numpy()
        timestamps_us = None
        if "Timestamp" in sub_df.columns:
            ts = pd.to_datetime(sub_df["Timestamp"], errors="coerce")
            if ts.notna().all():
                timestamps_us = (ts.astype("int64") // 1000).to_numpy()

        for start, end in split_contiguous_segments(labels, timestamps_us):
            start = min(start + trim, end)
            end = max(end - trim, start)
            if end - start < min_seg:
                continue
            x, y = windowize_labeled_stream(
                signal[start:end], labels[start:end],
                source_hz, target_hz, window_sec, stride_sec, label_to_id,
            )
            if len(x) == 0:
                continue
            all_x.append(x)
            all_y.append(y)
            all_subj.append(np.full(len(x), subj_to_id[subject], dtype=np.int64))

    if not all_x:
        raise RuntimeError("No windows extracted from posture data.")
    return np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_subj), class_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="dog/configs/datasets.yaml")
    parser.add_argument("--sensor", default="neck_acc", choices=list(SENSOR_PRESETS))
    parser.add_argument("--target-hz", type=int, default=None)
    parser.add_argument("--four-class", action="store_true", help="Exclude body shake")
    args = parser.parse_args()

    with (ROOT / args.config).open() as f:
        raw_cfg = yaml.safe_load(f)
    pcfg = _dataset_cfg(raw_cfg, "mendeley_posture")
    raw_path = Path(pcfg["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}")

    target_hz = args.target_hz or pcfg["target_rate_hz"]
    class_names = POSTURE_CLASSES_4 if args.four_class else POSTURE_CLASSES_5
    exclude = ["body shake"] if args.four_class else None
    suffix = "4cls" if args.four_class else "5cls"

    X, y, dog_ids, class_names = preprocess_posture(
        raw_path,
        SENSOR_PRESETS[args.sensor],
        pcfg["sample_rate_hz"],
        target_hz,
        pcfg["window_sec"],
        pcfg["stride_sec"],
        pcfg["transition_trim_sec"],
        class_names=class_names,
        exclude_classes=exclude,
    )
    out_dir = ROOT / pcfg["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.sensor}_{target_hz}hz_{suffix}.npz"
    np.savez_compressed(out_path, X=X, y=y, dog_ids=dog_ids, class_names=np.array(class_names))
    print(f"Saved {len(y)} windows, {len(np.unique(dog_ids))} dogs, {X.shape[2]} ch -> {out_path}")
    for i, name in enumerate(class_names):
        print(f"  {name}: {(y == i).sum()}")


if __name__ == "__main__":
    main()
