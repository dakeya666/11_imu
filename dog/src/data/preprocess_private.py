"""Preprocess private collar CSV sessions into merged npz for hierarchical training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from shared.src.data.base_preprocess import split_contiguous_segments, windowize_labeled_stream

PRIVATE_CLASSES = ["standing", "sitting", "lying down", "walking"]
LABEL_TO_ID = {n: i for i, n in enumerate(PRIVATE_CLASSES)}


def _load_session(imu_path: Path, labels_path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(imu_path)
    cols = {c.lower(): c for c in df.columns}
    acc = df[[cols.get("ax", "ax"), cols.get("ay", "ay"), cols.get("az", "az")]].values.astype(np.float32)
    if all(k in cols for k in ("gx", "gy", "gz")):
        gyr = df[[cols["gx"], cols["gy"], cols["gz"]]].values.astype(np.float32)
        sig = np.concatenate([acc, gyr], axis=1)
    else:
        sig = acc

    if labels_path and labels_path.exists():
        lab = pd.read_csv(labels_path)
        labels = np.array([""] * len(sig), dtype=object)
        tcol = "timestamp_ms" if "timestamp_ms" in df.columns else df.columns[0]
        t = df[tcol].values.astype(np.int64)
        for _, row in lab.iterrows():
            mask = (t >= row["t_start"]) & (t < row["t_end"])
            labels[mask] = str(row.get("label_l1", row.get("label", ""))).strip().lower()
    else:
        if "label_l1" in df.columns:
            labels = df["label_l1"].astype(str).str.strip().str.lower().values
        else:
            raise ValueError(f"No labels for {imu_path}; provide labels.csv or label_l1 column")
    return sig, labels


def preprocess_private(
    raw_dir: Path,
    source_hz: int,
    target_hz: int,
    window_sec: float,
    stride_sec: float,
    transition_trim_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    sessions = sorted(raw_dir.glob("**/imu_50hz.csv"))
    if not sessions:
        raise FileNotFoundError(f"No imu_50hz.csv under {raw_dir}")

    trim = int(transition_trim_sec * source_hz)
    min_seg = int(source_hz * window_sec * 0.5)
    all_x, all_y, all_subj = [], [], []
    dog_map: dict[str, int] = {}

    for imu_path in sessions:
        dog_id = imu_path.parent.name
        if dog_id not in dog_map:
            dog_map[dog_id] = len(dog_map)
        sid = dog_map[dog_id]
        labels_path = imu_path.parent / "labels.csv"
        sig, labels = _load_session(imu_path, labels_path if labels_path.exists() else None)

        for start, end in split_contiguous_segments(labels):
            start = min(start + trim, end)
            end = max(end - trim, start)
            if end - start < min_seg:
                continue
            seg_labels = labels[start:end]
            seg_sig = sig[start:end]
            x, y = windowize_labeled_stream(
                seg_sig, seg_labels, source_hz, target_hz, window_sec, stride_sec, LABEL_TO_ID,
            )
            if len(x) == 0:
                continue
            all_x.append(x)
            all_y.append(y)
            all_subj.append(np.full(len(x), sid, dtype=np.int64))

    if not all_x:
        raise RuntimeError("No private windows extracted; check labels and segment lengths.")
    return np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_subj), PRIVATE_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="dog/data/private")
    parser.add_argument("--output", default="dog/data/processed/private_merged.npz")
    parser.add_argument("--source-hz", type=int, default=50)
    parser.add_argument("--target-hz", type=int, default=50)
    args = parser.parse_args()

    raw_dir = ROOT / args.raw_dir
    X, y, dog_ids, class_names = preprocess_private(
        raw_dir, args.source_hz, args.target_hz, 2.0, 1.0, 1.0,
    )
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, dog_ids=dog_ids, class_names=np.array(class_names))
    print(f"Saved {len(y)} windows -> {out}")


if __name__ == "__main__":
    main()
