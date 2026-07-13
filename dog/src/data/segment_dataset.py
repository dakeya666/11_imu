"""Build frame-level Core-4 segments for FilterNet many-to-many training."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dog.src.data.merge_datasets import BEHAVIOR_TO_CORE4, CORE4, POSTURE_TO_CORE4
from dog.src.data.preprocess_mendeley_behavior import (
    BEHAVIOR_ALIASES,
    COLLAR_CHANNELS,
    discover_export_csvs,
)
from dog.src.data.preprocess_mendeley_posture import _normalize_columns
from shared.src.data.base_preprocess import resample_signal, split_contiguous_segments, zscore_per_segment

POSTURE_SENSOR = [
    "Neck_Acc_X", "Neck_Acc_Y", "Neck_Acc_Z",
    "Neck_Gyr_X", "Neck_Gyr_Y", "Neck_Gyr_Z",
]


@dataclass
class SegmentRecord:
    signal: np.ndarray  # (T, C)
    labels: np.ndarray  # (T,) Core-4 ids, -1 invalid
    dog_id: int
    source: str


def _core4_id(name: str, mapping: dict[str, str | None]) -> int:
    key = str(name).strip().lower()
    mapped = mapping.get(key)
    if mapped is None:
        return -1
    return CORE4.index(mapped)


def load_posture_segments(
    raw_path: Path,
    source_hz: int = 100,
    target_hz: int = 50,
    trim_sec: float = 0.25,
) -> list[SegmentRecord]:
    df = pd.read_csv(raw_path, low_memory=False)
    df = _normalize_columns(df)
    missing = [c for c in POSTURE_SENSOR if c not in df.columns]
    if missing:
        raise KeyError(f"Missing posture columns {missing}")

    df["Posture"] = df["Posture"].astype(str).str.strip().str.lower()
    subjects = sorted(df["Subject"].unique())
    subj_to_id = {s: i for i, s in enumerate(subjects)}
    trim = int(trim_sec * source_hz)
    min_len = int(source_hz * 0.5)
    segments: list[SegmentRecord] = []

    for subject in subjects:
        sub = df[df["Subject"] == subject].reset_index(drop=True)
        sid = subj_to_id[subject]
        sig = sub[POSTURE_SENSOR].to_numpy(dtype=np.float32)
        raw_labels = sub["Posture"].to_numpy()
        frame_ids = np.array([_core4_id(l, POSTURE_TO_CORE4) for l in raw_labels])

        for start, end in split_contiguous_segments(raw_labels):
            s = min(start + trim, end)
            e = max(end - trim, s)
            if e - s < min_len:
                continue
            chunk_sig = sig[s:e]
            chunk_lab = frame_ids[s:e]
            if (chunk_lab >= 0).sum() < min_len:
                continue
            chunk_sig = resample_signal(chunk_sig, source_hz, target_hz)
            src_idx = np.linspace(0, len(chunk_lab) - 1, len(chunk_sig)).astype(int)
            chunk_lab = chunk_lab[src_idx]
            chunk_sig = zscore_per_segment(chunk_sig)
            segments.append(SegmentRecord(chunk_sig, chunk_lab.astype(np.int64), sid, "mpph"))

    return segments


def _normalize_behavior_label(label: str) -> str | None:
    key = str(label).strip().lower()
    return BEHAVIOR_ALIASES.get(key, key)


def load_behavior_segments(
    export_dir: Path,
    source_hz: int = 100,
    target_hz: int = 50,
    trim_sec: float = 0.25,
) -> list[SegmentRecord]:
    export_dir = Path(export_dir)
    if not (export_dir / "manifest.json").exists():
        discover_export_csvs(export_dir)
    manifest = json.loads((export_dir / "manifest.json").read_text())
    files = manifest.get("files", [])
    trim = int(trim_sec * source_hz)
    min_len = int(source_hz * 0.5)
    segments: list[SegmentRecord] = []

    for fname in files:
        csv_path = export_dir / fname
        if not csv_path.exists():
            continue
        parts = csv_path.stem.split("_")
        dog_id = int(parts[1]) if len(parts) > 1 else 0

        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        sig = df[COLLAR_CHANNELS].values.astype(np.float32)
        raw = df["behavior"].astype(str).str.strip().str.lower().values
        norm = [_normalize_behavior_label(l) or "" for l in raw]
        frame_ids = np.array([_core4_id(l, BEHAVIOR_TO_CORE4) if l else -1 for l in norm])

        for start, end in split_contiguous_segments(np.array(norm)):
            s = min(start + trim, end)
            e = max(end - trim, s)
            if e - s < min_len:
                continue
            chunk_sig = sig[s:e]
            chunk_lab = frame_ids[s:e]
            if (chunk_lab >= 0).sum() < min_len:
                continue
            chunk_sig = resample_signal(chunk_sig, source_hz, target_hz)
            src_idx = np.linspace(0, len(chunk_lab) - 1, len(chunk_sig)).astype(int)
            chunk_lab = chunk_lab[src_idx]
            chunk_sig = zscore_per_segment(chunk_sig)
            segments.append(SegmentRecord(chunk_sig, chunk_lab.astype(np.int64), dog_id + 10_000, "vxhx"))

    return segments


def build_segment_cache(
    posture_raw: Path,
    behavior_export: Path,
    out_path: Path,
) -> dict:
    segs = load_posture_segments(posture_raw) + load_behavior_segments(behavior_export)
    if not segs:
        raise RuntimeError("No segments built.")

    # Offset vxhx dog ids to avoid collision with mpph subject ids
    dog_map: dict[tuple[str, int], int] = {}
    next_id = 0
    signals, labels, lengths, dog_ids, sources = [], [], [], [], []

    for seg in segs:
        key = (seg.source, seg.dog_id)
        if key not in dog_map:
            dog_map[key] = next_id
            next_id += 1
        did = dog_map[key]
        signals.append(seg.signal.astype(np.float32))
        labels.append(seg.labels.astype(np.int64))
        lengths.append(len(seg.labels))
        dog_ids.append(did)
        sources.append(seg.source)

    max_len = max(lengths)
    n = len(segs)
    c = signals[0].shape[1]
    X = np.zeros((n, max_len, c), dtype=np.float32)
    Y = np.full((n, max_len), -1, dtype=np.int64)
    for i, (sig, lab) in enumerate(zip(signals, labels)):
        t = len(lab)
        X[i, :t] = sig
        Y[i, :t] = lab

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X,
        Y=Y,
        lengths=np.array(lengths, dtype=np.int64),
        dog_ids=np.array(dog_ids, dtype=np.int64),
        sources=np.array(sources),
        class_names=np.array(CORE4),
    )
    meta = {
        "n_segments": n,
        "n_dogs": int(len(np.unique(dog_ids))),
        "max_len": int(max_len),
        "class_names": CORE4,
        "per_class_frames": {
            CORE4[i]: int((Y[Y >= 0] == i).sum()) for i in range(len(CORE4))
        },
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def load_segment_cache(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    data = np.load(path, allow_pickle=True)
    return (
        data["X"],
        data["Y"],
        data["lengths"],
        data["dog_ids"],
        list(data["class_names"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--posture-raw", default="dog/data/MendeleyData/df_raw.csv")
    parser.add_argument("--behavior-export", default="dog/data/csv")
    parser.add_argument("--output", default="dog/data/processed/segments_core4_50hz.npz")
    args = parser.parse_args()

    meta = build_segment_cache(
        ROOT / args.posture_raw,
        ROOT / args.behavior_export,
        ROOT / args.output,
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
