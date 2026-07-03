"""Preprocess vxhx934tbn DogMoveData.mat behavior dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))

from shared.src.data.base_preprocess import split_contiguous_segments, windowize_labeled_stream

BEHAVIOR_CLASSES = [
    "standing",
    "sitting",
    "lying on chest",
    "walking",
    "trotting",
    "galloping",
    "sniffing",
]
LABEL_TO_ID = {n: i for i, n in enumerate(BEHAVIOR_CLASSES)}


def _resolve_data_root(cfg: dict) -> Path:
    return (ROOT / cfg["data_root"]).resolve()


def _dataset_cfg(cfg: dict, name: str) -> dict:
    root = _resolve_data_root(cfg)
    out = dict(cfg[name])
    for k, v in out.items():
        if isinstance(v, str):
            out[k] = v.format(data_root=root)
    return out


def _mat_field(obj, name: str):
    if hasattr(obj, name):
        return getattr(obj, name)
    if isinstance(obj, np.ndarray) and obj.dtype.names and name in obj.dtype.names:
        return obj[name]
    return None


def extract_from_mat(mat_path: Path) -> list[tuple[np.ndarray, np.ndarray, int, str]]:
    """Return list of (signal[T,C], labels[T], dog_id, sensor_name)."""
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    if "DogMoveData" not in mat:
        raise KeyError(f"DogMoveData not in {mat_path}; keys={list(mat.keys())}")

    root = mat["DogMoveData"]
    records = []
    # Structure: array of structs with DogID, Sensor, Acc/Gyr, Labels, etc.
    entries = root if isinstance(root, np.ndarray) else [root]
    if entries.dtype == object or isinstance(entries, np.ndarray):
        flat = entries.ravel().tolist()
    else:
        flat = [entries]

    for idx, item in enumerate(flat):
        try:
            dog_id = int(_mat_field(item, "DogID") or idx)
            sensor = str(_mat_field(item, "Sensor") or "unknown")
            labels_raw = _mat_field(item, "Labels") or _mat_field(item, "Behavior")
            acc = _mat_field(item, "Acc")
            if acc is None:
                continue
            acc = np.asarray(acc, dtype=np.float32)
            if acc.ndim != 2 or acc.shape[1] != 3:
                continue
            if labels_raw is None:
                continue
            labels = np.array([str(l).strip().lower() for l in np.asarray(labels_raw).ravel()])
            records.append((acc, labels, dog_id, sensor))
        except Exception:
            continue
    return records


def preprocess_behavior(
    mat_path: Path,
    source_hz: int,
    target_hz: int,
    window_sec: float,
    stride_sec: float,
    transition_trim_sec: float,
    sensor_filter: str = "collar",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    records = extract_from_mat(mat_path)
    if not records:
        raise RuntimeError(f"No records parsed from {mat_path}")

    trim = int(transition_trim_sec * source_hz)
    min_seg = int(source_hz * window_sec * 0.5)
    all_x, all_y, all_subj = [], [], []
    dog_ids_seen: dict[int, int] = {}

    for acc, labels, dog_id, sensor in records:
        if sensor_filter.lower() not in sensor.lower():
            continue
        if dog_id not in dog_ids_seen:
            dog_ids_seen[dog_id] = len(dog_ids_seen)
        sid = dog_ids_seen[dog_id]
        labels = np.array([l if l in LABEL_TO_ID else "" for l in labels])
        mask = np.array([l in LABEL_TO_ID for l in labels])
        if mask.sum() < min_seg:
            continue
        acc = acc[mask]
        labels = labels[mask]

        for start, end in split_contiguous_segments(labels):
            start = min(start + trim, end)
            end = max(end - trim, start)
            if end - start < min_seg:
                continue
            x, y = windowize_labeled_stream(
                acc[start:end], labels[start:end],
                source_hz, target_hz, window_sec, stride_sec, LABEL_TO_ID,
            )
            if len(x) == 0:
                continue
            all_x.append(x)
            all_y.append(y)
            all_subj.append(np.full(len(x), sid, dtype=np.int64))

    if not all_x:
        raise RuntimeError("No behavior windows extracted; check .mat structure or sensor filter.")
    return np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_subj), BEHAVIOR_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="dog/configs/datasets.yaml")
    parser.add_argument("--sensor", default="collar")
    args = parser.parse_args()

    with (ROOT / args.config).open() as f:
        raw_cfg = yaml.safe_load(f)
    bcfg = _dataset_cfg(raw_cfg, "mendeley_behavior")
    mat_path = Path(bcfg["raw_mat"])
    if not mat_path.exists():
        raise FileNotFoundError(f"Missing {mat_path}")

    X, y, dog_ids, class_names = preprocess_behavior(
        mat_path, bcfg["sample_rate_hz"], bcfg["target_rate_hz"],
        bcfg["window_sec"], bcfg["stride_sec"], bcfg["transition_trim_sec"],
        sensor_filter=args.sensor,
    )
    out_dir = ROOT / bcfg["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.sensor}_{bcfg['target_rate_hz']}hz.npz"
    np.savez_compressed(out_path, X=X, y=y, dog_ids=dog_ids, class_names=np.array(class_names))
    print(f"Saved {len(y)} windows, {len(np.unique(dog_ids))} dogs -> {out_path}")


if __name__ == "__main__":
    main()
