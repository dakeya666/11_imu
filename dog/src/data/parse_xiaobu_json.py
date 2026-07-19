"""Parse xiaobu collar IMU export (IMCK chunks -> IMU1 batches @ ~20-50 Hz)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dog.src.data.imck_parser import parse_xiaobu_imck_json


@dataclass
class XiaobuStream:
    timestamps: np.ndarray  # float seconds from start
    signal: np.ndarray  # (T, 6) acc_xyz (g) + gyr_xyz (dps)
    meta: dict


def load_xiaobu_json(path: Path, scale_acc_to_ms2: bool = False) -> XiaobuStream:
    """Load xiaobu_*.json: reassemble IMCK -> IMU1, expand to per-sample 6-axis stream."""
    t, signal, meta, warnings = parse_xiaobu_imck_json(path, scale_acc_to_ms2=scale_acc_to_ms2)
    if warnings:
        meta["warnings"] = warnings[:20]

    doc = json.loads(path.read_text(encoding="utf-8"))
    meta.update({
        "device_sn": doc.get("device_sn"),
        "exported_at": doc.get("exported_at"),
        "parser": "imck_imu1",
    })
    return XiaobuStream(timestamps=t, signal=signal, meta=meta)


def resample_stream(
    stream: XiaobuStream,
    target_hz: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample parsed stream to uniform target_hz (linear interp)."""
    t = stream.timestamps
    x = stream.signal
    if len(t) < 2:
        raise ValueError("Need at least 2 samples to resample.")

    duration = t[-1] - t[0]
    if duration <= 0:
        raise ValueError("Non-positive stream duration.")

    n_out = max(int(round(duration * target_hz)) + 1, len(t))
    t_uniform = np.linspace(t[0], t[-1], n_out, dtype=np.float64)

    out = np.zeros((n_out, x.shape[1]), dtype=np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(t_uniform, t, x[:, c])

    return t_uniform, out


def windowize_stream(
    signal: np.ndarray,
    timestamps: np.ndarray,
    target_hz: int,
    window_sec: float = 2.0,
    stride_sec: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows (N, T, 6) + window center times."""
    from shared.src.data.base_preprocess import window_indices, zscore_per_window

    win = int(window_sec * target_hz)
    stride = max(1, int(stride_sec * target_hz))
    idxs = window_indices(len(signal), win, stride)
    if not idxs:
        raise ValueError(f"Signal too short for {window_sec}s window at {target_hz}Hz.")

    X, centers = [], []
    for start, end in idxs:
        chunk = zscore_per_window(signal[start:end])
        X.append(chunk)
        centers.append(timestamps[min(start + win // 2, len(timestamps) - 1)])

    return np.stack(X).astype(np.float32), np.array(centers, dtype=np.float64)
