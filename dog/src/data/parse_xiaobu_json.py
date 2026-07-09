"""Parse xiaobu collar IMU export (KCMI base64 JSON frames)."""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

# Each seq=0 packet ends with 6 floats: acc_xyz, gyr_xyz (device units, ~g + deg/s)
TAIL_BYTES = 24
PRIMARY_SEQ = 0


@dataclass
class XiaobuStream:
    timestamps: np.ndarray  # float seconds from start
    signal: np.ndarray  # (T, 6) acc_xyz + gyr_xyz
    meta: dict


def _parse_received_at(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _tail_six_floats(raw: bytes) -> tuple[float, ...] | None:
    if len(raw) < TAIL_BYTES:
        return None
    vals = struct.unpack_from("<6f", raw, len(raw) - TAIL_BYTES)
    if any(v != v or abs(v) > 500 for v in vals):
        return None
    acc_mag = float(np.linalg.norm(vals[:3]))
    if acc_mag < 0.05 or acc_mag > 30:
        return None
    return vals


def load_xiaobu_json(path: Path) -> XiaobuStream:
    """Load xiaobu_*.json and extract 6-axis stream from KCMI packets."""
    doc = json.loads(path.read_text())
    frames = doc.get("frames", [])
    if not frames:
        raise ValueError(f"No frames in {path}")

    rows: list[tuple[datetime, np.ndarray]] = []
    for fr in frames:
        raw = base64.b64decode(fr["base64"])
        if len(raw) < 12:
            continue
        seq = struct.unpack_from("<I", raw, 8)[0] >> 16
        if seq != PRIMARY_SEQ:
            continue
        vals = _tail_six_floats(raw)
        if vals is None:
            continue
        t = _parse_received_at(fr["received_at"])
        rows.append((t, np.array(vals, dtype=np.float32)))

    if not rows:
        raise ValueError("No valid IMU samples parsed; check KCMI packet format.")

    rows.sort(key=lambda x: x[0])
    t0 = rows[0][0]
    timestamps = np.array([(t - t0).total_seconds() for t, _ in rows], dtype=np.float64)
    signal = np.stack([v for _, v in rows], axis=0)

    # Acc often in g; scale to m/s^2-ish for closer match to Mendeley ActiGraph
    signal = signal.copy()
    signal[:, :3] *= 9.81

    meta = {
        "source": str(path),
        "n_packets": len(rows),
        "duration_sec": float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0,
        "approx_hz": len(rows) / max(timestamps[-1], 1e-6),
        "device_sn": doc.get("device_sn"),
        "exported_at": doc.get("exported_at"),
    }
    return XiaobuStream(timestamps=timestamps, signal=signal, meta=meta)


def resample_stream(
    stream: XiaobuStream,
    target_hz: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample irregular/low-rate stream to uniform target_hz."""
    t = stream.timestamps
    x = stream.signal
    if len(t) < 2:
        raise ValueError("Need at least 2 samples to resample.")

    duration = t[-1] - t[0]
    if duration <= 0:
        duration = (len(t) - 1) / max(stream.meta.get("approx_hz", 1.0), 1.0)

    n_out = max(int(round(duration * target_hz)) + 1, len(t))
    t_uniform = np.linspace(t[0], t[0] + duration, n_out, dtype=np.float64)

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
