"""Load xiaobu JSON IMU streams for annotation (raw g + deg/s)."""

from __future__ import annotations

import base64
import json
import struct
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TAIL_BYTES = 24
PRIMARY_SEQ = 0

LABELS = ["standing", "sitting", "lying down", "walking"]


@dataclass
class AnnotationStream:
    timestamps: np.ndarray  # seconds from first sample
    signal: np.ndarray  # (T, 6) ax,ay,az,gx,gy,gz in g + deg/s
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


def load_annotation_stream(path: Path) -> AnnotationStream:
    """Parse xiaobu JSON and return raw device units (g + deg/s)."""
    path = path.expanduser().resolve()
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

    duration = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    meta = {
        "source": str(path),
        "n_packets": len(rows),
        "duration_sec": duration,
        "approx_hz": len(rows) / max(duration, 1e-6),
        "device_sn": doc.get("device_sn"),
        "exported_at": doc.get("exported_at"),
    }
    return AnnotationStream(timestamps=timestamps, signal=signal, meta=meta)


def guess_video_path(json_path: Path) -> Path | None:
    """Return sibling .mp4 with same stem if it exists."""
    candidate = json_path.with_suffix(".mp4")
    return candidate if candidate.is_file() else None


def imu_to_video_time(imu_t: float, offset: float) -> float:
    return imu_t + offset


def video_to_imu_time(video_t: float, offset: float) -> float:
    return video_t - offset
