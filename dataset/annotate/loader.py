"""Load xiaobu JSON IMU streams for annotation (raw g + deg/s)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dog.src.data.parse_xiaobu_json import XiaobuStream, load_xiaobu_json

LABELS = ["standing", "sitting", "lying down", "walking"]


@dataclass
class AnnotationStream:
    timestamps: np.ndarray  # seconds from first sample
    signal: np.ndarray  # (T, 6) ax,ay,az,gx,gy,gz in g + deg/s
    meta: dict


def load_annotation_stream(path: Path) -> AnnotationStream:
    """Parse xiaobu JSON (IMCK -> IMU1) and return raw device units (g + deg/s)."""
    stream: XiaobuStream = load_xiaobu_json(path.expanduser().resolve())
    return AnnotationStream(
        timestamps=stream.timestamps,
        signal=stream.signal,
        meta=stream.meta,
    )


def guess_video_path(json_path: Path) -> Path | None:
    """Return sibling .mp4 with same stem if it exists."""
    candidate = json_path.with_suffix(".mp4")
    return candidate if candidate.is_file() else None


def imu_to_video_time(imu_t: float, offset: float) -> float:
    return imu_t + offset


def video_to_imu_time(video_t: float, offset: float) -> float:
    return video_t - offset
