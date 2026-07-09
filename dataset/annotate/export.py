"""Export annotated IMU stream to CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dataset.annotate.loader import AnnotationStream, imu_to_video_time
from dataset.annotate.persistence import Segment


def _label_for_time(video_t: float, segments: list[Segment]) -> str:
    """Later segments win on overlap."""
    label = ""
    for seg in segments:
        if seg.start_video <= video_t < seg.end_video:
            label = seg.label
    return label


def build_labeled_dataframe(
    stream: AnnotationStream,
    segments: list[Segment],
    offset: float,
    source: str,
) -> pd.DataFrame:
    video_times = imu_to_video_time(stream.timestamps, offset)
    positions = [_label_for_time(float(t), segments) for t in video_times]

    df = pd.DataFrame(
        {
            "time": np.round(video_times, 3),
            "source": source,
            "ax": stream.signal[:, 0],
            "ay": stream.signal[:, 1],
            "az": stream.signal[:, 2],
            "gx": stream.signal[:, 3],
            "gy": stream.signal[:, 4],
            "gz": stream.signal[:, 5],
            "Position": positions,
        }
    )
    return df


def export_csv(
    stream: AnnotationStream,
    segments: list[Segment],
    offset: float,
    source: str,
    out_path: Path | None = None,
) -> str:
    df = build_labeled_dataframe(stream, segments, offset, source)
    csv_text = df.to_csv(index=False)
    if out_path is not None:
        out_path = out_path.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(csv_text, encoding="utf-8")
    return csv_text


def default_csv_path(json_path: Path) -> Path:
    return json_path.with_name(f"{json_path.stem}_labeled.csv")


def overlap_warnings(segments: list[Segment]) -> list[str]:
    warnings: list[str] = []
    ordered = sorted(segments, key=lambda s: s.start_video)
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        if a.end_video > b.start_video:
            warnings.append(
                f"Overlap: [{a.start_video:.2f},{a.end_video:.2f}] "
                f"and [{b.start_video:.2f},{b.end_video:.2f}] "
                f"(later label '{b.label}' wins)"
            )
    return warnings
