"""Save and load annotation state (*.annotations.json)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Alignment:
    video_anchor: float = 0.0
    imu_anchor: float = 0.0
    offset: float = 0.0
    confirmed: bool = False

    def recompute_offset(self) -> None:
        self.offset = self.video_anchor - self.imu_anchor


@dataclass
class Segment:
    start_video: float
    end_video: float
    label: str

    def normalized(self) -> Segment:
        start, end = sorted((self.start_video, self.end_video))
        return Segment(start_video=start, end_video=end, label=self.label)


@dataclass
class AnnotationState:
    source_json: str = ""
    source_video: str = ""
    alignment: Alignment = field(default_factory=Alignment)
    segments: list[Segment] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source_json": self.source_json,
            "source_video": self.source_video,
            "alignment": asdict(self.alignment),
            "segments": [asdict(s) for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict) -> AnnotationState:
        align = data.get("alignment", {})
        segments = [Segment(**s) for s in data.get("segments", [])]
        return cls(
            source_json=data.get("source_json", ""),
            source_video=data.get("source_video", ""),
            alignment=Alignment(
                video_anchor=float(align.get("video_anchor", 0.0)),
                imu_anchor=float(align.get("imu_anchor", 0.0)),
                offset=float(align.get("offset", 0.0)),
                confirmed=bool(align.get("confirmed", False)),
            ),
            segments=segments,
        )


def annotations_path(json_path: Path) -> Path:
    return json_path.with_suffix(".annotations.json")


def load_state(json_path: Path) -> AnnotationState | None:
    path = annotations_path(json_path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return AnnotationState.from_dict(data)


def save_state(json_path: Path, state: AnnotationState) -> Path:
    path = annotations_path(json_path)
    path.write_text(
        json.dumps(state.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
