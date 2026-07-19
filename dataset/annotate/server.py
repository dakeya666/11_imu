"""FastAPI server for IMU + video annotation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.annotate.export import export_csv
from dataset.annotate.loader import LABELS, guess_video_path, load_annotation_stream
from dataset.annotate.persistence import AnnotationState, Segment, load_state, save_state

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DATASET = ROOT / "dataset"
_LOG_PATH = ROOT / ".cursor" / "debug-52f9b5.log"


def _dbg(hypothesis_id: str, location: str, message: str, data: dict, run_id: str = "startup") -> None:
    entry = {
        "sessionId": "52f9b5",
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
        "runId": run_id,
    }
    try:
        with _LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def _video_duration_sec(path: Path) -> float | None:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        val = float(out.strip())
        return val if val > 0 else None
    except Exception:
        return None


def _safe_path(path: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise HTTPException(404, f"File not found: {path}")
    try:
        resolved.relative_to(ROOT)
    except ValueError as exc:
        raise HTTPException(403, "Path outside workspace") from exc
    return resolved


class AlignmentPayload(BaseModel):
    video_anchor: float = 0.0
    imu_anchor: float = 0.0
    offset: float = 0.0
    confirmed: bool = False


class SegmentPayload(BaseModel):
    start_video: float
    end_video: float
    label: str


class SavePayload(BaseModel):
    source_json: str
    source_video: str = ""
    alignment: AlignmentPayload
    segments: list[SegmentPayload]


def create_app(dataset_dir: Path = DEFAULT_DATASET) -> FastAPI:
    app = FastAPI(title="IMU Video Annotator")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/files")
    def list_files() -> dict:
        files = sorted(dataset_dir.glob("*.json"))
        return {
            "files": [
                {
                    "json": str(f.relative_to(ROOT)),
                    "name": f.stem,
                    "has_video": guess_video_path(f) is not None,
                    "has_annotations": load_state(f) is not None,
                }
                for f in files
            ]
        }

    @app.get("/api/session")
    def get_session(json: str = Query(..., description="Path to xiaobu JSON")) -> dict:
        json_path = _safe_path(json)
        stream = load_annotation_stream(json_path)
        video_path = guess_video_path(json_path)
        video_duration = _video_duration_sec(video_path) if video_path else None
        if video_duration is None:
            video_duration = max(float(stream.timestamps[-1]) + 60.0, 60.0)

        saved = load_state(json_path)
        if saved:
            alignment = saved.alignment
            segments = saved.segments
            source_video = saved.source_video
        else:
            from dataset.annotate.persistence import Alignment

            alignment = Alignment()
            segments = []
            source_video = str(video_path) if video_path else ""

        t = stream.timestamps.tolist()
        sig = stream.signal
        return {
            "source_json": str(json_path.relative_to(ROOT)),
            "source_video": source_video or (str(video_path.relative_to(ROOT)) if video_path else ""),
            "labels": LABELS,
            "imu": {
                "t": t,
                "ax": sig[:, 0].tolist(),
                "ay": sig[:, 1].tolist(),
                "az": sig[:, 2].tolist(),
                "gx": sig[:, 3].tolist(),
                "gy": sig[:, 4].tolist(),
                "gz": sig[:, 5].tolist(),
                "duration": float(stream.timestamps[-1]) if len(t) else 0.0,
                "meta": stream.meta,
            },
            "video": {
                "url": f"/api/media?path={video_path.relative_to(ROOT)}" if video_path else None,
                "duration": video_duration,
            },
            "alignment": {
                "video_anchor": alignment.video_anchor,
                "imu_anchor": alignment.imu_anchor,
                "offset": alignment.offset,
                "confirmed": alignment.confirmed,
            },
            "segments": [
                {"start_video": s.start_video, "end_video": s.end_video, "label": s.label}
                for s in segments
            ],
        }

    @app.post("/api/session/save")
    def save_session(payload: SavePayload) -> dict:
        json_path = _safe_path(payload.source_json)
        from dataset.annotate.persistence import Alignment

        alignment = Alignment(
            video_anchor=payload.alignment.video_anchor,
            imu_anchor=payload.alignment.imu_anchor,
            offset=payload.alignment.offset,
            confirmed=payload.alignment.confirmed,
        )
        segments = [
            Segment(s.start_video, s.end_video, s.label).normalized()
            for s in payload.segments
        ]
        state = AnnotationState(
            source_json=payload.source_json,
            source_video=payload.source_video,
            alignment=alignment,
            segments=segments,
        )
        out = save_state(json_path, state)
        return {"saved": str(out.relative_to(ROOT))}

    @app.get("/api/session/export")
    def export_session(json: str = Query(...)) -> PlainTextResponse:
        json_path = _safe_path(json)
        stream = load_annotation_stream(json_path)
        saved = load_state(json_path)
        if not saved or not saved.alignment.confirmed:
            raise HTTPException(400, "Alignment not confirmed; save annotations first")
        csv_text = export_csv(
            stream,
            saved.segments,
            saved.alignment.offset,
            str(json_path.relative_to(ROOT)),
        )
        return PlainTextResponse(csv_text, media_type="text/csv")

    @app.get("/api/media")
    def serve_media(path: str = Query(...)) -> FileResponse:
        file_path = _safe_path(path)
        if file_path.suffix.lower() not in {".mp4", ".webm", ".mov"}:
            raise HTTPException(400, "Unsupported media type")
        return FileResponse(file_path)

    if not STATIC_DIR.is_dir():
        _dbg("H2", "server.py:create_app", "static dir missing", {"static_dir": str(STATIC_DIR)})
        raise FileNotFoundError(f"Static assets not found: {STATIC_DIR}")

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="IMU + video annotator server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    args = parser.parse_args()

    dataset_dir = Path(args.dataset).expanduser().resolve()
    _dbg(
        "H1",
        "server.py:main",
        "starting annotator server",
        {
            "host": args.host,
            "port": args.port,
            "static_exists": STATIC_DIR.is_dir(),
            "dataset": str(dataset_dir),
            "root_on_path": str(ROOT) in sys.path,
        },
        run_id="post-fix",
    )
    app = create_app(dataset_dir)
    print(f"Annotator: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
