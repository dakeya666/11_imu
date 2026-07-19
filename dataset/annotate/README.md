# IMU + Video Annotator

Web-based tool for aligning xiaobu collar IMU exports with session video and labeling posture segments.

## Install

```bash
pip install -r requirements-annotate.txt
```

Optional: install `ffprobe` (FFmpeg) for accurate video duration.

## Run

```bash
python dataset/annotate/app.py
```

Open **http://127.0.0.1:8765** in your browser.

## Workflow

### 1. Align (对齐)

Drag blue anchor lines on video timeline and IMU chart to the same moment, then click **确认对齐**.

### 2. Annotate (标注)

Click on IMU chart to add a box (non-overlapping), drag edges to adjust, select label, confirm segment.

### 3. Export

Save annotations and export CSV via sidebar buttons.

## Notes

- IMU chart always shows full timeline; playhead syncs with video after alignment.
- Annotation boxes cannot overlap existing segments.
