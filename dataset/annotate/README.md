# IMU + Video Annotator

Streamlit tool for aligning xiaobu collar IMU exports with session video and labeling posture segments.

## Install

```bash
pip install -r requirements-annotate.txt
```

Optional: install `ffprobe` (from FFmpeg) for accurate video duration detection.

## Run

```bash
streamlit run dataset/annotate/app.py -- --json dataset/xiaobu_2.json
```

Open the URL shown in the terminal (default `http://localhost:8501`).

## Workflow

### 1. Load data

- JSON path defaults to `dataset/xiaobu_2.json`
- Matching video `dataset/xiaobu_2.mp4` is auto-detected when present
- Click **加载数据** in the sidebar if you change paths

### 2. Align (对齐)

1. Scrub the **video time** slider to a visible reference moment (e.g. dog starts moving)
2. Click **设为视频锚点**
3. Click the corresponding point on the IMU chart (or use the IMU slider), then **设为 IMU 锚点**
4. Click **确认对齐**

After alignment, video time and IMU playhead are linked via `offset = video_anchor - imu_anchor`.

### 3. Annotate (标注)

- IMU chart x-axis switches to **video time**
- Click twice on the chart to select a segment start/end
- Choose label: `standing`, `sitting`, `lying down`, `walking`
- Click **添加片段**
- Annotations auto-save to `*.annotations.json` via **保存标注**

### 4. Export (导出)

- Preview labeled rows
- **下载 CSV** or **写入磁盘**
- Default output: `dataset/xiaobu_2_labeled.csv`

## Output CSV format

| Column | Description |
|--------|-------------|
| `time` | Video time (seconds, 3 decimal places) |
| `source` | Source JSON path |
| `ax`, `ay`, `az` | Accelerometer (g) |
| `gx`, `gy`, `gz` | Gyroscope (deg/s) |
| `Position` | Label if inside a segment, empty otherwise |

## Files

| File | Role |
|------|------|
| `dataset/annotate/app.py` | Streamlit UI |
| `dataset/annotate/loader.py` | Parse xiaobu JSON (raw g + deg/s) |
| `dataset/annotate/charts.py` | Plotly IMU charts |
| `dataset/annotate/export.py` | CSV export |
| `dataset/annotate/persistence.py` | `*.annotations.json` I/O |
| `dataset/xiaobu_2.annotations.json` | Saved alignment + segments (created on save) |

## Notes

- `st.video` does not report playback position; use the video time **slider** as the primary playhead control.
- Overlapping segments: the later-added label wins at export time (warning shown in UI).
