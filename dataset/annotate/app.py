#!/usr/bin/env python3
"""Streamlit IMU + video annotation tool for xiaobu collar exports."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_plotly_events import plotly_events

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.annotate.charts import build_imu_figure
from dataset.annotate.export import (
    build_labeled_dataframe,
    default_csv_path,
    export_csv,
    overlap_warnings,
)
from dataset.annotate.loader import (
    LABELS,
    AnnotationStream,
    guess_video_path,
    load_annotation_stream,
    video_to_imu_time,
)
from dataset.annotate.persistence import Alignment, AnnotationState, Segment, load_state, save_state


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IMU + video annotator")
    parser.add_argument(
        "--json",
        default="dataset/xiaobu_2.json",
        help="Path to xiaobu JSON export",
    )
    return parser.parse_known_args()[0]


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


def _init_session(default_json: str) -> None:
    defaults = {
        "json_path": default_json,
        "video_path": "",
        "stream": None,
        "video_duration": 600.0,
        "alignment": Alignment(),
        "segments": [],
        "phase": "对齐",
        "video_time": 0.0,
        "imu_time_align": 0.0,
        "sel_start_video": None,
        "sel_end_video": None,
        "pending_click_video": None,
        "loaded_key": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _load_data(json_path: Path) -> None:
    key = str(json_path.resolve())
    if st.session_state.loaded_key == key and st.session_state.stream is not None:
        return

    stream = load_annotation_stream(json_path)
    video_path = guess_video_path(json_path)
    duration = _video_duration_sec(video_path) if video_path else None
    if duration is None:
        duration = max(float(stream.timestamps[-1]) + 120.0, 60.0)

    saved = load_state(json_path)
    if saved and saved.source_json == str(json_path):
        alignment = saved.alignment
        segments = saved.segments
    else:
        alignment = Alignment()
        segments = []

    st.session_state.json_path = str(json_path)
    st.session_state.video_path = str(video_path) if video_path else ""
    st.session_state.stream = stream
    st.session_state.video_duration = duration
    st.session_state.alignment = alignment
    st.session_state.segments = segments
    st.session_state.loaded_key = key
    st.session_state.video_time = 0.0
    st.session_state.imu_time_align = 0.0
    st.session_state.sel_start_video = None
    st.session_state.sel_end_video = None
    st.session_state.pending_click_video = None


def _save_annotations() -> Path:
    json_path = Path(st.session_state.json_path)
    state = AnnotationState(
        source_json=st.session_state.json_path,
        source_video=st.session_state.video_path,
        alignment=st.session_state.alignment,
        segments=st.session_state.segments,
    )
    return save_state(json_path, state)


def _render_sidebar() -> None:
    st.sidebar.header("数据")
    json_input = st.sidebar.text_input("JSON 路径", value=st.session_state.json_path)
    if st.sidebar.button("加载数据", use_container_width=True):
        path = Path(json_input).expanduser()
        if not path.is_file():
            st.sidebar.error(f"文件不存在: {path}")
        else:
            st.session_state.loaded_key = None
            _load_data(path)
            st.rerun()

    stream: AnnotationStream | None = st.session_state.stream
    if stream is None:
        return

    st.sidebar.divider()
    st.sidebar.metric("IMU 样本数", stream.meta["n_packets"])
    st.sidebar.metric("IMU 时长 (s)", f"{stream.meta['duration_sec']:.1f}")
    st.sidebar.metric("近似采样率", f"{stream.meta['approx_hz']:.2f} Hz")

    if st.session_state.video_path:
        st.sidebar.text(f"视频: {Path(st.session_state.video_path).name}")
        st.sidebar.metric("视频时长 (s)", f"{st.session_state.video_duration:.1f}")
    else:
        st.sidebar.warning("未找到同名 .mp4")

    st.sidebar.divider()
    st.session_state.phase = st.sidebar.radio(
        "阶段",
        ["对齐", "标注", "导出"],
        index=["对齐", "标注", "导出"].index(st.session_state.phase),
    )

    align: Alignment = st.session_state.alignment
    if align.confirmed:
        st.sidebar.success(f"已对齐 (offset={align.offset:.2f}s)")
    else:
        st.sidebar.warning("未对齐")

    if st.sidebar.button("保存标注", use_container_width=True):
        out = _save_annotations()
        st.sidebar.success(f"已保存: {out.name}")

    if st.sidebar.button("重新加载标注文件", use_container_width=True):
        saved = load_state(Path(st.session_state.json_path))
        if saved:
            st.session_state.alignment = saved.alignment
            st.session_state.segments = saved.segments
            st.sidebar.success("已从 .annotations.json 恢复")
        else:
            st.sidebar.info("无已保存标注")


def _handle_plotly_click(x_val: float, phase: str, align: Alignment) -> None:
    if phase == "对齐":
        if not align.confirmed:
            st.session_state.imu_time_align = float(x_val)
    elif phase == "标注" and align.confirmed:
        video_t = float(x_val)
        pending = st.session_state.pending_click_video
        if pending is None:
            st.session_state.pending_click_video = video_t
            st.session_state.sel_start_video = video_t
            st.session_state.sel_end_video = video_t
        else:
            st.session_state.sel_start_video = min(pending, video_t)
            st.session_state.sel_end_video = max(pending, video_t)
            st.session_state.pending_click_video = None


def _render_align_phase(stream: AnnotationStream, align: Alignment) -> None:
    st.subheader("时间对齐")
    st.caption(
        "1) 拖动左侧视频滑块到参考时刻，点击「设为视频锚点」"
        "  2) 在右侧 IMU 图点击对应时刻（或拖动 IMU 滑块）"
        "  3) 点击「确认对齐」"
    )

    col_v, col_i = st.columns([1, 1])

    with col_v:
        if st.session_state.video_path:
            st.video(st.session_state.video_path, start_time=int(st.session_state.video_time))
        else:
            st.info("无视频文件")

        video_t = st.slider(
            "视频时间 (s)",
            0.0,
            float(st.session_state.video_duration),
            float(st.session_state.video_time),
            0.1,
            key="align_video_slider",
        )
        st.session_state.video_time = video_t
        if st.button("设为视频锚点"):
            align.video_anchor = video_t
            align.recompute_offset()
            st.success(f"视频锚点 = {video_t:.2f}s")

        st.metric("视频锚点", f"{align.video_anchor:.2f} s")

    with col_i:
        imu_max = float(stream.timestamps[-1])
        imu_t = st.slider(
            "IMU 时间 (s)",
            0.0,
            imu_max,
            float(st.session_state.imu_time_align),
            0.1,
            key="align_imu_slider",
        )
        st.session_state.imu_time_align = imu_t
        if st.button("设为 IMU 锚点"):
            align.imu_anchor = imu_t
            align.recompute_offset()
            st.success(f"IMU 锚点 = {imu_t:.2f}s")

        st.metric("IMU 锚点", f"{align.imu_anchor:.2f} s")
        st.metric("偏移 offset (video−imu)", f"{align.offset:.2f} s")

        fig = build_imu_figure(
            stream.timestamps,
            stream.signal,
            offset=align.offset,
            playhead_imu=imu_t,
            anchor_imu=align.imu_anchor,
            time_axis="imu",
            title="IMU（对齐模式：横轴为 IMU 时间）",
        )
        clicked = plotly_events(
            fig,
            click_event=True,
            hover_event=False,
            select_event=False,
            override_height=520,
            key="align_chart",
        )
        if clicked:
            _handle_plotly_click(clicked[0]["x"], "对齐", align)

    if st.button("确认对齐", type="primary"):
        if align.video_anchor == 0.0 and align.imu_anchor == 0.0:
            st.warning("请先设置视频锚点和 IMU 锚点")
        else:
            align.recompute_offset()
            align.confirmed = True
            st.session_state.video_time = align.video_anchor
            st.success(f"对齐完成，offset = {align.offset:.2f}s")
            st.rerun()

    if align.confirmed and st.button("重新对齐"):
        align.confirmed = False
        st.rerun()


def _render_annotate_phase(stream: AnnotationStream, align: Alignment) -> None:
    if not align.confirmed:
        st.warning("请先在「对齐」阶段完成时间对齐")
        return

    st.subheader("片段标注")
    st.caption("在 IMU 图上点击两次选择起止时间（视频时间轴），再选择姿态类别并添加片段。")

    col_v, col_i = st.columns([1, 1])

    with col_v:
        if st.session_state.video_path:
            st.video(st.session_state.video_path, start_time=int(st.session_state.video_time))
        video_t = st.slider(
            "视频时间 (s)",
            0.0,
            float(st.session_state.video_duration),
            float(st.session_state.video_time),
            0.1,
            key="annotate_video_slider",
        )
        st.session_state.video_time = video_t
        imu_playhead = video_to_imu_time(video_t, align.offset)
        st.caption(f"对应 IMU 时间: {imu_playhead:.2f}s")

    with col_i:
        sel_start = st.session_state.sel_start_video
        sel_end = st.session_state.sel_end_video
        sel_start_imu = video_to_imu_time(sel_start, align.offset) if sel_start is not None else None
        sel_end_imu = video_to_imu_time(sel_end, align.offset) if sel_end is not None else None

        fig = build_imu_figure(
            stream.timestamps,
            stream.signal,
            offset=align.offset,
            playhead_imu=imu_playhead,
            selection_start=sel_start_imu,
            selection_end=sel_end_imu,
            segments=st.session_state.segments,
            time_axis="video",
            title="IMU（标注模式：横轴为视频时间）",
        )
        clicked = plotly_events(
            fig,
            click_event=True,
            hover_event=False,
            select_event=False,
            override_height=520,
            key="annotate_chart",
        )
        if clicked:
            _handle_plotly_click(clicked[0]["x"], "标注", align)

    st.divider()
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        if sel_start is not None and sel_end is not None:
            st.write(
                f"当前选区（视频时间）: **{min(sel_start, sel_end):.2f}s** – "
                f"**{max(sel_start, sel_end):.2f}s**"
            )
        else:
            st.write("当前选区: 在图上点击两次设置起止")

    with c2:
        label = st.selectbox("姿态类别", LABELS, key="label_pick")

    with c3:
        if st.button("添加片段", type="primary", use_container_width=True):
            if sel_start is None or sel_end is None:
                st.error("请先选择起止时间")
            elif abs(sel_end - sel_start) < 0.05:
                st.error("片段太短")
            else:
                seg = Segment(
                    start_video=min(sel_start, sel_end),
                    end_video=max(sel_start, sel_end),
                    label=label,
                ).normalized()
                st.session_state.segments.append(seg)
                st.session_state.sel_start_video = None
                st.session_state.sel_end_video = None
                st.session_state.pending_click_video = None
                st.success(f"已添加: {seg.label} [{seg.start_video:.2f}, {seg.end_video:.2f}]")
                st.rerun()

    if st.button("清除当前选区"):
        st.session_state.sel_start_video = None
        st.session_state.sel_end_video = None
        st.session_state.pending_click_video = None
        st.rerun()

    segments: list[Segment] = st.session_state.segments
    if segments:
        st.subheader("已标注片段")
        df = pd.DataFrame(
            [
                {
                    "start_video": s.start_video,
                    "end_video": s.end_video,
                    "duration": s.end_video - s.start_video,
                    "label": s.label,
                }
                for s in segments
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

        for w in overlap_warnings(segments):
            st.warning(w)

        del_idx = st.number_input(
            "删除片段编号 (0-based)",
            min_value=0,
            max_value=len(segments) - 1,
            step=1,
            value=0,
        )
        if st.button("删除所选片段"):
            st.session_state.segments.pop(int(del_idx))
            st.rerun()


def _render_export_phase(stream: AnnotationStream, align: Alignment) -> None:
    st.subheader("导出 CSV")
    if not align.confirmed:
        st.warning("请先完成时间对齐")
        return

    json_path = Path(st.session_state.json_path)
    out_default = default_csv_path(json_path)
    out_path = st.text_input("输出路径", value=str(out_default))

    df = build_labeled_dataframe(
        stream,
        st.session_state.segments,
        align.offset,
        st.session_state.json_path,
    )
    labeled = (df["Position"] != "").sum()
    st.metric("总样本", len(df))
    st.metric("已标注样本", int(labeled))
    st.metric("未标注样本", int(len(df) - labeled))

    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    csv_text = export_csv(
        stream,
        st.session_state.segments,
        align.offset,
        st.session_state.json_path,
    )
    st.download_button(
        "下载 CSV",
        csv_text,
        file_name=Path(out_path).name,
        mime="text/csv",
        use_container_width=True,
    )
    if st.button("写入磁盘", type="primary"):
        export_csv(
            stream,
            st.session_state.segments,
            align.offset,
            st.session_state.json_path,
            Path(out_path),
        )
        st.success(f"已写入 {out_path}")


def main() -> None:
    st.set_page_config(page_title="IMU 视频标注", layout="wide")
    args = _parse_args()
    _init_session(args.json)

    st.title("IMU + 视频标注工具")
    st.caption("xiaobu 项圈数据：对齐 → 标注 → 导出 CSV")

    if st.session_state.stream is None:
        default = Path(args.json)
        if default.is_file():
            _load_data(default)

    _render_sidebar()

    stream: AnnotationStream | None = st.session_state.stream
    if stream is None:
        st.info("请在侧边栏输入 JSON 路径并点击「加载数据」")
        return

    align: Alignment = st.session_state.alignment
    phase = st.session_state.phase

    if phase == "对齐":
        _render_align_phase(stream, align)
    elif phase == "标注":
        _render_annotate_phase(stream, align)
    else:
        _render_export_phase(stream, align)


if __name__ == "__main__":
    main()
