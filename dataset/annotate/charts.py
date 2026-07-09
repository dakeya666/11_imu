"""Plotly charts for IMU annotation."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dataset.annotate.persistence import Segment

LABEL_COLORS = {
    "standing": "rgba(31, 119, 180, 0.25)",
    "sitting": "rgba(255, 127, 14, 0.25)",
    "lying down": "rgba(44, 160, 44, 0.25)",
    "walking": "rgba(214, 39, 40, 0.25)",
}

ACC_COLORS = {"ax": "#1f77b4", "ay": "#ff7f0e", "az": "#2ca02c"}
GYR_COLORS = {"gx": "#9467bd", "gy": "#8c564b", "gz": "#e377c2"}


def build_imu_figure(
    timestamps,
    signal,
    *,
    offset: float = 0.0,
    playhead_imu: float | None = None,
    anchor_imu: float | None = None,
    selection_start: float | None = None,
    selection_end: float | None = None,
    segments: list[Segment] | None = None,
    time_axis: str = "imu",
    title: str = "IMU",
) -> go.Figure:
    """Build dual-panel IMU chart.

    time_axis:
        imu — x-axis is IMU time (alignment mode)
        video — x-axis is video time (annotation mode after alignment)
    """
    segments = segments or []
    if time_axis == "video":
        x = timestamps + offset
        x_label = "video time (s)"
    else:
        x = timestamps
        x_label = "IMU time (s)"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Accelerometer (g)", "Gyroscope (deg/s)"),
    )

    names_acc = ["ax", "ay", "az"]
    names_gyr = ["gx", "gy", "gz"]
    for i, name in enumerate(names_acc):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=signal[:, i],
                mode="lines",
                name=name,
                line=dict(color=ACC_COLORS[name], width=1),
                hovertemplate=f"{name}=%{{y:.3f}}<br>t=%{{x:.3f}}s<extra></extra>",
            ),
            row=1,
            col=1,
        )
    for i, name in enumerate(names_gyr):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=signal[:, 3 + i],
                mode="lines",
                name=name,
                line=dict(color=GYR_COLORS[name], width=1),
                hovertemplate=f"{name}=%{{y:.3f}}<br>t=%{{x:.3f}}s<extra></extra>",
            ),
            row=2,
            col=1,
        )

    if time_axis == "video":
        seg_for_shapes = segments
        playhead_x = playhead_imu + offset if playhead_imu is not None else None
        anchor_x = anchor_imu + offset if anchor_imu is not None else None
        sel_start_x = selection_start + offset if selection_start is not None else None
        sel_end_x = selection_end + offset if selection_end is not None else None
        shape_offset = 0.0
    else:
        seg_for_shapes = [
            Segment(
                start_video=s.start_video,
                end_video=s.end_video,
                label=s.label,
            )
            for s in segments
        ]
        playhead_x = playhead_imu
        anchor_x = anchor_imu
        sel_start_x = selection_start
        sel_end_x = selection_end
        shape_offset = offset

    for seg in seg_for_shapes:
        if time_axis == "video":
            x0, x1 = seg.start_video, seg.end_video
        else:
            x0 = seg.start_video - shape_offset
            x1 = seg.end_video - shape_offset
        color = LABEL_COLORS.get(seg.label, "rgba(128,128,128,0.2)")
        for r in (1, 2):
            fig.add_vrect(x0=x0, x1=x1, fillcolor=color, line_width=0, row=r, col=1)

    if playhead_x is not None:
        for r in (1, 2):
            fig.add_vline(x=playhead_x, line_color="#d62728", line_width=2, row=r, col=1)

    if anchor_x is not None:
        for r in (1, 2):
            fig.add_vline(
                x=anchor_x,
                line_color="#2ca02c",
                line_width=2,
                line_dash="dash",
                row=r,
                col=1,
            )

    if sel_start_x is not None and sel_end_x is not None:
        x0, x1 = sorted((sel_start_x, sel_end_x))
        for r in (1, 2):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(255, 215, 0, 0.35)",
                line_width=1,
                line_color="#ffd700",
                row=r,
                col=1,
            )

    fig.update_layout(
        title=title,
        height=520,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text=x_label, row=2, col=1)
    fig.update_yaxes(title_text="g", row=1, col=1)
    fig.update_yaxes(title_text="deg/s", row=2, col=1)
    return fig
