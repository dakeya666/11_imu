#!/usr/bin/env python3
"""Visualize IMU batches from IMCK parsed JSONL or raw IMCK JSON log.

Reads output of parse_imck_log.py (JSONL) or parses IMCK_data / IMCK_data_base64 directly.
Supports mini-program export format: `[BLE缓存] 全部数据: [...]`
Supports base64 lines: one Notify per line (IMCK_data_base64).

Usage:
    python imu/imck/visualize_imck.py imu/imck/IMCK_data
    python imu/imck/visualize_imck.py imu/imck/IMCK_data_base64 --time-mode index
    python imu/imck/visualize_imck.py imu/imck/IMCK_parsed.jsonl

On backward time-axis jumps (merged sessions), auto-splits into separate PNG/CSV per segment.
Use --no-auto-split to keep a single combined plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from parse_imck_log import assemble_batches, load_records, sniff_format  # noqa: E402

IMCK_DIR = _SCRIPT_DIR

# Backward step between consecutive batches (sorted by batch_index) triggers a segment split.
DEFAULT_SPLIT_BACKWARD_S = 2.0


@dataclass
class FlatSample:
    batch_index: int
    sample_index: int
    t_ms: float
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float


def load_jsonl(path: Path) -> list[dict]:
    batches = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                batches.append(json.loads(line))
    return batches


def parse_iso_ms(iso: str) -> float:
    """Parse ISO-8601 UTC timestamp to milliseconds since epoch."""
    normalized = iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp() * 1000.0


def flatten_batches(batches: list[dict], time_mode: str = "received") -> list[FlatSample]:
    """Flatten IMU1 batches into a continuous timeline.

    time_mode:
        received  — use received_at_first + uniform sample spacing (default)
        index     — batch ordinal × 1s + sample index spacing
        batch_id  — batch_index × 1s + sample index spacing
        dt_ms     — batch_index × 1s + sample dt_ms
    """
    if not batches:
        return []

    sorted_batches = sorted(batches, key=lambda b: b["batch_index"])
    t0_ms: float | None = None
    if time_mode == "received":
        for b in sorted_batches:
            if b.get("received_at_first"):
                t0_ms = parse_iso_ms(b["received_at_first"])
                break

    out: list[FlatSample] = []
    for ordinal, b in enumerate(sorted_batches):
        rate = b["sample_rate_hz"]
        interval = 1000.0 / rate

        if time_mode == "received" and b.get("received_at_first") and t0_ms is not None:
            base_ms = parse_iso_ms(b["received_at_first"]) - t0_ms
        elif time_mode == "batch_id":
            base_ms = b["batch_index"] * 1000.0
        else:
            # index / dt_ms: relative timeline from first plotted batch
            base_ms = ordinal * 1000.0

        for i, s in enumerate(b["samples"]):
            if time_mode == "dt_ms":
                t_ms = base_ms + s["dt_ms"]
            else:
                t_ms = base_ms + i * interval
            out.append(
                FlatSample(
                    batch_index=b["batch_index"],
                    sample_index=i,
                    t_ms=t_ms,
                    ax=s["ax"],
                    ay=s["ay"],
                    az=s["az"],
                    gx=s["gx"],
                    gy=s["gy"],
                    gz=s["gz"],
                )
            )
    return out


def batch_start_ms(b: dict, time_mode: str, t0_ms: float | None) -> float | None:
    """Start time (ms) of the first sample in a batch, or None if unavailable."""
    if time_mode == "received":
        if not b.get("received_at_first") or t0_ms is None:
            return None
        return parse_iso_ms(b["received_at_first"]) - t0_ms
    if time_mode == "batch_id":
        return float(b["batch_index"] * 1000)
    if time_mode == "dt_ms" and b.get("samples"):
        return float(b["batch_index"] * 1000 + b["samples"][0]["dt_ms"])
    return None


def split_batches_by_time(
    batches: list[dict],
    time_mode: str,
    backward_threshold_s: float = DEFAULT_SPLIT_BACKWARD_S,
) -> list[list[dict]]:
    """Split batches when timeline goes backward between consecutive batch_index values."""
    if time_mode == "index" or len(batches) < 2:
        return [batches]

    sorted_batches = sorted(batches, key=lambda b: b["batch_index"])
    t0_ms: float | None = None
    if time_mode == "received":
        for b in sorted_batches:
            if b.get("received_at_first"):
                t0_ms = parse_iso_ms(b["received_at_first"])
                break
        if t0_ms is None:
            return [batches]

    threshold_ms = backward_threshold_s * 1000.0
    segments: list[list[dict]] = []
    current: list[dict] = []
    prev_start: float | None = None

    for b in sorted_batches:
        start = batch_start_ms(b, time_mode, t0_ms)
        if (
            current
            and start is not None
            and prev_start is not None
            and start < prev_start - threshold_ms
        ):
            segments.append(current)
            current = []
        current.append(b)
        if start is not None:
            prev_start = start

    if current:
        segments.append(current)
    return segments if len(segments) > 1 else [batches]


def segment_output_path(base: Path, seg_idx: int, n_segments: int) -> Path:
    if n_segments <= 1:
        return base
    return base.with_name(f"{base.stem}_seg{seg_idx}{base.suffix}")


def export_csv(samples: list[FlatSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", "t_sec", "batch_index", "sample_index", "ax", "ay", "az", "gx", "gy", "gz"])
        for s in samples:
            w.writerow(
                [
                    f"{s.t_ms:.1f}",
                    f"{s.t_ms / 1000:.4f}",
                    s.batch_index,
                    s.sample_index,
                    s.ax,
                    s.ay,
                    s.az,
                    s.gx,
                    s.gy,
                    s.gz,
                ]
            )


def plot_samples(
    samples: list[FlatSample],
    batches: list[dict],
    out_png: Path,
    title: str,
) -> None:
    if not samples:
        raise SystemExit("No samples to plot.")

    t = np.array([s.t_ms for s in samples]) / 1000.0
    ax = np.array([s.ax for s in samples])
    ay = np.array([s.ay for s in samples])
    az = np.array([s.az for s in samples])
    gx = np.array([s.gx for s in samples])
    gy = np.array([s.gy for s in samples])
    gz = np.array([s.gz for s in samples])
    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    batch_indices = sorted({b["batch_index"] for b in batches})
    rate = batches[0]["sample_rate_hz"] if batches else 20

    # Batch boundary lines at each batch's first sample time
    batch_starts: dict[int, float] = {}
    for s in samples:
        if s.sample_index == 0:
            batch_starts[s.batch_index] = s.t_ms / 1000.0

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    fig.suptitle(title, fontsize=13, y=0.995)

    axes[0].plot(t, ax, label="ax", lw=1.0, alpha=0.9)
    axes[0].plot(t, ay, label="ay", lw=1.0, alpha=0.9)
    axes[0].plot(t, az, label="az", lw=1.0, alpha=0.9)
    axes[0].axhline(1.0, color="#888", ls="--", lw=0.8, alpha=0.6, label="1g ref")
    axes[0].set_ylabel("accel (g)")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f"Accelerometer @ {rate} Hz", fontsize=10, loc="left")

    axes[1].plot(t, gx, label="gx", lw=1.0, alpha=0.9)
    axes[1].plot(t, gy, label="gy", lw=1.0, alpha=0.9)
    axes[1].plot(t, gz, label="gz", lw=1.0, alpha=0.9)
    axes[1].set_ylabel("gyro (dps)")
    axes[1].legend(loc="upper right", ncol=3, fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title("Gyroscope", fontsize=10, loc="left")

    axes[2].plot(t, acc_mag, color="#72b7b2", lw=1.2, label="|a|")
    axes[2].axhline(1.0, color="#888", ls="--", lw=0.8, alpha=0.6)
    axes[2].set_ylabel("|a| (g)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(t, gyro_mag, color="#b279a2", lw=1.2, label="|g|")
    axes[3].set_ylabel("|g| (dps)")
    axes[3].set_xlabel("time (s)")
    axes[3].legend(loc="upper right", fontsize=8)
    axes[3].grid(True, alpha=0.3)

    for bi in batch_indices[1:]:
        if bi in batch_starts:
            axes[0].axvline(batch_starts[bi], color="#ccc", ls=":", lw=0.8, alpha=0.8)

    duration = t[-1] - t[0] if len(t) > 1 else 0
    bi_range = f"{batch_indices[0]}..{batch_indices[-1]}" if batch_indices else "-"
    fig.text(
        0.01,
        0.01,
        f"batches={bi_range} (n={len(batch_indices)})  samples={len(samples)}  duration≈{duration:.2f}s",
        fontsize=9,
        color="#555",
    )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary(
    samples: list[FlatSample],
    batches: list[dict],
    warnings: list[str],
    *,
    label: str | None = None,
) -> None:
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Batches plotted:  {len(batches)}")
    print(f"{prefix}Total samples:    {len(samples)}")
    if warnings and label is None:
        print("Warnings:")
        for w in warnings:
            print(f"  {w}")
    if samples:
        t0, t1 = samples[0].t_ms, samples[-1].t_ms
        print(f"{prefix}Time span:        {t0/1000:.2f}s .. {t1/1000:.2f}s ({(t1-t0)/1000:.2f}s)")
        az = [s.az for s in samples]
        print(f"{prefix}az range:         {min(az):+.4f} .. {max(az):+.4f} g  (expect ~1g if flat)")


def load_batches(path: Path, from_imck: bool) -> tuple[list[dict], list[str]]:
    if path.suffix == ".jsonl":
        return load_jsonl(path), []

    records = load_records(path)
    fmt = sniff_format(path)
    print(f"input format: {fmt}, {len(records)} notify(s)", file=sys.stderr)
    batches, warnings = assemble_batches(records)
    return batches, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize IMCK / IMU1 parsed JSONL")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=IMCK_DIR / "IMCK_data",
        help="IMCK_data (BLE cache export) or IMCK_parsed.jsonl",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PNG (default: IMCK_plots.png in this directory)",
    )
    parser.add_argument(
        "--from-imck",
        action="store_true",
        help="Force parse as raw IMCK log (default for IMCK_data)",
    )
    parser.add_argument(
        "--time-mode",
        choices=("received", "index", "batch_id", "dt_ms"),
        default="received",
        help="Timeline: received=ISO timestamps; index=0..N batches; batch_id=use batch_index",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Export flat samples CSV")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument(
        "--no-auto-split",
        action="store_true",
        help="Do not split into separate plots when timeline jumps backward",
    )
    parser.add_argument(
        "--split-threshold",
        type=float,
        default=DEFAULT_SPLIT_BACKWARD_S,
        metavar="SEC",
        help=f"Backward time gap (s) between batches that triggers a split (default: {DEFAULT_SPLIT_BACKWARD_S})",
    )
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input not found: {input_path}")

    batches, warnings = load_batches(input_path, args.from_imck)

    has_received = any(b.get("received_at_first") for b in batches)
    time_mode = args.time_mode
    if time_mode == "received" and not has_received:
        print("no received_at timestamps; using --time-mode index", file=sys.stderr)
        time_mode = "index"
    if not batches:
        raise SystemExit("No complete IMU1 batches to plot. Check warnings.")

    out_png = args.output
    if out_png is None:
        out_png = IMCK_DIR / "IMCK_plots.png"
    else:
        out_png = out_png.expanduser().resolve()

    if args.no_auto_split:
        batch_segments = [batches]
    else:
        batch_segments = split_batches_by_time(
            batches,
            time_mode=time_mode,
            backward_threshold_s=args.split_threshold,
        )

    n_segments = len(batch_segments)
    if n_segments > 1:
        print(
            f"Time axis jump detected — splitting into {n_segments} segment(s) "
            f"(threshold={args.split_threshold}s backward)",
            file=sys.stderr,
        )
        if warnings:
            print("Warnings:")
            for w in warnings:
                print(f"  {w}")

    for seg_i, seg_batches in enumerate(batch_segments, start=1):
        samples = flatten_batches(seg_batches, time_mode=time_mode)
        seg_label = f"seg{seg_i}/{n_segments}" if n_segments > 1 else None
        print_summary(samples, seg_batches, warnings, label=seg_label)

        seg_png = segment_output_path(out_png, seg_i, n_segments)
        title = f"IMU BLE — {input_path.name}"
        if n_segments > 1:
            bi = sorted(b["batch_index"] for b in seg_batches)
            title += f" (segment {seg_i}/{n_segments}, batch {bi[0]}..{bi[-1]})"
        plot_samples(samples, seg_batches, seg_png, title=title)
        print(f"Plot saved:       {seg_png}")

        if not args.no_csv:
            base_csv = args.csv or out_png.with_suffix(".csv")
            csv_path = segment_output_path(base_csv, seg_i, n_segments)
            export_csv(samples, csv_path)
            print(f"CSV saved:        {csv_path}")


if __name__ == "__main__":
    main()
