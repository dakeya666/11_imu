"""Stream FilterNet ms-C/L inference with overlap fusion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dog.src.data.parse_xiaobu_json import load_xiaobu_json, resample_stream
from dog.src.models.filternet_whistle import build_filternet_mscl, upsample_logits_to_input

CLASS_NAMES = ["standing", "sitting", "lying down", "walking"]
CLASS_COLORS = {
    "standing": "#4C78A8",
    "sitting": "#F58518",
    "lying down": "#54A24B",
    "walking": "#E45756",
}


@torch.no_grad()
def infer_stream(
    signal: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    chunk_len: int = 512,
    stride: int = 256,
) -> np.ndarray:
    """Frame-level predictions for signal (T, C)."""
    model.eval()
    t = len(signal)
    if t < chunk_len:
        pad = chunk_len - t
        sig = np.pad(signal, ((0, pad), (0, 0)), mode="edge")
        x = torch.from_numpy(sig).float().transpose(0, 1).unsqueeze(0).to(device)
        logits = upsample_logits_to_input(model(x), chunk_len)
        return logits.argmax(1).squeeze(0).cpu().numpy()[:t]

    acc = np.zeros(t, dtype=np.float64)
    wsum = np.zeros(t, dtype=np.float64)
    win = np.hanning(stride * 2) if stride > 0 else None

    for start in range(0, t - chunk_len + 1, stride):
        end = start + chunk_len
        x = torch.from_numpy(signal[start:end]).float().transpose(0, 1).unsqueeze(0).to(device)
        logits = upsample_logits_to_input(model(x), chunk_len)
        pred = logits.argmax(1).squeeze(0).cpu().numpy().astype(np.float64)
        weights = np.ones(chunk_len, dtype=np.float64)
        if win is not None and stride > 0:
            weights[:stride] = win[:stride]
            weights[-stride:] = win[stride:]
        acc[start:end] += pred * weights
        wsum[start:end] += weights

    out = np.round(acc / np.maximum(wsum, 1e-8)).astype(np.int64)
    return out


def frames_to_window_preds(frame_pred: np.ndarray, target_hz: int = 50, window_sec: float = 2.0, stride_sec: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    win = int(window_sec * target_hz)
    stride = int(stride_sec * target_hz)
    times, labels = [], []
    for start in range(0, len(frame_pred) - win + 1, stride):
        seg = frame_pred[start : start + win]
        counts = np.bincount(seg, minlength=4)
        labels.append(int(np.argmax(counts)))
        times.append(start / target_hz)
    return np.array(times), np.array(labels)


def plot_timeline(times: np.ndarray, labels: np.ndarray, signal: np.ndarray, t_uniform: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [1, 2, 2]})
    ax0 = axes[0]
    if len(times) > 0:
        for i, t0 in enumerate(times):
            t1 = times[i + 1] if i + 1 < len(times) else t0 + 1.0
            name = CLASS_NAMES[int(labels[i])]
            ax0.axvspan(t0, t1, color=CLASS_COLORS[name], alpha=0.7)
    ax0.set_ylim(0, 1)
    ax0.set_yticks([])
    ax0.set_ylabel("Posture")

    mag = np.linalg.norm(signal, axis=1)
    axes[1].plot(t_uniform, mag, color="#333", lw=0.8)
    axes[1].set_ylabel("|acc|")
    for ch, color in zip(range(min(3, signal.shape[1])), ["#4C78A8", "#F58518", "#54A24B"]):
        axes[2].plot(t_uniform, signal[:, ch], color=color, lw=0.6, label=f"ch{ch}")
    axes[2].set_ylabel("Signal")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="dataset/xiaobu_2.json")
    parser.add_argument("--model", default="dog/outputs/filternet/segments_core4_50hz/merged_core4_mscl_deploy.pt")
    parser.add_argument("--output", default="dog/outputs/xiaobu_infer_filternet")
    parser.add_argument("--target-hz", type=int, default=50)
    args = parser.parse_args()

    ckpt_path = ROOT / args.model
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_filternet_mscl(ckpt["in_channels"], ckpt["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    stream = load_xiaobu_json(ROOT / args.input)
    t_uniform, signal = resample_stream(stream, target_hz=args.target_hz)
    frame_pred = infer_stream(signal, model, device, chunk_len=int(ckpt.get("chunk_len", 512)))
    win_times, win_labels = frames_to_window_preds(frame_pred, args.target_hz)

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_names = [CLASS_NAMES[int(p)] for p in win_labels]
    summary = {
        "input": args.input,
        "model": args.model,
        "n_frames": int(len(frame_pred)),
        "n_windows": int(len(win_labels)),
        "class_counts": {n: int((win_labels == i).sum()) for i, n in enumerate(CLASS_NAMES)},
        "pred_sequence": pred_names,
    }
    (out_dir / "predictions.json").write_text(json.dumps(summary, indent=2))
    plot_timeline(win_times, win_labels, signal, t_uniform, out_dir / "xiaobu_posture_timeline_filternet.png")
    print(json.dumps(summary["class_counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
