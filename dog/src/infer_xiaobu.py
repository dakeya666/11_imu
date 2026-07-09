"""Infer posture on private xiaobu JSON; visualize predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dog.src.data.dataset_dog import load_processed_npz
from dog.src.data.parse_xiaobu_json import load_xiaobu_json, resample_stream, windowize_stream
from dog.src.data.dataset_dog import WindowDataset, load_processed_npz
from dog.src.models.baselines import build_dl_model
from dog.src.models.hierarchical import HierarchicalConfig, HierarchicalRF

CLASS_NAMES = ["standing", "sitting", "lying down", "walking"]
CLASS_COLORS = {
    "standing": "#4C78A8",
    "sitting": "#F58518",
    "lying down": "#54A24B",
    "walking": "#E45756",
    "static": "#72B7B2",
    "dynamic": "#B279A2",
}


def train_or_load_model(
    npz_path: Path,
    model_path: Path | None,
    n_estimators: int,
) -> HierarchicalRF:
    if model_path is not None and model_path.exists():
        print(f"Loading model {model_path}", flush=True)
        return joblib.load(model_path)

    if not npz_path.exists():
        raise FileNotFoundError(
            f"No model at {model_path} and training npz missing: {npz_path}\n"
            "Train on server first: bash dog/scripts/10_combined_baseline.sh loso"
        )
    print(f"Training hierarchical RF on {npz_path} ...", flush=True)
    bundle = load_processed_npz(npz_path)
    cfg = HierarchicalConfig()
    model = HierarchicalRF(cfg, n_estimators=n_estimators)
    model.fit(bundle.X, bundle.y)
    return model


def save_model(model: HierarchicalRF, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved model -> {path}", flush=True)


def plot_predictions(
    times: np.ndarray,
    preds: np.ndarray,
    signal: np.ndarray,
    timestamps: np.ndarray,
    out_path: Path,
    stage1: np.ndarray | None = None,
) -> None:
    labels = [CLASS_NAMES[int(p)] for p in preds]
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [1, 2, 2]})

    # Timeline strip
    ax0 = axes[0]
    for i, (t, name) in enumerate(zip(times, labels)):
        ax0.axvspan(t, t + (times[1] - times[0] if i == 0 and len(times) > 1 else 0.5), color=CLASS_COLORS[name], alpha=0.7)
    ax0.set_yticks([])
    ax0.set_ylabel("pred")
    ax0.set_title("Predicted posture (2s windows)")

    if stage1 is not None:
        for i, t in enumerate(times):
            c = CLASS_COLORS["dynamic" if stage1[i] == 1 else "static"]
            ax0.axvline(t, color=c, alpha=0.25, linewidth=0.8)

    # Acc magnitude
    acc_mag = np.linalg.norm(signal[:, :3], axis=1)
    axes[1].plot(timestamps, acc_mag, color="#333", linewidth=0.8)
    axes[1].set_ylabel("|acc| (m/s²)")
    axes[1].set_title("Accelerometer magnitude")

    axes[2].plot(timestamps, signal[:, 3], label="gyr_x", alpha=0.8)
    axes[2].plot(timestamps, signal[:, 4], label="gyr_y", alpha=0.8)
    axes[2].plot(timestamps, signal[:, 5], label="gyr_z", alpha=0.8)
    axes[2].set_ylabel("gyro")
    axes[2].set_xlabel("time (s)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_title("Gyroscope (resampled)")

    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=CLASS_COLORS[n], label=n) for n in CLASS_NAMES]
    ax0.legend(handles=legend_items, loc="upper right", ncol=4, fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote plot -> {out_path}", flush=True)


def predict_dl_windows(X: np.ndarray, ckpt_path: Path, device: torch.device) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_dl_model(ckpt["model_name"], ckpt["in_channels"], ckpt["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    ds = WindowDataset(X, np.zeros(len(X), dtype=np.int64))
    loader = torch.utils.data.DataLoader(ds, batch_size=64)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer posture on xiaobu JSON export")
    parser.add_argument("--input", default="xiaobu_2.json")
    parser.add_argument(
        "--train-npz",
        default="dog/data/processed/merged_core4_50hz.npz",
        help="NPZ to train RF if --model not set",
    )
    parser.add_argument("--model", default=None, help="joblib RF model from server (optional)")
    parser.add_argument("--dl-model", default=None, help="PyTorch .pt from train_deploy_dl.py")
    parser.add_argument("--output", default="dog/outputs/xiaobu_infer")
    parser.add_argument("--target-hz", type=int, default=50)
    parser.add_argument("--save-model", default=None, help="Save trained RF to this path")
    args = parser.parse_args()

    in_path = ROOT / args.input
    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    stream = load_xiaobu_json(in_path)
    print(json.dumps(stream.meta, indent=2), flush=True)

    t_uniform, signal = resample_stream(stream, target_hz=args.target_hz)
    X, win_times = windowize_stream(signal, t_uniform, args.target_hz)

    npz_path = ROOT / args.train_npz
    fallback_npz = ROOT / "dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz"
    train_npz = npz_path if npz_path.exists() else fallback_npz

    if args.dl_model:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        flat = predict_dl_windows(X, ROOT / args.dl_model, device)
        s1 = None
        out_name = "xiaobu_posture_timeline_dl.png"
    else:
        model_path: Path | None = None
        if args.model:
            model_path = ROOT / args.model
        elif (out_dir / "hierarchical_rf.joblib").exists():
            model_path = out_dir / "hierarchical_rf.joblib"

        model = train_or_load_model(train_npz, model_path, n_estimators=200)

        if args.save_model:
            save_model(model, ROOT / args.save_model)
        elif model_path is None:
            save_model(model, out_dir / "hierarchical_rf.joblib")

        s1, _, flat = model.predict(X)
        out_name = "xiaobu_posture_timeline.png"

    class_names = CLASS_NAMES
    pred_names = [class_names[int(p)] for p in flat]

    summary = {
        "input": str(args.input),
        "n_windows": int(len(flat)),
        "class_counts": {n: int((flat == i).sum()) for i, n in enumerate(CLASS_NAMES)},
        "pred_sequence": pred_names,
        "window_times_sec": win_times.tolist(),
        "meta": stream.meta,
    }
    (out_dir / "predictions.json").write_text(json.dumps(summary, indent=2))

    plot_predictions(
        win_times,
        flat,
        signal,
        t_uniform,
        out_dir / out_name,
        stage1=s1,
    )

    print("Prediction counts:", summary["class_counts"], flush=True)


if __name__ == "__main__":
    main()
