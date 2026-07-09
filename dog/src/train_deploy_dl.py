"""Train CNN1D on full dataset and save weights for private inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dog.src.data.dataset_dog import WindowDataset, load_processed_npz
from dog.src.models.baselines import build_dl_model
from dog.src.train_baseline import train_dl_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dog/data/processed/merged_core4_50hz.npz")
    parser.add_argument("--model", default="cnn1d", choices=["cnn1d", "cnn_lstm"])
    parser.add_argument("--output", default="dog/outputs/combined_dl_flat")
    parser.add_argument("--config", default="dog/configs/exp_core5.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    data_path = ROOT / args.data
    bundle = load_processed_npz(data_path)
    out_dir = ROOT / args.output / data_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = WindowDataset(bundle.X, bundle.y)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=cfg.get("dl_batch_size", 64), shuffle=True,
    )

    model = build_dl_model(args.model, bundle.X.shape[2], len(bundle.class_names))
    model = train_dl_model(
        model, loader, device,
        epochs=cfg.get("dl_epochs", 15),
        lr=cfg.get("dl_lr", 1e-3),
    )

    ckpt = {
        "model_name": args.model,
        "state_dict": model.state_dict(),
        "in_channels": int(bundle.X.shape[2]),
        "n_classes": len(bundle.class_names),
        "class_names": list(bundle.class_names),
        "window_len": int(bundle.X.shape[1]),
        "target_hz": 50,
        "window_sec": 2.0,
    }
    ckpt_path = out_dir / f"{args.model}_deploy.pt"
    torch.save(ckpt, ckpt_path)

    meta = {
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "n_windows": int(len(bundle.y)),
        "n_dogs": int(len(set(bundle.dog_ids.tolist()))),
        "class_names": list(bundle.class_names),
        "shape": list(bundle.X.shape),
    }
    (out_dir / f"{args.model}_deploy.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {ckpt_path}", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
