"""Train FilterNetLite for Stage1 dynamic/static many-to-many classification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.src.data.loso import loso_splits
from shared.src.evaluate import compute_metrics, save_confusion_matrix, save_metrics
from dog.src.data.dataset_dog import load_processed_npz, subset_bundle_for_smoke
from dog.src.models.filternet_adapter import FilterNetLite, window_logits
from dog.src.models.hierarchical import flat_to_stage1, HierarchicalConfig
from dog.src.train_baseline import holdout_split


class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float().transpose(1, 2)
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i]


def train_one(
    model: FilterNetLite,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> None:
    model.train().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = window_logits(model(xb))
            opt.zero_grad()
            loss = crit(logits, yb)
            loss.backward()
            opt.step()


@torch.no_grad()
def predict(model: FilterNetLite, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, labels = [], []
    for xb, yb in loader:
        logits = window_logits(model(xb.to(device)))
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(yb.numpy())
    return np.concatenate(labels), np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz")
    parser.add_argument("--output", default="dog/outputs/filternet")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--loso", action="store_true")
    args = parser.parse_args()

    data_path = ROOT / args.data
    bundle = load_processed_npz(data_path)
    hcfg = HierarchicalConfig()

    if args.smoke_test:
        bundle = subset_bundle_for_smoke(bundle, max_dogs=3)
    y_stage1 = flat_to_stage1(bundle.y, hcfg)

    out_dir = ROOT / args.output / data_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.loso:
        oof_t, oof_p = [], []
        for train_m, test_m, _ in loso_splits(bundle.dog_ids.astype(str)):
            ds_tr = SeqDataset(bundle.X[train_m], y_stage1[train_m])
            ds_te = SeqDataset(bundle.X[test_m], y_stage1[test_m])
            model = FilterNetLite(bundle.X.shape[2], 2)
            train_one(model, DataLoader(ds_tr, 64, shuffle=True), device, args.epochs, 1e-3)
            t, p = predict(model, DataLoader(ds_te, 64), device)
            oof_t.append(t)
            oof_p.append(p)
        y_true, y_pred = np.concatenate(oof_t), np.concatenate(oof_p)
    else:
        train_m, test_m, _, _ = holdout_split(bundle.dog_ids)
        ds_tr = SeqDataset(bundle.X[train_m], y_stage1[train_m])
        ds_te = SeqDataset(bundle.X[test_m], y_stage1[test_m])
        model = FilterNetLite(bundle.X.shape[2], 2)
        train_one(model, DataLoader(ds_tr, 64, shuffle=True), device, args.epochs, 1e-3)
        y_true, y_pred = predict(model, DataLoader(ds_te, 64), device)

    metrics = compute_metrics(y_true, y_pred)
    save_metrics(metrics, out_dir)
    save_confusion_matrix(y_true, y_pred, ["static", "dynamic"], out_dir / "confusion_matrix.png")
    with (out_dir / "summary.json").open("w") as f:
        json.dump({"stage1_filternet_lite": metrics}, f, indent=2)
    print(f"FilterNetLite Stage1 macro-F1={metrics['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
