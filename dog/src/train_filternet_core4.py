"""Train FilterNet ms-C/L Core-4 with LOSO and optional augmentation."""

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

from dog.src.data.augment_imu import AugmentConfig, apply_imu_augment, config_from_preset
from dog.src.data.segment_dataset import build_segment_cache, load_segment_cache
from dog.src.eval_core4 import aggregate_loso_results, save_eval_report
from dog.src.models.filternet_whistle import FilterNetMSCL, build_filternet_mscl, upsample_logits_to_input
from shared.src.data.loso import loso_splits
from shared.src.evaluate import append_experiment_log, compute_metrics


class SegmentChunkDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        lengths: np.ndarray,
        indices: np.ndarray,
        chunk_len: int = 512,
        augment: AugmentConfig | None = None,
        training: bool = True,
    ):
        self.X = X
        self.Y = Y
        self.lengths = lengths
        self.indices = indices
        self.chunk_len = chunk_len
        self.augment = augment
        self.training = training
        self.samples: list[tuple[int, int]] = []
        for si in indices:
            seg_len = int(lengths[si])
            if seg_len < chunk_len:
                continue
            if training:
                for start in range(0, seg_len - chunk_len + 1, chunk_len // 2):
                    self.samples.append((int(si), start))
            else:
                for start in range(0, seg_len - chunk_len + 1, chunk_len // 2):
                    self.samples.append((int(si), start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        si, start = self.samples[i]
        end = start + self.chunk_len
        x = self.X[si, start:end].copy()
        y = self.Y[si, start:end].copy()
        valid = y >= 0
        if self.training and self.augment is not None:
            x = apply_imu_augment(x, self.augment)
        x = torch.from_numpy(x).float().transpose(0, 1)
        y = torch.from_numpy(np.where(valid, y, -100)).long()
        mask = torch.from_numpy(valid.astype(np.float32))
        return x, y, mask


def _class_weights(Y: np.ndarray, lengths: np.ndarray, train_idx: np.ndarray, n_classes: int = 4) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    for si in train_idx:
        lab = Y[si, : int(lengths[si])]
        lab = lab[lab >= 0]
        for c in range(n_classes):
            counts[c] += (lab == c).sum()
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (n_classes * counts)
    return torch.from_numpy(weights.astype(np.float32))


def train_one(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    class_weights: torch.Tensor | None = None,
) -> None:
    model.train().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None, ignore_index=-100)
    for _ in range(epochs):
        for xb, yb, mask in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = upsample_logits_to_input(model(xb), xb.shape[-1])
            loss = crit(logits.transpose(1, 2).reshape(-1, logits.shape[1]), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_segments(
    model: nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    lengths: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    chunk_len: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    frame_true, frame_pred = [], []
    for si in test_idx:
        seg_len = int(lengths[si])
        if seg_len < chunk_len:
            continue
        preds = np.zeros(seg_len, dtype=np.float64)
        counts = np.zeros(seg_len, dtype=np.float32)
        for start in range(0, seg_len - chunk_len + 1, chunk_len // 2):
            end = start + chunk_len
            x = torch.from_numpy(X[si, start:end]).float().transpose(0, 1).unsqueeze(0).to(device)
            logits = upsample_logits_to_input(model(x), chunk_len)
            pred = logits.argmax(1).squeeze(0).cpu().numpy().astype(np.float64)
            preds[start:end] += pred
            counts[start:end] += 1.0
        mask = counts > 0
        final = np.zeros(seg_len, dtype=np.int64)
        final[mask] = np.round(preds[mask] / counts[mask]).astype(np.int64)
        final = np.clip(final, 0, 3)
        valid = Y[si, :seg_len] >= 0
        if valid.any():
            frame_true.append(Y[si, :seg_len][valid])
            frame_pred.append(final[valid])
    if not frame_true:
        return np.array([]), np.array([])
    return np.concatenate(frame_true), np.concatenate(frame_pred)


def frames_to_windows(
    frame_true: np.ndarray,
    frame_pred: np.ndarray,
    window: int = 100,
    stride: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    if len(frame_true) < window:
        return np.array([]), np.array([])
    yt, yp = [], []
    for start in range(0, len(frame_true) - window + 1, stride):
        end = start + window
        seg_t = frame_true[start:end]
        seg_p = frame_pred[start:end]
        valid = (seg_t >= 0) & (seg_p >= 0)
        if valid.sum() < window * 0.8:
            continue
        counts = np.bincount(seg_t[valid].astype(int), minlength=4)
        yt.append(int(np.argmax(counts)))
        counts_p = np.bincount(seg_p[valid].astype(int), minlength=4)
        yp.append(int(np.argmax(counts_p)))
    return np.array(yt, dtype=np.int64), np.array(yp, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", default="dog/data/processed/segments_core4_50hz.npz")
    parser.add_argument("--output", default="dog/outputs/filternet")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--chunk-len", type=int, default=512)
    parser.add_argument("--loso", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--augment", default="none", choices=["none", "A0", "A1", "A2", "A3"])
    parser.add_argument("--class-weight", action="store_true", help="Use inverse-frequency class weights")
    parser.add_argument("--build-segments", action="store_true")
    parser.add_argument("--deploy", action="store_true", help="Train on all data and save checkpoint")
    parser.add_argument("--max-folds", type=int, default=None)
    args = parser.parse_args()

    seg_path = ROOT / args.segments
    if args.build_segments or not seg_path.exists():
        build_segment_cache(
            ROOT / "dog/data/MendeleyData/df_raw.csv",
            ROOT / "dog/data/DogMoveData/csv",
            seg_path,
        )

    X, Y, lengths, dog_ids, class_names = load_segment_cache(seg_path)
    augment = config_from_preset(args.augment)
    if args.augment == "A3":
        args.class_weight = True

    out_dir = ROOT / args.output / seg_path.stem
    if args.augment not in ("none", "A0"):
        out_dir = out_dir.parent / f"{seg_path.stem}_{args.augment.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unique_dogs = np.unique(dog_ids)
    if args.smoke_test:
        unique_dogs = unique_dogs[:3]

    def run_fold(train_mask: np.ndarray, test_mask: np.ndarray) -> dict:
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        ds_tr = SegmentChunkDataset(X, Y, lengths, train_idx, args.chunk_len, augment if args.augment != "none" else None, True)
        loader = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=len(ds_tr) > 32)
        model = build_filternet_mscl(X.shape[2], len(class_names))
        cw = _class_weights(Y, lengths, train_idx) if args.class_weight else None
        train_one(model, loader, device, args.epochs, 1e-3, cw)
        ft, fp = predict_segments(model, X, Y, lengths, test_idx, device, args.chunk_len)
        wt, wp = frames_to_windows(ft, fp)
        fm = compute_metrics(ft, fp) if len(ft) else {}
        wm = compute_metrics(wt, wp) if len(wt) else {}
        return {"frame": fm, "window": wm, "model": model, "frame_true": ft, "frame_pred": fp}

    if args.deploy:
        train_idx = np.arange(len(dog_ids))
        ds_tr = SegmentChunkDataset(X, Y, lengths, train_idx, args.chunk_len, augment if args.augment not in ("none", "A0") else None, True)
        loader = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=len(ds_tr) > 32)
        model = build_filternet_mscl(X.shape[2], len(class_names))
        cw = _class_weights(Y, lengths, train_idx) if args.class_weight else None
        train_one(model, loader, device, args.epochs, 1e-3, cw)
        ckpt = {
            "model_name": "filternet_mscl",
            "state_dict": model.state_dict(),
            "in_channels": int(X.shape[2]),
            "n_classes": len(class_names),
            "class_names": list(class_names),
            "chunk_len": args.chunk_len,
            "target_hz": 50,
        }
        ckpt_path = out_dir / "merged_core4_mscl_deploy.pt"
        torch.save(ckpt, ckpt_path)
        print(f"Saved {ckpt_path}", flush=True)
        if not args.loso:
            return

    if not args.loso:
        return

    fold_metrics = []
    frame_true_all, frame_pred_all = [], []
    n_folds = 0
    for train_m, test_m, held in loso_splits(dog_ids):
        result = run_fold(train_m, test_m)
        wm = result.get("window", {})
        fm = result.get("frame", {})
        if wm:
            wm["held_dog"] = held
            fold_metrics.append(wm)
        if len(result.get("frame_true", [])):
            frame_true_all.append(result["frame_true"])
            frame_pred_all.append(result["frame_pred"])
        n_folds += 1
        print(f"Fold {held}: window macro-F1={wm.get('macro_f1', 0):.4f}", flush=True)
        if args.max_folds and n_folds >= args.max_folds:
            break

    if frame_true_all:
        ft = np.concatenate(frame_true_all)
        fp = np.concatenate(frame_pred_all)
        wt, wp = frames_to_windows(ft, fp)
        save_eval_report(out_dir, wt, wp, class_names=list(class_names), frame_true=ft, frame_pred=fp)

    summary = aggregate_loso_results(fold_metrics)
    (out_dir / "loso_summary.json").write_text(json.dumps(summary, indent=2))
    append_experiment_log(
        ROOT / "dog/docs/experiment_log.md",
        {"run_id": str(out_dir.relative_to(ROOT)), "model": "filternet_mscl", "augment": args.augment, **summary},
    )
    print(json.dumps(summary, indent=2), flush=True)

    if args.deploy and fold_metrics:
        train_idx = np.arange(len(dog_ids))
        ds_tr = SegmentChunkDataset(X, Y, lengths, train_idx, args.chunk_len, augment if args.augment not in ("none", "A0") else None, True)
        loader = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=len(ds_tr) > 32)
        model = build_filternet_mscl(X.shape[2], len(class_names))
        cw = _class_weights(Y, lengths, train_idx) if args.class_weight else None
        train_one(model, loader, device, args.epochs, 1e-3, cw)
        ckpt_path = out_dir / "merged_core4_mscl_deploy.pt"
        torch.save({
            "model_name": "filternet_mscl",
            "state_dict": model.state_dict(),
            "in_channels": int(X.shape[2]),
            "n_classes": len(class_names),
            "class_names": list(class_names),
            "chunk_len": args.chunk_len,
            "target_hz": 50,
        }, ckpt_path)
        print(f"Saved {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
