"""Train RF / 1D-CNN / CNN-LSTM with optional LOSO evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.src.data.loso import loso_splits
from shared.src.evaluate import append_experiment_log, compute_metrics, save_confusion_matrix, save_metrics
from dog.src.data.dataset_dog import (
    ProcessedBundle,
    WindowDataset,
    load_processed_npz,
    make_synthetic_bundle,
    subset_bundle_for_smoke,
)
from dog.src.models.baselines import build_dl_model, predict_rf, train_rf


def _make_train_loader(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: dict,
    augment_preset: str | None,
) -> DataLoader:
    batch = cfg.get("dl_batch_size", 64)
    if augment_preset and augment_preset not in ("none", "A0"):
        from dog.src.data.augment_dataset import AugmentWindowDataset
        from dog.src.data.augment_imu import config_from_preset

        ds = AugmentWindowDataset(X_train, y_train, config_from_preset(augment_preset))
    else:
        ds = WindowDataset(X_train, y_train)
    return DataLoader(ds, batch_size=batch, shuffle=True)


def train_dl_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> torch.nn.Module:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_dl(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, labels = [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(yb.numpy())
    return np.concatenate(labels), np.concatenate(preds)


def _train_and_predict(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    cfg: dict,
    device: torch.device,
    n_classes: int,
    augment_preset: str | None = None,
) -> np.ndarray:
    if model_name == "rf":
        clf = train_rf(X_train, y_train, n_estimators=cfg.get("rf_n_estimators", 200), class_weight=cfg.get("class_weight"))
        return predict_rf(clf, X_test)
    train_loader = _make_train_loader(X_train, y_train, cfg, augment_preset)
    test_ds = WindowDataset(X_test, np.zeros(len(X_test), dtype=np.int64))
    test_loader = DataLoader(test_ds, batch_size=cfg.get("dl_batch_size", 64))
    model = build_dl_model(model_name, X_train.shape[2], n_classes)
    model = train_dl_model(model, train_loader, device, cfg.get("dl_epochs", 15), cfg.get("dl_lr", 1e-3))
    _, pred = predict_dl(model, test_loader, device)
    return pred


def holdout_split(
    dog_ids: np.ndarray,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Split by dog: hold out a fraction of subjects for test."""
    unique = np.sort(np.unique(dog_ids))
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(len(unique) * test_fraction)))
    test_dogs = set(rng.choice(unique, size=n_test, replace=False).tolist())
    train_dogs = [d for d in unique if d not in test_dogs]
    test_mask = np.isin(dog_ids, list(test_dogs))
    train_mask = ~test_mask
    return train_mask, test_mask, [str(d) for d in train_dogs], [str(d) for d in test_dogs]


def _save_model_results(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_dir: Path,
) -> dict:
    metrics = compute_metrics(y_true, y_pred)
    model_out = out_dir / model_name
    save_metrics(metrics, model_out)
    save_confusion_matrix(y_true, y_pred, class_names, model_out / "confusion_matrix.png")
    print(f"[{model_name}] macro-F1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f}", flush=True)
    return metrics


def run_holdout(
    bundle: ProcessedBundle,
    models: list[str],
    cfg: dict,
    out_dir: Path,
    device: torch.device,
    augment_preset: str | None = None,
) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_mask, test_mask, train_dogs, test_dogs = holdout_split(
        bundle.dog_ids,
        test_fraction=cfg.get("test_dog_fraction", 0.2),
        seed=cfg.get("seed", 42),
    )
    print(
        f"\n=== Holdout split: train {len(train_dogs)} dogs ({train_mask.sum()} windows), "
        f"test {len(test_dogs)} dogs ({test_mask.sum()} windows) ===",
        flush=True,
    )
    print(f"  test dogs: {test_dogs}", flush=True)

    X_train, y_train = bundle.X[train_mask], bundle.y[train_mask]
    X_test, y_test = bundle.X[test_mask], bundle.y[test_mask]
    results: dict[str, dict] = {}

    for model_name in models:
        print(f"\n--- {model_name} ---", flush=True)
        pred = _train_and_predict(
            model_name, X_train, y_train, X_test, cfg, device, len(bundle.class_names), augment_preset,
        )
        results[model_name] = _save_model_results(model_name, y_test, pred, bundle.class_names, out_dir)

    summary_path = out_dir / "summary.json"
    with summary_path.open("w") as f:
        json.dump({"split": "holdout", "test_dogs": test_dogs, "results": results}, f, indent=2)
    return results


def run_loso(
    bundle: ProcessedBundle,
    models: list[str],
    cfg: dict,
    out_dir: Path,
    device: torch.device,
    max_folds: int | None = None,
    augment_preset: str | None = None,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    dog_ids = bundle.dog_ids.astype(str)
    n_folds = len(np.unique(dog_ids))
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_name in models:
        print(f"\n=== {model_name} LOSO ({n_folds} folds, {len(bundle.y)} windows) ===", flush=True)
        oof_true, oof_pred = [], []
        for fold_i, (train_mask, test_mask, held_dog) in enumerate(loso_splits(dog_ids), 1):
            if max_folds is not None and fold_i > max_folds:
                break
            print(f"  fold {fold_i}/{n_folds} held_out={held_dog} train={train_mask.sum()} test={test_mask.sum()}", flush=True)
            X_train, y_train = bundle.X[train_mask], bundle.y[train_mask]
            X_test, y_test = bundle.X[test_mask], bundle.y[test_mask]
            pred = _train_and_predict(
                model_name, X_train, y_train, X_test, cfg, device, len(bundle.class_names), augment_preset,
            )
            oof_true.append(y_test)
            oof_pred.append(pred)

        y_true = np.concatenate(oof_true)
        y_pred = np.concatenate(oof_pred)
        results[model_name] = _save_model_results(model_name, y_true, y_pred, bundle.class_names, out_dir)

    summary_path = out_dir / "summary.json"
    with summary_path.open("w") as f:
        json.dump({"split": "loso", "results": results}, f, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="dog/configs/exp_core5.yaml")
    parser.add_argument("--data", default=None, help="Path to processed .npz")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--model", default="rf,cnn1d,cnn_lstm")
    parser.add_argument("--output", default="dog/outputs/phase_a")
    parser.add_argument("--loso", action="store_true", help="Enable LOSO cross-validation (default: holdout split)")
    parser.add_argument("--smoke-test", action="store_true", help="Fast run: small data subset, tiny models")
    parser.add_argument("--max-folds", type=int, default=None, help="Limit LOSO folds (only with --loso)")
    parser.add_argument("--max-dogs", type=int, default=3)
    parser.add_argument("--class-weight", default=None, choices=["balanced"])
    parser.add_argument("--augment", default="none", choices=["none", "A0", "A1", "A2", "A3"])
    args = parser.parse_args()

    cfg_path = ROOT / args.config
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)

    if args.synthetic:
        bundle = make_synthetic_bundle(seed=cfg.get("seed", 42))
        run_tag = "synthetic"
    else:
        data_path = Path(args.data or ROOT / "dog/data/processed/mendeley_posture/neck_acc_25hz.npz")
        if not data_path.is_absolute():
            data_path = ROOT / data_path
        if not data_path.exists():
            raise FileNotFoundError(
                f"Processed data not found: {data_path}\n"
                "Run preprocess first or use --synthetic for smoke test."
            )
        bundle = load_processed_npz(data_path)
        run_tag = data_path.stem

    if args.smoke_test:
        if not args.synthetic:
            bundle = subset_bundle_for_smoke(bundle, max_dogs=args.max_dogs)
        cfg = dict(cfg)
        cfg["rf_n_estimators"] = 10
        cfg["dl_epochs"] = 2
        run_tag = f"{run_tag}_smoke"

    if args.class_weight:
        cfg = dict(cfg)
        cfg["class_weight"] = args.class_weight
        run_tag = f"{run_tag}_cw"

    if args.augment not in ("none", "A0"):
        run_tag = f"{run_tag}_{args.augment.lower()}"

    models = [m.strip() for m in args.model.split(",") if m.strip()]
    out_base = Path(args.output)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    out_dir = out_base if out_base.name == run_tag else out_base / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_loso = args.loso or cfg.get("split") == "loso"
    max_folds = 2 if (args.smoke_test and use_loso) else args.max_folds
    split_name = "loso" if use_loso else "holdout"
    print(
        f"Device: {device} | data: {run_tag} | split: {split_name} | out: {out_dir} | smoke={args.smoke_test}",
        flush=True,
    )

    if use_loso:
        results = run_loso(bundle, models, cfg, out_dir, device, max_folds=max_folds, augment_preset=args.augment)
    else:
        results = run_holdout(bundle, models, cfg, out_dir, device, augment_preset=args.augment)

    append_experiment_log(
        ROOT / "dog/docs/experiment_log.md",
        {"run_id": str(out_dir.relative_to(ROOT)), "split": split_name, "models": models,
         "metrics": {k: round(v["macro_f1"], 4) for k, v in results.items()}},
    )
    print(f"Results saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
