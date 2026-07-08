"""Train/evaluate dataset fusion strategies (posture + vxhx)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.src.data.base_preprocess import extract_handcrafted_features_batch
from shared.src.data.loso import loso_splits
from shared.src.evaluate import compute_metrics, save_confusion_matrix, save_metrics
from dog.src.data.dataset_dog import load_processed_npz
from dog.src.data.merge_datasets import (
    BEHAVIOR_TO_CORE4,
    CORE4,
    POSTURE_TO_CORE4,
    _remap_y,
    merge_bundles,
)
from dog.src.models.baselines import predict_rf, train_rf
from dog.src.models.hierarchical import HierarchicalConfig, HierarchicalRF
from dog.src.train_baseline import holdout_split


def _resolve_behavior_path(path: Path) -> Path:
    if path.exists():
        return path
    for alt in ("collar_50hz.npz", "collar_25hz.npz"):
        p = path.parent / alt
        if p.exists():
            return p
    return path


def eval_cross(
    train_path: Path,
    test_path: Path,
    train_map: dict,
    test_map: dict,
    hierarchical: bool,
) -> dict:
    train_b = load_processed_npz(train_path)
    test_b = load_processed_npz(test_path)
    y_tr, v_tr = _remap_y(train_b.y, list(train_b.class_names), train_map, CORE4)
    y_te, v_te = _remap_y(test_b.y, list(test_b.class_names), test_map, CORE4)
    if not v_tr.any() or not v_te.any():
        raise RuntimeError("Empty train or test after label mapping.")

    if hierarchical:
        cfg = HierarchicalConfig()
        model = HierarchicalRF(cfg, n_estimators=200)
        model.fit(train_b.X[v_tr], y_tr[v_tr])
        _, _, pred = model.predict(test_b.X[v_te])
    else:
        clf = train_rf(train_b.X[v_tr], y_tr[v_tr], n_estimators=200)
        pred = predict_rf(clf, test_b.X[v_te])

    return compute_metrics(y_te[v_te], pred)


def eval_pooled(merged_path: Path, hierarchical: bool, loso: bool) -> dict:
    bundle = load_processed_npz(merged_path)
    cfg = HierarchicalConfig()

    if loso:
        oof_t, oof_p = [], []
        for train_m, test_m, _ in loso_splits(bundle.dog_ids.astype(str)):
            if hierarchical:
                model = HierarchicalRF(cfg, n_estimators=200)
                model.fit(bundle.X[train_m], bundle.y[train_m])
                _, _, pred = model.predict(bundle.X[test_m])
            else:
                clf = train_rf(bundle.X[train_m], bundle.y[train_m], n_estimators=200)
                pred = predict_rf(clf, bundle.X[test_m])
            oof_t.append(bundle.y[test_m])
            oof_p.append(pred)
        y_true, y_pred = np.concatenate(oof_t), np.concatenate(oof_p)
    else:
        train_m, test_m, _, _ = holdout_split(bundle.dog_ids)
        if hierarchical:
            model = HierarchicalRF(cfg, n_estimators=200)
            model.fit(bundle.X[train_m], bundle.y[train_m])
            _, _, y_pred = model.predict(bundle.X[test_m])
            y_true = bundle.y[test_m]
        else:
            clf = train_rf(bundle.X[train_m], bundle.y[train_m], n_estimators=200)
            y_pred = predict_rf(clf, bundle.X[test_m])
            y_true = bundle.y[test_m]

    return compute_metrics(y_true, y_pred)


def _ensure_merged(posture: str, behavior: Path, merged: Path, per_dataset_zscore: bool) -> None:
    if merged.exists():
        return
    cmd = [
        sys.executable,
        str(ROOT / "dog/src/data/merge_datasets.py"),
        "--posture", posture,
        "--behavior", str(behavior.relative_to(ROOT)),
        "--output", str(merged.relative_to(ROOT)),
    ]
    if per_dataset_zscore:
        cmd.append("--per-dataset-zscore")
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        choices=[
            "cross_a2b",
            "cross_b2a",
            "pooled_flat",
            "pooled_hier",
            "pooled_hier_zscore",
            "cascade_merged",
        ],
        required=True,
    )
    parser.add_argument("--posture", default="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz")
    parser.add_argument("--behavior", default="dog/data/processed/mendeley_behavior/collar_50hz.npz")
    parser.add_argument("--merged", default="dog/data/processed/merged_core4_50hz.npz")
    parser.add_argument("--output", default="dog/outputs/fusion")
    parser.add_argument("--loso", action="store_true")
    args = parser.parse_args()

    posture_p = ROOT / args.posture
    behavior_p = _resolve_behavior_path(ROOT / args.behavior)
    merged_p = ROOT / args.merged
    out_dir = ROOT / args.output / args.strategy
    out_dir.mkdir(parents=True, exist_ok=True)

    per_z = args.strategy == "pooled_hier_zscore"
    if args.strategy.startswith("pooled") or args.strategy == "cascade_merged":
        _ensure_merged(args.posture, behavior_p, merged_p, per_z)

    if args.strategy == "cross_a2b":
        metrics = eval_cross(posture_p, behavior_p, POSTURE_TO_CORE4, BEHAVIOR_TO_CORE4, hierarchical=True)
    elif args.strategy == "cross_b2a":
        metrics = eval_cross(behavior_p, posture_p, BEHAVIOR_TO_CORE4, POSTURE_TO_CORE4, hierarchical=True)
    elif args.strategy == "pooled_flat":
        metrics = eval_pooled(merged_p, hierarchical=False, loso=args.loso)
    elif args.strategy in ("pooled_hier", "pooled_hier_zscore"):
        metrics = eval_pooled(merged_p, hierarchical=True, loso=args.loso)
    else:
        metrics = eval_pooled(merged_p, hierarchical=True, loso=args.loso)

    save_metrics(metrics, out_dir)
    lie = metrics.get("per_class", {}).get("2", {}).get("recall")
    summary = {
        "strategy": args.strategy,
        "loso": args.loso,
        "macro_f1": metrics["macro_f1"],
        "lie_recall": lie,
        "metrics": metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{args.strategy} macro-F1={metrics['macro_f1']:.4f} lie_recall={lie}", flush=True)


if __name__ == "__main__":
    main()
