"""Hierarchical training: Stage1 dynamic/static + Stage2 static 3-class."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.src.data.loso import loso_splits
from shared.src.evaluate import append_experiment_log, compute_metrics, lie_recall, save_confusion_matrix, save_metrics
from dog.src.data.dataset_dog import load_processed_npz, subset_bundle_for_smoke
from dog.src.models.hierarchical import HierarchicalConfig, HierarchicalRF, flat_to_stage1
from dog.src.train_baseline import holdout_split


def _hier_cfg(raw: dict) -> HierarchicalConfig:
    return HierarchicalConfig(
        dynamic_class_id=raw.get("dynamic_class_id", 3),
        static_class_ids=tuple(raw.get("static_class_ids", [0, 1, 2])),
        stage1_names=tuple(raw.get("stage1_class_names", ["static", "dynamic"])),
        stage2_names=tuple(raw.get("stage2_static_names", ["standing", "sitting", "lying down"])),
    )


def _eval_stage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_dir: Path,
    prefix: str,
) -> dict:
    metrics = compute_metrics(y_true, y_pred)
    save_metrics(metrics, out_dir, prefix=prefix)
    save_confusion_matrix(y_true, y_pred, class_names, out_dir / f"{prefix}_confusion_matrix.png")
    return metrics


def _run_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cfg: HierarchicalConfig,
    train_cfg: dict,
) -> dict:
    model = HierarchicalRF(
        cfg,
        n_estimators=train_cfg.get("rf_n_estimators", 200),
        class_weight=train_cfg.get("class_weight"),
    )
    model.fit(X_train, y_train)
    s1_pred, s2_pred, flat_pred = model.predict(X_test)

    y_s1 = flat_to_stage1(y_test, cfg)
    static_mask = y_s1 == 0
    remap = {old: i for i, old in enumerate(cfg.static_class_ids)}
    y_s2 = np.array([remap[int(v)] for v in y_test[static_mask]], dtype=np.int64)

    return {
        "s1_pred": s1_pred,
        "s2_pred": s2_pred,
        "flat_pred": flat_pred,
        "y_s1": y_s1,
        "y_s2": y_s2,
        "static_mask": static_mask,
    }


def _aggregate_metrics(
    results: list[dict],
    cfg: HierarchicalConfig,
    flat_names: list[str],
) -> dict:
    flat_true = np.concatenate([r["y_test"] for r in results])
    flat_pred = np.concatenate([r["flat_pred"] for r in results])
    s1_true = np.concatenate([r["y_s1"] for r in results])
    s1_pred = np.concatenate([r["s1_pred"] for r in results])

    out = {
        "end_to_end": compute_metrics(flat_true, flat_pred),
        "stage1": compute_metrics(s1_true, s1_pred),
    }

    s2_true_all, s2_pred_all = [], []
    for r in results:
        m = r["static_mask"]
        if m.sum() == 0:
            continue
        remap = {old: i for i, old in enumerate(cfg.static_class_ids)}
        y_s2 = np.array([remap[int(v)] for v in r["y_test"][m]], dtype=np.int64)
        s2_true_all.append(y_s2)
        s2_pred_all.append(r["s2_pred"][m])
    if s2_true_all:
        out["stage2_static"] = compute_metrics(
            np.concatenate(s2_true_all), np.concatenate(s2_pred_all)
        )
    out["flat_class_names"] = flat_names
    return out


def run_evaluation(
    bundle,
    cfg: HierarchicalConfig,
    train_cfg: dict,
    out_dir: Path,
    split: str,
    max_folds: int | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_results: list[dict] = []

    if split == "loso":
        dog_ids = bundle.dog_ids.astype(str)
        n_folds = len(np.unique(dog_ids))
        splits = list(loso_splits(dog_ids))
        if max_folds:
            splits = splits[:max_folds]
        for i, (train_mask, test_mask, held) in enumerate(splits, 1):
            print(f"  fold {i}/{n_folds} held_out={held}", flush=True)
            r = _run_fold(
                bundle.X[train_mask], bundle.y[train_mask],
                bundle.X[test_mask], bundle.y[test_mask],
                cfg, train_cfg,
            )
            r["y_test"] = bundle.y[test_mask]
            fold_results.append(r)
    else:
        train_mask, test_mask, _, test_dogs = holdout_split(
            bundle.dog_ids, train_cfg.get("test_dog_fraction", 0.2), train_cfg.get("seed", 42),
        )
        print(f"  holdout test dogs: {test_dogs}", flush=True)
        r = _run_fold(
            bundle.X[train_mask], bundle.y[train_mask],
            bundle.X[test_mask], bundle.y[test_mask],
            cfg, train_cfg,
        )
        r["y_test"] = bundle.y[test_mask]
        fold_results.append(r)

    metrics = _aggregate_metrics(fold_results, cfg, list(bundle.class_names))
    flat_true = np.concatenate([r["y_test"] for r in fold_results])
    flat_pred = np.concatenate([r["flat_pred"] for r in fold_results])
    save_confusion_matrix(flat_true, flat_pred, list(bundle.class_names), out_dir / "e2e_confusion_matrix.png")

    summary = {"split": split, "metrics": metrics, "lie_recall_e2e": lie_recall(metrics["end_to_end"], 2)}
    if "stage2_static" in metrics:
        summary["lie_recall_stage2"] = lie_recall(metrics["stage2_static"], 2)
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Stage1 macro-F1={metrics['stage1']['macro_f1']:.4f}", flush=True)
    if "stage2_static" in metrics:
        print(f"Stage2-static macro-F1={metrics['stage2_static']['macro_f1']:.4f}", flush=True)
    print(f"End-to-end macro-F1={metrics['end_to_end']['macro_f1']:.4f}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="dog/configs/hierarchical.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output", default="dog/outputs/hierarchical")
    parser.add_argument("--loso", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--max-dogs", type=int, default=3)
    parser.add_argument("--class-weight", default=None, choices=[None, "balanced"], nargs="?")
    args = parser.parse_args()

    with (ROOT / args.config).open() as f:
        train_cfg = yaml.safe_load(f)
    hcfg = _hier_cfg(train_cfg)

    data_path = Path(args.data or train_cfg["default_data"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Missing {data_path}. Run preprocess first.")

    bundle = load_processed_npz(data_path)
    run_tag = data_path.stem

    if args.class_weight:
        train_cfg = dict(train_cfg)
        train_cfg["class_weight"] = args.class_weight

    if args.smoke_test:
        bundle = subset_bundle_for_smoke(bundle, max_dogs=args.max_dogs)
        train_cfg = dict(train_cfg)
        train_cfg["rf_n_estimators"] = 10
        run_tag = f"{run_tag}_smoke"

    out_base = ROOT / args.output
    out_dir = out_base / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    split = "loso" if args.loso else "holdout"
    max_folds = 2 if (args.smoke_test and args.loso) else args.max_folds
    print(f"split={split} | data={run_tag} | ch={bundle.X.shape[2]} | out={out_dir}", flush=True)

    metrics = run_evaluation(bundle, hcfg, train_cfg, out_dir, split, max_folds)
    append_experiment_log(
        ROOT / "dog/docs/experiment_log.md",
        {
            "run_id": str(out_dir.relative_to(ROOT)),
            "hierarchical": True,
            "split": split,
            "e2e_macro_f1": round(metrics["end_to_end"]["macro_f1"], 4),
        },
    )
    print(f"Results -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
