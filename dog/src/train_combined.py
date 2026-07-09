"""Train baselines on merged posture + DogMove (vxhx) datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.src.data.loso import loso_splits
from shared.src.evaluate import append_experiment_log, compute_metrics, lie_recall, save_confusion_matrix, save_metrics
from dog.src.data.dataset_dog import load_processed_npz, subset_bundle_for_smoke
from dog.src.models.baselines import predict_rf, train_rf
from dog.src.models.hierarchical import HierarchicalConfig, HierarchicalRF, flat_to_stage1
from dog.src.train_baseline import holdout_split


def _run_rf_oof(X: np.ndarray, y: np.ndarray, dog_ids: np.ndarray, loso: bool, n_estimators: int) -> tuple[np.ndarray, np.ndarray]:
    if loso:
        oof_t, oof_p = [], []
        for train_m, test_m, _ in loso_splits(dog_ids.astype(str)):
            clf = train_rf(X[train_m], y[train_m], n_estimators=n_estimators)
            oof_p.append(predict_rf(clf, X[test_m]))
            oof_t.append(y[test_m])
        return np.concatenate(oof_t), np.concatenate(oof_p)

    train_m, test_m, _, _ = holdout_split(dog_ids)
    clf = train_rf(X[train_m], y[train_m], n_estimators=n_estimators)
    return y[test_m], predict_rf(clf, X[test_m])


def _run_hier_oof(
    X: np.ndarray,
    y: np.ndarray,
    dog_ids: np.ndarray,
    cfg: HierarchicalConfig,
    loso: bool,
    n_estimators: int,
    class_weight: str | None,
) -> dict:
    if loso:
        s1_t, s1_p, s2_t, s2_p, flat_t, flat_p, static_masks = [], [], [], [], [], [], []
        for train_m, test_m, _ in loso_splits(dog_ids.astype(str)):
            model = HierarchicalRF(cfg, n_estimators=n_estimators, class_weight=class_weight)
            model.fit(X[train_m], y[train_m])
            s1_pred, s2_pred, flat_pred = model.predict(X[test_m])
            y_s1 = flat_to_stage1(y[test_m], cfg)
            static_mask = y_s1 == 0
            remap = {old: i for i, old in enumerate(cfg.static_class_ids)}
            y_s2 = np.array([remap[int(v)] for v in y[test_m][static_mask]], dtype=np.int64)

            s1_t.append(y_s1)
            s1_p.append(s1_pred)
            flat_t.append(y[test_m])
            flat_p.append(flat_pred)
            if static_mask.any():
                s2_t.append(y_s2)
                s2_p.append(s2_pred[static_mask])
            static_masks.append(static_mask)

        y_flat_t, y_flat_p = np.concatenate(flat_t), np.concatenate(flat_p)
        y_s1_t, y_s1_p = np.concatenate(s1_t), np.concatenate(s1_p)
        if s2_t:
            y_s2_t, y_s2_p = np.concatenate(s2_t), np.concatenate(s2_p)
        else:
            y_s2_t = y_s2_p = np.array([], dtype=np.int64)

        return {
            "end_to_end": compute_metrics(y_flat_t, y_flat_p),
            "stage1": compute_metrics(y_s1_t, y_s1_p),
            "stage2_static": compute_metrics(y_s2_t, y_s2_p) if len(y_s2_t) else {},
            "flat_class_names": list(cfg.stage2_names) + ["walking"],
        }

    train_m, test_m, _, _ = holdout_split(dog_ids)
    model = HierarchicalRF(cfg, n_estimators=n_estimators, class_weight=class_weight)
    model.fit(X[train_m], y[train_m])
    s1_pred, s2_pred, flat_pred = model.predict(X[test_m])
    y_test = y[test_m]
    y_s1 = flat_to_stage1(y_test, cfg)
    static_mask = y_s1 == 0
    remap = {old: i for i, old in enumerate(cfg.static_class_ids)}
    y_s2 = np.array([remap[int(v)] for v in y_test[static_mask]], dtype=np.int64)

    return {
        "end_to_end": compute_metrics(y_test, flat_pred),
        "stage1": compute_metrics(y_s1, s1_pred),
        "stage2_static": compute_metrics(y_s2, s2_pred[static_mask]) if static_mask.any() else {},
        "flat_class_names": ["standing", "sitting", "lying down", "walking"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train on merged mpph + DogMove CSV datasets")
    parser.add_argument("--data", default="dog/data/processed/merged_core4_50hz.npz")
    parser.add_argument("--config", default="dog/configs/combined.yaml")
    parser.add_argument("--output", default="dog/outputs/combined_baseline")
    parser.add_argument("--model", choices=["rf", "hierarchical", "both"], default="both")
    parser.add_argument("--loso", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--class-weight", default=None)
    args = parser.parse_args()

    cfg_path = ROOT / args.config
    train_cfg = yaml.safe_load(cfg_path.open()) if cfg_path.exists() else {}
    hcfg = HierarchicalConfig(
        dynamic_class_id=train_cfg.get("dynamic_class_id", 3),
        static_class_ids=tuple(train_cfg.get("static_class_ids", [0, 1, 2])),
    )

    data_path = ROOT / args.data
    bundle = load_processed_npz(data_path)
    if args.smoke_test:
        bundle = subset_bundle_for_smoke(bundle, max_dogs=5)

    split = "loso" if args.loso else "holdout"
    run_tag = data_path.stem + ("_smoke" if args.smoke_test else "")
    out_dir = ROOT / args.output / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = list(bundle.class_names)
    n_estimators = train_cfg.get("rf_n_estimators", 200)
    class_weight = args.class_weight or train_cfg.get("class_weight")
    summary: dict = {
        "data": str(args.data),
        "split": split,
        "n_windows": int(len(bundle.y)),
        "n_dogs": int(len(np.unique(bundle.dog_ids))),
        "class_names": class_names,
        "models": {},
    }

    if args.model in ("rf", "both"):
        y_true, y_pred = _run_rf_oof(bundle.X, bundle.y, bundle.dog_ids, args.loso, n_estimators)
        rf_metrics = compute_metrics(y_true, y_pred)
        save_metrics(rf_metrics, out_dir / "rf")
        save_confusion_matrix(y_true, y_pred, class_names, out_dir / "rf" / "confusion_matrix.png")
        summary["models"]["rf"] = rf_metrics
        print(f"RF macro-F1={rf_metrics['macro_f1']:.4f} lie_recall={lie_recall(rf_metrics):.4f}", flush=True)

    if args.model in ("hierarchical", "both"):
        hier_metrics = _run_hier_oof(
            bundle.X, bundle.y, bundle.dog_ids, hcfg, args.loso, n_estimators, class_weight,
        )
        save_metrics(hier_metrics["end_to_end"], out_dir / "hierarchical", prefix="e2e")
        summary["models"]["hierarchical"] = hier_metrics
        e2e = hier_metrics["end_to_end"]
        print(
            f"Hierarchical e2e macro-F1={e2e['macro_f1']:.4f} "
            f"lie_recall={lie_recall(e2e):.4f}",
            flush=True,
        )
        # Fit full-data model for deployment / private inference
        deploy_model = HierarchicalRF(hcfg, n_estimators=n_estimators, class_weight=class_weight)
        deploy_model.fit(bundle.X, bundle.y)
        joblib.dump(deploy_model, out_dir / "hierarchical_rf.joblib")
        print(f"Saved deployment model -> {out_dir / 'hierarchical_rf.joblib'}", flush=True)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    append_experiment_log(
        ROOT / "dog/docs/experiment_log.md",
        {
            "run_id": str(out_dir.relative_to(ROOT)),
            "combined": True,
            "split": split,
            "rf_macro_f1": summary["models"].get("rf", {}).get("macro_f1"),
            "hier_e2e_f1": summary["models"].get("hierarchical", {}).get("end_to_end", {}).get("macro_f1"),
        },
    )
    print(f"Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
