"""Unified Core-4 evaluation: window-level + frame-level metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from shared.src.evaluate import compute_metrics, lie_recall, save_confusion_matrix, save_metrics


CORE4 = ["standing", "sitting", "lying down", "walking"]
LIE_ID = 2


def window_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str] | None = None) -> dict[str, Any]:
    names = class_names or CORE4
    m = compute_metrics(y_true, y_pred)
    m["lie_recall"] = lie_recall(m, LIE_ID)
    m["class_names"] = names
    return m


def frame_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    m = compute_metrics(y_true, y_pred)
    m["lie_recall"] = lie_recall(m, LIE_ID)
    return m


def event_boundary_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tolerance: int = 5,
) -> dict[str, float]:
    """F1 for detecting label transitions within +/- tolerance frames."""
    if len(y_true) < 2:
        return {"boundary_precision": 0.0, "boundary_recall": 0.0, "boundary_f1": 0.0}

    true_edges = set(np.where(y_true[1:] != y_true[:-1])[0] + 1)
    pred_edges = set(np.where(y_pred[1:] != y_pred[:-1])[0] + 1)

    if not pred_edges and not true_edges:
        return {"boundary_precision": 1.0, "boundary_recall": 1.0, "boundary_f1": 1.0}
    if not pred_edges:
        return {"boundary_precision": 0.0, "boundary_recall": 0.0, "boundary_f1": 0.0}

    matched_true = set()
    matched_pred = set()
    for pe in pred_edges:
        for te in true_edges:
            if abs(pe - te) <= tolerance:
                matched_true.add(te)
                matched_pred.add(pe)
                break

    prec = len(matched_pred) / len(pred_edges) if pred_edges else 0.0
    rec = len(matched_true) / len(true_edges) if true_edges else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"boundary_precision": prec, "boundary_recall": rec, "boundary_f1": f1}


def aggregate_loso_results(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["accuracy", "macro_f1", "weighted_f1", "lie_recall"]
    out: dict[str, Any] = {"n_folds": len(fold_metrics), "per_fold": fold_metrics}
    for k in keys:
        vals = [float(f[k]) for f in fold_metrics if k in f]
        if vals:
            out[k] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals))
    return out


def save_eval_report(
    out_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
    prefix: str = "window",
    frame_true: np.ndarray | None = None,
    frame_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    names = class_names or CORE4
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    wm = window_metrics(y_true, y_pred, names)
    report["window"] = wm
    save_metrics(wm, out_dir, prefix=f"{prefix}_metrics")
    save_confusion_matrix(y_true, y_pred, names, out_dir / f"{prefix}_confusion_matrix.png")

    if frame_true is not None and frame_pred is not None:
        fm = frame_metrics(frame_true, frame_pred)
        fm.update(event_boundary_f1(frame_true, frame_pred))
        report["frame"] = fm
        save_metrics(fm, out_dir, prefix="frame_metrics")

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(report, indent=2))
    return report
