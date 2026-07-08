"""Evaluation metrics and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def lie_recall(metrics: dict, lie_class_id: int = 2) -> float:
    pc = metrics.get("per_class", {})
    key = str(lie_class_id)
    if key in pc:
        return float(pc[key].get("recall", 0.0))
    return 0.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str] | None = None) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_metrics(metrics: dict[str, Any], out_dir: Path, prefix: str = "metrics") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prefix}.json"
    with path.open("w") as f:
        json.dump(metrics, f, indent=2)
    return path


def append_experiment_log(log_path: Path, entry: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if log_path.exists():
        lines.append("")
    lines.append(f"## {entry.get('run_id', 'run')}")
    for k, v in entry.items():
        lines.append(f"- **{k}**: {v}")
    with log_path.open("a") as f:
        f.write("\n".join(lines) + "\n")
