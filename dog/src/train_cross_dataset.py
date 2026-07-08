"""Cross-dataset evaluation: train on dataset A, test on dataset B."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.src.evaluate import compute_metrics
from dog.src.data.dataset_dog import load_processed_npz
from dog.src.models.hierarchical import HierarchicalConfig, HierarchicalRF


CORE4 = ["standing", "sitting", "lying down", "walking"]
LABEL_MAP_BEHAVIOR = {
    "standing": "standing",
    "sitting": "sitting",
    "lying on chest": "lying down",
    "walking": "walking",
    "trotting": "walking",
    "galloping": "walking",
    "sniffing": "walking",
}


def remap_labels(y: np.ndarray, src_names: list[str], target_names: list[str], mapping: dict[str, str]) -> np.ndarray:
    src_id = {n: i for i, n in enumerate(src_names)}
    tgt_id = {n: i for i, n in enumerate(target_names)}
    out = np.full_like(y, -1)
    for i, name in enumerate(src_names):
        mapped = mapping.get(name, name)
        if mapped in tgt_id:
            out[y == i] = tgt_id[mapped]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Train npz (e.g. posture neck_6)")
    parser.add_argument("--test", required=True, help="Test npz (e.g. behavior collar)")
    parser.add_argument("--output", default="dog/outputs/cross_dataset")
    args = parser.parse_args()

    train_b = load_processed_npz(ROOT / args.train)
    test_b = load_processed_npz(ROOT / args.test)

    y_test = remap_labels(test_b.y, list(test_b.class_names), CORE4, LABEL_MAP_BEHAVIOR)
    valid = y_test >= 0
    if valid.sum() == 0:
        raise RuntimeError("No overlapping labels after mapping.")

    cfg = HierarchicalConfig()
    model = HierarchicalRF(cfg, n_estimators=200)
    model.fit(train_b.X, train_b.y)
    _, _, pred = model.predict(test_b.X[valid])

    metrics = compute_metrics(y_test[valid], pred)
    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "train": args.train,
        "test": args.test,
        "n_test": int(valid.sum()),
        "metrics": metrics,
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Cross-dataset macro-F1={metrics['macro_f1']:.4f} n={valid.sum()}", flush=True)


if __name__ == "__main__":
    main()
