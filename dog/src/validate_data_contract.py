"""Validate merged Core-4 data contract and write merge metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dog.src.data.dataset_dog import load_processed_npz
from dog.src.data.merge_datasets import BEHAVIOR_TO_CORE4, CORE4, POSTURE_TO_CORE4


def validate_npz(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    bundle = load_processed_npz(path)
    names = list(bundle.class_names)
    if names != CORE4:
        raise ValueError(f"Expected Core-4 {CORE4}, got {names}")
    per_class = {names[i]: int((bundle.y == i).sum()) for i in range(len(names))}
    return {
        "path": str(path.relative_to(ROOT)),
        "n_windows": int(len(bundle.y)),
        "n_dogs": int(len(np.unique(bundle.dog_ids))),
        "shape": list(bundle.X.shape),
        "class_names": names,
        "per_class": per_class,
        "mapping": {
            "posture_to_core4": POSTURE_TO_CORE4,
            "behavior_to_core4": BEHAVIOR_TO_CORE4,
            "sniffing_to_walking": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", default="dog/data/processed/merged_core4_50hz.npz")
    parser.add_argument("--output", default="dog/data/processed/merged_core4_50hz.json")
    args = parser.parse_args()

    merged = ROOT / args.merged
    meta = validate_npz(merged)
    cfg = yaml.safe_load((ROOT / "dog/configs/core4.yaml").read_text())
    meta["config"] = cfg

    out = ROOT / args.output
    out.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
