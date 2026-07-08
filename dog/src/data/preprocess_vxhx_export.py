"""Load MATLAB-exported vxhx934tbn CSV export and build collar 6-axis npz."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dog.src.data.preprocess_mendeley_behavior import (
    BEHAVIOR_CLASSES,
    LABEL_TO_ID,
    preprocess_from_export_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="dog/configs/datasets.yaml")
    parser.add_argument("--export-dir", default=None, help="CSV directory (default: dog/data/csv from config)")
    parser.add_argument("--sensor", default="collar", choices=["collar", "neck"])
    parser.add_argument("--target-hz", type=int, default=None, help="Override target Hz (default from config)")
    args = parser.parse_args()

    with (ROOT / args.config).open() as f:
        raw_cfg = yaml.safe_load(f)
    bcfg = raw_cfg["mendeley_behavior"]
    export_dir = Path(args.export_dir) if args.export_dir else ROOT / bcfg.get(
        "export_dir", "dog/data/vxhx934tbn/export"
    )
    target_hz = args.target_hz or bcfg["target_rate_hz"]

    if not export_dir.exists() or not (export_dir / "manifest.json").exists():
        print(
            "Export directory missing or empty.\n"
            "Run in MATLAB: run('dog/scripts/export_dogmove_mat.m')\n"
            f"Expected: {export_dir}/manifest.json"
        )
        sys.exit(1)

    X, y, dog_ids, class_names = preprocess_from_export_dir(
        export_dir,
        bcfg["sample_rate_hz"],
        target_hz,
        bcfg["window_sec"],
        bcfg["stride_sec"],
        bcfg["transition_trim_sec"],
    )
    out_dir = ROOT / bcfg["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.sensor}_{target_hz}hz.npz"
    np.savez_compressed(out_path, X=X, y=y, dog_ids=dog_ids, class_names=np.array(class_names))
    print(f"Saved {len(y)} windows, {len(np.unique(dog_ids))} dogs -> {out_path}")


if __name__ == "__main__":
    main()
