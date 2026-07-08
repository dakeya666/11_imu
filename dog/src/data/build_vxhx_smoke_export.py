"""Build vxhx-style CSV export from posture df_raw for pipeline smoke tests.

Not a substitute for real vxhx934tbn data — use export_dogmove_mat.m for production.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dog.src.data.preprocess_mendeley_posture import _normalize_columns, SENSOR_PRESETS

POSTURE_TO_BEHAVIOR = {
    "standing": "standing",
    "sitting": "sitting",
    "lying down": "lying on chest",
    "walking": "walking",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=None, help="df_raw.csv path")
    parser.add_argument("--output", default="dog/data/vxhx934tbn/export_smoke")
    parser.add_argument("--max-dogs", type=int, default=5)
    args = parser.parse_args()

    candidates = [
        Path(args.raw) if args.raw else None,
        ROOT / "dog/data/MendeleyData/df_raw.csv",
        Path("/Users/kyle/workspace/01_AnimalActivityRecognition/dog/data/MendeleyData/df_raw.csv"),
    ]
    raw_path = next((p for p in candidates if p and p.exists()), None)
    if raw_path is None:
        raise FileNotFoundError("df_raw.csv not found; pass --raw")

    cols_needed = ["Subject", "Posture"] + SENSOR_PRESETS["neck_6"]
    df = pd.read_csv(raw_path, low_memory=False)
    df = _normalize_columns(df)
    missing = [c for c in cols_needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns {missing} in {raw_path}")
    df = df[cols_needed]
    df = df[df["Posture"].str.strip().str.lower().isin(POSTURE_TO_BEHAVIOR)].copy()
    dogs = df["Subject"].astype(str).unique()[: args.max_dogs]
    df = df[df["Subject"].astype(str).isin(dogs)]

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    dog_ids = []

    for i, (subj, g) in enumerate(df.groupby("Subject")):
        g = g.sort_index()
        sig = g[SENSOR_PRESETS["neck_6"]].values.astype(np.float32)
        beh = g["Posture"].str.strip().str.lower().map(POSTURE_TO_BEHAVIOR).values
        out = pd.DataFrame({
            "acc_x": sig[:, 0], "acc_y": sig[:, 1], "acc_z": sig[:, 2],
            "gyr_x": sig[:, 3], "gyr_y": sig[:, 4], "gyr_z": sig[:, 5],
            "behavior": beh,
        })
        dog_id = int("".join(c for c in str(subj) if c.isdigit()) or (100 + i))
        fname = f"dog_{dog_id}_test_1_neck.csv"
        out.to_csv(out_dir / fname, index=False)
        files.append(fname)
        dog_ids.append(dog_id)

    manifest = {
        "files": files,
        "dog_ids": sorted(set(dog_ids)),
        "n_sessions": len(files),
        "n_dogs": len(set(dog_ids)),
        "sample_rate_hz": 100,
        "source": "posture_smoke_proxy",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Smoke export: {len(files)} sessions -> {out_dir}")


if __name__ == "__main__":
    main()
