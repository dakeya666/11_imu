"""Export hierarchical RF stages to ONNX and benchmark CPU latency."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dog.src.data.dataset_dog import load_processed_npz
from dog.src.models.hierarchical import HierarchicalConfig, HierarchicalRF
from shared.src.data.base_preprocess import extract_handcrafted_features_batch


def export_sklearn_onnx(clf, n_features: int, path: Path, name: str) -> bool:
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        print("skl2onnx not installed; skip ONNX export")
        return False

    initial = [("input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(clf, initial_types=initial, target_opset=12)
    out = path / f"{name}.onnx"
    with out.open("wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"Exported {out}")
    return True


def benchmark_rf(clf, X: np.ndarray, n_runs: int = 200) -> dict:
    feats = extract_handcrafted_features_batch(X[:1])
    n_feat = feats.shape[1]
    warm = extract_handcrafted_features_batch(X[:32])
    clf.predict(warm)
    batch = extract_handcrafted_features_batch(X[:32])
    t0 = time.perf_counter()
    for _ in range(n_runs):
        clf.predict(batch)
    elapsed_ms = (time.perf_counter() - t0) / n_runs * 1000
    return {"batch_size": 32, "n_features": n_feat, "ms_per_batch": elapsed_ms, "ms_per_window": elapsed_ms / 32}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz")
    parser.add_argument("--output", default="dog/outputs/onnx")
    args = parser.parse_args()

    bundle = load_processed_npz(ROOT / args.data)
    cfg = HierarchicalConfig()
    model = HierarchicalRF(cfg, n_estimators=50)
    model.fit(bundle.X, bundle.y)

    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    n_feat = extract_handcrafted_features_batch(bundle.X[:1]).shape[1]
    export_sklearn_onnx(model.stage1, n_feat, out_dir, "stage1_static_dynamic")
    if model.stage2 is not None:
        export_sklearn_onnx(model.stage2, n_feat, out_dir, "stage2_static3")

    bench = {
        "stage1": benchmark_rf(model.stage1, bundle.X),
    }
    if model.stage2 is not None:
        bench["stage2"] = benchmark_rf(model.stage2, bundle.X)

    with (out_dir / "latency_benchmark.json").open("w") as f:
        json.dump(bench, f, indent=2)
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
