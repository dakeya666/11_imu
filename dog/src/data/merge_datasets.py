"""Merge mpph6bmn7g posture + vxhx934tbn behavior into unified training npz."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dog.src.data.dataset_dog import ProcessedBundle, load_processed_npz

# Harmonized Core-4 (product v1 static + walk)
CORE4 = ["standing", "sitting", "lying down", "walking"]

POSTURE_TO_CORE4 = {
    "standing": "standing",
    "sitting": "sitting",
    "lying down": "lying down",
    "walking": "walking",
    "body shake": None,
}

BEHAVIOR_TO_CORE4 = {
    "standing": "standing",
    "sitting": "sitting",
    "lying on chest": "lying down",
    "walking": "walking",
    "trotting": "walking",
    "galloping": "walking",
    "sniffing": "walking",
}

# Extended taxonomy for hierarchical Stage2-dynamic (vxhx-only classes kept)
EXTENDED7 = [
    "standing",
    "sitting",
    "lying down",
    "walking",
    "trot",
    "gallop",
    "sniff",
]

BEHAVIOR_TO_EXT7 = {
    "standing": "standing",
    "sitting": "sitting",
    "lying on chest": "lying down",
    "walking": "walking",
    "trotting": "trot",
    "galloping": "gallop",
    "sniffing": "sniff",
}

POSTURE_TO_EXT7 = {
    "standing": "standing",
    "sitting": "sitting",
    "lying down": "lying down",
    "walking": "walking",
    "body shake": None,
}


def _remap_y(
    y: np.ndarray,
    src_names: list[str],
    mapping: dict[str, str | None],
    target_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    tgt_id = {n: i for i, n in enumerate(target_names)}
    out = np.full_like(y, -1)
    for src_i, name in enumerate(src_names):
        mapped = mapping.get(name, name)
        if mapped is None or mapped not in tgt_id:
            continue
        out[y == src_i] = tgt_id[mapped]
    return out, out >= 0


def _align_time(X: np.ndarray, target_t: int) -> np.ndarray:
    if X.shape[1] == target_t:
        return X
    scale = target_t / X.shape[1]
    out = np.zeros((len(X), target_t, X.shape[2]), dtype=np.float32)
    for i in range(len(X)):
        for c in range(X.shape[2]):
            out[i, :, c] = zoom(X[i, :, c], scale, order=1)
    return out


def _align_channels(X: np.ndarray, target_c: int) -> np.ndarray:
    if X.shape[2] == target_c:
        return X
    if target_c == 6 and X.shape[2] == 3:
        return np.concatenate([X, np.zeros_like(X)], axis=2)
    if target_c == 3 and X.shape[2] == 6:
        return X[:, :, :3]
    raise ValueError(f"Cannot align channels {X.shape[2]} -> {target_c}")


def _dataset_zscore(X: np.ndarray, dataset_id: int, dataset_ids: np.ndarray) -> np.ndarray:
    out = X.copy()
    mask = dataset_ids == dataset_id
    if not mask.any():
        return out
    ref = out[mask]
    mean = ref.mean(axis=(0, 1), keepdims=True)
    std = ref.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    out[mask] = (ref - mean) / std
    return out


def merge_bundles(
    bundles: list[tuple[ProcessedBundle, int, dict[str, str | None], str]],
    taxonomy: str = "core4",
    target_t: int | None = None,
    target_c: int = 6,
    per_dataset_zscore: bool = False,
    dog_id_offset: int = 1000,
) -> ProcessedBundle:
    """Merge multiple bundles with label harmonization.

    Each item: (bundle, dataset_index, label_map, display_name)
    """
    if taxonomy == "core4":
        class_names = CORE4
    elif taxonomy == "ext7":
        class_names = EXTENDED7
    else:
        raise ValueError(f"Unknown taxonomy: {taxonomy}")

    xs, ys, dogs, ds_ids = [], [], [], []
    for bi, (bundle, ds_idx, label_map, _name) in enumerate(bundles):
        y_new, valid = _remap_y(bundle.y, list(bundle.class_names), label_map, class_names)
        if not valid.any():
            continue
        X = bundle.X[valid]
        y = y_new[valid]
        d = bundle.dog_ids[valid].astype(np.int64) + bi * dog_id_offset
        xs.append(X)
        ys.append(y)
        dogs.append(d)
        ds_ids.append(np.full(len(y), ds_idx, dtype=np.int64))

    if not xs:
        raise RuntimeError("No valid windows after label mapping.")

    X = np.concatenate(xs)
    y = np.concatenate(ys)
    dog_ids = np.concatenate(dogs)
    dataset_ids = np.concatenate(ds_ids)

    t = target_t or max(x.shape[1] for x in xs)
    X = _align_channels(X, target_c)
    X = _align_time(X, t)

    if per_dataset_zscore:
        for ds_idx in np.unique(dataset_ids):
            X = _dataset_zscore(X, int(ds_idx), dataset_ids)

    return ProcessedBundle(X, y, dog_ids, class_names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--posture", default="dog/data/processed/mendeley_posture/neck_6_50hz_4cls.npz")
    parser.add_argument("--behavior", default="dog/data/processed/mendeley_behavior/collar_50hz.npz")
    parser.add_argument("--output", default="dog/data/processed/merged_core4_50hz.npz")
    parser.add_argument("--taxonomy", choices=["core4", "ext7"], default="core4")
    parser.add_argument("--per-dataset-zscore", action="store_true")
    parser.add_argument("--target-t", type=int, default=100)
    args = parser.parse_args()

    posture = load_processed_npz(ROOT / args.posture)
    behavior_path = ROOT / args.behavior
    if not behavior_path.exists():
        alt = ROOT / "dog/data/processed/mendeley_behavior/collar_25hz.npz"
        if alt.exists():
            behavior_path = alt
        else:
            raise FileNotFoundError(
                f"Missing {args.behavior}. Run export + preprocess first."
            )
    behavior = load_processed_npz(behavior_path)

    if args.taxonomy == "core4":
        posture_map, behavior_map = POSTURE_TO_CORE4, BEHAVIOR_TO_CORE4
    else:
        posture_map, behavior_map = POSTURE_TO_EXT7, BEHAVIOR_TO_EXT7

    merged = merge_bundles(
        [
            (posture, 0, posture_map, "mpph6bmn7g"),
            (behavior, 1, behavior_map, "vxhx934tbn"),
        ],
        taxonomy=args.taxonomy,
        target_t=args.target_t,
        target_c=6,
        per_dataset_zscore=args.per_dataset_zscore,
    )

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X=merged.X,
        y=merged.y,
        dog_ids=merged.dog_ids,
        class_names=np.array(merged.class_names),
    )
    meta = {
        "posture": str(args.posture),
        "behavior": str(behavior_path),
        "taxonomy": args.taxonomy,
        "n_windows": int(len(merged.y)),
        "n_dogs": int(len(np.unique(merged.dog_ids))),
        "class_names": merged.class_names,
        "per_class": {merged.class_names[i]: int((merged.y == i).sum()) for i in range(len(merged.class_names))},
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
