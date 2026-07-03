"""Dog IMU dataset loading and synthetic data for smoke tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class ProcessedBundle:
    X: np.ndarray  # (N, T, C)
    y: np.ndarray  # (N,)
    dog_ids: np.ndarray  # (N,)
    class_names: list[str]


class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float().transpose(1, 2)  # (N, C, T)
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def load_processed_npz(path: Path) -> ProcessedBundle:
    data = np.load(path, allow_pickle=True)
    dog_ids = data["dog_ids"] if "dog_ids" in data.files else data["subject_id"]
    return ProcessedBundle(
        X=data["X"],
        y=data["y"],
        dog_ids=dog_ids,
        class_names=list(data["class_names"]),
    )


def subset_bundle_for_smoke(
    bundle: ProcessedBundle,
    max_dogs: int = 3,
    max_windows_per_dog: int = 80,
    seed: int = 42,
) -> ProcessedBundle:
    """Keep a small subset for fast pipeline verification."""
    rng = np.random.default_rng(seed)
    unique_dogs = np.unique(bundle.dog_ids)
    keep_dogs = unique_dogs[:max_dogs] if len(unique_dogs) > max_dogs else unique_dogs

    idx_list = []
    for dog in keep_dogs:
        dog_idx = np.where(bundle.dog_ids == dog)[0]
        if len(dog_idx) > max_windows_per_dog:
            dog_idx = rng.choice(dog_idx, size=max_windows_per_dog, replace=False)
        idx_list.append(dog_idx)

    idx = np.concatenate(idx_list)
    remap = {old: i for i, old in enumerate(keep_dogs)}
    new_dog_ids = np.array([remap[d] for d in bundle.dog_ids[idx]], dtype=bundle.dog_ids.dtype)
    return ProcessedBundle(
        X=bundle.X[idx],
        y=bundle.y[idx],
        dog_ids=new_dog_ids,
        class_names=bundle.class_names,
    )


def make_synthetic_bundle(
    n_dogs: int = 5,
    windows_per_dog: int = 40,
    window_len: int = 100,
    n_channels: int = 3,
    n_classes: int = 5,
    seed: int = 42,
) -> ProcessedBundle:
    rng = np.random.default_rng(seed)
    class_names = [f"class_{i}" for i in range(n_classes)]
    X_list, y_list, dog_list = [], [], []
    for d in range(n_dogs):
        for _ in range(windows_per_dog):
            label = int(rng.integers(0, n_classes))
            base = rng.normal(label * 0.5, 1.0, size=(window_len, n_channels))
            X_list.append(base.astype(np.float32))
            y_list.append(label)
            dog_list.append(d)
    return ProcessedBundle(
        X=np.stack(X_list),
        y=np.asarray(y_list, dtype=np.int64),
        dog_ids=np.asarray(dog_list),
        class_names=class_names,
    )

