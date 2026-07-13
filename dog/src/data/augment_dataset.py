"""Augmented WindowDataset wrapper for train_baseline."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from dog.src.data.augment_imu import AugmentConfig, apply_imu_augment


class AugmentWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, cfg: AugmentConfig):
        self.X = X
        self.y = y
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = apply_imu_augment(self.X[i], self.cfg)
        return torch.from_numpy(x).float().transpose(0, 1), torch.tensor(self.y[i], dtype=torch.long)
