"""Baseline models: Random Forest, 1D-CNN, CNN-LSTM."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

from shared.src.data.base_preprocess import extract_handcrafted_features_batch


def train_rf(X_train: np.ndarray, y_train: np.ndarray, n_estimators: int = 200, class_weight: str | None = None) -> RandomForestClassifier:
    feats = extract_handcrafted_features_batch(X_train)
    cw = class_weight if class_weight in ("balanced", "balanced_subsample") else None
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1, class_weight=cw)
    clf.fit(feats, y_train)
    return clf


def predict_rf(clf: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    feats = extract_handcrafted_features_batch(X)
    return clf.predict(feats)


class CNN1D(nn.Module):
    def __init__(self, in_channels: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x).squeeze(-1)
        return self.head(h)


class CNNLSTM(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, hidden: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out[:, -1, :])


def build_dl_model(name: str, in_channels: int, n_classes: int) -> nn.Module:
    if name == "cnn1d":
        return CNN1D(in_channels, n_classes)
    if name == "cnn_lstm":
        return CNNLSTM(in_channels, n_classes)
    raise ValueError(f"Unknown model: {name}")
