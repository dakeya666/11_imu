"""Many-to-many temporal classifier (FilterNet-style) for 6-ch IMU @ 50Hz."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FilterNetLite(nn.Module):
    """Lightweight multiscale CNN + BiLSTM many-to-many head."""

    def __init__(self, in_channels: int = 6, num_classes: int = 2, hidden: int = 64):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2),
            nn.ReLU(),
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, 32, 15, padding=7),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=4, padding=2),
            nn.ReLU(),
        )
        self.fuse = nn.Conv1d(128, hidden, 1)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Conv1d(hidden * 2, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = F.interpolate(self.branch2(x), size=b1.shape[-1], mode="linear", align_corners=False)
        h = self.fuse(torch.cat([b1, b2], dim=1))
        h = h.transpose(1, 2)
        h, _ = self.lstm(h)
        h = h.transpose(1, 2)
        return self.head(h)


def window_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits.mean(dim=-1)
