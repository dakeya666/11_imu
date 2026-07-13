"""Whistle FilterNet ms-C/L style many-to-many classifier for 6-ch IMU @ 50Hz.

Architecture follows Chambers et al., Sensors 2020 (multiscale strided CNN + BiLSTM).
Optional wrapper for third_party/FilterNet when submodule is present.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY = ROOT / "third_party" / "FilterNet"


class FilterNetMSCL(nn.Module):
    """Multiscale pooled CNN + BiLSTM many-to-many head (ms-C/L variant)."""

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 4,
        hidden: int = 64,
        stride_ratio: int = 2,
    ):
        super().__init__()
        self.stride_ratio = stride_ratio
        self.branch_short = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2),
            nn.ReLU(),
        )
        self.branch_long = nn.Sequential(
            nn.Conv1d(in_channels, 32, 15, padding=7),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=4, padding=2),
            nn.ReLU(),
        )
        self.fuse = nn.Conv1d(128, hidden, 1)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Conv1d(hidden * 2, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) -> logits (B, num_classes, T_out)."""
        b1 = self.branch_short(x)
        b2 = F.interpolate(self.branch_long(x), size=b1.shape[-1], mode="linear", align_corners=False)
        h = self.fuse(torch.cat([b1, b2], dim=1))
        h = h.transpose(1, 2)
        h, _ = self.lstm(h)
        h = h.transpose(1, 2)
        return self.head(h)

    @property
    def output_stride(self) -> int:
        return self.stride_ratio


def build_filternet_mscl(in_channels: int, num_classes: int) -> nn.Module:
    """Prefer official Whistle FilterNet if installed; else local ms-C/L."""
    if THIRD_PARTY.exists() and (THIRD_PARTY / "filternet").exists():
        sys.path.insert(0, str(THIRD_PARTY))
        try:
            from filternet.models import FilterNetModel  # type: ignore

            return FilterNetModel(
                in_channels=in_channels,
                num_classes=num_classes,
                variant="ms-C/L",
            )
        except Exception:
            pass
    return FilterNetMSCL(in_channels, num_classes)


def upsample_logits_to_input(logits: torch.Tensor, target_len: int) -> torch.Tensor:
    """Align many-to-many logits to input sequence length."""
    if logits.shape[-1] == target_len:
        return logits
    return F.interpolate(logits, size=target_len, mode="linear", align_corners=False)


def hanning_blend(chunks: list[np.ndarray], overlap: int) -> np.ndarray:
    """Weighted average of overlapping 1D label/logit chunks."""
    import numpy as np

    if not chunks:
        return np.array([])
    if len(chunks) == 1:
        return chunks[0]

    out_len = sum(len(c) for c in chunks) - overlap * (len(chunks) - 1)
    acc = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    pos = 0
    win = np.hanning(overlap * 2) if overlap > 0 else None

    for i, chunk in enumerate(chunks):
        clen = len(chunk)
        weights = np.ones(clen, dtype=np.float64)
        if overlap > 0 and win is not None:
            if i > 0:
                weights[:overlap] = win[:overlap]
            if i < len(chunks) - 1:
                weights[-overlap:] = win[overlap:]
        acc[pos : pos + clen] += chunk.astype(np.float64) * weights
        wsum[pos : pos + clen] += weights
        pos += clen - overlap

    return (acc / np.maximum(wsum, 1e-8)).astype(np.float32)
