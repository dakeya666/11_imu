"""Shared preprocessing utilities for IMU time series."""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.signal import resample_poly


def resample_signal(x: np.ndarray, orig_hz: float, target_hz: float) -> np.ndarray:
    if orig_hz == target_hz:
        return x.astype(np.float32)
    g = int(np.gcd(int(orig_hz), int(target_hz)))
    up, down = int(target_hz) // g, int(orig_hz) // g
    if x.ndim == 1:
        return resample_poly(x, up, down).astype(np.float32)
    return resample_poly(x, up, down, axis=0).astype(np.float32)


def zscore_per_channel(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    return ((x - mean) / (std + eps)).astype(np.float32)


def zscore_per_window(window: np.ndarray) -> np.ndarray:
    mean = window.mean(axis=0, keepdims=True)
    std = window.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((window - mean) / std).astype(np.float32)


def zscore_per_segment(signal: np.ndarray) -> np.ndarray:
    mean = signal.mean(axis=0, keepdims=True)
    std = signal.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((signal - mean) / std).astype(np.float32)


def window_indices(n_samples: int, window: int, stride: int) -> list[tuple[int, int]]:
    if n_samples < window:
        return []
    return [(s, s + window) for s in range(0, n_samples - window + 1, stride)]


def majority_label(labels: np.ndarray) -> int:
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def split_contiguous_segments(
    labels: np.ndarray,
    timestamps_us: np.ndarray | None = None,
    gap_us: int = 15_000,
) -> list[tuple[int, int]]:
    if len(labels) == 0:
        return []
    segments: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(labels)):
        time_break = False
        if timestamps_us is not None and i > 0:
            time_break = (timestamps_us[i] - timestamps_us[i - 1]) > gap_us
        label_break = str(labels[i]).strip().lower() != str(labels[start]).strip().lower()
        if label_break or time_break:
            segments.append((start, i))
            start = i
    segments.append((start, len(labels)))
    return segments


def windowize_labeled_stream(
    sig: np.ndarray,
    labels: np.ndarray,
    source_hz: int,
    target_hz: int,
    window_seconds: float,
    stride_seconds: float,
    label_to_id: dict[str, int],
    min_label_fraction: float = 0.8,
    normalize: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    sig = resample_signal(sig, source_hz, target_hz)
    if normalize == "segment":
        sig = zscore_per_segment(sig)
    label_ids = np.array([label_to_id.get(str(l).strip().lower(), -1) for l in labels])

    win = int(window_seconds * target_hz)
    stride = max(1, int(stride_seconds * target_hz))
    windows: list[np.ndarray] = []
    y: list[int] = []

    for start in range(0, len(sig) - win + 1, stride):
        end = start + win
        seg = label_ids[start:end]
        valid = seg[seg >= 0]
        if len(valid) < win * min_label_fraction:
            continue
        counts = np.bincount(valid)
        label = int(np.argmax(counts))
        if counts[label] / len(valid) < min_label_fraction:
            continue
        chunk = sig[start:end]
        if normalize == "window":
            chunk = zscore_per_window(chunk)
        windows.append(chunk.astype(np.float32))
        y.append(label)

    if not windows:
        return np.empty((0, win, sig.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.stack(windows), np.array(y, dtype=np.int64)


def extract_handcrafted_features(window: np.ndarray) -> np.ndarray:
    feats: list[float] = []
    for ch in range(window.shape[1]):
        w = window[:, ch]
        feats.extend([
            float(w.mean()), float(w.std()), float(w.min()), float(w.max()),
            float(np.sqrt(np.mean(w ** 2))), float(np.mean(np.abs(w))),
        ])
    mag = np.linalg.norm(window, axis=1)
    feats.extend([float(mag.mean()), float(mag.std()), float(mag.max())])
    return np.asarray(feats, dtype=np.float32)


def extract_handcrafted_features_batch(X: np.ndarray) -> np.ndarray:
    """Vectorized features for X shape (N, T, C)."""
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    mn = X.min(axis=1)
    mx = X.max(axis=1)
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    mabs = np.mean(np.abs(X), axis=1)
    per_ch = np.concatenate([mean, std, mn, mx, rms, mabs], axis=1)
    mag = np.linalg.norm(X, axis=2)
    mag_stats = np.stack([mag.mean(axis=1), mag.std(axis=1), mag.max(axis=1)], axis=1)
    return np.concatenate([per_ch, mag_stats], axis=1).astype(np.float32)
