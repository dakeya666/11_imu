"""Online IMU augmentations for Core-4 training."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import resample_poly

from shared.src.data.base_preprocess import resample_signal


@dataclass
class AugmentConfig:
    rate_jitter: bool = False
    rate_hz_range: tuple[float, float] = (40.0, 50.0)
    time_shift: bool = False
    time_shift_frac: float = 0.1
    amplitude_scale: bool = False
    amp_range: tuple[float, float] = (0.9, 1.1)
    gaussian_noise: bool = False
    noise_std_frac: float = 0.03
    rotation: bool = False
    channel_dropout: bool = False
    channel_dropout_p: float = 0.1
    seed: int | None = None


def config_from_preset(preset: str) -> AugmentConfig:
    if preset == "none" or preset == "A0":
        return AugmentConfig()
    if preset == "A1":
        return AugmentConfig(rate_jitter=True)
    if preset in ("A2", "A3"):
        return AugmentConfig(
            rate_jitter=True,
            time_shift=True,
            amplitude_scale=True,
            gaussian_noise=True,
            rotation=True,
        )
    raise ValueError(f"Unknown augment preset: {preset}")


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random(3)
    q = np.array([
        np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3),
    ])
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def apply_imu_augment(
    x: np.ndarray,
    cfg: AugmentConfig,
    base_hz: float = 50.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Augment window/segment (T, C). C=6 assumed acc+gyro."""
    rng = rng or np.random.default_rng(cfg.seed)
    out = x.astype(np.float32).copy()
    t, c = out.shape

    if cfg.rate_jitter and t > 4:
        target_hz = float(rng.uniform(*cfg.rate_hz_range))
        if abs(target_hz - base_hz) > 0.5:
            new_t = max(4, int(round(t * target_hz / base_hz)))
            out = resample_signal(out, int(base_hz), int(round(target_hz)))
            out = resample_signal(out, int(round(target_hz)), int(base_hz))
            if len(out) > t:
                start = rng.integers(0, len(out) - t + 1)
                out = out[start : start + t]
            elif len(out) < t:
                pad = t - len(out)
                out = np.pad(out, ((0, pad), (0, 0)), mode="edge")[:t]

    if cfg.time_shift and t > 4:
        max_shift = int(t * cfg.time_shift_frac)
        if max_shift > 0:
            shift = int(rng.integers(-max_shift, max_shift + 1))
            out = np.roll(out, shift, axis=0)

    if cfg.amplitude_scale:
        scale = rng.uniform(*cfg.amp_range, size=(1, c)).astype(np.float32)
        out *= scale

    if cfg.rotation and c >= 3:
        r = _random_rotation_matrix(rng)
        out[:, :3] = out[:, :3] @ r.T
        if c >= 6:
            out[:, 3:6] = out[:, 3:6] @ r.T

    if cfg.gaussian_noise:
        std = out.std(axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        out += rng.normal(0, cfg.noise_std_frac, out.shape).astype(np.float32) * std

    if cfg.channel_dropout and c >= 6:
        if rng.random() < cfg.channel_dropout_p:
            ch = int(rng.integers(3, 6))
            out[:, ch] = 0.0

    return out.astype(np.float32)
