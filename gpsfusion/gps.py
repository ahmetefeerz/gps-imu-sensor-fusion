"""GPS position receiver model.

Fixes are produced every (imu_rate / gps_rate) IMU ticks with white Gaussian
noise per axis. Missing fixes (random dropout or configured outage windows)
are NaN with valid=False, so consumers must check the mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .config import GpsConfig

if TYPE_CHECKING:
    from .simulator import Trajectory


@dataclass(frozen=True)
class GpsData:
    t: np.ndarray          # (M,) s
    imu_index: np.ndarray  # (M,) index into the IMU/truth timeline
    position: np.ndarray   # (M, 2) m, NaN where missing
    valid: np.ndarray      # (M,) bool
    noise_std: float

    def lookup(self, n_imu: int) -> np.ndarray:
        """Map IMU index -> GPS row (or -1) for O(1) access in filter loops."""
        table = np.full(n_imu, -1, dtype=np.int64)
        table[self.imu_index] = np.arange(self.imu_index.size)
        return table


def in_outage(t: np.ndarray, windows) -> np.ndarray:
    mask = np.zeros(t.shape, dtype=bool)
    for start, end in windows:
        mask |= (t >= start) & (t < end)
    return mask


def simulate_gps(truth: "Trajectory", cfg: GpsConfig, imu_rate_hz: float, rng: np.random.Generator) -> GpsData:
    step = int(round(imu_rate_hz / cfg.rate_hz))
    idx = np.arange(0, truth.n, step)
    t = truth.t[idx]
    noise = cfg.position_noise_std * rng.standard_normal((idx.size, 2))
    dropped = rng.random(idx.size) < cfg.dropout_prob
    valid = ~(dropped | in_outage(t, cfg.outages_s))
    pos = truth.position[idx] + noise
    pos[~valid] = np.nan
    return GpsData(t=t, imu_index=idx, position=pos, valid=valid, noise_std=cfg.position_noise_std)
