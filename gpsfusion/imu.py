"""Planar IMU model: 2-axis accelerometer + z gyro in the body frame.

accel_k = a_body(t_k) + b_a,k + n_a,   n_a ~ N(0, accel_noise_std^2 I)
gyro_k  = w(t_k)      + b_g,k + n_g,   n_g ~ N(0, gyro_noise_std^2)
b_{k+1} = b_k + rw_std * sqrt(dt) * N(0, 1)   (random-walk bias)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .config import ImuConfig

if TYPE_CHECKING:
    from .simulator import Trajectory


@dataclass(frozen=True)
class ImuData:
    t: np.ndarray           # (N,) s
    accel: np.ndarray       # (N, 2) m/s^2, body frame
    gyro: np.ndarray        # (N,) rad/s
    accel_bias: np.ndarray  # (N, 2) true bias (for evaluation only)
    gyro_bias: np.ndarray   # (N,) true bias (for evaluation only)

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])


def _random_walk(rng: np.random.Generator, n: int, dim: int, init_std: float, rw_std: float, dt: float):
    steps = rw_std * np.sqrt(dt) * rng.standard_normal((n, dim))
    steps[0] = init_std * rng.standard_normal(dim)
    return np.cumsum(steps, axis=0)


def simulate_imu(truth: "Trajectory", cfg: ImuConfig, rng: np.random.Generator) -> ImuData:
    n, dt = truth.n, 1.0 / cfg.rate_hz
    b_a = _random_walk(rng, n, 2, cfg.accel_bias_init_std, cfg.accel_bias_rw_std, dt)
    b_g = _random_walk(rng, n, 1, cfg.gyro_bias_init_std, cfg.gyro_bias_rw_std, dt)[:, 0]
    accel = truth.body_accel + b_a + cfg.accel_noise_std * rng.standard_normal((n, 2))
    gyro = truth.yaw_rate + b_g + cfg.gyro_noise_std * rng.standard_normal(n)
    return ImuData(t=truth.t.copy(), accel=accel, gyro=gyro, accel_bias=b_a, gyro_bias=b_g)
