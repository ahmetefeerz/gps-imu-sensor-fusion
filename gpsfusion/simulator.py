"""Reproducible ground-truth trajectory and full scenario generation.

The vehicle is a planar unicycle: speed s(t) and yaw rate w(t) are sums of
sinusoids with seeded random frequencies/phases, so heading, velocity and
acceleration are smooth and known analytically. Position is integrated on a
10x oversampled grid (trapezoid), then decimated to the IMU timeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .config import ConfigError, SimulationConfig, TrajectoryConfig
from .gps import GpsData, simulate_gps
from .imu import ImuData, simulate_imu

_OVERSAMPLE = 10


@dataclass(frozen=True)
class Trajectory:
    t: np.ndarray             # (N,) s
    position: np.ndarray      # (N, 2) m, ENU
    velocity: np.ndarray      # (N, 2) m/s, ENU
    acceleration: np.ndarray  # (N, 2) m/s^2, ENU
    heading: np.ndarray       # (N,) rad
    yaw_rate: np.ndarray      # (N,) rad/s
    body_accel: np.ndarray    # (N, 2) m/s^2, body frame (x forward, y left)

    @property
    def n(self) -> int:
        return self.t.size


@dataclass(frozen=True)
class Scenario:
    config: SimulationConfig
    truth: Trajectory
    imu: ImuData
    gps: GpsData
    x0: np.ndarray            # initial estimate [px, py, vx, vy, heading]
    x0_error_std: np.ndarray  # 1-sigma used to draw x0 (also the filters' P0)


def _harmonics(rng: np.random.Generator, n: int, total_amp: float, f_lo: float, f_hi: float):
    w = rng.uniform(0.2, 1.0, n)
    amp = total_amp * w / w.sum() * rng.choice([-1.0, 1.0], n)
    freq = rng.uniform(f_lo, f_hi, n)
    phase = rng.uniform(0.0, 2.0 * np.pi, n)
    return amp, 2.0 * np.pi * freq, phase


def generate_trajectory(cfg: TrajectoryConfig, rate_hz: float, rng: np.random.Generator) -> Trajectory:
    if cfg.mean_speed_mps - cfg.speed_variation_mps < cfg.min_speed_mps:
        raise ConfigError("mean_speed_mps - speed_variation_mps must be >= min_speed_mps")
    n = int(round(cfg.duration_s * rate_hz)) + 1
    t = np.arange(n) / rate_hz
    tf = np.arange((n - 1) * _OVERSAMPLE + 1) / (rate_hz * _OVERSAMPLE)

    sa, sw, sp = _harmonics(rng, cfg.n_harmonics, cfg.speed_variation_mps, 0.005, 0.03)
    ya, yw, yp = _harmonics(rng, cfg.n_harmonics, cfg.max_yaw_rate_radps, 0.01, 0.05)

    def speed(tt):
        return cfg.mean_speed_mps + (sa * np.sin(np.outer(tt, sw) + sp)).sum(axis=1)

    def speed_dot(tt):
        return (sa * sw * np.cos(np.outer(tt, sw) + sp)).sum(axis=1)

    def yaw_rate(tt):
        return (ya * np.sin(np.outer(tt, yw) + yp)).sum(axis=1)

    def heading(tt):
        # Exact integral of yaw_rate.
        return cfg.initial_heading_rad + (ya / yw * (np.cos(yp) - np.cos(np.outer(tt, yw) + yp))).sum(axis=1)

    psi_f = heading(tf)
    vel_f = speed(tf)[:, None] * np.column_stack([np.cos(psi_f), np.sin(psi_f)])
    pos_f = np.asarray(cfg.initial_position_m, float) + cumulative_trapezoid(vel_f, tf, axis=0, initial=0.0)

    idx = np.arange(n) * _OVERSAMPLE
    psi, s, sd, w = heading(t), speed(t), speed_dot(t), yaw_rate(t)
    c, si = np.cos(psi), np.sin(psi)
    body = np.column_stack([sd, s * w])          # tangential, centripetal
    acc = np.column_stack([c * body[:, 0] - si * body[:, 1], si * body[:, 0] + c * body[:, 1]])
    return Trajectory(t=t, position=pos_f[idx], velocity=vel_f[idx], acceleration=acc,
                      heading=psi, yaw_rate=w, body_accel=body)


def build_scenario(cfg: SimulationConfig) -> Scenario:
    """Generate truth, sensor streams and the initial estimate for one seed."""
    cfg.validate()
    traj_rng, imu_rng, gps_rng, init_rng = (np.random.default_rng(s)
                                            for s in np.random.SeedSequence(cfg.seed).spawn(4))
    truth = generate_trajectory(cfg.trajectory, cfg.imu.rate_hz, traj_rng)
    imu = simulate_imu(truth, cfg.imu, imu_rng)
    gps = simulate_gps(truth, cfg.gps, cfg.imu.rate_hz, gps_rng)

    fc = cfg.filter
    std = np.array([fc.initial_position_std] * 2 + [fc.initial_velocity_std] * 2 + [fc.initial_heading_std])
    x_true = np.concatenate([truth.position[0], truth.velocity[0], [truth.heading[0]]])
    x0 = x_true + std * init_rng.standard_normal(5)
    return Scenario(config=cfg, truth=truth, imu=imu, gps=gps, x0=x0, x0_error_std=std)
