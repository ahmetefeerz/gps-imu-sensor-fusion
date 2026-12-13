"""Run an estimator over a scenario and record its full history."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from .ekf import DeadReckoning, GpsImuEKF
from .kalman_filter import FilterError, GpsImuKF
from .simulator import Scenario

log = logging.getLogger(__name__)

ESTIMATORS = {"kf": GpsImuKF, "ekf": GpsImuEKF, "imu_dr": DeadReckoning}


@dataclass(frozen=True)
class RunResult:
    name: str
    t: np.ndarray                # (N,)
    position: np.ndarray         # (N, 2)
    velocity: np.ndarray         # (N, 2)
    acceleration: np.ndarray     # (N, 2) world-frame, bias-corrected
    heading: np.ndarray          # (N,)
    pv_cov: np.ndarray           # (N, 4, 4) covariance of [px, py, vx, vy]
    since_update_s: np.ndarray   # (N,) time since last accepted GPS update (inf if none)
    gps_t: np.ndarray            # (K,) epochs with an attempted update
    innovation: np.ndarray       # (K, 2)
    innovation_cov: np.ndarray   # (K, 2, 2)
    nis: np.ndarray              # (K,)
    accepted: np.ndarray         # (K,) bool
    step_time_s: float           # mean wall time per IMU step (predict + optional update)
    failed_at: float | None      # time of FilterError, None if the run completed


def run_estimator(sc: Scenario, kind: str) -> RunResult:
    if kind not in ESTIMATORS:
        raise ValueError(f"unknown estimator {kind!r}; choose from {sorted(ESTIMATORS)}")
    cfg = sc.config
    est = ESTIMATORS[kind](sc.x0, sc.x0_error_std, cfg.imu, cfg.filter, cfg.gps.position_noise_std)
    imu, gps = sc.imu, sc.gps
    n, dt = imu.t.size, imu.dt
    gps_row = gps.lookup(n)

    pos = np.full((n, 2), np.nan)
    vel, acc = pos.copy(), pos.copy()
    head = np.full(n, np.nan)
    cov = np.full((n, 4, 4), np.nan)
    since = np.full(n, np.inf)
    g_t, g_y, g_s, g_nis, g_ok = [], [], [], [], []
    last_update, failed_at = -np.inf, None

    t0 = time.perf_counter()
    try:
        for k in range(n):
            r = gps_row[k]
            if r >= 0 and gps.valid[r]:
                res = est.update_gps(gps.position[r])
                if res is not None:
                    g_t.append(imu.t[k]); g_y.append(res.innovation); g_s.append(res.S)
                    g_nis.append(res.nis); g_ok.append(res.accepted)
                    if res.accepted:
                        last_update = imu.t[k]
            x = est.x
            pos[k], vel[k], head[k] = x[0:2], x[2:4], est.heading
            acc[k] = est.world_accel(imu.accel[k])
            cov[k] = est.pv_covariance
            since[k] = imu.t[k] - last_update
            if k + 1 < n:
                est.predict(imu.accel[k], float(imu.gyro[k]), dt)
    except FilterError as exc:
        failed_at = float(imu.t[k])
        log.error("estimator=%s failed at t=%.2fs: %s", kind, failed_at, exc)
    elapsed = time.perf_counter() - t0

    return RunResult(
        name=kind, t=imu.t, position=pos, velocity=vel, acceleration=acc, heading=head, pv_cov=cov,
        since_update_s=since, gps_t=np.asarray(g_t), innovation=np.asarray(g_y).reshape(-1, 2),
        innovation_cov=np.asarray(g_s).reshape(-1, 2, 2), nis=np.asarray(g_nis),
        accepted=np.asarray(g_ok, dtype=bool), step_time_s=elapsed / n, failed_at=failed_at)
