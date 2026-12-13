"""Extended Kalman filter for planar GPS/IMU fusion.

State x = [px, py, vx, vy, psi, bax, bay, bg]  (m, m/s, rad, m/s^2, rad/s)
Inputs  u = [a_m (body, 2), w_m]

Nonlinear process model (body accel is rotated by the *estimated* heading):
  f    = a_m - b_a
  p'   = p + dt v + dt^2/2 R(psi) f
  v'   = v + dt R(psi) f
  psi' = psi + dt (w_m - b_g)
  b'   = b
The rotation R(psi) makes f(x,u) nonlinear in psi, which is why an EKF is
needed here; the GPS measurement h(x) = p stays linear.
"""

from __future__ import annotations

import numpy as np

from .config import FilterConfig, ImuConfig
from .kalman_filter import (FilterError, UpdateResult, gate_threshold, joseph_update,
                            predict_covariance, rot)

N_STATE = 8
H_GPS = np.hstack([np.eye(2), np.zeros((2, 6))])


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def drot(psi: float) -> np.ndarray:
    """dR/dpsi."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[-s, -c], [c, -s]])


def process_model(x: np.ndarray, accel: np.ndarray, gyro: float, dt: float) -> np.ndarray:
    psi = x[4]
    aw = rot(psi) @ (accel - x[5:7])
    out = x.copy()
    out[0:2] = x[0:2] + dt * x[2:4] + 0.5 * dt * dt * aw
    out[2:4] = x[2:4] + dt * aw
    out[4] = wrap_angle(psi + dt * (gyro - x[7]))
    return out


def process_jacobian(x: np.ndarray, accel: np.ndarray, dt: float) -> np.ndarray:
    psi, f = x[4], accel - x[5:7]
    R, dR = rot(psi), drot(psi)
    F = np.eye(N_STATE)
    F[0:2, 2:4] = dt * np.eye(2)
    F[0:2, 4] = 0.5 * dt * dt * (dR @ f)
    F[0:2, 5:7] = -0.5 * dt * dt * R
    F[2:4, 4] = dt * (dR @ f)
    F[2:4, 5:7] = -dt * R
    F[4, 7] = -dt
    return F


def noise_jacobian(x: np.ndarray, dt: float) -> np.ndarray:
    """L maps w = [n_a(2), n_g, w_ba(2), w_bg] into the state."""
    R = rot(x[4])
    L = np.zeros((N_STATE, 6))
    L[0:2, 0:2] = -0.5 * dt * dt * R
    L[2:4, 0:2] = -dt * R
    L[4, 2] = -dt
    L[5:8, 3:6] = np.eye(3)
    return L


class GpsImuEKF:
    name = "ekf"

    def __init__(self, x0: np.ndarray, x0_std: np.ndarray, imu: ImuConfig, fc: FilterConfig, gps_std: float):
        self.x = np.concatenate([x0[:4], [wrap_angle(x0[4])], [0.0, 0.0, 0.0]])
        self.P = np.diag(np.concatenate([x0_std[:5] ** 2,
                                         [imu.accel_bias_init_std ** 2] * 2,
                                         [imu.gyro_bias_init_std ** 2]]))
        self.imu, self.fc = imu, fc
        self.R = np.eye(2) * (gps_std * fc.gps_noise_scale) ** 2
        self.gate = gate_threshold(fc.gate_probability, 2)

    def _q_noise(self, dt: float) -> np.ndarray:
        i = self.imu
        return np.diag([i.accel_noise_std ** 2] * 2 + [i.gyro_noise_std ** 2]
                       + [i.accel_bias_rw_std ** 2 * dt] * 2 + [i.gyro_bias_rw_std ** 2 * dt])

    def predict(self, accel: np.ndarray, gyro: float, dt: float) -> None:
        F = process_jacobian(self.x, accel, dt)                 # linearise at the prior
        L = noise_jacobian(self.x, dt)
        Q = L @ self._q_noise(dt) @ L.T * self.fc.process_noise_scale
        self.x = process_model(self.x, accel, gyro, dt)
        self.P = predict_covariance(self.P, F, Q)
        if not np.all(np.isfinite(self.x)):
            raise FilterError("EKF state became non-finite")

    def update_gps(self, z: np.ndarray) -> UpdateResult | None:
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.shape != (2,):
            raise ValueError("GPS measurement must have 2 elements")
        if np.any(np.isnan(z)):
            return None
        self.x, self.P, res = joseph_update(self.x, self.P, z, H_GPS, self.R, self.gate)
        self.x[4] = wrap_angle(self.x[4])
        return res

    def world_accel(self, accel: np.ndarray) -> np.ndarray:
        return rot(self.x[4]) @ (accel - self.x[5:7])

    @property
    def heading(self) -> float:
        return float(self.x[4])

    @property
    def pv_covariance(self) -> np.ndarray:
        return self.P[:4, :4]


class DeadReckoning(GpsImuEKF):
    """IMU-only baseline: the EKF process model and covariance with GPS ignored.

    Bias states stay at their prior (zero), so this is plain strapdown
    integration of uncorrected gyro and accelerometer readings.
    """

    name = "imu_dr"

    def update_gps(self, z: np.ndarray) -> None:
        return None
