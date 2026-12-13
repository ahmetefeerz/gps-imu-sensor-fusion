"""Linear Kalman filter core and the linear GPS/IMU filter.

Shared numerics (used by the EKF too):
  predict:  x = F x + G u,           P = F P F^T + Q
  update:   S = H P H^T + R,          K = P H^T S^-1
            x = x + K (z - H x),      P = (I-KH) P (I-KH)^T + K R K^T   (Joseph form)
S is factorised with Cholesky (never inverted); P is re-symmetrised each step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.stats import chi2

from .config import FilterConfig, ImuConfig


class FilterError(RuntimeError):
    """Raised when filter numerics become invalid (non-finite / non-PD)."""


@dataclass(frozen=True)
class UpdateResult:
    innovation: np.ndarray
    S: np.ndarray
    nis: float
    accepted: bool


def symmetrize(P: np.ndarray) -> np.ndarray:
    return 0.5 * (P + P.T)


def predict_covariance(P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return symmetrize(F @ P @ F.T + Q)


def joseph_update(x: np.ndarray, P: np.ndarray, z: np.ndarray, H: np.ndarray, R: np.ndarray,
                  gate: float | None = None) -> tuple[np.ndarray, np.ndarray, UpdateResult]:
    """Kalman measurement update. Returns (x, P, result); state untouched if gated out."""
    y = z - H @ x
    S = symmetrize(H @ P @ H.T + R)
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(S))):
        raise FilterError("non-finite innovation or innovation covariance")
    try:
        c = cho_factor(S, lower=True, check_finite=False)
    except LinAlgError as exc:
        raise FilterError("innovation covariance is not positive definite") from exc
    nis = float(y @ cho_solve(c, y, check_finite=False))
    if gate is not None and nis > gate:
        return x, P, UpdateResult(y, S, nis, accepted=False)
    K = cho_solve(c, H @ P, check_finite=False).T          # P H^T S^-1 (S, P symmetric)
    IKH = np.eye(P.shape[0]) - K @ H
    P_new = symmetrize(IKH @ P @ IKH.T + K @ R @ K.T)
    return x + K @ y, P_new, UpdateResult(y, S, nis, accepted=True)


def gate_threshold(probability: float | None, dof: int) -> float | None:
    return None if probability is None else float(chi2.ppf(probability, dof))


class KalmanFilter:
    """Generic linear Kalman filter with dimension checks."""

    def __init__(self, x0: np.ndarray, P0: np.ndarray):
        x0 = np.asarray(x0, dtype=float).reshape(-1)
        P0 = np.asarray(P0, dtype=float)
        n = x0.size
        if P0.shape != (n, n):
            raise ValueError(f"P0 must be {n}x{n}, got {P0.shape}")
        if not np.allclose(P0, P0.T) or np.linalg.eigvalsh(P0).min() < 0:
            raise ValueError("P0 must be symmetric positive semidefinite")
        self.x, self.P = x0.copy(), symmetrize(P0.copy())

    @property
    def n(self) -> int:
        return self.x.size

    def predict(self, F: np.ndarray, Q: np.ndarray, G: np.ndarray | None = None, u: np.ndarray | None = None) -> None:
        n = self.n
        if F.shape != (n, n) or Q.shape != (n, n):
            raise ValueError(f"F and Q must be {n}x{n}")
        x = F @ self.x
        if G is not None:
            u = np.asarray(u, dtype=float).reshape(-1)
            if G.shape != (n, u.size):
                raise ValueError(f"G must be {n}x{u.size}, got {G.shape}")
            x = x + G @ u
        self.x, self.P = x, predict_covariance(self.P, F, Q)

    def update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray, gate: float | None = None) -> UpdateResult | None:
        """Measurement update. A missing measurement (any NaN in z) is skipped: returns None."""
        z = np.asarray(z, dtype=float).reshape(-1)
        m = z.size
        if H.shape != (m, self.n) or R.shape != (m, m):
            raise ValueError(f"H must be {m}x{self.n} and R {m}x{m}")
        if np.any(np.isnan(z)):
            return None
        self.x, self.P, res = joseph_update(self.x, self.P, z, H, R, gate)
        return res


def rot(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])


class GpsImuKF:
    """Linear (time-varying) KF, state x = [px, py, vx, vy, bax, bay].

    Heading is NOT estimated: it is integrated open-loop from the gyro and
    treated as a known input, which makes the model linear in x:
      p' = p + dt v + dt^2/2 R(psi) (a_m - b)
      v' = v + dt R(psi) (a_m - b)
      b' = b
    GPS measures p directly (H = [I 0 0]). Heading error from gyro bias is not
    observable here; it is approximated by extra white accel noise.
    """

    name = "kf"
    H = np.hstack([np.eye(2), np.zeros((2, 4))])

    def __init__(self, x0: np.ndarray, x0_std: np.ndarray, imu: ImuConfig, fc: FilterConfig, gps_std: float):
        P0 = np.diag(np.concatenate([x0_std[:4] ** 2, [imu.accel_bias_init_std ** 2] * 2]))
        self.kf = KalmanFilter(np.concatenate([x0[:4], [0.0, 0.0]]), P0)
        self.heading = float(x0[4])
        self.imu, self.fc = imu, fc
        self.R = np.eye(2) * (gps_std * fc.gps_noise_scale) ** 2
        self.gate = gate_threshold(fc.gate_probability, 2)

    def predict(self, accel: np.ndarray, gyro: float, dt: float) -> None:
        Rm = rot(self.heading)
        I2, Z2 = np.eye(2), np.zeros((2, 2))
        F = np.block([[I2, dt * I2, -0.5 * dt * dt * Rm],
                      [Z2, I2, -dt * Rm],
                      [Z2, Z2, I2]])
        G = np.vstack([0.5 * dt * dt * Rm, dt * Rm, Z2])
        f = accel - self.kf.x[4:6]
        var_a = self.imu.accel_noise_std ** 2 + (np.linalg.norm(f) * self.fc.kf_heading_error_std) ** 2
        Ga = np.vstack([0.5 * dt * dt * I2, dt * I2, Z2])     # isotropic noise: rotation drops out
        Q = var_a * (Ga @ Ga.T)
        Q[4:, 4:] += np.eye(2) * self.imu.accel_bias_rw_std ** 2 * dt
        self.kf.predict(F, Q * self.fc.process_noise_scale, G, accel)
        self.heading = float(np.angle(np.exp(1j * (self.heading + gyro * dt))))

    def update_gps(self, z: np.ndarray) -> UpdateResult | None:
        return self.kf.update(z, self.H, self.R, self.gate)

    def world_accel(self, accel: np.ndarray) -> np.ndarray:
        return rot(self.heading) @ (accel - self.kf.x[4:6])

    @property
    def x(self) -> np.ndarray:
        return self.kf.x

    @property
    def P(self) -> np.ndarray:
        return self.kf.P

    @property
    def pv_covariance(self) -> np.ndarray:
        return self.kf.P[:4, :4]
