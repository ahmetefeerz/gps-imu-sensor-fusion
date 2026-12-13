import numpy as np
import pytest

from gpsfusion.config import FilterConfig, ImuConfig
from gpsfusion.ekf import (GpsImuEKF, N_STATE, noise_jacobian, process_jacobian, process_model, wrap_angle)
from gpsfusion.kalman_filter import (FilterError, GpsImuKF, KalmanFilter, joseph_update, rot)


def _psd(P, tol=1e-12):
    return np.allclose(P, P.T, atol=0) and np.linalg.eigvalsh(P).min() >= -tol


# --- generic KF -------------------------------------------------------------

def test_kf_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        KalmanFilter(np.zeros(2), np.eye(3))
    with pytest.raises(ValueError):
        KalmanFilter(np.zeros(2), np.array([[1.0, 2.0], [0.0, 1.0]]))   # asymmetric
    kf = KalmanFilter(np.zeros(2), np.eye(2))
    with pytest.raises(ValueError):
        kf.predict(np.eye(3), np.eye(3))
    with pytest.raises(ValueError):
        kf.update(np.zeros(1), np.zeros((1, 3)), np.eye(1))
    with pytest.raises(ValueError):
        kf.predict(np.eye(2), np.eye(2), G=np.ones((3, 1)), u=[1.0])


def test_kf_predict_equations():
    dt = 0.1
    F = np.array([[1.0, dt], [0.0, 1.0]])
    G = np.array([[0.5 * dt * dt], [dt]])
    Q = np.diag([1e-3, 2e-3])
    P0 = np.array([[2.0, 0.3], [0.3, 1.0]])
    kf = KalmanFilter(np.array([1.0, 2.0]), P0)
    kf.predict(F, Q, G, [3.0])
    np.testing.assert_allclose(kf.x, F @ [1.0, 2.0] + G[:, 0] * 3.0)
    np.testing.assert_allclose(kf.P, F @ P0 @ F.T + Q)


def test_kf_scalar_update_matches_closed_form():
    kf = KalmanFilter(np.array([0.0]), np.array([[4.0]]))
    res = kf.update(np.array([2.0]), np.eye(1), np.array([[1.0]]))
    K = 4.0 / 5.0
    assert kf.x[0] == pytest.approx(K * 2.0)
    assert kf.P[0, 0] == pytest.approx((1 - K) * 4.0)
    assert res.nis == pytest.approx(4.0 / 5.0)
    assert res.accepted


def test_joseph_equals_standard_form():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(6, 6))
    P = A @ A.T + np.eye(6)
    H = rng.normal(size=(2, 6))
    R = np.diag([0.5, 2.0])
    x = rng.normal(size=6)
    z = rng.normal(size=2)
    xj, Pj, _ = joseph_update(x, P, z, H, R)
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    np.testing.assert_allclose(xj, x + K @ (z - H @ x), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Pj, (np.eye(6) - K @ H) @ P, rtol=1e-9, atol=1e-12)
    assert _psd(Pj)


def test_missing_measurement_leaves_state_unchanged():
    kf = KalmanFilter(np.array([1.0, 2.0]), np.eye(2))
    x, P = kf.x.copy(), kf.P.copy()
    assert kf.update(np.array([np.nan, 1.0]), np.eye(2), np.eye(2)) is None
    np.testing.assert_array_equal(kf.x, x)
    np.testing.assert_array_equal(kf.P, P)


def test_gate_rejects_outlier():
    x, P = np.zeros(2), np.eye(2)
    x2, P2, res = joseph_update(x, P, np.array([100.0, 0.0]), np.eye(2), np.eye(2), gate=13.8)
    assert not res.accepted and res.nis > 13.8
    np.testing.assert_array_equal(x2, x)
    np.testing.assert_array_equal(P2, P)


def test_non_pd_innovation_covariance_raises():
    with pytest.raises(FilterError):
        joseph_update(np.zeros(2), np.zeros((2, 2)), np.ones(2), np.eye(2), -np.eye(2))


def test_covariance_stays_symmetric_psd_under_extreme_noise():
    rng = np.random.default_rng(0)
    for r in (1e-10, 1e10):
        kf = KalmanFilter(np.zeros(4), np.diag([1e6, 1e6, 1e-6, 1e-6]))
        F = np.eye(4)
        F[0:2, 2:4] = 0.01 * np.eye(2)
        H = np.hstack([np.eye(2), np.zeros((2, 2))])
        for k in range(2000):
            kf.predict(F, np.eye(4) * 1e-9)
            if k % 10 == 0:
                kf.update(rng.normal(size=2), H, np.eye(2) * r)
            assert np.array_equal(kf.P, kf.P.T)
        assert np.linalg.eigvalsh(kf.P).min() > 0


# --- EKF --------------------------------------------------------------------

def test_ekf_jacobian_matches_finite_difference():
    rng = np.random.default_rng(3)
    x = np.array([10.0, -5.0, 3.0, 1.0, 0.7, 0.05, -0.02, 0.003])
    u, w, dt = rng.normal(size=2), 0.1, 0.01
    F = process_jacobian(x, u, dt)
    eps = 1e-6
    Fn = np.zeros((N_STATE, N_STATE))
    for i in range(N_STATE):
        d = np.zeros(N_STATE)
        d[i] = eps
        Fn[:, i] = (process_model(x + d, u, w, dt) - process_model(x - d, u, w, dt)) / (2 * eps)
    np.testing.assert_allclose(F, Fn, atol=1e-8)


def test_ekf_noise_jacobian_shape_and_rotation():
    L = noise_jacobian(np.array([0, 0, 0, 0, np.pi / 2, 0, 0, 0.0]), 0.1)
    assert L.shape == (N_STATE, 6)
    np.testing.assert_allclose(L[2:4, 0:2], -0.1 * rot(np.pi / 2))


def test_ekf_noise_free_prediction_tracks_truth(scenario_factory):
    sc = scenario_factory({"imu": {k: 0.0 for k in ("accel_noise_std", "gyro_noise_std", "accel_bias_init_std",
                                                    "accel_bias_rw_std", "gyro_bias_init_std", "gyro_bias_rw_std")},
                           "trajectory": {"duration_s": 30.0}})
    tr, imu = sc.truth, sc.imu
    x0 = np.concatenate([tr.position[0], tr.velocity[0], [tr.heading[0]]])
    ekf = GpsImuEKF(x0, sc.x0_error_std, sc.config.imu, sc.config.filter, 1.0)
    for k in range(tr.n - 1):
        ekf.predict(imu.accel[k], imu.gyro[k], imu.dt)
    # Only discretisation error remains (ZOH on smooth inputs over 30 s).
    assert np.linalg.norm(ekf.x[0:2] - tr.position[-1]) < 1.0
    assert abs(wrap_angle(ekf.x[4] - tr.heading[-1])) < 1e-2


def test_wrap_angle():
    assert wrap_angle(np.pi + 0.1) == pytest.approx(-np.pi + 0.1)
    assert wrap_angle(-np.pi - 0.1) == pytest.approx(np.pi - 0.1)
    assert wrap_angle(0.3) == pytest.approx(0.3)


def test_ekf_update_reduces_position_uncertainty():
    ekf = GpsImuEKF(np.zeros(5), np.array([10, 10, 1, 1, 0.1]), ImuConfig(), FilterConfig(), 3.0)
    before = np.trace(ekf.P[:2, :2])
    res = ekf.update_gps(np.array([1.0, -1.0]))
    assert res.accepted and np.trace(ekf.P[:2, :2]) < before and _psd(ekf.P)
    assert ekf.update_gps(np.array([np.nan, np.nan])) is None
    with pytest.raises(ValueError):
        ekf.update_gps(np.zeros(3))


def test_kf_state_dimension_and_heading_integration():
    kf = GpsImuKF(np.array([0, 0, 1, 0, 0.0]), np.ones(5), ImuConfig(), FilterConfig(), 3.0)
    assert kf.x.shape == (6,) and kf.P.shape == (6, 6) and kf.pv_covariance.shape == (4, 4)
    kf.predict(np.zeros(2), 0.5, 0.1)
    assert kf.heading == pytest.approx(0.05)
    np.testing.assert_allclose(kf.x[0:2], [0.1, 0.0])
