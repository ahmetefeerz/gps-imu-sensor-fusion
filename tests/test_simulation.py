import json

import numpy as np
import pytest

from gpsfusion.config import ConfigError, load_config


def test_defaults_validate():
    cfg = load_config()
    assert cfg.imu.rate_hz == 100.0 and cfg.gps.rate_hz == 1.0


@pytest.mark.parametrize("ov", [
    {"imu": {"rate_hz": 0}},
    {"imu": {"accel_noise_std": -1}},
    {"gps": {"rate_hz": 3.0}},                     # 100/3 not an integer
    {"gps": {"dropout_prob": 1.0}},
    {"gps": {"outages_s": [[10, 5]]}},
    {"trajectory": {"duration_s": 0.5}},           # < 2 GPS epochs
    {"filter": {"gate_probability": 1.5}},
    {"seed": -1},
    {"unknown_key": 1},
    {"imu": {"nope": 1}},
])
def test_invalid_config_rejected(ov):
    with pytest.raises(ConfigError):
        load_config(overrides=ov)


def test_config_file_loading(tmp_path, root):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"gps": {"outages_s": [[1, 2]], "position_noise_std": 2}}))
    cfg = load_config(p)
    assert cfg.gps.outages_s == ((1, 2),) and cfg.gps.position_noise_std == 2.0
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.json")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "bad.json")
    for f in (root / "configs").glob("*.json"):
        load_config(f)


def test_infeasible_speed_profile_rejected(scenario_factory):
    with pytest.raises(ConfigError):
        scenario_factory({"trajectory": {"mean_speed_mps": 3.0, "speed_variation_mps": 5.0}})


def test_reproducible_and_seed_dependent(scenario_factory):
    a, b, c = scenario_factory(seed=3), scenario_factory(seed=3), scenario_factory(seed=4)
    for x, y in ((a.truth.position, b.truth.position), (a.imu.accel, b.imu.accel),
                 (a.gps.position, b.gps.position), (a.x0, b.x0)):
        np.testing.assert_array_equal(x, y)
    assert not np.allclose(a.truth.position, c.truth.position)


def test_sensor_streams_independent_of_other_sensor_config(scenario_factory):
    a = scenario_factory({"gps": {"position_noise_std": 1.0}})
    b = scenario_factory({"gps": {"position_noise_std": 9.0}})
    np.testing.assert_array_equal(a.imu.accel, b.imu.accel)
    np.testing.assert_array_equal(a.truth.position, b.truth.position)


def test_truth_kinematics_consistent(scenario_factory):
    tr = scenario_factory().truth
    v_fd = np.gradient(tr.position, tr.t, axis=0)
    a_fd = np.gradient(tr.velocity, tr.t, axis=0)
    assert np.abs(v_fd - tr.velocity)[1:-1].max() < 1e-3
    assert np.abs(a_fd - tr.acceleration)[1:-1].max() < 1e-3
    # Body accel rotated by heading equals world accel.
    c, s = np.cos(tr.heading), np.sin(tr.heading)
    aw = np.column_stack([c * tr.body_accel[:, 0] - s * tr.body_accel[:, 1],
                          s * tr.body_accel[:, 0] + c * tr.body_accel[:, 1]])
    np.testing.assert_allclose(aw, tr.acceleration, atol=1e-12)
    assert np.linalg.norm(tr.velocity, axis=1).min() >= load_config().trajectory.min_speed_mps


def test_imu_noise_free_equals_truth_plus_bias(scenario_factory):
    sc = scenario_factory({"imu": {"accel_noise_std": 0.0, "gyro_noise_std": 0.0}})
    np.testing.assert_allclose(sc.imu.accel, sc.truth.body_accel + sc.imu.accel_bias)
    np.testing.assert_allclose(sc.imu.gyro, sc.truth.yaw_rate + sc.imu.gyro_bias)


def test_imu_noise_statistics(scenario_factory):
    sc = scenario_factory({"imu": {"accel_noise_std": 0.3, "accel_bias_rw_std": 0.0}})
    resid = sc.imu.accel - sc.truth.body_accel - sc.imu.accel_bias
    assert resid.std() == pytest.approx(0.3, rel=0.05)
    assert np.ptp(sc.imu.accel_bias, axis=0).max() == 0.0     # constant bias without random walk


def test_gps_rate_noise_and_missing(scenario_factory):
    sc = scenario_factory({"gps": {"rate_hz": 2.0, "dropout_prob": 0.2, "outages_s": [[10.0, 20.0]]}})
    g = sc.gps
    assert np.allclose(np.diff(g.t), 0.5)
    assert np.all(np.isnan(g.position[~g.valid])) and np.all(np.isfinite(g.position[g.valid]))
    assert not g.valid[(g.t >= 10.0) & (g.t < 20.0)].any()
    err = g.position[g.valid] - sc.truth.position[g.imu_index[g.valid]]
    assert err.std() == pytest.approx(3.0, rel=0.15)
    assert 0.05 < 1 - g.valid[(g.t < 10) | (g.t >= 20)].mean() < 0.4
