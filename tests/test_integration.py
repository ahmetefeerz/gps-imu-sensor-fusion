import json

import jsonschema
import numpy as np
import pytest

from gpsfusion.evaluation import evaluate_scenario, nees_pv
from gpsfusion.experiments import aggregate
from gpsfusion.health import health_check
from gpsfusion.interface import (SCHEMA_VERSION, StatusPolicy, estimation_status, iter_states, read_jsonl,
                                 write_jsonl)
from gpsfusion.pipeline import ESTIMATORS, run_estimator


@pytest.fixture(scope="module")
def nominal_runs():
    from gpsfusion.config import load_config
    from gpsfusion.simulator import build_scenario
    sc = build_scenario(load_config(overrides={"seed": 11, "trajectory": {"duration_s": 60.0}}))
    return sc, {k: run_estimator(sc, k) for k in ESTIMATORS}


def test_unknown_estimator_rejected(nominal_runs):
    with pytest.raises(ValueError):
        run_estimator(nominal_runs[0], "ukf")


def test_fusion_beats_gps_and_dead_reckoning(nominal_runs):
    sc, runs = nominal_runs
    m = evaluate_scenario(sc, runs)
    assert m["ekf"]["position_rmse_m"] < m["gps"]["position_rmse_m"]
    assert m["ekf"]["position_rmse_m"] < m["imu_dr"]["position_rmse_m"]
    assert m["ekf"]["velocity_rmse_mps"] < m["gps"]["velocity_rmse_mps"]
    for k in ("kf", "ekf", "imu_dr"):
        assert m[k]["covariance"]["psd"] and m[k]["failed_at_s"] is None


def test_ekf_is_statistically_consistent(nominal_runs):
    sc, runs = nominal_runs
    r = runs["ekf"]
    assert 1.0 < r.nis.mean() < 3.5          # E[NIS] = 2
    assert 1.5 < np.nanmean(nees_pv(sc, r)) < 8.0  # E[NEES] = 4 (single run, loose)


def test_dead_reckoning_ignores_gps_and_covariance_grows(nominal_runs):
    r = nominal_runs[1]["imu_dr"]
    assert r.nis.size == 0
    tr = r.pv_cov[:, 0, 0] + r.pv_cov[:, 1, 1]
    assert np.all(np.diff(tr) >= -1e-9)


def test_outage_uses_prediction_only(scenario_factory):
    sc = scenario_factory({"trajectory": {"duration_s": 60.0}, "gps": {"outages_s": [[20.0, 40.0]]}})
    r = run_estimator(sc, "ekf")
    assert not np.any((r.gps_t >= 20.0) & (r.gps_t < 40.0))
    k0, k1 = np.searchsorted(r.t, [20.0, 39.99])
    s = r.pv_cov[:, 0, 0]
    assert s[k1] > s[k0]                         # uncertainty grows in the outage
    assert r.since_update_s[k1] > 19.0


def test_contract_records_validate_against_schema(nominal_runs, root, tmp_path):
    sc, runs = nominal_runs
    schema = json.loads((root / "schemas" / "estimated_state.v1.schema.json").read_text(encoding="utf-8"))
    recs = list(iter_states(runs["ekf"], sc.config.gps.rate_hz, output_rate_hz=5.0))
    assert len(recs) == pytest.approx(60 * 5 + 1, abs=1)
    for rec in recs:
        jsonschema.validate(rec, schema)
    assert recs[0]["schema_version"] == SCHEMA_VERSION
    assert {r["estimation_status"] for r in recs} <= {"nominal", "dead_reckoning"}
    path = tmp_path / "s.jsonl"
    assert write_jsonl(path, recs) == len(recs)
    assert read_jsonl(path) == recs
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**recs[0], "schema_version": "2.0.0"}) + "\n")
    with pytest.raises(ValueError):
        read_jsonl(bad)


def test_status_rules():
    P = np.eye(2)
    assert estimation_status(float("inf"), P, True, 1.0) == "initializing"
    assert estimation_status(1.0, P, True, 1.0) == "nominal"
    assert estimation_status(5.0, P, True, 1.0) == "dead_reckoning"
    assert estimation_status(5.0, P * 1e4, True, 1.0) == "degraded"
    assert estimation_status(0.0, P, False, 1.0) == "invalid"
    assert estimation_status(5.0, P, True, 1.0, StatusPolicy(nominal_gap_periods=10)) == "nominal"


def test_aggregate_and_health(nominal_runs):
    sc, runs = nominal_runs
    m = evaluate_scenario(sc, runs)
    agg = aggregate([m, m])
    assert agg["ekf"]["position_rmse_m"]["std"] == 0.0 and agg["ekf"]["failed_runs"] == 0
    assert health_check()["status"] == "ok"


def test_cli_export_and_health(tmp_path, root):
    import main
    out = tmp_path / "x.jsonl"
    assert main.main(["--log-level", "WARNING", "export", "--estimator", "kf", "--rate", "1",
                      "--config", str(root / "configs" / "sparse_gps.json"), "--out", str(out)]) == 0
    assert len(read_jsonl(out)) == 121
    assert main.main(["--log-level", "WARNING", "export", "--config", str(tmp_path / "nope.json"),
                      "--out", str(out)]) == 2


def test_cli_experiments_smoke(tmp_path):
    import main
    rc = main.main(["--log-level", "WARNING", "experiments", "--seeds", "2", "--configs", "nominal",
                    "--no-plots", "--out", str(tmp_path)])
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["summary"]["nominal"]["ekf"]["position_rmse_m"]["n"] == 2
    assert "±3σ" in (tmp_path / "summary.md").read_text(encoding="utf-8")
