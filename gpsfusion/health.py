"""Module health check: short end-to-end run with invariant checks."""

from __future__ import annotations

import numpy as np

from . import __version__
from .config import load_config
from .evaluation import covariance_health
from .interface import SCHEMA_VERSION, STATUSES, iter_states
from .pipeline import ESTIMATORS, run_estimator
from .simulator import build_scenario


def health_check() -> dict:
    checks: dict[str, bool] = {}
    detail: dict[str, str] = {}
    try:
        cfg = load_config(overrides={"name": "health", "seed": 0, "trajectory": {"duration_s": 20.0}})
        sc = build_scenario(cfg)
        for kind in ESTIMATORS:
            run = run_estimator(sc, kind)
            cov = covariance_health(run)
            checks[f"{kind}_completed"] = run.failed_at is None
            checks[f"{kind}_finite"] = bool(np.all(np.isfinite(run.position)) and np.all(np.isfinite(run.velocity)))
            checks[f"{kind}_covariance_psd"] = cov["psd"] and cov["max_asymmetry"] < 1e-9
            if kind == "ekf":
                recs = list(iter_states(run, cfg.gps.rate_hz, output_rate_hz=1.0))
                checks["contract_statuses_valid"] = all(r["estimation_status"] in STATUSES for r in recs)
                checks["contract_version"] = all(r["schema_version"] == SCHEMA_VERSION for r in recs)
                err = np.linalg.norm(run.position - sc.truth.position, axis=1)
                checks["ekf_error_bounded"] = bool(err.max() < 50.0)
                detail["ekf_max_position_error_m"] = f"{err.max():.3f}"
    except Exception as exc:  # report, never raise
        checks["no_exception"] = False
        detail["error"] = f"{type(exc).__name__}: {exc}"
    status = "ok" if checks and all(checks.values()) else "fail"
    return {"module": "gps-imu-sensor-fusion", "version": __version__, "contract_version": SCHEMA_VERSION,
            "status": status, "checks": checks, "detail": detail}
