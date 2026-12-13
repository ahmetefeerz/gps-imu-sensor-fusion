"""Error metrics, innovation statistics and filter consistency checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import chi2

from .gps import GpsData, in_outage
from .pipeline import RunResult
from .simulator import Scenario


@dataclass(frozen=True)
class ErrorMetrics:
    position_rmse_m: float
    position_mae_m: float
    position_max_m: float
    velocity_rmse_mps: float | None
    velocity_mae_mps: float | None
    n_samples: int


def _norm_err(est: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.linalg.norm(est - ref, axis=1)


def error_metrics(pos_err: np.ndarray, vel_err: np.ndarray | None) -> ErrorMetrics:
    """Metrics on per-sample Euclidean (2D) error norms."""
    pos_err = pos_err[np.isfinite(pos_err)]
    if pos_err.size == 0:
        raise ValueError("no finite position errors")
    v = None if vel_err is None else vel_err[np.isfinite(vel_err)]
    return ErrorMetrics(
        position_rmse_m=float(np.sqrt(np.mean(pos_err ** 2))),
        position_mae_m=float(np.mean(pos_err)),
        position_max_m=float(np.max(pos_err)),
        velocity_rmse_mps=None if v is None or v.size == 0 else float(np.sqrt(np.mean(v ** 2))),
        velocity_mae_mps=None if v is None or v.size == 0 else float(np.mean(v)),
        n_samples=int(pos_err.size))


def estimator_errors(sc: Scenario, run: RunResult) -> tuple[np.ndarray, np.ndarray]:
    return _norm_err(run.position, sc.truth.position), _norm_err(run.velocity, sc.truth.velocity)


def gps_baseline(sc: Scenario) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw GPS errors at valid epochs. Velocity = np.gradient over valid fixes.

    Returns (t_valid, position_error, velocity_error).
    """
    g: GpsData = sc.gps
    idx = g.imu_index[g.valid]
    t, p = g.t[g.valid], g.position[g.valid]
    pos_err = _norm_err(p, sc.truth.position[idx])
    vel_err = _norm_err(np.gradient(p, t, axis=0), sc.truth.velocity[idx]) if t.size >= 2 else np.full(t.size, np.nan)
    return t, pos_err, vel_err


def innovation_stats(run: RunResult, dof: int = 2) -> dict:
    """NIS and whiteness of accepted innovations. Consistent filter: E[NIS] = dof."""
    ok = run.accepted
    nis, y, S = run.nis[ok], run.innovation[ok], run.innovation_cov[ok]
    if nis.size == 0:
        return {"n": 0}
    lo, hi = chi2.ppf([0.025, 0.975], dof)
    # Whitened innovations L^-1 y should be ~N(0, I) and uncorrelated in time.
    w = np.array([np.linalg.solve(np.linalg.cholesky(Si), yi) for yi, Si in zip(y, S)])
    lag1 = float(np.mean([np.corrcoef(w[:-1, i], w[1:, i])[0, 1] for i in range(dof)])) if len(w) > 2 else None
    return {
        "n": int(nis.size),
        "n_rejected": int((~run.accepted).sum()),
        "mean_innovation_m": [float(v) for v in y.mean(axis=0)],
        "innovation_std_m": [float(v) for v in y.std(axis=0)],
        "nis_mean": float(nis.mean()),
        "nis_expected": float(dof),
        "nis_frac_in_95pct": float(np.mean((nis >= lo) & (nis <= hi))),
        "whitened_lag1_autocorr": lag1,
    }


def nees_pv(sc: Scenario, run: RunResult) -> np.ndarray:
    """NEES of [p, v] (4 dof) per step. Consistent filter: E[NEES] = 4."""
    e = np.hstack([run.position - sc.truth.position, run.velocity - sc.truth.velocity])
    ok = np.all(np.isfinite(e), axis=1)
    out = np.full(len(e), np.nan)
    out[ok] = np.einsum("ni,ni->n", e[ok], np.linalg.solve(run.pv_cov[ok], e[ok][..., None])[..., 0])
    return out


def covariance_health(run: RunResult, tol: float = 1e-9) -> dict:
    P = run.pv_cov[np.all(np.isfinite(run.pv_cov), axis=(1, 2))]
    asym = float(np.max(np.abs(P - np.transpose(P, (0, 2, 1))))) if len(P) else float("nan")
    min_eig = float(np.min(np.linalg.eigvalsh(P))) if len(P) else float("nan")
    return {"max_asymmetry": asym, "min_eigenvalue": min_eig, "psd": bool(min_eig >= -tol)}


def evaluate_scenario(sc: Scenario, runs: dict[str, RunResult]) -> dict:
    """All metrics for one seed: GPS baseline + every estimator."""
    out: dict = {"seed": sc.config.seed, "config": sc.config.name}
    _, gp, gv = gps_baseline(sc)
    out["gps"] = asdict(error_metrics(gp, gv))
    outage = in_outage(sc.truth.t, sc.config.gps.outages_s)
    for name, run in runs.items():
        pe, ve = estimator_errors(sc, run)
        d = asdict(error_metrics(pe, ve))
        d["heading_rmse_deg"] = float(np.degrees(np.sqrt(np.nanmean(
            ((run.heading - sc.truth.heading + np.pi) % (2 * np.pi) - np.pi) ** 2))))
        if outage.any():
            d["outage_position_rmse_m"] = float(np.sqrt(np.nanmean(pe[outage] ** 2)))
            d["outage_position_max_m"] = float(np.nanmax(pe[outage]))
        d["step_time_us"] = run.step_time_s * 1e6
        d["failed_at_s"] = run.failed_at
        if name != "imu_dr":
            d["innovation"] = innovation_stats(run)
        e = run.position - sc.truth.position
        sig = np.sqrt(np.stack([run.pv_cov[:, 0, 0], run.pv_cov[:, 1, 1]], axis=1))
        d["position_3sigma_coverage"] = float(np.mean(np.abs(e) <= 3.0 * sig))   # Gaussian: 0.9973
        nees = nees_pv(sc, run)
        d["nees_pv_mean"] = float(np.nanmean(nees))
        d["covariance"] = covariance_health(run)
        out[name] = d
    return out
