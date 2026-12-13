"""Monte Carlo experiments over several noise configurations."""

from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from .config import SimulationConfig, load_config
from .evaluation import evaluate_scenario
from .pipeline import ESTIMATORS, run_estimator
from .simulator import build_scenario

log = logging.getLogger(__name__)

SUMMARY_METRICS = ("position_rmse_m", "position_mae_m", "position_max_m", "velocity_rmse_mps",
                   "velocity_mae_mps", "heading_rmse_deg", "outage_position_rmse_m", "outage_position_max_m",
                   "nees_pv_mean", "position_3sigma_coverage", "step_time_us")


def run_seed(cfg: SimulationConfig) -> tuple[dict, object, dict]:
    sc = build_scenario(cfg)
    runs = {k: run_estimator(sc, k) for k in ESTIMATORS}
    return evaluate_scenario(sc, runs), sc, runs


def _stats(values: list[float]) -> dict | None:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def aggregate(per_seed: list[dict]) -> dict:
    out: dict = {}
    for method in ("gps", *ESTIMATORS):
        rows = [r[method] for r in per_seed]
        m = {k: _stats([row.get(k) for row in rows]) for k in SUMMARY_METRICS if any(k in row for row in rows)}
        if method != "gps":
            inn = [row["innovation"] for row in rows if row.get("innovation", {}).get("n")]
            if inn:
                m["nis_mean"] = _stats([i["nis_mean"] for i in inn])
                m["nis_frac_in_95pct"] = _stats([i["nis_frac_in_95pct"] for i in inn])
                m["n_rejected"] = _stats([i["n_rejected"] for i in inn])
            m["failed_runs"] = int(sum(row["failed_at_s"] is not None for row in rows))
            m["all_covariances_psd"] = bool(all(row["covariance"]["psd"] for row in rows))
        out[method] = m
    return out


def run_experiments(config_paths: list[Path], n_seeds: int, out_dir: Path, plot: bool = True) -> dict:
    from . import visualization as viz            # matplotlib only when needed
    from .interface import iter_states, write_jsonl

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, t_start = {}, time.perf_counter()
    with (out_dir / "metrics_per_seed.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for path in config_paths:
            base = load_config(path)
            per_seed = []
            for seed in range(n_seeds):
                res, sc, runs = run_seed(base.with_seed(seed))
                fh.write(json.dumps(res) + "\n")
                per_seed.append(res)
                if seed == 0 and plot:
                    viz.plot_scenario(sc, runs, out_dir / base.name)
                    if base.name == "nominal":
                        n = write_jsonl(out_dir / "state_stream_ekf.jsonl",
                                        iter_states(runs["ekf"], base.gps.rate_hz, output_rate_hz=10.0))
                        log.info("wrote %d contract records", n)
            summary[base.name] = aggregate(per_seed)
            e = summary[base.name]
            log.info("config=%s seeds=%d pos_rmse gps=%.2f dr=%.2f kf=%.2f ekf=%.2f", base.name, n_seeds,
                     e["gps"]["position_rmse_m"]["mean"], e["imu_dr"]["position_rmse_m"]["mean"],
                     e["kf"]["position_rmse_m"]["mean"], e["ekf"]["position_rmse_m"]["mean"])
    meta = {"n_seeds": n_seeds, "configs": [Path(p).name for p in config_paths],
            "wall_time_s": round(time.perf_counter() - t_start, 2), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
            "processor": platform.processor()}
    result = {"meta": meta, "summary": summary}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(result), encoding="utf-8")
    if plot:
        viz.plot_monte_carlo(summary, out_dir / "monte_carlo_position_rmse.png")
        viz.plot_monte_carlo(summary, out_dir / "monte_carlo_velocity_rmse.png",
                             "velocity_rmse_mps", "Velocity RMSE [m/s]")
    return result


def _fmt(s: dict | None, nd: int = 2) -> str:
    return "n/a" if not s else f"{s['mean']:.{nd}f} ± {s['std']:.{nd}f}"


def summary_markdown(result: dict) -> str:
    meta, summary = result["meta"], result["summary"]
    lines = [f"# Monte Carlo results ({meta['n_seeds']} seeds per configuration)", "",
             f"Python {meta['python']}, NumPy {meta['numpy']}, SciPy {meta['scipy']}, {meta['platform']}. "
             f"Total wall time {meta['wall_time_s']} s. Values: mean ± sample std over seeds.", "",
             "| Config | Method | Pos RMSE [m] | Pos MAE [m] | Vel RMSE [m/s] | Heading RMSE [°] | Outage pos RMSE [m] | NIS mean (exp. 2) | NEES p,v (exp. 4) | ±3σ coverage (exp. 0.997) | GPS rejected | µs/step |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cfg, s in summary.items():
        for m in ("gps", "imu_dr", "kf", "ekf"):
            r = s[m]
            lines.append(f"| {cfg} | {m} | {_fmt(r.get('position_rmse_m'))} | {_fmt(r.get('position_mae_m'))} | "
                         f"{_fmt(r.get('velocity_rmse_mps'))} | {_fmt(r.get('heading_rmse_deg'))} | "
                         f"{_fmt(r.get('outage_position_rmse_m'))} | {_fmt(r.get('nis_mean'))} | "
                         f"{_fmt(r.get('nees_pv_mean'))} | {_fmt(r.get('position_3sigma_coverage'), 3)} | {_fmt(r.get('n_rejected'), 1)} | {_fmt(r.get('step_time_us'), 1)} |")
    lines += ["", "GPS velocity is a finite difference (np.gradient) of consecutive valid fixes. "
              "GPS rows are evaluated at valid GPS epochs only; estimators at every IMU sample.", ""]
    return "\n".join(lines)
