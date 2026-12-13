"""Static result plots (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from .evaluation import estimator_errors, gps_baseline  # noqa: E402
from .pipeline import RunResult  # noqa: E402
from .simulator import Scenario  # noqa: E402

# Fixed identity colours (validated categorical slots 1-3); truth/GPS are neutral.
COLORS = {"ekf": "#257de0", "kf": "#f47230", "imu_dr": "#00b894", "truth": "#191919", "gps": "#9c9c9c"}
LABELS = {"ekf": "EKF (fused)", "kf": "Linear KF (fused)", "imu_dr": "IMU-only dead reckoning",
          "truth": "Ground truth", "gps": "Noisy GPS"}
ORDER = ("imu_dr", "kf", "ekf")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 140, "font.size": 9, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#9c9c9c",
    "axes.labelcolor": "#333333", "xtick.color": "#666666", "ytick.color": "#666666",
    "lines.linewidth": 1.4, "legend.frameon": False,
})


def _shade_outages(ax, sc: Scenario) -> None:
    for i, (a, b) in enumerate(sc.config.gps.outages_s):
        ax.axvspan(a, min(b, sc.truth.t[-1]), color="#f2f2f2", zorder=0, label="GPS outage" if i == 0 else None)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_trajectory(sc: Scenario, runs: dict[str, RunResult], path: Path) -> Path:
    tr, g = sc.truth, sc.gps
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(tr.position[:, 0], tr.position[:, 1], color=COLORS["truth"], lw=2.0, label=LABELS["truth"], zorder=3)
    ax.scatter(g.position[g.valid, 0], g.position[g.valid, 1], s=10, color=COLORS["gps"], label=LABELS["gps"], zorder=2)
    for name in ORDER:
        if name in runs:
            r = runs[name]
            ax.plot(r.position[:, 0], r.position[:, 1], color=COLORS[name], label=LABELS[name], zorder=4)
    # Keep the view on the true path; dead reckoning may leave it.
    lo, hi = tr.position.min(0), tr.position.max(0)
    pad = 0.15 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title(f"Trajectory - {sc.config.name}, seed {sc.config.seed}")
    ax.legend(loc="best")
    return _save(fig, path)


def plot_errors(sc: Scenario, runs: dict[str, RunResult], path: Path, which: str) -> Path:
    """which = 'position' | 'velocity'. Top: error norm (log). Bottom: EKF x-error with +-3 sigma."""
    col, unit = (0, "m") if which == "position" else (2, "m/s")
    gt, gp, gv = gps_baseline(sc)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    _shade_outages(a1, sc)
    a1.scatter(gt, gp if which == "position" else gv, s=8, color=COLORS["gps"], label=LABELS["gps"])
    for name in ORDER:
        if name in runs:
            pe, ve = estimator_errors(sc, runs[name])
            a1.plot(runs[name].t, pe if which == "position" else ve, color=COLORS[name], label=LABELS[name])
    a1.set_yscale("log")
    a1.set_ylabel(f"|{which} error| [{unit}]")
    a1.set_title(f"{which.capitalize()} error over time - {sc.config.name}")
    a1.legend(loc="upper left", ncol=2)
    if "ekf" in runs:
        r = runs["ekf"]
        truth = sc.truth.position[:, 0] if which == "position" else sc.truth.velocity[:, 0]
        est = r.position[:, 0] if which == "position" else r.velocity[:, 0]
        sig = 3.0 * np.sqrt(r.pv_cov[:, col, col])
        _shade_outages(a2, sc)
        a2.fill_between(r.t, -sig, sig, color=COLORS["ekf"], alpha=0.15, lw=0, label="EKF ±3σ")
        a2.plot(r.t, est - truth, color=COLORS["ekf"], lw=1.0, label="EKF east error")
        a2.set_ylabel(f"East {which} error [{unit}]")
        a2.legend(loc="upper left")
    a2.set_xlabel("Time [s]")
    return _save(fig, path)


def plot_covariance(sc: Scenario, runs: dict[str, RunResult], path: Path) -> Path:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    for ax in (a1, a2):
        _shade_outages(ax, sc)
    for name in ORDER:
        if name in runs:
            r = runs[name]
            a1.plot(r.t, np.sqrt(r.pv_cov[:, 0, 0] + r.pv_cov[:, 1, 1]), color=COLORS[name], label=LABELS[name])
            a2.plot(r.t, np.sqrt(r.pv_cov[:, 2, 2] + r.pv_cov[:, 3, 3]), color=COLORS[name], label=LABELS[name])
    a1.set_yscale("log")
    a2.set_yscale("log")
    a1.set_ylabel("Position σ (√tr P_pp) [m]")
    a2.set_ylabel("Velocity σ (√tr P_vv) [m/s]")
    a2.set_xlabel("Time [s]")
    a1.set_title(f"Covariance evolution - {sc.config.name}")
    a1.legend(loc="upper left")
    return _save(fig, path)


def plot_nis(runs: dict[str, RunResult], path: Path, title: str) -> Path:
    lo, hi = chi2.ppf([0.025, 0.975], 2)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axhspan(lo, hi, color="#f2f2f2", zorder=0, label="95% χ²(2) band")
    ax.axhline(2.0, color="#666666", lw=0.8, ls="--", label="E[NIS] = 2")
    for name in ("kf", "ekf"):
        if name in runs and runs[name].nis.size:
            r = runs[name]
            ax.plot(r.gps_t, r.nis, marker="o", ms=3, lw=0.8, color=COLORS[name], label=LABELS[name])
    ax.set_yscale("log")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("NIS")
    ax.set_title(f"Normalised innovation squared - {title}")
    ax.legend(loc="upper right", ncol=2)
    return _save(fig, path)


def plot_monte_carlo(summary: dict, path: Path, metric: str = "position_rmse_m", ylabel: str = "Position RMSE [m]") -> Path:
    configs = list(summary)
    methods = ["gps", "imu_dr", "kf", "ekf"]
    width = 0.2
    x = np.arange(len(configs))
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, m in enumerate(methods):
        means = [summary[c][m][metric]["mean"] if summary[c][m].get(metric) else np.nan for c in configs]
        stds = [summary[c][m][metric]["std"] if summary[c][m].get(metric) else 0.0 for c in configs]
        ax.bar(x + (i - 1.5) * width, means, width * 0.9, yerr=stds, capsize=2, color=COLORS[m],
               label=LABELS[m], error_kw={"elinewidth": 0.8, "ecolor": "#666666"})
    ax.set_yscale("log")
    ax.set_xticks(x, configs, rotation=15)
    ax.set_ylabel(ylabel + " (mean ± std over seeds, log)")
    ax.set_title("Monte Carlo comparison across noise configurations")
    ax.legend(ncol=4, loc="upper left")
    return _save(fig, path)


def plot_scenario(sc: Scenario, runs: dict[str, RunResult], out_dir: Path) -> list[Path]:
    d = Path(out_dir)
    return [
        plot_trajectory(sc, runs, d / "trajectory.png"),
        plot_errors(sc, runs, d / "position_error.png", "position"),
        plot_errors(sc, runs, d / "velocity_error.png", "velocity"),
        plot_covariance(sc, runs, d / "covariance.png"),
        plot_nis(runs, d / "nis.png", sc.config.name),
    ]
