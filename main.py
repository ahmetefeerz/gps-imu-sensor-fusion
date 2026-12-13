"""Command-line entry point.

  python main.py run         [--config FILE] [--seed N] [--out DIR]     single scenario + plots
  python main.py experiments [--seeds N] [--out DIR]                    Monte Carlo over configs/
  python main.py export      [--config FILE] [--estimator ekf] [--rate HZ] --out FILE.jsonl
  python main.py health                                                 exit 0 = healthy
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIGS = ["nominal", "low_noise", "high_noise", "gps_outage", "sparse_gps", "high_dropout", "kf_gated"]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({"time": self.formatTime(record), "level": record.levelname,
                           "logger": record.name, "message": record.getMessage()})


def setup_logging(level: str, fmt: str) -> None:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(JsonFormatter() if fmt == "json" else
                   logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=level.upper(), handlers=[h], force=True)


def cmd_run(a) -> int:
    from gpsfusion.config import load_config
    from gpsfusion.experiments import run_seed
    from gpsfusion.visualization import plot_scenario

    cfg = load_config(a.config, {"seed": a.seed} if a.seed is not None else None)
    res, sc, runs = run_seed(cfg)
    out = Path(a.out)
    plot_scenario(sc, runs, out)
    (out / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for m in ("gps", "imu_dr", "kf", "ekf"):
        r = res[m]
        vel = r["velocity_rmse_mps"]
        print(f"{m:7s} position RMSE {r['position_rmse_m']:8.3f} m   velocity RMSE "
              f"{'n/a' if vel is None else f'{vel:7.3f}'} m/s")
    print(f"outputs: {out}")
    return 0


def cmd_experiments(a) -> int:
    from gpsfusion.experiments import run_experiments

    paths = [ROOT / "configs" / f"{n}.json" for n in (a.configs or DEFAULT_CONFIGS)]
    res = run_experiments(paths, a.seeds, Path(a.out), plot=not a.no_plots)
    print((Path(a.out) / "summary.md").read_text(encoding="utf-8"))
    return 0 if all(s[m]["failed_runs"] == 0 for s in res["summary"].values() for m in ("kf", "ekf")) else 1


def cmd_export(a) -> int:
    from gpsfusion.config import load_config
    from gpsfusion.interface import iter_states, write_jsonl
    from gpsfusion.pipeline import run_estimator
    from gpsfusion.simulator import build_scenario

    cfg = load_config(a.config, {"seed": a.seed} if a.seed is not None else None)
    run = run_estimator(build_scenario(cfg), a.estimator)
    n = write_jsonl(a.out, iter_states(run, cfg.gps.rate_hz, a.rate))
    print(f"wrote {n} records to {a.out}")
    return 0 if run.failed_at is None else 1


def cmd_health(a) -> int:
    from gpsfusion.health import health_check

    rep = health_check()
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "ok" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GPS/IMU sensor fusion simulator")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--log-format", choices=["text", "json"], default="text")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="simulate one scenario, run all estimators, plot")
    r.add_argument("--config", default=str(ROOT / "configs" / "nominal.json"))
    r.add_argument("--seed", type=int)
    r.add_argument("--out", default=str(ROOT / "results" / "single_run"))
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("experiments", help="Monte Carlo over noise configurations")
    e.add_argument("--seeds", type=int, default=30)
    e.add_argument("--configs", nargs="*", help=f"names in configs/ (default: {' '.join(DEFAULT_CONFIGS)})")
    e.add_argument("--out", default=str(ROOT / "results"))
    e.add_argument("--no-plots", action="store_true")
    e.set_defaults(fn=cmd_experiments)

    x = sub.add_parser("export", help="write the versioned state stream (JSON Lines)")
    x.add_argument("--config", default=str(ROOT / "configs" / "nominal.json"))
    x.add_argument("--seed", type=int)
    x.add_argument("--estimator", choices=["ekf", "kf", "imu_dr"], default="ekf")
    x.add_argument("--rate", type=float, default=10.0, help="output rate in Hz")
    x.add_argument("--out", required=True)
    x.set_defaults(fn=cmd_export)

    h = sub.add_parser("health", help="end-to-end self check")
    h.set_defaults(fn=cmd_health)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    # Output contains σ/±; Windows consoles and pipes may default to cp1252.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    setup_logging(a.log_level, a.log_format)
    from gpsfusion.config import ConfigError

    try:
        return a.fn(a)
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        logging.getLogger("main").error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
