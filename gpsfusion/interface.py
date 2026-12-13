"""Versioned, JSON-compatible state output contract (gpsfusion.estimated_state).

Consumers (e.g. the navigation simulator) read JSON Lines files matching
schemas/estimated_state.v1.schema.json; they never import this package.
Compatibility: MINOR adds optional fields only; MAJOR changes break consumers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .pipeline import RunResult

SCHEMA_ID = "gpsfusion.estimated_state"
SCHEMA_VERSION = "1.0.0"
COV_ORDER = ("px", "py", "vx", "vy")
STATUSES = ("initializing", "nominal", "dead_reckoning", "degraded", "invalid")


@dataclass(frozen=True)
class StatusPolicy:
    nominal_gap_periods: float = 2.5     # GPS periods without update still counted as nominal
    max_position_std_m: float = 25.0     # above this the estimate is "degraded"


def estimation_status(since_update_s: float, pos_cov: np.ndarray, finite: bool,
                      gps_period_s: float, policy: StatusPolicy = StatusPolicy()) -> str:
    if not finite:
        return "invalid"
    if math.isinf(since_update_s):
        return "initializing"
    if math.sqrt(max(float(np.linalg.eigvalsh(pos_cov).max()), 0.0)) > policy.max_position_std_m:
        return "degraded"
    if since_update_s <= policy.nominal_gap_periods * gps_period_s + 1e-9:
        return "nominal"
    return "dead_reckoning"


def _r(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


def iter_states(run: RunResult, gps_rate_hz: float, output_rate_hz: float | None = None,
                policy: StatusPolicy = StatusPolicy()) -> Iterator[dict]:
    """Yield contract records, optionally decimated to output_rate_hz."""
    n = run.t.size
    step = 1
    if output_rate_hz is not None:
        if output_rate_hz <= 0:
            raise ValueError("output_rate_hz must be > 0")
        step = max(1, int(round(1.0 / (output_rate_hz * (run.t[1] - run.t[0])))))
    for k in range(0, n, step):
        vals = np.concatenate([run.position[k], run.velocity[k], run.acceleration[k], run.pv_cov[k].ravel()])
        finite = bool(np.all(np.isfinite(vals))) and (run.failed_at is None or run.t[k] < run.failed_at)
        status = estimation_status(float(run.since_update_s[k]), run.pv_cov[k][:2, :2], finite, 1.0 / gps_rate_hz, policy)
        since = float(run.since_update_s[k])
        yield {
            "schema": SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "estimator": run.name,
            "frame": "ENU",
            "timestamp": _r(run.t[k]),
            "position": [_r(v) for v in run.position[k]] if finite else None,
            "velocity": [_r(v) for v in run.velocity[k]] if finite else None,
            "acceleration": [_r(v) for v in run.acceleration[k]] if finite else None,
            "covariance": {"order": list(COV_ORDER),
                           "matrix": [[_r(v, 9) for v in row] for row in run.pv_cov[k]]} if finite else None,
            "estimation_status": status,
            "time_since_gps_s": None if math.isinf(since) else _r(since),
        }


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    """Reference reader: checks schema id and major version."""
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            rec = json.loads(line)
            if rec.get("schema") != SCHEMA_ID or str(rec.get("schema_version", "")).split(".")[0] != SCHEMA_VERSION.split(".")[0]:
                raise ValueError(f"line {i}: unsupported schema {rec.get('schema')} {rec.get('schema_version')}")
            out.append(rec)
    return out
