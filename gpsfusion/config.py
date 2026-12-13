"""Typed, validated configuration.

Units: metres, seconds, radians. Frame: local ENU plane (x = east, y = north);
heading is measured counter-clockwise from +x. Noise "std" values are 1-sigma.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised for invalid configuration values."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _non_negative(name: str, value: float) -> None:
    _require(math.isfinite(value) and value >= 0.0, f"{name} must be finite and >= 0, got {value!r}")


def _positive(name: str, value: float) -> None:
    _require(math.isfinite(value) and value > 0.0, f"{name} must be finite and > 0, got {value!r}")


@dataclass(frozen=True)
class TrajectoryConfig:
    duration_s: float = 120.0
    initial_position_m: tuple[float, float] = (0.0, 0.0)
    initial_heading_rad: float = 0.0
    mean_speed_mps: float = 12.0
    speed_variation_mps: float = 5.0
    min_speed_mps: float = 2.0
    max_yaw_rate_radps: float = 0.25
    n_harmonics: int = 3

    def validate(self) -> None:
        _positive("trajectory.duration_s", self.duration_s)
        _require(len(self.initial_position_m) == 2, "trajectory.initial_position_m needs 2 values")
        _positive("trajectory.mean_speed_mps", self.mean_speed_mps)
        _non_negative("trajectory.speed_variation_mps", self.speed_variation_mps)
        _non_negative("trajectory.min_speed_mps", self.min_speed_mps)
        _non_negative("trajectory.max_yaw_rate_radps", self.max_yaw_rate_radps)
        _require(self.n_harmonics >= 1, "trajectory.n_harmonics must be >= 1")


@dataclass(frozen=True)
class ImuConfig:
    rate_hz: float = 100.0
    accel_noise_std: float = 0.05            # m/s^2, per sample
    gyro_noise_std: float = 0.002            # rad/s, per sample
    accel_bias_init_std: float = 0.05        # m/s^2
    accel_bias_rw_std: float = 0.002         # m/s^2/sqrt(s)
    gyro_bias_init_std: float = 0.002        # rad/s
    gyro_bias_rw_std: float = 0.0001         # rad/s/sqrt(s)

    def validate(self) -> None:
        _positive("imu.rate_hz", self.rate_hz)
        for f in fields(self):
            if f.name != "rate_hz":
                _non_negative(f"imu.{f.name}", getattr(self, f.name))


@dataclass(frozen=True)
class GpsConfig:
    rate_hz: float = 1.0
    position_noise_std: float = 3.0          # m, per axis
    dropout_prob: float = 0.05               # independent per-epoch loss
    outages_s: tuple[tuple[float, float], ...] = ()   # [start, end) windows

    def validate(self) -> None:
        _positive("gps.rate_hz", self.rate_hz)
        _non_negative("gps.position_noise_std", self.position_noise_std)
        _require(0.0 <= self.dropout_prob < 1.0, "gps.dropout_prob must be in [0, 1)")
        for w in self.outages_s:
            _require(len(w) == 2 and 0.0 <= w[0] < w[1], f"gps outage window invalid: {w!r}")


@dataclass(frozen=True)
class FilterConfig:
    """Estimator tuning. Defaults match the simulated sensor model."""

    initial_position_std: float = 3.0        # m
    initial_velocity_std: float = 1.0        # m/s
    initial_heading_std: float = math.radians(5.0)
    process_noise_scale: float = 1.0         # multiplies all IMU-derived Q terms
    gps_noise_scale: float = 1.0             # multiplies GPS R std
    gate_probability: float | None = None    # chi-square innovation gate (e.g. 0.9999); None disables
    kf_heading_error_std: float = 0.2        # rad; KF only: unmodelled heading error -> extra accel noise

    def validate(self) -> None:
        for name in ("initial_position_std", "initial_velocity_std", "initial_heading_std",
                     "process_noise_scale", "gps_noise_scale"):
            _positive(f"filter.{name}", getattr(self, name))
        _non_negative("filter.kf_heading_error_std", self.kf_heading_error_std)
        if self.gate_probability is not None:
            _require(0.0 < self.gate_probability < 1.0, "filter.gate_probability must be in (0, 1)")


@dataclass(frozen=True)
class SimulationConfig:
    name: str = "nominal"
    seed: int = 42
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    gps: GpsConfig = field(default_factory=GpsConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)

    def validate(self) -> "SimulationConfig":
        _require(isinstance(self.seed, int) and self.seed >= 0, "seed must be a non-negative int")
        self.trajectory.validate()
        self.imu.validate()
        self.gps.validate()
        self.filter.validate()
        ratio = self.imu.rate_hz / self.gps.rate_hz
        _require(ratio >= 1.0 and abs(ratio - round(ratio)) < 1e-9,
                 "imu.rate_hz must be an integer multiple of gps.rate_hz")
        _require(self.trajectory.duration_s * self.gps.rate_hz >= 2,
                 "duration must contain at least two GPS epochs")
        return self

    def with_seed(self, seed: int) -> "SimulationConfig":
        return replace_nested(self, {"seed": seed})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def replace_nested(cfg: Any, overrides: dict[str, Any]) -> Any:
    """Return a copy of a (nested) frozen dataclass with dict overrides applied."""
    kwargs = {}
    for f in fields(cfg):
        cur = getattr(cfg, f.name)
        if f.name not in overrides:
            kwargs[f.name] = cur
            continue
        new = overrides[f.name]
        if is_dataclass(cur) and isinstance(new, dict):
            kwargs[f.name] = replace_nested(cur, new)
        else:
            kwargs[f.name] = _coerce(cur, new)
    unknown = set(overrides) - {f.name for f in fields(cfg)}
    _require(not unknown, f"unknown config keys for {type(cfg).__name__}: {sorted(unknown)}")
    return type(cfg)(**kwargs)


def _coerce(current: Any, new: Any) -> Any:
    # JSON lists -> tuples for frozen fields.
    if isinstance(current, tuple) and isinstance(new, list):
        return tuple(tuple(v) if isinstance(v, list) else v for v in new)
    if isinstance(current, float) and isinstance(new, int) and not isinstance(new, bool):
        return float(new)
    return new


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> SimulationConfig:
    """Load a JSON config (partial files allowed; missing keys use defaults)."""
    cfg = SimulationConfig()
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid JSON in {p}: {exc}") from exc
        _require(isinstance(data, dict), f"config root must be an object: {p}")
        cfg = replace_nested(cfg, data)
    if overrides:
        cfg = replace_nested(cfg, overrides)
    return cfg.validate()
