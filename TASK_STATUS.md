# TASK_STATUS: gps-imu-sensor-fusion

_Last updated: 2026-12-13_

## Completed (verified)

| Task | Verification |
|---|---|
| Separate modules: `simulator`, `gps`, `imu`, `kalman_filter`, `ekf`, `evaluation`, `visualization`, `config` + `pipeline`, `experiments`, `interface`, `health`; `main.py` CLI | 43/43 pytest pass (local, Python 3.14.6) |
| Reproducible ground truth: position, velocity, acceleration, heading (seeded, independent RNG streams per component) | `test_reproducible_and_seed_dependent`, `test_truth_kinematics_consistent` (finite-difference error < 1e-3) |
| IMU: noise, turn-on + random-walk bias, 100 Hz; GPS: noise, 1 Hz (configurable), random dropout, outage windows | `test_imu_*`, `test_gps_rate_noise_and_missing` |
| Configurable noise / rates / seeds with validation (JSON configs + overrides) | 10 invalid-config cases, `test_config_file_loading` |
| Linear (time-varying) KF, state [p, v, b_a] | predict equations, scalar closed form, dimension checks |
| EKF, state [p, v, ψ, b_a, b_g], nonlinear process model, analytic Jacobian | `test_ekf_jacobian_matches_finite_difference` (atol 1e-8), noise-free propagation test |
| Joseph-form update, Cholesky on S, symmetrisation, NaN = missing measurement, optional χ² gate, FilterError on non-PD S | `test_joseph_equals_standard_form`, `test_missing_measurement_*`, `test_covariance_stays_symmetric_psd_under_extreme_noise`, `test_non_pd_*` |
| IMU-only dead-reckoning and raw-GPS baselines | integration tests; Monte Carlo |
| Metrics: position/velocity RMSE + MAE, max, error over time, outage RMSE, NIS stats, innovation whiteness, NEES, ±3σ coverage, covariance health, step timing | `results/summary.md` |
| Monte Carlo: 7 configurations × 30 seeds | `python main.py experiments --seeds 30`, exit 0, 0 filter failures, every covariance PSD |
| Plots: trajectory, position/velocity error (+EKF ±3σ), covariance evolution, NIS, Monte Carlo bars | `results/<config>/*.png`, inspected visually |
| Versioned JSON Lines contract `gpsfusion.estimated_state` 1.0.0 + JSON Schema + reference reader + `export` command | `test_contract_records_validate_against_schema` (jsonschema), `test_cli_export_and_health` |
| Health check (`python main.py health`, exit code) | returns `status: ok` |
| README (theory, LaTeX equations, KF vs EKF, noise, methodology, measured results, limitations), LICENSE (MIT), requirements, pyproject, .gitignore | files present |
| GitHub Actions workflow (Ubuntu + Windows, Python 3.10 + 3.12) | written, **not yet run** (repo not pushed) |

## Key measured results (30 seeds, nominal)
- Position RMSE: GPS 4.23 m, IMU-only 182 m, linear KF 5.19 m, **EKF 2.35 m**.
- Velocity RMSE: GPS (finite diff.) 3.12 m/s, KF 1.26 m/s, **EKF 0.50 m/s**.
- EKF consistency: NIS 1.99 (expected 2), NEES 4.34 (expected 4).
- The linear KF never beats raw GPS on position (open-loop heading, NEES ≫ 4).
- At 0.2 Hz GPS, the EKF (4.71 m) is worse than raw GPS (4.19 m).

## Remaining / not done
- CI not run on GitHub: the repository has not been pushed.
- No real sensor data replay (the brief asks for synthetic data only).

## Known issues / limitations
- 2D model only; white GPS noise; filters tuned with true noise parameters (see README Limitations).
- χ² gating with an inconsistent filter (KF) causes GPS lock-out (`kf_gated` config). Gating is off by default.
- Wall-clock step timings vary between runs by roughly ±25%.

## Dependencies
Python ≥ 3.10; numpy, scipy, matplotlib (runtime); pytest, jsonschema (dev). Verified with numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pytest 9.2.0, jsonschema 4.26.0.

## Integration readiness
**Ready.** The navigation project reads `gpsfusion.estimated_state` v1.0.0 JSON Lines (`python main.py export --out <file>`) validated by `schemas/estimated_state.v1.schema.json`. It has no import dependency on this package. Module health: `python main.py health` (exit 0 = healthy). No dependency on other portfolio projects.
