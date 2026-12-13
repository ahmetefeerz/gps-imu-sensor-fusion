# gps-imu-sensor-fusion

A planar GPS/IMU sensor-fusion simulator with a **linear Kalman filter**, an
**Extended Kalman filter** and an **IMU-only dead-reckoning** baseline. All data is
synthetic and seeded, so every number in this README can be reproduced with one
command.

![Trajectory](results/nominal/trajectory.png)

## Contents
- [Quick start](#quick-start)
- [Sensor fusion fundamentals](#sensor-fusion-fundamentals)
- [State-space model](#state-space-model)
- [Kalman filter vs EKF](#kalman-filter-vs-ekf)
- [Noise assumptions](#noise-assumptions)
- [Simulation methodology](#simulation-methodology)
- [Results](#results)
- [Integration interface](#integration-interface)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

## Quick start

Requires Python ≥ 3.10.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

python main.py health                       # end-to-end self check, exit code 0 = healthy
python main.py run                          # one scenario -> results/single_run/ (plots + metrics.json)
python main.py experiments --seeds 30       # Monte Carlo over configs/ -> results/
python main.py export --out state.jsonl     # versioned state stream for other modules
pytest                                      # unit + integration tests
```

Options: `--config configs/<name>.json`, `--seed N`, `--log-level DEBUG`,
`--log-format json` (structured logs on stderr). Exit codes: `0` ok, `1` a
filter failed / health check failed, `2` invalid input (bad config, missing file).

## Sensor fusion fundamentals

- **GPS** gives absolute position with bounded but large white noise (metres) at a
  low rate (1 Hz), and it can drop out.
- **IMU** gives acceleration and angular rate at a high rate (100 Hz) with small
  noise, but integrating it twice turns a constant bias into an error that grows
  quadratically with time.

The two error types are complementary. A Kalman filter propagates the state
with the IMU (prediction) and corrects it whenever a GPS fix arrives (update),
weighting each source by its covariance. The result is smoother than GPS and
bounded, unlike pure IMU integration.

## State-space model

Frame: local ENU plane (x = east, y = north), heading $\psi$ counter-clockwise
from +x. Units: m, s, m/s, m/s², rad, rad/s.
IMU sample period $\Delta t = 0.01$ s; inputs are held constant over one period (zero-order hold).

$$R(\psi)=\begin{bmatrix}\cos\psi & -\sin\psi\\ \sin\psi & \cos\psi\end{bmatrix},\qquad
\mathbf f_k = \mathbf a^{m}_k - \mathbf b_{a,k}$$

### Linear Kalman filter (`gpsfusion/kalman_filter.py`)

State $\mathbf x = [p_x, p_y, v_x, v_y, b_{ax}, b_{ay}]^\top$ (6).
Heading is **not** a state: it is integrated open-loop from the gyro,
$\hat\psi_{k+1} = \hat\psi_k + \Delta t\,\omega^m_k$, and treated as a known input. With
$R_k = R(\hat\psi_k)$ the model is linear (time-varying) in $\mathbf x$:

$$\mathbf x_{k+1} = F_k\mathbf x_k + G_k\mathbf a^m_k + \mathbf w_k,\quad
F_k=\begin{bmatrix} I & \Delta t I & -\tfrac12\Delta t^2R_k\\ 0 & I & -\Delta t R_k\\ 0&0&I\end{bmatrix},\quad
G_k=\begin{bmatrix}\tfrac12\Delta t^2R_k\\ \Delta t R_k\\ 0\end{bmatrix}$$

$$Q_k = \sigma_{a,\mathrm{eff}}^2\,\Gamma\Gamma^\top + \mathrm{diag}(0,0,0,0,\sigma_{ba,rw}^2\Delta t,\sigma_{ba,rw}^2\Delta t),\quad
\Gamma=\begin{bmatrix}\tfrac12\Delta t^2 I\\ \Delta t I\\ 0\end{bmatrix},\quad
\sigma_{a,\mathrm{eff}}^2=\sigma_a^2+(\lVert\mathbf f_k\rVert\,\sigma_\psi)^2$$

The second term of $\sigma_{a,\mathrm{eff}}$ approximates the effect of the
unmodelled heading error $\sigma_\psi$ (`filter.kf_heading_error_std`) as
white acceleration noise.

### Extended Kalman filter (`gpsfusion/ekf.py`)

State $\mathbf x = [p_x, p_y, v_x, v_y, \psi, b_{ax}, b_{ay}, b_g]^\top$ (8).

$$\begin{aligned}
\mathbf p_{k+1} &= \mathbf p_k + \Delta t\,\mathbf v_k + \tfrac12\Delta t^2 R(\psi_k)\mathbf f_k\\
\mathbf v_{k+1} &= \mathbf v_k + \Delta t\,R(\psi_k)\mathbf f_k\\
\psi_{k+1} &= \psi_k + \Delta t\,(\omega^m_k - b_{g,k})\\
\mathbf b_{a,k+1} &= \mathbf b_{a,k},\qquad b_{g,k+1} = b_{g,k}
\end{aligned}$$

Jacobian $F_k = \partial f/\partial\mathbf x$ evaluated at the prior estimate, with
$R'(\psi)=\begin{bmatrix}-\sin\psi&-\cos\psi\\ \cos\psi&-\sin\psi\end{bmatrix}$:

$$F_k=\begin{bmatrix}
I & \Delta t I & \tfrac12\Delta t^2R'\mathbf f & -\tfrac12\Delta t^2 R & 0\\
0 & I & \Delta t R'\mathbf f & -\Delta t R & 0\\
0 & 0 & 1 & 0 & -\Delta t\\
0&0&0&I&0\\ 0&0&0&0&1\end{bmatrix}$$

Process noise $Q_k = L_k Q_n L_k^\top$ with noise vector
$\mathbf w=[\mathbf n_a, n_g, \mathbf w_{ba}, w_{bg}]$,
$Q_n=\mathrm{diag}(\sigma_a^2,\sigma_a^2,\sigma_g^2,\sigma_{ba,rw}^2\Delta t,\sigma_{ba,rw}^2\Delta t,\sigma_{bg,rw}^2\Delta t)$
and $L_k$ mapping accelerometer noise through $-\tfrac12\Delta t^2R$ / $-\Delta tR$,
gyro noise through $-\Delta t$ and bias random walks through $I$.
The Jacobian is checked against central finite differences in `tests/test_filters.py`.

### Measurement model (both filters)

$$\mathbf z_k = H\mathbf x_k + \boldsymbol\nu_k,\quad H=[I_2\;0],\quad \boldsymbol\nu_k\sim\mathcal N(0,\sigma_{gps}^2 I_2)$$

### Update equations and numerical safeguards

$$\begin{aligned}
\mathbf y &= \mathbf z - H\hat{\mathbf x}^-, & S &= HP^-H^\top + R\\
K &= P^-H^\top S^{-1}, & \hat{\mathbf x}^+ &= \hat{\mathbf x}^- + K\mathbf y\\
P^+ &= (I-KH)P^-(I-KH)^\top + KRK^\top && \text{(Joseph form)}
\end{aligned}$$

- $S$ is Cholesky-factorised (`scipy.linalg.cho_factor`); no explicit inverse. A
  non-positive-definite $S$ or non-finite values raise `FilterError`, which the
  runner records (`failed_at`) instead of silently continuing.
- $P$ is re-symmetrised after every predict and update.
- A missing measurement (NaN) is a no-op: prediction only.
- Optional chi-square innovation gate: reject if $\mathrm{NIS}=\mathbf y^\top S^{-1}\mathbf y > \chi^2_2(p)$
  (`filter.gate_probability`, disabled by default; see [Results](#results) for why).
- Heading is wrapped to $[-\pi,\pi)$ after each step.

## Kalman filter vs EKF

| | Linear KF | EKF |
|---|---|---|
| State | p, v, accel bias (6) | p, v, **heading**, accel bias, **gyro bias** (8) |
| Process model | linear in x (heading is an external input) | nonlinear in x: $R(\psi)$ rotates the body-frame acceleration |
| Linearisation | none: optimal for the assumed linear-Gaussian model | first-order Taylor expansion at the current estimate |
| Heading / gyro bias | open-loop, never corrected | observable from GPS during manoeuvres, corrected |

The KF is *not* an EKF with fewer states. Its model is exactly linear because
it assumes the heading is known; the price is that gyro bias and initial heading
error cannot be corrected. The EKF puts heading in the state, which makes the
dynamics nonlinear and requires the Jacobian above. The GPS model is linear for
both, so the EKF's nonlinearity is only in the process.

## Noise assumptions

| Parameter (config key) | Nominal | Meaning |
|---|---|---|
| `imu.rate_hz` | 100 Hz | IMU sample rate |
| `imu.accel_noise_std` | 0.05 m/s² | white noise per sample |
| `imu.gyro_noise_std` | 0.002 rad/s | white noise per sample |
| `imu.accel_bias_init_std` | 0.05 m/s² | turn-on bias, per axis |
| `imu.accel_bias_rw_std` | 0.002 m/s²/√s | bias random walk |
| `imu.gyro_bias_init_std` | 0.002 rad/s (0.11 °/s) | turn-on bias |
| `imu.gyro_bias_rw_std` | 1e-4 rad/s/√s | bias random walk |
| `gps.rate_hz` | 1 Hz | must divide the IMU rate |
| `gps.position_noise_std` | 3 m | white, per axis, independent between epochs |
| `gps.dropout_prob` | 0.05 | independent loss per epoch |
| `gps.outages_s` | none | `[start, end)` windows with no fixes |
| `filter.initial_{position,velocity,heading}_std` | 3 m, 1 m/s, 5° | initial-estimate error, also used as $P_0$ |

All noise is zero-mean Gaussian. The filters are tuned with the true sensor
parameters (matched model), except the KF's extra heading term
(`kf_heading_error_std` = 0.2 rad), which is a tuning value. GPS errors are
white, which real receivers are not (see [Limitations](#limitations)).

## Simulation methodology

1. **Ground truth** (`simulator.py`): a planar unicycle. Speed
   $s(t)=\bar s+\sum_i A_i\sin(\omega_it+\phi_i)$ and yaw rate
   $\omega(t)=\sum_i B_i\sin(\Omega_it+\theta_i)$ use seeded random amplitudes,
   frequencies and phases. Heading is integrated analytically, position
   numerically on a 10× oversampled grid. Acceleration is exact:
   body frame $[\dot s,\ s\omega]$, rotated to world. The truth is checked against
   finite differences in the tests (error < 1e-3).
2. **IMU** (`imu.py`): body-frame acceleration and yaw rate plus random-walk
   bias and white noise.
3. **GPS** (`gps.py`): truth position plus white noise every 1/`rate_hz` s;
   dropped and outage epochs are NaN with `valid=False`.
4. **Initial estimate**: truth plus a draw from $\mathcal N(0,P_0)$, shared by
   KF, EKF and dead reckoning.
5. **Seeds**: one `SeedSequence(seed)` is split into independent streams
   (trajectory / IMU / GPS / init). Changing GPS settings does not change the
   IMU noise for the same seed, so configurations are paired comparisons.
6. **Monte Carlo**: every configuration in `configs/` runs with seeds `0..N-1`;
   metrics are averaged over seeds (mean ± sample std).

Baselines: **noisy GPS** is evaluated at valid GPS epochs (velocity from
`np.gradient` of consecutive fixes). **IMU-only dead reckoning** uses the EKF
process model with GPS ignored and biases fixed at zero. Estimators are
evaluated at every IMU sample.

Metrics (`evaluation.py`): position and velocity RMSE and MAE on the 2D error
norm, max error, heading RMSE, error during outage windows, NIS mean and
fraction inside the 95% $\chi^2_2$ band, lag-1 autocorrelation of whitened
innovations, mean innovation, mean NEES of $[p,v]$ (consistent filter ⇒ 4),
covariance symmetry and minimum eigenvalue, and wall time per step.

## Results

All numbers below come from `python main.py experiments --seeds 30` (30 seeds per
configuration, 372.47 s total, Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, Windows 11).
Values are mean ± sample std over seeds. The full table, including MAE, max error and timing, is in
[`results/summary.md`](results/summary.md); per-seed metrics are regenerated in `results/metrics_per_seed.jsonl`.

### Position RMSE [m]

| Config | What changes | GPS | IMU-only DR | Linear KF | EKF |
|---|---|---|---|---|---|
| nominal | defaults | 4.23 ± 0.20 | 182.0 ± 102.3 | 5.19 ± 2.77 | 2.35 ± 0.32 |
| low_noise | GPS 1 m, IMU 5× quieter | 1.41 ± 0.07 | 103.3 ± 50.7 | 1.74 ± 1.07 | 0.81 ± 0.11 |
| high_noise | GPS 8 m, IMU 4–5× noisier | 11.29 ± 0.52 | 628.8 ± 324.2 | 21.44 ± 11.66 | 6.39 ± 0.87 |
| gps_outage | no GPS for t ∈ [40, 70) s | 4.21 ± 0.29 | 182.0 ± 102.3 | 11.02 ± 8.58 | 6.92 ± 4.63 |
| sparse_gps | GPS at 0.2 Hz | 4.19 ± 0.37 | 182.0 ± 102.3 | 8.11 ± 4.63 | 4.71 ± 1.05 |
| high_dropout | 50% of fixes lost | 4.19 ± 0.24 | 182.0 ± 102.3 | 6.47 ± 3.51 | 3.32 ± 0.48 |
| kf_gated | χ² gate p=0.9999, KF heading term 0.05 rad | 4.23 ± 0.20 | 182.0 ± 102.3 | 28.37 ± 42.34 | 2.34 ± 0.32 |

![Monte Carlo position RMSE](results/monte_carlo_position_rmse.png)

### Velocity RMSE [m/s]

| Config | GPS (finite diff.) | IMU-only DR | Linear KF | EKF |
|---|---|---|---|---|
| nominal | 3.12 ± 0.16 | 3.78 ± 1.87 | 1.26 ± 0.71 | 0.50 ± 0.09 |
| low_noise | 1.05 ± 0.06 | 1.69 ± 0.76 | 0.56 ± 0.34 | 0.26 ± 0.07 |
| high_noise | 8.32 ± 0.43 | 14.28 ± 6.18 | 5.57 ± 3.15 | 1.27 ± 0.19 |
| gps_outage | 3.20 ± 0.29 | 3.78 ± 1.87 | 1.36 ± 0.78 | 0.71 ± 0.29 |
| sparse_gps | 1.83 ± 0.48 | 3.78 ± 1.87 | 1.40 ± 0.80 | 0.73 ± 0.20 |
| high_dropout | 3.34 ± 0.33 | 3.78 ± 1.87 | 1.33 ± 0.75 | 0.60 ± 0.12 |
| kf_gated | 3.12 ± 0.16 | 3.78 ± 1.87 | 1.50 ± 1.05 | 0.50 ± 0.09 |

### Filter consistency

A consistent filter has mean NIS = 2 (2-D innovation), about 95% of NIS values inside the
95% χ² band, and mean NEES of [p, v] = 4.

| Config | KF NIS mean | EKF NIS mean | EKF NIS in 95% band | KF NEES | EKF NEES | EKF heading RMSE [°] | KF heading RMSE [°] |
|---|---|---|---|---|---|---|---|
| nominal | 5.27 ± 4.76 | 1.99 ± 0.19 | 94.7% | 109.2 ± 128.3 | 4.34 ± 1.18 | 2.35 ± 0.71 | 7.79 ± 4.78 |
| low_noise | 5.30 ± 5.61 | 1.99 ± 0.19 | 94.6% | 54.8 ± 76.3 | 4.36 ± 1.29 | 1.28 ± 0.54 | 3.56 ± 2.59 |
| high_noise | 10.55 ± 9.51 | 1.99 ± 0.19 | 94.7% | 289.7 ± 280.1 | 4.51 ± 1.11 | 6.71 ± 2.25 | 38.11 ± 22.36 |
| gps_outage | 4.94 ± 4.21 | 1.97 ± 0.28 | 94.2% | 99.3 ± 121.0 | 4.45 ± 1.52 | 3.15 ± 1.44 | 7.79 ± 4.78 |
| sparse_gps | 8.01 ± 9.78 | 1.93 ± 0.41 | 96.7% | 74.9 ± 96.5 | 4.16 ± 1.28 | 3.30 ± 1.47 | 7.79 ± 4.78 |
| high_dropout | 6.00 ± 6.15 | 1.94 ± 0.23 | 95.2% | 96.3 ± 118.0 | 4.29 ± 1.08 | 2.63 ± 0.81 | 7.79 ± 4.78 |
| kf_gated | 3.17 ± 0.91 | 1.98 ± 0.19 | 94.8% | 212.3 ± 237.2 | 4.33 ± 1.17 | 2.35 ± 0.71 | 7.79 ± 4.78 |

### What the measurements show

- **The EKF has the lowest error of the three estimators in every configuration.** It beats raw GPS
  everywhere except `sparse_gps`, where it is worse (4.71 ± 1.05 m vs 4.19 ± 0.37 m: at 0.2 Hz the 5 s
  of IMU propagation between fixes adds more error than averaging removes), and `gps_outage`, where GPS
  is scored only at epochs that have a fix while the EKF is also scored inside the outage. In the nominal case it reduces
  position RMSE from 4.23 ± 0.20 m (raw GPS) to 2.35 ± 0.32 m
  and velocity RMSE from 3.12 ± 0.16 m/s (differenced GPS) to 0.50 ± 0.09 m/s.
- **The EKF is statistically consistent**: NIS ≈ 2 and NEES ≈ 4.3–4.5 across all configurations, so its
  covariance can be trusted by downstream modules. Over the 30 nominal seeds, 99.65% of per-axis position
  errors lie inside ±3σ (worst seed 96.1%; Gaussian expectation 99.73%), see
  [`results/nominal/position_error.png`](results/nominal/position_error.png).
- **The linear KF does not beat raw GPS on position** in any configuration (nominal
  5.19 ± 2.77 m vs GPS 4.23 ± 0.20 m), although it does smooth velocity
  (1.26 ± 0.71 m/s vs 3.12 ± 0.16 m/s). Its heading comes from integrating the gyro
  open-loop, so it has the same heading error as dead reckoning (7.79 ± 4.78°). The rotated
  acceleration then carries a systematic error that the linear model cannot represent. NEES ≫ 4 shows the KF
  is overconfident. This is the practical reason for moving heading into the state, which
  makes the model nonlinear and requires the EKF.
- **Chi-square gating is harmful for an inconsistent filter.** With the gate enabled (`kf_gated`) the KF
  rejects 20.2 of ~115 fixes per run on average, drifts further, and its RMSE rises to
  28.37 ± 42.34 m. The consistent EKF is unaffected (2.34 ± 0.32 m). Gating is
  therefore disabled by default; this simulation contains no GPS outliers.
- **GPS outage (30 s)**: dead reckoning reaches 117.3 ± 61.0 m RMSE inside the window, the
  KF 19.46 ± 17.05 m and the EKF 12.86 ± 9.64 m. The EKF has calibrated its biases before the
  outage, so it drifts less. Its covariance grows to cover the drift and collapses at the first
  fix after the outage ([`results/gps_outage/covariance.png`](results/gps_outage/covariance.png)).
- **IMU-only dead reckoning diverges** (≈182 m RMSE after 120 s, nominal). Its
  NEES ≈ 4 shows that the propagated covariance correctly describes this growth.
- **Cost**: about 42 µs per EKF step and 53 µs per KF step in pure NumPy
  (8×8 and 6×6 matrices, one thread), roughly 200× faster than real time at 100 Hz. Timings are wall-clock on one
  Windows machine and vary run to run (see std).

### Plots (seed 0 of each configuration)

| | |
|---|---|
| ![](results/nominal/position_error.png) | ![](results/nominal/velocity_error.png) |
| ![](results/gps_outage/trajectory.png) | ![](results/gps_outage/covariance.png) |
| ![](results/nominal/nis.png) | ![](results/monte_carlo_velocity_rmse.png) |

Each `results/<config>/` folder contains `trajectory.png`, `position_error.png`, `velocity_error.png`,
`covariance.png` and `nis.png`. The trajectory plot keeps the view on the true path, so the
dead-reckoning curve can leave the frame.

## Integration interface

The navigation project consumes estimated states as **JSON Lines** matching
[`schemas/estimated_state.v1.schema.json`](schemas/estimated_state.v1.schema.json).
It never imports this package.

```bash
python main.py export --estimator ekf --rate 10 --out nav_input/state.jsonl
```

```json
{"schema":"gpsfusion.estimated_state","schema_version":"1.0.0","estimator":"ekf","frame":"ENU",
 "timestamp":12.3,"position":[101.2,-54.7],"velocity":[11.8,3.1],"acceleration":[0.21,-0.95],
 "covariance":{"order":["px","py","vx","vy"],"matrix":[[2.1,0.0,0.3,0.0],[0.0,2.1,0.0,0.3],[0.3,0.0,0.2,0.0],[0.0,0.3,0.0,0.2]]},
 "estimation_status":"nominal","time_since_gps_s":0.3}
```

| Field | Unit | Notes |
|---|---|---|
| `timestamp` | s | since scenario start |
| `position`, `velocity` | m, m/s | ENU |
| `acceleration` | m/s² | world frame, bias-corrected IMU |
| `covariance` | SI | 4×4 covariance of `[px, py, vx, vy]` |
| `estimation_status` | – | `initializing` (no GPS update yet), `nominal` (update within 2.5 GPS periods), `dead_reckoning` (longer gap), `degraded` (position σ > 25 m), `invalid` (non-finite or filter failure; vectors are `null`) |
| `time_since_gps_s` | s | `null` before the first accepted fix |

Versioning: MINOR adds optional fields only, MAJOR breaks consumers; readers
should check `schema` and the major version (`gpsfusion.interface.read_jsonl`
is a reference reader). Module health: `python main.py health` prints a JSON
report and exits `0` when every check passes.

## Project layout

```
gpsfusion/
  config.py         typed, validated config (JSON files + overrides)
  simulator.py      ground-truth trajectory, scenario assembly
  imu.py, gps.py    sensor models
  kalman_filter.py  generic KF, Joseph update, linear GPS/IMU KF
  ekf.py            EKF + dead-reckoning baseline
  pipeline.py       runs an estimator over a scenario, records history
  evaluation.py     RMSE/MAE, innovation statistics, NEES, covariance health
  visualization.py  plots
  experiments.py    Monte Carlo runner, summaries
  interface.py      versioned state output contract
  health.py         self check
main.py             CLI
configs/            experiment configurations
schemas/            JSON Schema of the output contract
results/            generated plots, summary.json, summary.md, sample state stream
tests/              pytest suite
```

## Limitations

- Planar (2D) motion only; no gravity, attitude (roll/pitch), lever arm or Earth rotation.
- GPS noise is white and position-only. Real GNSS errors are time-correlated
  (multipath, atmosphere) and come with velocity/Doppler measurements that are not used here.
- The EKF linearises once per step (no iterated EKF/UKF); large initial heading
  errors (tens of degrees) are outside the tested range.
- Filters are tuned with the true noise parameters. Real sensors need
  identification (e.g. Allan variance).
- Ground truth uses smooth sinusoidal motion; no stops, reversals or wheel slip.
- Timings are single-thread Python on one machine and are only for relative comparison.

## Future improvements

- 3D INS mechanisation with quaternion attitude (error-state EKF).
- GNSS velocity/Doppler and time-correlated (Gauss–Markov) GPS error.
- UKF and RTS smoother for comparison.
- Adaptive noise estimation and robust (Huber) updates instead of hard gating.
- Replay of logged real sensor data through the same pipeline.

## License

MIT — see [LICENSE](LICENSE). Dependencies: NumPy (BSD-3-Clause), SciPy
(BSD-3-Clause), Matplotlib (PSF-based Matplotlib license), pytest (MIT, dev),
jsonschema (MIT, dev). All are compatible with MIT.
