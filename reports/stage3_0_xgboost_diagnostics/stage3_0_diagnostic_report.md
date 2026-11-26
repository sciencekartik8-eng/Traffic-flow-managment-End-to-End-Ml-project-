# Stage 3.0 — XGBoost (Experiment B) Diagnostic & Error Analysis Report

**Model Audited**: Stage 2.5 Experiment B (`XGBoost`, Approach 1 + Approach 2, `28` features).
**Artifact Note**: Stage 2.5 did not serialize Exp B `.joblib` files; therefore, Test residual/day/band metrics use the saved `reports/stage2_6_evaluation/ablation_predictions.parquet`, while Exp B models were reconstructed in memory (`random_state=42`) solely for native/permutation feature importances and verified to match the saved Test predictions bit-for-bit (`max |diff| = 0.00e+00`).

---

## 1. Feature Importance & Horizon Shifts (`feature_importance.csv`)
- **Top features** (by out-of-sample Validation permutation importance, `scoring="neg_mean_absolute_error"`):
  1. `Approach1_Queue_lag0` (mean Val perm imp `0.07194`, native `0.41927`)
  2. `time_sin` (`0.01691`, native `0.03489`)
  3. `time_cos` (`0.01197`, native `0.06838`)
  4. `Approach1_Stop_lag0` (`0.00898`, native `0.10612`)
  5. `Approach1_Stop_lag1` (`0.00382`, native `0.02624`)
- **Group importance across horizons** (sum of Val permutation importance):

| Feature Group | `target_h1` (15m) | `target_h2` (30m) | `target_h3` (45m) | `target_h4` (60m) |
|---|---|---|---|---|
| Historical queue density | **0.10269** | **0.08025** | **0.06882** | **0.05495** |
| Calendar features | 0.00908 | 0.02430 | 0.03510 | **0.04417** |
| Historical stop density | 0.01021 | 0.01489 | 0.01548 | 0.01833 |
| Approach 2 spatial features | 0.00685 | 0.00191 | 0.00206 | 0.00320 |
| Rolling statistics | 0.00031 | 0.00228 | 0.00265 | 0.00414 |

- **Correlated-feature limitation**: Lagged queue/stop features and rolling means are strongly collinear. Native gain importance splits credit arbitrarily among correlated features, while marginal permutation importance holds correlated lags fixed. Neither measures causal effect.

---

## 2. Residual Analysis (`per_horizon_residual_metrics.csv`)
Residual = `Actual - Predicted` (`+` = underprediction, `-` = overprediction).

| Horizon | Mean Res | Median Res | Std Res | MAE | RMSE | % Overpred | % Underpred |
|---|---|---|---|---|---|---|---|
| `target_h1` (15m) | -0.00077 | -0.00053 | 0.03445 | 0.02436 | 0.03440 | 51.74% | 48.26% |
| `target_h2` (30m) | +0.00516 | +0.00517 | 0.03489 | 0.02542 | 0.03521 | 38.89% | **61.11%** |
| `target_h3` (45m) | +0.00711 | +0.00678 | 0.04276 | 0.03371 | 0.04328 | 41.32% | **58.68%** |
| `target_h4` (60m) | +0.00705 | +0.00613 | 0.05058 | 0.03957 | 0.05098 | 45.14% | **54.86%** |

---

## 3. Day-Wise Performance (`per_day_metrics.csv`)

| Date | Type | Exp B MAE | Exp B RMSE | Persistence MAE |
|---|---|---|---|---|
| `2020-12-18` | Clean (Best) | **0.02432** | **0.03284** | 0.05131 |
| `2020-12-17` | Clean | 0.02818 | 0.03823 | 0.05275 |
| `2020-12-16` | Anomalous (All frozen) | 0.02836 | 0.03631 | **0.00173** |
| `2020-12-19` | Anomalous (App 2 frozen) | 0.03158 | 0.04288 | 0.05750 |
| `2020-12-08` | Anomalous (Cam 6 frozen) | 0.03491 | 0.04538 | 0.06124 |
| `2020-12-15` | Clean (Worst) | **0.03724** | **0.04748** | 0.05384 |

---

## 4. Density-Range Errors (`density_range_errors.csv`)
Analytical bands only (not official HCM LOS):
- **Low (`0.00–0.30`, $n=4$)** has the highest MAE (`0.0594` at `h1` → `0.1103` at `h4`) with **100% overprediction** (`mean_residual = -0.0594` to `-0.1103`).
- **High (`0.60–1.00`, $n=125–127$)** shows systematic **underprediction** (`mean_residual = +0.0087` at `h1` → `+0.0237` at `h4`), with MAE `0.0206` → `0.0416`.
- **Medium (`0.30–0.60`, $n=157–159$)** has near-zero bias (`-0.0069` to `-0.0005`) and lowest MAE at 30–60m (`0.0231`–`0.0362`).

---

## 5. Verified Findings vs. Hypotheses for Improvement
- **Verified**: (1) `Approach1_Queue_lag0` dominates 15m while `time_sin`/`time_cos` rise sharply by 60m; (2) 30–60m predictions show mild underprediction overall and consistent underprediction in `High (0.60–1.00)`; (3) `Low (0.00–0.30)` rare morning transitions are consistently overpredicted; (4) `2020-12-15` (clean) and `2020-12-08`/`19` (sensor-frozen) are the hardest days.
- **Hypotheses (Three Most Promising Improvements)**:
  1. **Reliability-aware routing**: Fall back to `Exp A` (Approach 1 only) when `Approach 2` freezes (`Dec 19`).
  2. **Camera-level (`Cam 1` & `Cam 2`) features in GBDT**: Separate front/back camera signals (`r = 0.14`) instead of averaging them into `Approach1_Queue_lag*`.
  3. **Targeted regime / loss calibration**: Address peak-hour underprediction (`High` band) and early-morning overprediction (`Low` band) via quantile/asymmetric loss or day-type/regime features.
