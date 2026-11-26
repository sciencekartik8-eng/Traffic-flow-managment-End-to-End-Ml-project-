# Short-Term Urban Traffic Density and Congestion Prediction with Route Decision Support

> **MSc Research Project** *(Repository Title: Indian Urban Traffic Flow Prediction & Dynamic Route Optimization)*
>
> **Current Implemented Scope:** Short-term, multi-horizon (`15`, `30`, `45`, and `60` minutes ahead) urban traffic queue-density forecasting on an Indian signalized intersection using machine learning, deep learning, spatial feature ablation, and historical-only sensor reliability detection. Illustrative congestion-level mapping and route decision-support prototypes exist in the repository (`src/traffic_service.py`, `app.py`) and are explicitly separated from the validated forecasting experiments.

---

## Table of Contents
1. [Project Overview](#a-project-overview)
2. [Project Objectives](#b-project-objectives)
3. [Dataset Description](#c-dataset-description)
4. [Data Preprocessing and Forecasting Dataset Construction](#d-data-preprocessing-and-forecasting-dataset-construction)
5. [Data Leakage Correction](#e-data-leakage-correction)
6. [Train, Validation and Test Methodology](#f-train-validation-and-test-methodology)
7. [Project Architecture and Workflow](#project-architecture-and-workflow)
8. [Machine Learning Models (Stage 2)](#g-machine-learning-models)
9. [Deep Learning Experiments (Stages 2.8 and 2.9)](#h-deep-learning-experiments)
10. [Spatial Feature Ablation (Stage 2.5)](#i-spatial-feature-ablation)
11. [Sensor Reliability and Data-Quality Investigation (Stages 2.6, 2.7, 2.7.2)](#j-sensor-reliability-and-data-quality-investigation)
12. [Current Best Results (Primary Benchmark)](#k-current-best-results)
13. [Research Limitations](#l-research-limitations)
14. [Current Project Status and Future Work](#m-current-project-status-and-future-work)
15. [Research Papers Reviewed](#research-papers-reviewed)
16. [Repository Structure and Reproducibility](#repository-structure-and-reproducibility)

---

## A. Project Overview

Urban traffic congestion occurs when vehicular demand exceeds the capacity of road segments and signalized intersections, creating growing queues, stop-and-go waves, increased travel times, and higher fuel emissions. Short-term traffic forecasting—predicting traffic conditions `15` to `60` minutes into the future—enables proactive signal timing adjustments, congestion warnings, and route guidance before gridlock propagates.

Indian urban traffic differs substantially from lane-disciplined highway corridors commonly studied in Western benchmarks (such as California PeMS). Indian intersections experience mixed vehicle classes (two-wheelers, auto-rickshaws, cars, buses), weak lane discipline, and sharp directional queue spillovers. Studying real telemetry from an Indian urban intersection is therefore essential for evaluating whether standard forecasting models generalize to heterogeneous urban conditions.

### Traffic Density vs. Vehicle Counts vs. Vehicle Speed
It is important to distinguish three common traffic variables:
- **Vehicle-count prediction** forecasts the discrete number of vehicles crossing a detector per unit time (flow/volume).
- **Traffic-speed prediction** forecasts average traversal speed (km/h) along a road link.
- **Traffic-density forecasting (this project)** forecasts the normalized spatial occupancy of vehicles in a monitored road zone on an approximate `0` to `1` scale.

Our primary dataset measures **queue density** and **stop density** extracted from roadside video telemetry, **not** direct vehicle counts or vehicle speeds.

---

## B. Project Objectives

| # | Research Objective | Current Status |
|---|---|---|
| 1 | Analyze traffic density patterns from an Indian urban intersection | **Completed** |
| 2 | Build a leakage-free, timestamp-aligned time-series forecasting dataset | **Completed** |
| 3 | Predict future `Approach1_Queue` density at `15`, `30`, `45`, and `60`-minute horizons | **Completed** |
| 4 | Benchmark traditional machine learning models (`Persistence`, `Ridge`, `Random Forest`, `XGBoost`) | **Completed** |
| 5 | Evaluate recurrent (`GRU`) and graph-based (`GCN-GRU`) neural architectures | **Completed** |
| 6 | Investigate spatial relationships across intersection approaches via feature ablation | **Completed** |
| 7 | Audit all raw telemetry files for sensor freezes and data-quality anomalies | **Completed** |
| 8 | Develop and test a historical-only sensor freeze detector and paired-camera fallback | **Completed (Initial Evaluation)** |
| 9 | Validate congestion estimation and city-wide route decision support | **In Progress / Planned** |

---

## C. Dataset Description

- **Dataset Name:** Delhi Traffic Density Dataset (IIT Delhi)
- **Official Source:** [https://delhi-trafficdensity-dataset.github.io/](https://delhi-trafficdensity-dataset.github.io/) *(Raw CSV files are excluded from GitHub to respect source distribution terms; researchers should obtain the 40 daily CSV files directly from the official dataset page and place them under `data/external/DelhiTrafficDensityDataset/`.)*
- **Observation Period:** `12 September 2020` to `19 December 2020`, covering **40 nonconsecutive observation days** (out of 99 calendar days).
- **Daily Operating Window & Sampling:** `07:00`–`22:00` IST (`07:00`–`21:45` 15-minute bins), originally sampled at **1-second** intervals (`54,001` rows/day).
- **Measurements per Camera:**
  - `QueueDensity` (`0` to `1`): Proportion of the monitored road zone occupied by all vehicles (moving and stopped).
  - `StopDensity` (`0` to `1`): Proportion occupied by stopped vehicles waiting at the intersection; physically bounded by `StopDensity <= QueueDensity`.

### Camera-to-Approach Mapping
The intersection has **3 approaches** monitored by **6 cameras** (2 pole-mounted cameras per approach—one front-facing and one back-facing):
- **Approach 1 (Forecast Target):** Cameras `1` and `2` → `Approach1_Queue = (QueueDensity1 + QueueDensity2) / 2`, `Approach1_Stop = (StopDensity1 + StopDensity2) / 2`
- **Approach 2:** Cameras `3` and `4` → `Approach2_Queue`, `Approach2_Stop`
- **Approach 3:** Cameras `5` and `6` → `Approach3_Queue`, `Approach3_Stop`

![Dataset and Camera-to-Approach Structure](reports/academic_summary/figures/02_dataset_camera_layout.png)

### Empirical Camera-Correlation Finding
On the 34 clean Train+Validation days (`2020-09-12` to `2020-11-28`), paired cameras do not behave identically across approaches:
- **Approach 2 (`Cam 3` & `Cam 4`)**: Strongly correlated (`r = 0.8260` for Queue, `0.8255` for Stop).
- **Approach 3 (`Cam 5` & `Cam 6`)**: Moderately correlated (`r = 0.4036` for Queue, `0.3085` for Stop).
- **Approach 1 (`Cam 1` & `Cam 2`)**: Weakly correlated (`r = 0.1403` for Queue, `0.0419` for Stop), reflecting front-facing vs. back-facing directional asymmetry. Averaging `(Cam1 + Cam2)/2` therefore discards within-approach directional detail, motivating our 6-node vs. 3-node spatial experiment in Stage 2.8.

---

## D. Data Preprocessing and Forecasting Dataset Construction

Implemented in `ingest_delhi.py` and `src/build_forecasting_dataset.py`:
1. **15-Minute Aggregation:** Raw 1-second `EpochTime` timestamps are converted to `Asia/Kolkata` local time, resampled into 15-minute means, and filtered to the `07:00`–`21:45` daily window (`40 days × 60 intervals = 2,400` rows in `data/interim/delhi_15min_density.parquet`).
2. **Continuous Calendar Grid (No Imputation):** Before computing lags or targets, the data is reindexed onto a gapless 15-minute calendar grid (`pd.date_range(..., freq="15min")`). Overnight intervals (`22:00`–`06:45`) and missing calendar days remain `NaN`. **No forward-fill, backward-fill, or zero-fill is used.**
3. **Exact Timestamp-Aligned Features (38 Features):**
   - **Historical Lags (`30` features):** `lag0` (`t`), `lag1` (`t-15m`), `lag2` (`t-30m`), `lag3` (`t-45m`), and `lag4` (`t-60m`) for all 6 approach series (`Approach{1,2,3}_{Queue,Stop}`). Raw camera columns (`QueueDensity1–6`, `StopDensity1–6`) are excluded.
   - **Strictly-Past Rolling Statistics (`4` features):** Rolling mean and standard deviation of `Approach1_Queue` over `4`-step (`1h`) and `8`-step (`2h`) windows computed on `.shift(1)` with `min_periods=window`, strictly excluding `t`.
   - **Cyclical Calendar Encodings (`4` features):** `time_sin`, `time_cos` (period `1440` min) and `day_sin`, `day_cos` (period `7` days).
4. **Multi-Horizon Targets (`4` targets):** `target_h1` (`t+15m`), `target_h2` (`t+30m`), `target_h3` (`t+45m`), and `target_h4` (`t+60m`) of `Approach1_Queue`.
5. **Boundary Trimming:** Dropping rows with incomplete windows (`07:00`–`08:45`) or incomplete horizons (`21:00`–`21:45`) leaves **`48` valid rows per day** (`09:00`–`20:45`), yielding **`1,920` rows × `42` columns** (`38` features + `4` targets) in `data/processed/delhi_forecasting_dataset.parquet` with zero nulls.

![Forecasting Pipeline](reports/academic_summary/figures/03_forecasting_pipeline.png)

**Why continuous timestamp alignment was necessary:** Positional `.shift(k)` on concatenated nonconsecutive days would erroneously connect `21:45` of one day to `07:00` of the next available file (crossing overnight closures and up to 37-day observation gaps). Reindexing onto a continuous 15-minute calendar grid guarantees `lag1` is always exactly `15` minutes earlier and `target_h4` is always exactly `60` minutes ahead.

---

## E. Data Leakage Correction

During an early audit of the original prototype (`src/models/train_baselines.ipynb`), we discovered why unregularized `LinearRegression` reported `0.0000` MAE and RMSE:
- **The Original Problem:** The prototype predicted `Approach1_Queue(t)` at the **same** timestamp `t` (0-step nowcasting) while retaining `QueueDensity1(t)` and `QueueDensity2(t)` in `X`. Because `Approach1_Queue(t) = 0.5 * QueueDensity1(t) + 0.5 * QueueDensity2(t)`, OLS recovered the exact algebraic identity (`w1 = 0.5, w2 = 0.5`), and `Ridge` (`0.0085` MAE) merely masked this leakage via $L_2$ shrinkage.
- **How We Corrected It:**
  1. Replaced the contemporaneous target with genuine future targets (`t+15m`, `t+30m`, `t+45m`, `t+60m`).
  2. Removed all raw camera columns and restricted all inputs to information available at or before forecast origin `t`.
  3. Enforced exact calendar-time lag alignment without crossing overnight or missing-day gaps.
  4. Applied strict day-grouped chronological splitting.

This correction eliminated artificial near-zero errors and established scientifically meaningful forecasting benchmarks.

---

## F. Train, Validation and Test Methodology

Implemented in `src/split_forecasting_dataset.py`, the `1,920`-row dataset is partitioned chronologically by **complete calendar dates** (`70% / 15% / 15%`):

| Partition | Date Range | Observed Days | Rows | Forecast Origins | Target Range |
|---|---|---:|---:|---|---|
| **Train** | `2020-09-12` .. `2020-11-22` | 28 | 1,344 | `09:00` .. `20:45` | `09:15` .. `21:45` |
| **Validation** | `2020-11-23` .. `2020-11-28` | 6 | 288 | `09:00` .. `20:45` | `09:15` .. `21:45` |
| **Test** | `2020-12-08` .. `2020-12-19` | 6 | 288 | `09:00` .. `20:45` | `09:15` .. `21:45` |
| **Total** | `2020-09-12` .. `2020-12-19` | **40** | **1,920** | — | — |

![Chronological Split](reports/academic_summary/figures/04_chronological_split.png)

- **Why random splitting is inappropriate:** Adjacent 15-minute traffic intervals are strongly autocorrelated; random splitting places `t` in training and `t+15m` in testing, leaking local trajectories.
- **Whole-day grouping & zero overlap:** All 48 intraday intervals for a date stay in one partition. Because targets are strictly intraday (ending by `21:45`), there is at least an 11-hour overnight gap between partitions and zero target overlap.
- **Validation vs. Test separation:** Hyperparameters and early-stopping checkpoints are selected strictly on `Validation`; `Test` is held out untouched for final evaluation. Because the test set contains only 6 days, generalization claims must be interpreted cautiously.

---

## Project Architecture and Workflow

```text
Raw 1s Delhi CSVs (40 Days, 12 Channels)
  ├──► Raw-Data Quality Audit & 300s Backward Freeze Detector (Stage 2.7 / 2.7.2)
  └──► 15-Min Continuous Calendar Grid (No Imputation)
         └──► 38 Features + 4 Targets (15m, 30m, 45m, 60m)
                └──► Day-Grouped Split (28 Train / 6 Val / 6 Test)
                       ├──► Stage 2 & 2.5: Persistence, Ridge, Random Forest, XGBoost
                       ├──► Stage 2.8 & 2.9: GCN-GRU (3/6-Node) vs. GRU-Only (3/6-Node)
                       └──► Evaluation (MAE, RMSE, WMAPE, sMAPE; Full / Clean / Anomalous)
                              │
                              ▼ [Planned / In-Progress Integration]
                       Congestion LOS & Route Decision Support (app.py, traffic_service.py)
```

![Project Workflow](reports/academic_summary/figures/01_project_workflow.png)

---

## G. Machine Learning Models

Implemented in `src/benchmark_baselines.py` (separate model per horizon; tuned on Train → Val; refitted on Train + Val with Train+Val-only `StandardScaler` inside a `Pipeline` for Ridge):
1. **Persistence Baseline:** Forecasts `Approach1_Queue(t + h) = Approach1_Queue(t)` (`lag0`). Provides the naive no-skill reference.
2. **Ridge Regression:** $L_2$-regularized linear model with `StandardScaler` to test whether linear combinations of lags and time features capture multi-horizon dynamics.
3. **Random Forest Regressor:** Bagged decision-tree ensemble capturing non-linear interactions without feature scaling.
4. **XGBoost Regressor:** Gradient-boosted decision trees with shrinkage and subsampling.

### Stage 2 Benchmark Results (Full 6-Day Test Set, 288 Rows, All 38 Features)

| Model | Horizon | MAE | RMSE | WMAPE (%) | sMAPE (%) |
|---|---|---:|---:|---:|---:|
| **Persistence** | 15m (`target_h1`) | 0.0273 | 0.0427 | 4.78 | 5.40 |
| | 30m (`target_h2`) | 0.0386 | 0.0601 | 6.74 | 7.47 |
| | 45m (`target_h3`) | 0.0528 | 0.0799 | 9.23 | 10.06 |
| | 60m (`target_h4`) | 0.0669 | 0.0981 | 11.71 | 12.70 |
| **Ridge** | 15m (`target_h1`) | 0.0309 | 0.0436 | 5.40 | 5.84 |
| | 30m (`target_h2`) | 0.0462 | 0.0644 | 8.07 | 8.60 |
| | 45m (`target_h3`) | 0.0626 | 0.0861 | 10.94 | 11.68 |
| | 60m (`target_h4`) | 0.0754 | 0.1026 | 13.20 | 14.09 |
| **Random Forest** | 15m (`target_h1`) | 0.0288 | 0.0375 | 5.03 | 5.74 |
| | 30m (`target_h2`) | 0.0306 | 0.0407 | 5.35 | 5.97 |
| | 45m (`target_h3`) | 0.0380 | 0.0489 | 6.65 | 7.36 |
| | 60m (`target_h4`) | 0.0458 | 0.0592 | 8.01 | 8.84 |
| **XGBoost (Best Stage 2)** | 15m (`target_h1`) | **0.0239** | **0.0330** | **4.18** | **4.68** |
| | 30m (`target_h2`) | **0.0276** | **0.0365** | **4.82** | **5.26** |
| | 45m (`target_h3`) | **0.0367** | **0.0467** | **6.42** | **7.06** |
| | 60m (`target_h4`) | **0.0430** | **0.0545** | **7.54** | **8.20** |

**XGBoost** is the strongest model across every horizon, with mean Test MAE `0.0328` (vs. `0.0358` Random Forest, `0.0464` Persistence, `0.0538` Ridge).

![Model Comparison](reports/academic_summary/figures/07_model_comparison.png)
![Horizon Error Comparison](reports/academic_summary/figures/06_horizon_error_comparison.png)

---

## H. Deep Learning Experiments

Implemented in `src/stage2_8_spatial_models.py` and `src/stage2_9_temporal_ablation.py` (trained on Train with `L1Loss`, `AdamW`, Train-only `StandardScaler`, and Val-MAE early stopping):

1. **GRU-Only (`TemporalOnlyGRU`):** A Gated Recurrent Unit (GRU) processes `T = 5` consecutive historical 15-minute steps (`[t-60m..t]`) across either `3` approach nodes (`8,068` parameters) or `6` camera nodes (`12,676` parameters) using a shared per-node projection (`2 → 16`) concatenated in node order into a `GRU(hidden=32)` plus 4 calendar features at origin `t`, predicting all 4 horizons jointly. Evaluated across 3 fixed random seeds (`42, 100, 2024`).
2. **GCN-GRU (`SpatialGCNGRU`):** Adds a 1-layer Graph Convolutional Network ($\text{ReLU}(\hat{A} X_t W_g + b_g)$) before the GRU, using a symmetric normalized Pearson correlation adjacency matrix $\hat{A}$ estimated **strictly on Train data** (with self-loops `1.0` and negative edges clipped to `0.0`). Tested in **3-Node** (`8,068` params) and **6-Node** (`12,676` params) configurations.

### Neural Network Comparison (Mean Across 4 Horizons)

| Model | Full Test (`288`) MAE | Clean Days (`144`) MAE | Full Test WMAPE (%) | Clean Days WMAPE (%) |
|---|---:|---:|---:|---:|
| **XGBoost (Stage 2.5 Exp B)** | **0.0308** | **0.0299** | **5.38** | **5.01** |
| Persistence | 0.0464 | 0.0526 | 8.12 | 8.81 |
| `GRU_Only_3Node` (3 seeds) | 0.0533 ± 0.0042 | 0.0469 ± 0.0011 | 9.33 ± 0.73 | 7.85 ± 0.18 |
| `GRU_Only_6Node` (3 seeds) | 0.0548 ± 0.0049 | **0.0434 ± 0.0024** | 9.58 ± 0.86 | **7.26 ± 0.40** |
| `GCN_GRU_6Node` (Stage 2.8) | 0.0579 | 0.0586 | 10.13 | 9.80 |
| `GCN_GRU_3Node` (Stage 2.8) | 0.0618 | 0.0586 | 10.80 | 9.81 |

**Key Finding:** Adding correlation-based graph convolution **did not improve** GRU forecasting (`GRU_Only` outperformed `GCN_GRU` in both 3-node and 6-node settings), likely due to spatial over-smoothing across heterogeneous camera/approach signals on a small `1,344`-row training set. `XGBoost` remained substantially stronger than all neural models.

![GRU vs GCN-GRU](reports/academic_summary/figures/12_gru_vs_gcn_gru.png)

---

## I. Spatial Feature Ablation

Implemented in `src/stage2_5_ablation.py` and `src/stage2_6_evaluation.py` using `XGBoost`:
- **Experiment A (`18` features):** Approach 1 (`Queue` & `Stop` lags `0–4`), Approach 1 rolling stats (`4`, `8`), calendar features.
- **Experiment B (`28` features):** Experiment A + Approach 2 (`Queue` & `Stop` lags `0–4`).
- **Experiment C (`38` features):** Experiment B + Approach 3 (`Queue` & `Stop` lags `0–4`).

| Experiment | Features | Full Test (`288`) MAE | Clean Days (`144`) MAE | Anomalous Days (`144`) MAE | Full Test WMAPE (%) |
|---|---:|---:|---:|---:|---:|
| Exp A (Approach 1 only) | 18 | 0.0314 | 0.0315 | **0.0313** | 5.49 |
| **Exp B (App 1 + App 2)** | **28** | **0.0308** | **0.0299** | 0.0316 | **5.38** |
| Exp C (All 3 Approaches) | 38 | 0.0327 | 0.0310 | 0.0344 | 5.72 |

**Interpretation:** Adding Approach 2 (`Exp B`) improves Clean-Day MAE across all horizons (`0.0315 → 0.0299`), whereas adding Approach 3 (`Exp C`) degrades Full-Test performance (`0.0327` MAE), largely because `Approach 3` (`Dec 8`) and `Approach 2` (`Dec 19`) experience raw sensor freezes in the test split.

![Spatial Feature Ablation](reports/academic_summary/figures/08_spatial_ablation.png)

---

## J. Sensor Reliability and Data-Quality Investigation

A full 40-day raw-data audit (`src/audit_raw_data_quality.py`) scanned all `40 × 12 = 480` raw 1-second camera channels:
- **37 of 40 days** (all `28` Train days, all `6` Validation days, and `3` Test days: `Dec 15, 17, 18`) were completely clean (`max` consecutive constant run `<= 2` seconds).
- **3 Test days** exhibited prolonged raw sensor freezes (values repeating identically for hours):
  1. **`2020-12-08` (`Dec8.csv`)**: Camera 6 (`QueueDensity6`, `StopDensity6`) was constant for the **entire day** (`900.0` min, `100%`).
  2. **`2020-12-16` (`Dec16.csv`)**: **All 12 channels** froze simultaneously at **`09:09:20`** (`770.67` min, `85.63%` of the day).
  3. **`2020-12-19` (`Dec19.csv`)**: Approach 2 cameras (`QueueDensity3/4`, `StopDensity3/4`) froze at **`10:19:29`** (`700.52` min, `77.84%` of the day).

![Clean vs Anomalous](reports/academic_summary/figures/09_clean_vs_anomalous.png)
![Sensor Freeze Detection](reports/academic_summary/figures/10_sensor_freeze_detection.png)

### Backward-Looking Freeze Detector & Paired-Camera Fallback (Stages 2.7 & 2.7.2)
Implemented in `src/stage2_7_reliability.py` and verified in `src/stage2_7_2_correction.py`:
- **Historical-only detector:** Counts consecutive identical 1-second readings strictly backward ($\le t$) and flags a freeze at the **300th identical sample (`5` minutes)**, using zero future data. It produced **`0` false positives** across all 37 clean days and detected all 3 freezes.
- **Paired-camera fallback:** When one camera in a pair freezes while its partner is healthy (`2020-12-08`, Cam 6 frozen), the approach uses the healthy partner (`Cam 5`). When **both** cameras freeze (`Dec 16`, `Dec 19` App 2), the approach is marked `NaN` (unavailable) and **never silently replaced with zero**.
- **Corrected Stage 2.7.2 Saved-Model Evaluation** (on the exact `192` non-`NaN` rows: `144` Clean + `48` Dec 8):
  - **Clean Days (`144`):** Original and fallback predictions remained bit-for-bit identical (`0.03079` MAE).
  - **December 8 (`48`):** Mean MAE improved from **`0.03913`** to **`0.03793`** (`7.25% → 7.02%` WMAPE).
  - **Exact 4-Day Subset (`192`):** Mean MAE improved from **`0.03288`** to **`0.03257`** (`5.64% → 5.58%` WMAPE).

![Camera Fallback Dec 08](reports/academic_summary/figures/11_camera_fallback_dec08.png)

*Note: While promising on single-camera failures, paired-camera failures (`Dec 16`, `Dec 19`) require imputation or fallback model routing (e.g., switching to `Exp A`), and further anomalous days are needed for broader validation.*

---

## K. Current Best Results

The current primary benchmark is **Stage 2.5 Experiment B (`XGBoost`, Approach 1 + Approach 2, `28` features)** evaluated on the untouched chronological Test set (`288` rows):

| Horizon | Full Test MAE (`288`) | Full Test RMSE | Full Test WMAPE (%) | Clean Days MAE (`144`) | Anomalous Days MAE (`144`) |
|---|---:|---:|---:|---:|---:|
| **15 min (`target_h1`)** | 0.0244 | 0.0344 | 4.26% | 0.0240 | 0.0247 |
| **30 min (`target_h2`)** | 0.0254 | 0.0352 | 4.44% | 0.0274 | 0.0234 |
| **45 min (`target_h3`)** | 0.0337 | 0.0433 | 5.90% | 0.0321 | 0.0354 |
| **60 min (`target_h4`)** | 0.0396 | 0.0510 | 6.93% | 0.0362 | 0.0430 |
| **Mean Across Horizons** | **0.0308** | **0.0410** | **5.38%** | **0.0299** | **0.0316** |

![Actual vs Predicted](reports/academic_summary/figures/05_actual_vs_predicted.png)

**Metric Definitions (on the approximate `0`–`1` density scale):**
- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted density.
- **RMSE (Root Mean Squared Error):** Square root of average squared errors; penalizes larger errors more heavily.
- **WMAPE (Weighted Mean Absolute Percentage Error):** Total absolute error divided by total actual density ($\times 100\%$); stable when individual values are near zero.
- **sMAPE (Symmetric Mean Absolute Percentage Error):** Percentage error normalized by the average of actual and predicted magnitudes.

---

## L. Research Limitations

1. **Single intersection:** Data comes from one 3-approach intersection in New Delhi; spatial generalization to a city-wide road network is not tested.
2. **Small sample size:** Only `40` nonconsecutive days (`1,920` valid 15-min rows) are available.
3. **Small test set (`6` days):** Limits statistical power and sensitivity to day-specific traffic regimes.
4. **Test-set sensor anomalies:** `3` of the `6` test days contain raw camera freezes (`Dec 8`, `Dec 16`, `Dec 19`), whereas `Train` and `Val` are completely clean.
5. **Density-only telemetry:** Measures normalized `QueueDensity` and `StopDensity`, not direct vehicle counts or speeds.
6. **Correlation-based graph edges:** Pearson correlation in `GCN-GRU` captures statistical co-movement, not verified physical turning movements.
7. **Neural underperformance:** `GRU` and `GCN-GRU` did not outperform `XGBoost` on `1,344` training rows.
8. **Unvalidated route optimization:** The downstream route-optimization prototype (`src/traffic_service.py`, `app.py`) has not been validated against real city-wide travel-time data.
9. **Limited fallback evidence:** Sensor fallback was quantitatively tested on only one single-camera failure day (`Dec 8`).

---

## M. Current Project Status and Future Work

### Completed
- Dataset exploration, 15-minute resampling, and continuous calendar-grid alignment.
- Leakage diagnosis and corrected multi-horizon dataset (`1,920 × 42`).
- Complete-day chronological splitting (`28 / 6 / 6` days).
- Stage 2 ML benchmarking (`Persistence`, `Ridge`, `Random Forest`, `XGBoost`).
- Stage 2.5 spatial feature ablation (`Exp A`, `Exp B`, `Exp C`).
- Stage 2.6 clean vs. anomalous test-day evaluation.
- Full 40-day raw-data quality audit and Stage 2.7 / 2.7.2 sensor reliability detection & fallback evaluation.
- Stage 2.8 & 2.9 `GCN-GRU` and multi-seed `GRU-Only` experiments plus architecture/training audit.
- Stage 3.0 `XGBoost` (`Exp B`) diagnostic and error analysis.

### In Progress / Planned
- Camera-level (`Cam 1` & `Cam 2`) feature engineering in GBDTs to capture front/back asymmetry.
- Reliability-aware model routing (automatic fallback to Approach-1-only models when auxiliary approaches freeze).
- Prediction uncertainty estimation (e.g., quantile intervals).
- Congestion classification and validation of route decision-support (`src/traffic_service.py`, `app.py`).
- Final MSc dissertation synthesis.

---

## Research Papers Reviewed

1. **Razali, N. A. M., et al. (2021).** *Gap, techniques and evaluation: traffic flow prediction using machine learning and deep learning.* **Journal of Big Data**. DOI: [https://doi.org/10.1186/s40537-021-00542-7](https://doi.org/10.1186/s40537-021-00542-7) *(Based on accessible metadata/abstract)*
   - **Focus & Method:** Surveys ML and DL traffic forecasting models, input features, and evaluation gaps (MAE, RMSE, MAPE issues).
   - **Influence:** Reinforced our choice of zero-safe metrics (`WMAPE`, `sMAPE`) alongside `MAE`/`RMSE` and strict separation of ML vs. DL benchmarks.

2. **Sayed, S. A., Abdel-Hamid, Y., & Hefny, H. A. (2023).** *Artificial intelligence-based traffic flow prediction: a comprehensive review.* **Journal of Electrical Systems and Information Technology**. DOI: [https://doi.org/10.1186/s43067-023-00081-6](https://doi.org/10.1186/s43067-023-00081-6) *(Based on accessible metadata/abstract)*
   - **Focus & Method:** Reviews statistical, traditional ML, and deep learning methods for short-term traffic prediction.
   - **Influence:** Guided our staged progression from persistence and linear baselines to tree ensembles and recurrent/graph neural models.

3. **Huang, X., Wang, J., Lan, Y., Jiang, C., & Yuan, X. (2023).** *MD-GCN: A Multi-Scale Temporal Dual Graph Convolution Network for Traffic Flow Prediction.* **Sensors**, 23(2), 841. DOI: [https://doi.org/10.3390/s23020841](https://doi.org/10.3390/s23020841) *(Based on accessible metadata/abstract)*
   - **Focus & Method:** Combines multi-scale temporal modeling with dual graph convolutions to capture spatial-temporal dependencies.
   - **Influence:** Motivated our Stage 2.8–2.9 controlled comparison between correlation-based `GCN-GRU` and `GRU-Only` to test whether graph message passing helps on a small 3–6 node intersection.

4. **Zhang, Z., Wang, X., Tan, X., & Pi, J. (2025).** *DSSA-TCN: Exploiting adaptive sparse attention and diffusion graph convolutions in temporal convolutional networks for traffic flow forecasting.* **PLOS ONE**. DOI: [https://doi.org/10.1371/journal.pone.0336787](https://doi.org/10.1371/journal.pone.0336787) *(Based on accessible metadata/abstract)*
   - **Focus & Method:** Integrates adaptive sparse attention and diffusion graph convolution within temporal convolutional networks.
   - **Influence:** Informed our awareness of advanced spatiotemporal architectures as future directions once larger multi-intersection datasets are available; not implemented here due to our `1,344`-row sample limit.

5. **Chu, Y., et al. (2025/2026).** *STICformer: Spatio-temporal intrinsic connections transformer for traffic flow prediction.* **Scientific Reports**. DOI: [https://doi.org/10.1038/s41598-025-31594-x](https://doi.org/10.1038/s41598-025-31594-x) *(Based on accessible metadata/abstract)*
   - **Focus & Method:** Transformer-based architecture modeling intrinsic spatio-temporal traffic connections.
   - **Influence:** Considered during literature review for long-horizon attention modeling; intentionally deferred in Stage 2.8–2.9 to avoid over-parameterization on `1,344` training rows.

6. **Patil, P., Mittal, V., Mondhe, D., Upadhyay, A., & Giri, N. (2025).** *Exploring the Efficacy of Graph Neural Networks in Predicting Traffic Flow in India.* **Journal of Information Systems Engineering and Management**, 10(10s). DOI: [https://doi.org/10.52783/jisem.v10i10s.1360](https://doi.org/10.52783/jisem.v10i10s.1360) *(Based on accessible metadata/abstract)*
   - **Focus & Method:** Evaluates GNNs (e.g., STGCN) on Indian vehicular traffic data (DIVA).
   - **Influence:** Highlighted the need to empirically test—rather than assume—whether GNNs outperform simpler models under Indian mixed-traffic conditions.

7. **Kamaeshwaran, M., Jayanthi, K., & Arunachalam, K. (2025).** *Multivariate N-bEATS Algorithm for Vehicular Traffic Flow Prediction Analysis For Indian Road Scenario.* **International Journal of Intelligent Transportation Systems Research**, 23. DOI: [https://doi.org/10.1007/s13177-025-00493-w](https://doi.org/10.1007/s13177-025-00493-w) *(Based on accessible metadata/abstract)*
   - **Focus & Method:** Applies a multivariate deep time-series architecture (`N-BEATS`) to Indian urban traffic observations.
   - **Influence:** Reinforced the value of multivariate temporal features across approaches without requiring complex spatial graphs.

---

## Repository Structure and Reproducibility

- **Core Pipeline:** `ingest_delhi.py`, `src/build_forecasting_dataset.py`, `src/split_forecasting_dataset.py`, `src/evaluate.py`
- **Experiments & Audits:** `src/benchmark_baselines.py` (Stage 2), `src/stage2_5_ablation.py` (Stage 2.5), `src/audit_raw_data_quality.py`, `src/stage2_6_evaluation.py` (Stage 2.6), `src/stage2_7_reliability.py` & `src/stage2_7_2_correction.py` (Stage 2.7), `src/stage2_8_spatial_models.py` (Stage 2.8), `src/stage2_9_temporal_ablation.py` (Stage 2.9), `src/stage3_0_xgboost_diagnostics.py` (Stage 3.0)
- **Consolidated Academic Summary:** `reports/academic_summary/` (`project_summary.md`, `tables/`, `figures/`)
- **Tests:** `pytest -v` (`tests/test_pipeline.py`, `tests/test_forecasting_dataset.py`, `tests/test_split_forecasting_dataset.py`, `tests/test_stage2_benchmarks.py`, `tests/test_stage2_8_spatial_models.py`)
