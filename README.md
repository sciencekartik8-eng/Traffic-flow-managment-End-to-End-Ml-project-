# Short-Term Urban Traffic Queue-Density Forecasting: Leakage-Aware Benchmark & Spatial Ablation

> **MSc Research Project** *(Repository Title: Indian Urban Traffic Flow Prediction & Dynamic Route Optimization)*
>
> **Current Implemented Scope:** Short-term, multi-horizon (`15`, `30`, `45`, and `60` minutes ahead) queue-density forecasting on a single Indian signalized intersection using a leakage-free pipeline, selection-clean 5-fold blocked CV (locked `SARIMA` headline at `0.0394` Full Test MAE), pre-registered equal-protocol benchmarking (`Protocol X/Y`), single-factor GCN ablations (`A3` negative spatial result), **per-camera predictability auditing (`Part T`: `Cam1_Queue` high-SNR signal hidden inside `Approach1_Queue`)**, and a **54-cell synthetic 1-second fault-injection study (`Part F` / `v6` non-circular 9-day detector & false-alarm budget audit)** alongside separate `Dec 08` real-fault re-evaluation and `56/56` passing `pytest` invariants. An unvalidated FastAPI/Streamlit serving and 4-node synthetic Dijkstra routing prototype (`src/traffic_service.py`, `app.py`) is separated into `Appendix B` and excluded from evaluated research claims.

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
12. [Selection-Clean Headline Results & Claims Summary](#k-selection-clean-headline-results--claims-summary)
13. [Pre-Registered v4–v6 Extensions (Camera Targets, Fault Injection & Cleanup)](#k2-pre-registered-v4--v5--v6-extensions-camera-targets-synthetic-faults--cleanup)
14. [Research Limitations & Fair-Comparison Disclosures](#l-research-limitations--fair-comparison-disclosures)
15. [Current Project Status and Future Work](#m-current-project-status-and-future-work)
16. [Research Papers Reviewed](#research-papers-reviewed)
17. [Repository Structure and Reproducibility](#repository-structure-and-reproducibility)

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
| 5 | Evaluate recurrent (`LSTM`, `GRU`) and graph (`GCN-GRU`) models under equal protocols & `A3` ablations | **Completed** (`negative spatial result`) |
| 6 | Test cross-approach spatial features (`Exp A/B/C`, `XGB_6Cam` vs `OwnCam`) & graph adjacency | **Completed** (`inconclusive / not supported`) |
| 7 | Audit all 40 raw telemetry files & forecast individual `Cam 1–6` targets (`Part T`) | **Completed** (`Cam1_Queue` beats Persistence, masked in `Approach1_Queue`) |
| 8 | Evaluate 54-cell synthetic 1s fault injection (`Part F`) & 9-day non-circular detectors (`v6`) | **Completed** (helps `dropout`/`stuck_zero`; hurts `freeze`/`noise`; `D3`/`OR` exceed `10%` FA budget) |
| 9 | Re-evaluate real `Dec 08` fallback under current `Protocol X` (`XGBoost_6Cam`, `n=1` day) | **Completed** (`0.03170 -> 0.03162`, null gain; superseded 38-feat claim not supported) |
| 10 | Validate congestion estimation and city-wide route decision support | **Unvalidated Prototype** (`Appendix B`, deferred) |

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
Paired cameras do not behave identically across approaches (`r = 0.1403` Queue / `0.0419` Stop on the `3` Clean Test days; `r = 0.2590` all-day across `Train+Val` in `results/camera_targets/descriptive_camera_diagnostics.csv`, rising to `0.5594–0.6121` in morning/midday and falling to `0.3416` in evening):
- **Approach 2 (`Cam 3` & `Cam 4`)**: Strongly correlated (`r = 0.8260` Queue, `0.8255` Stop).
- **Approach 3 (`Cam 5` & `Cam 6`)**: Moderately correlated (`r = 0.4036` Queue, `0.3085` Stop).
- **Approach 1 (`Cam 1` & `Cam 2`)**: Weakly correlated (`r = 0.1403` Clean Test / `0.2590` Train+Val), mixing high-SNR `Cam1_Queue` (`SNR = 2.375`) with noisier `Cam2_Queue` (`SNR = 0.837`)—verified directly in `Part T` (`results/camera_targets/`).

---

## D. Data Preprocessing and Forecasting Dataset Construction

Implemented in `scripts/ingest_delhi.py` and `src/build_forecasting_dataset.py` (orchestrated via `configs/config.yaml`):
1. **15-Minute Aggregation:** Raw 1-second `EpochTime` timestamps from the `40` CSVs in `data/external/DelhiTrafficDensityDataset/` are converted to `Asia/Kolkata` local time, resampled into 15-minute means, and filtered to the `07:00`–`21:45` daily window (`40 days × 60 intervals = 2,400` rows saved to `data/interim/reproduced/delhi_15min_density.parquet`).
2. **Continuous Calendar Grid (No Imputation):** Before computing lags or targets, the data is reindexed onto a gapless 15-minute calendar grid (`pd.date_range(..., freq="15min")`). Overnight intervals (`22:00`–`06:45`) and missing calendar days remain `NaN`. **No forward-fill, backward-fill, or zero-fill is used.**
3. **Exact Timestamp-Aligned Features (38 Features):**
   - **Historical Lags (`30` features):** `lag0` (`t`), `lag1` (`t-15m`), `lag2` (`t-30m`), `lag3` (`t-45m`), and `lag4` (`t-60m`) for all 6 approach series (`Approach{1,2,3}_{Queue,Stop}`). Raw camera columns (`QueueDensity1–6`, `StopDensity1–6`) are excluded.
   - **Strictly-Past Rolling Statistics (`4` features):** Rolling mean and standard deviation of `Approach1_Queue` over `4`-step (`1h`) and `8`-step (`2h`) windows computed on `.shift(1)` with `min_periods=window`, strictly excluding `t`.
   - **Cyclical Calendar Encodings (`4` features):** `time_sin`, `time_cos` (period `1440` min) and `day_sin`, `day_cos` (period `7` days).
4. **Multi-Horizon Targets (`4` targets):** `target_h1` (`t+15m`), `target_h2` (`t+30m`), `target_h3` (`t+45m`), and `target_h4` (`t+60m`) of `Approach1_Queue`.
5. **Boundary Trimming:** Dropping rows with incomplete windows (`07:00`–`08:45`) or incomplete horizons (`21:00`–`21:45`) leaves **`48` valid rows per day** (`09:00`–`20:45`), yielding **`1,920` rows × `42` columns** (`38` features + `4` targets) in `data/processed/reproduced/delhi_forecasting_dataset.parquet` with zero nulls.

![Forecasting Pipeline](reports/academic_summary/figures/03_forecasting_pipeline.png)

**Why continuous timestamp alignment was necessary:** Positional `.shift(k)` on concatenated nonconsecutive days would erroneously connect `21:45` of one day to `07:00` of the next available file (crossing overnight closures and up to 37-day observation gaps). Reindexing onto a continuous 15-minute calendar grid guarantees `lag1` is always exactly `15` minutes earlier and `target_h4` is always exactly `60` minutes ahead.

---

## E. Data Leakage Audit and Correction

During auditing of the repository's legacy prototypes and notebooks, we identified and eliminated five sources of test-period leakage, misalignment, and hard-coded reporting:
1. **0-step contemporaneous target leakage (`src/models/train_baselines.ipynb`):** The initial notebook predicted `Approach1_Queue(t)` at time `t` while retaining `QueueDensity1(t)` and `QueueDensity2(t)` in `X`. Because `Approach1_Queue(t) = 0.5 * QueueDensity1(t) + 0.5 * QueueDensity2(t)`, OLS recovered the exact algebraic identity (`0.0000` MAE/RMSE) and `Ridge` (`0.0085` MAE) masked it via $L_2$ shrinkage.
2. **Positional shifts & raw camera leakage (`src/build_features.py`, `src/evaluate_multihorizon.ipynb`, `src/export_pipeline.py`):** `delhi_features.parquet` applied positional `.shift()` across nonconsecutive days (crossing overnight and multi-day gaps) and kept raw camera channels `QueueDensity1–6(t)` and `StopDensity1–6(t)` in `X`. Furthermore, `src/export_pipeline.py` originally trained on all rows of `delhi_features.parquet` (including the test period).
3. **Full-dataset scaling and graph correlation leakage (`src/models/train_lstm.py`, `src/models/build_graph.ipynb`, `src/models/train_stgcn.ipynb`):** Legacy neural scripts fit `MinMaxScaler()` and computed spatial Pearson correlation matrices across the entire dataset **before** splitting train and test, used a 70/30 row split instead of the day-grouped chronological split, and evaluated 1-step (`15m`) scaled targets rather than all 4 horizons (`15–60m`) on the `[0, 1]` scale.
4. **Open-loop multi-day SARIMA horizon mismatch (`src/models/train_sarima.py`):** The original script ran a single 702-step open-loop `.forecast()` from the end of training on `delhi_features.parquet` (`0.1429` MAE / `27.70%` WMAPE) rather than causal rolling 15–60 minute horizon evaluation.
5. **Hard-coded and simulated metrics in visualizations (`src/visualize_results.py`, `src/evaluate_multihorizon.ipynb`, `app.py`):** Legacy plots and the Streamlit benchmark tab displayed hard-coded Stage 1–4 numbers (`stgcn_wmape`, `mae_vals`, etc.) rather than reading saved evaluation outputs.

**How We Corrected All Five:**
- Replaced all modeling inputs with the canonical continuous-grid dataset (`src/build_forecasting_dataset.py`) and 28/6/6 day-grouped chronological split (`src/split_forecasting_dataset.py`), saved to `data/processed/reproduced/`.
- Rebuilt `src/models/train_lstm.py` (`TrafficMultiHorizonLSTM`, Train-only `StandardScaler`, Val-MAE early stopping, 4 horizons) and `src/models/train_sarima.py` (fitted strictly on Train+Val, causal rolling Kalman `.extend()` over Test origins), and added timestamped prediction saving to `src/stage2_9_temporal_ablation.py`.
- Consolidated all 14 model configurations into `src/run_evaluation.py` with `src/utils/run_logger.py`, saving timestamped predictions (`results/evaluation/predictions.parquet`), derived metrics (`results/evaluation/metrics_summary.csv`, `metrics_by_horizon.csv`, `metrics_by_day.csv`), per-run logs/configs (`results/runs/<run_id>/`), and evaluation model checkpoints separated from production bundles (`artifacts/evaluation_models/` vs. `artifacts/production/`).
- Rebuilt `src/visualize_results.py`, `notebooks/02_evaluate_multihorizon.ipynb`, `src/export_pipeline.py`, and `app.py` to use project-relative paths configured in `configs/config.yaml`, strictly leakage-free Train+Val models, and saved evaluation outputs with zero hard-coded or simulated numbers.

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

![Project Workflow (v2.7)](results/figures/v2.7/workflow_diagram_v27.png)

---

## G. Forecasting Models & Unified Benchmark

All forecasting models are evaluated via `python -m src.run_evaluation` on the **exact same `288`-row chronological holdout** (`2020-12-08` to `2020-12-19`, `target_h1..target_h4` of `Approach1_Queue` at `15`, `30`, `45`, and `60` minutes ahead):

1. **Baselines (`Persistence`, `MovingAverage_4`):** `Persistence` forecasts `Approach1_Queue(t)` (`lag0`). `MovingAverage_4` averages `[t-45m..t]` (`lag0..lag3`). *(Note: `SeasonalNaive_24h` is omitted because `Dec 08` and `Dec 15` lack a prior calendar day.)*
2. **Statistical Time-Series (`SARIMA`):** `SARIMAX(2,0,1)(1,0,0,60)` implemented in `src/models/train_sarima.py`, fitted **strictly on Train+Val** (`2,040` interim observations) and evaluated via causal rolling Kalman state filtering (`.extend()`) at each Test forecast origin without refitting parameters on Test.
3. **Tabular Machine Learning (`src/benchmark_baselines.py` & `src/stage2_5_ablation.py`):** `Ridge` (`StandardScaler` + `Ridge`), `RandomForest`, and `XGBoost` (`38` features across all 3 approaches), plus spatial ablations `XGBoost_Exp_A_App1` (`18` features) and `XGBoost_Exp_B_App1_App2` (`28` features). All tune hyperparameters strictly on `Train -> Val` and refit on `Train + Val` (`1,632` rows).

### Selection-Clean Blocked CV Headline & Equal-Protocol Summary (`selection_lock.json`, `docs/a3_and_inference_patch.md`)

An internal audit (`AUDIT.md`) established that the earlier reproducible evaluation (`eval_20261214_002821_b3e854`) selected `XGBoost_Exp_B_App1_App2` (`0.0308` Full Test MAE) by ranking models directly on the `288`-row Test set and trained tabular vs. neural models on unequal row counts and features (`COMPARISON_AUDIT.md`). Under the **A1 selection-clean 5-fold expanding blocked CV protocol** over the `34` Train+Validation days (`results/cv_selection_summary.csv`), **`SARIMA` (`0.0429 ± 0.0115` CV MAE)** won overall and was locked in `selection_lock.json` (`da0b93d`) prior to holdout testing, achieving **`0.0394` Full Test MAE** (`95%` day-block CI `[0.0344, 0.0455]`, `0.0540` RMSE, `6.90%` WMAPE, `7.47%` sMAPE; `Clean_Days_3d = 0.0415`, `Anomalous_Days_3d = 0.0374`; `results/final_test_eval.csv`).

Under pre-registered **Protocol X (`34d` equal refit, `68` matched features, `N=6` random-search trials, `5` seeds)** (`results/inference_v2/protocol_xy_side_by_side.csv`), tree ensembles and matched LSTM sit close statistically: `XGBoost_6Cam` achieves `0.0314 ± 0.0007` (`0.0307` ens), `XGBoost_Exp_B_App1_App2` `0.0315 ± 0.0002` (`0.0314` ens), `RandomForest` `0.0364 ± 0.0004` (`0.0362` ens), `LSTM_6Node_matched` `0.0377 ± 0.0033` (`0.0354` ens), and `SARIMA` `0.0394`, while `Persistence` (`0.0464`) beats `TimeOfDay_Profile` (`0.0753`). Under whole-day block bootstrap inference (`Holm m=40`), `LSTM_6Node_matched` vs. `XGBoost_Exp_B_App1_App2` is **inconclusive** across all main strata (`26d`: `+0.00181`, `p=0.853`; `Folds 4–5`: `-0.00098`, `p=1.0`; `Test 6d`: `+0.00403`, `p=1.0`), refuting any blanket claim that XGBoost beats all deep learning models.

### Historical Reference Only: Earlier Test-Selected Run (`eval_20261214_002821_b3e854` — Superseded for Selection)

*(Retained below solely for audit traceability with `AUDIT.md` and `evaluation_report.md`; **do not cite as primary winner**.)*

| Model | Family | Seeds | Full Test MAE | Full Test RMSE | Full Test WMAPE (%) | Full Test sMAPE (%) | Clean Days (`144`) MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| `XGBoost_Exp_B_App1_App2` *(Test-selected)* | GBDT (Ablation) | 1 | 0.0308 | 0.0410 | 5.38 | 5.90 | 0.0299 |
| `XGBoost_Exp_A_App1` | GBDT (Ablation) | 1 | 0.0314 | 0.0423 | 5.49 | 5.98 | 0.0315 |
| `XGBoost` (All 3 Apps) | GBDT (Stage 2) | 1 | 0.0328 | 0.0427 | 5.74 | 6.30 | 0.0308 |
| `RandomForest` | Tree Ensemble | 1 | 0.0357 | 0.0464 | 6.25 | 6.96 | 0.0320 |
| `SARIMA` (Causal Rolling) | Statistical | 1 | 0.0394 | 0.0540 | 6.90 | 7.47 | 0.0415 |
| `Persistence` (`lag0`) | Baseline | 1 | 0.0464 | 0.0702 | 8.12 | 8.91 | 0.0526 |
| `GRU_Only_3Node` | Recurrent NN | 3 | 0.0533 ± 0.0042 | 0.0698 ± 0.0031 | 9.33 ± 0.73 | 10.04 ± 0.81 | 0.0469 ± 0.0011 |
| `Ridge` | Linear ML | 1 | 0.0538 | 0.0742 | 9.40 | 10.05 | 0.0483 |
| `GRU_Only_6Node` | Recurrent NN | 3 | 0.0548 ± 0.0049 | 0.0710 ± 0.0058 | 9.58 ± 0.86 | 10.15 ± 0.80 | 0.0434 ± 0.0024 |
| `LSTM_6Node` | Recurrent NN | 3 | 0.0550 ± 0.0021 | 0.0710 ± 0.0011 | 9.62 ± 0.36 | 10.14 ± 0.43 | **0.0431 ± 0.0008** |
| `LSTM_3Node` | Recurrent NN | 3 | 0.0582 ± 0.0027 | 0.0737 ± 0.0026 | 10.18 ± 0.47 | 10.91 ± 0.47 | 0.0497 ± 0.0010 |
| `GCN_GRU_6Node` | Graph RNN | 3 | 0.0597 ± 0.0021 | 0.0778 ± 0.0011 | 10.45 ± 0.36 | 11.00 ± 0.35 | 0.0552 ± 0.0029 |
| `GCN_GRU_3Node` | Graph RNN | 3 | 0.0613 ± 0.0021 | 0.0792 ± 0.0008 | 10.72 ± 0.36 | 11.50 ± 0.41 | 0.0568 ± 0.0055 |
| `MovingAverage_4` | Baseline | 1 | 0.0670 | 0.0927 | 11.71 | 12.66 | 0.0748 |

### Stage 2 Benchmark Results by Horizon (Full 6-Day Test Set, 288 Rows, All 38 Features)

| Model | Horizon | MAE | RMSE | WMAPE (%) | sMAPE (%) |
|---|---|---:|---:|---:|---:|
| **Persistence** | 15m (`target_h1`) | 0.0273 | 0.0427 | 4.78 | 5.40 |
| | 30m (`target_h2`) | 0.0386 | 0.0601 | 6.74 | 7.47 |
| | 45m (`target_h3`) | 0.0528 | 0.0799 | 9.23 | 10.06 |
| | 60m (`target_h4`) | 0.0669 | 0.0981 | 11.71 | 12.70 |
| **SARIMA (Causal Rolling)** | 15m (`target_h1`) | 0.0258 | 0.0365 | 4.50 | 4.99 |
| | 30m (`target_h2`) | 0.0339 | 0.0470 | 5.92 | 6.45 |
| | 45m (`target_h3`) | 0.0442 | 0.0605 | 7.73 | 8.32 |
| | 60m (`target_h4`) | 0.0539 | 0.0720 | 9.43 | 10.13 |
| **Ridge** | 15m (`target_h1`) | 0.0309 | 0.0436 | 5.40 | 5.84 |
| | 30m (`target_h2`) | 0.0462 | 0.0644 | 8.07 | 8.60 |
| | 45m (`target_h3`) | 0.0626 | 0.0861 | 10.94 | 11.68 |
| | 60m (`target_h4`) | 0.0754 | 0.1026 | 13.20 | 14.09 |
| **Random Forest** | 15m (`target_h1`) | 0.0287 | 0.0377 | 5.01 | 5.72 |
| | 30m (`target_h2`) | 0.0311 | 0.0411 | 5.44 | 6.08 |
| | 45m (`target_h3`) | 0.0376 | 0.0483 | 6.58 | 7.25 |
| | 60m (`target_h4`) | 0.0455 | 0.0587 | 7.96 | 8.78 |
| **XGBoost (Stage 2, 38 feats)** | 15m (`target_h1`) | **0.0239** | **0.0330** | **4.18** | **4.68** |
| | 30m (`target_h2`) | **0.0276** | **0.0365** | **4.82** | **5.26** |
| | 45m (`target_h3`) | **0.0367** | **0.0467** | **6.42** | **7.06** |
| | 60m (`target_h4`) | **0.0430** | **0.0545** | **7.54** | **8.20** |

**Key Takeaway (Updated):** **`SARIMA` (`0.0394` Full Test MAE)** is the selection-clean CV-locked headline (`results/final_test_eval.csv`), while `XGBoost_Exp_B_App1_App2` (`0.0308` under historical single-Val tuning; `0.0332` under descriptive CV tuning) is retained strictly as an engineering bundle choice. Under equal Protocol X (`docs/a3_and_inference_patch.md`), `XGBoost` beats matched `GRU`/`GCN_GRU` on `26d`/`Test_6d` (though inconclusive on `Folds 4–5`), whereas `XGBoost` vs. `LSTM_6Node_matched` is **inconclusive** across all strata.

![Model Comparison (Selection-Clean & Protocol X)](results/figures/v2.7/model_comparison_mae.png)
![Horizon Error Comparison (Protocol X)](results/figures/v2.7/multi_horizon_degradation.png)

---

## H. Deep Learning Experiments

Implemented in `src/models/train_lstm.py`, `src/stage2_8_spatial_models.py`, and `src/stage2_9_temporal_ablation.py` (all trained on `Train` [`1,344` rows] with `L1Loss`, `AdamW`, Train-only `StandardScaler`, and `Val`-MAE early stopping across 3 fixed random seeds `[42, 100, 2024]`):

1. **LSTM (`TrafficMultiHorizonLSTM`):** Processes `T = 5` historical 15-minute steps (`[t-60m..t]`) across `3` approach nodes or `6` camera nodes via a shared per-node projection (`2 → 16`) concatenated into an `LSTM(hidden=32)` plus 4 calendar features at origin `t`, predicting all 4 horizons jointly.
2. **GRU-Only (`TemporalOnlyGRU`):** Identical preprocessing, capacity, and training protocol with `GRU(hidden=32)`.
3. **GCN-GRU (`SpatialGCNGRU`):** Adds a 1-layer Graph Convolutional Network ($\text{ReLU}(\hat{A} X_t W_g + b_g)$) before the GRU, using a symmetric normalized Pearson correlation adjacency matrix $\hat{A}$ estimated **strictly on Train data** (self-loops `1.0`, negative edges clipped to `0.0`).

### Historical Native 28-Day Neural Comparison vs. Superseded Test-Selected References (`eval_20261214_002821_b3e854`)

*(Note: Under equal `Protocol X` in `results/inference_v2/protocol_xy_side_by_side.csv`, matching `68` features & `34` days improves `LSTM_6Node_matched` to **`0.0377 ± 0.0033`** [`0.0354` ens] vs. `SARIMA` `0.0394` and `XGBoost_Exp_B` `0.0315`—rendering `XGBoost` vs. `LSTM_6Node_matched` inconclusive across all strata.)*

| Model | Full Test (`288`) MAE | Clean Days (`144`) MAE | Full Test WMAPE (%) | Clean Days WMAPE (%) |
|---|---:|---:|---:|---:|
| `SARIMA` (Causal Rolling — Locked CV Winner) | 0.0394 | 0.0415 | 6.90 | 6.94 |
| `XGBoost (Exp_B_App1_App2)` *(Historical Test-Selected 34d ref)* | 0.0308 | 0.0299 | 5.38 | 5.01 |
| `Persistence` | 0.0464 | 0.0526 | 8.12 | 8.81 |
| `GRU_Only_3Node` (3 seeds) | 0.0533 ± 0.0042 | 0.0469 ± 0.0011 | 9.33 ± 0.73 | 7.85 ± 0.18 |
| `GRU_Only_6Node` (3 seeds) | 0.0548 ± 0.0049 | 0.0434 ± 0.0024 | 9.58 ± 0.86 | 7.26 ± 0.40 |
| `LSTM_6Node` (3 seeds) | 0.0550 ± 0.0021 | **0.0431 ± 0.0008** | 9.62 ± 0.36 | **7.22 ± 0.13** |
| `LSTM_3Node` (3 seeds) | 0.0582 ± 0.0027 | 0.0497 ± 0.0010 | 10.18 ± 0.47 | 8.32 ± 0.17 |
| `GCN_GRU_6Node` (3 seeds) | 0.0597 ± 0.0021 | 0.0552 ± 0.0029 | 10.45 ± 0.36 | 9.24 ± 0.48 |
| `GCN_GRU_3Node` (3 seeds) | 0.0613 ± 0.0021 | 0.0568 ± 0.0055 | 10.72 ± 0.36 | 9.50 ± 0.92 |

*(Note: Single-seed `seed=42` `GCN_GRU` metrics preserved in `reports/stage2_8_spatial_models/` are `0.0579` Full Test MAE for 6-Node and `0.0618` for 3-Node; the 3-seed mean above puts `LSTM`, `GRU-Only`, and `GCN-GRU` on an identical multi-seed footing.)*

**Key Finding (`A3` & `A2/A4` Updated Synthesis):** Under the superseded native `28d` setup, `6`-node RNNs led `3`-node RNNs on `Clean_Days_3d` (`3`-node models were excluded from equal protocols, leaving `6-node > 3-node` **untested** under feature/data parity), and `GCN_GRU` trailed `GRU_Only`. However, **equal-protocol and `A3` ablation tests (`results/a3/a3_variant_summary.csv`, `docs/a3_and_inference_patch.md`) refute spatial over-smoothing as the error mechanism**: matching the `68` camera features reduces the pooled `26d` `GRU - GCN_GRU` gap from `-0.00610` (`p=0.008`) to `-0.00032` (`p=1.0`, inconclusive), `Depth 1->3` collapses node variance (`0.1807 -> 0.0017`, cosine `0.9098 -> 0.9933`) without degrading Test MAE (`0.0447 -> 0.0420`), and zero GCN variant outperforms `A3_GRU_Only_ref` on `26d` or `Folds 4–5` (`A3_Adj_Learned` stays near identity, diagonal `0.996–0.998`). Spatial graph structure gives **no demonstrated benefit** over lag-matched temporal models.

![Neural Architecture Comparison (Protocol X & Y)](results/figures/v2.7/neural_architecture_comparison.png)
![A3 GCN Ablation & Over-Smoothing Diagnostics](results/figures/v2.7/a3_gcn_ablation_oversmoothing.png)

---

## I. Spatial Feature Ablation

Implemented in `src/stage2_5_ablation.py` and `src/stage2_6_evaluation.py` using `XGBoost`:
- **Experiment A (`18` features):** Approach 1 (`Queue` & `Stop` lags `0–4`), Approach 1 rolling stats (`4`, `8`), calendar features.
- **Experiment B (`28` features):** Experiment A + Approach 2 (`Queue` & `Stop` lags `0–4`).
- **Experiment C (`38` features):** Experiment B + Approach 3 (`Queue` & `Stop` lags `0–4`).

| Experiment | Features | Full Test (`288`) MAE | Clean Days (`144`) MAE | Anomalous Days (`144`) MAE | Full Test WMAPE (%) |
|---|---:|---:|---:|---:|---:|
| Exp A (Approach 1 only, `Train->Val->Refit`) | 18 | 0.0314 | 0.0315 | 0.0313 | 5.49 |
| Exp B (App 1 + App 2, historical Test-selected ref) | 28 | 0.0308 | 0.0299 | 0.0316 | 5.38 |
| Exp C (All 3 Approaches — favored on Validation `0.04495`) | 38 | 0.0327 | 0.0310 | 0.0344 | 5.72 |

**Interpretation (Updated):** Although `Exp B` (`0.0308` Full Test / `0.0299` Clean) scored lower than `Exp A` (`0.0314` / `0.0315`) under historical Test selection (largely because `Exp B` omits `Approach 3`, whose Camera 6 froze on `Dec 8`), Validation actually favored `Exp C` (`0.04495` vs `0.04556`; `AUDIT.md`). Under pre-registered whole-day block bootstrap inference (`Holm m=40`), **`Exp B` vs. `Exp A`** (`26d`: `-0.00149`, `p=0.210`; `Test 6d`: `-0.00053`, `p=1.0`) and **`Exp B` vs. `XGBoost_6Cam`** (`26d`/`Folds 4–5`/`Test 6d`: `p=1.0`) are **inconclusive**, yielding **no statistical support** that Approach 2 or camera-level tabular features improve accuracy.

![Spatial Feature Ablation (Inconclusive Under Day-Block Inference)](results/figures/v2.7/spatial_ablation.png)

---

## J. Sensor Reliability and Data-Quality Investigation

A full 40-day raw-data audit (`src/audit_raw_data_quality.py`) scanned all `40 × 12 = 480` raw 1-second camera channels:
- **37 of 40 days** (all `28` Train days, all `6` Validation days, and `3` Test days: `Dec 15, 17, 18`) were completely clean (`max` consecutive constant run `<= 2` seconds).
- **3 Test days** exhibited prolonged raw sensor freezes (values repeating identically for hours):
  1. **`2020-12-08` (`Dec8.csv`)**: Camera 6 (`QueueDensity6`, `StopDensity6`) was constant for the **entire day** (`900.0` min, `100%`).
  2. **`2020-12-16` (`Dec16.csv`)**: **All 12 channels** froze simultaneously at **`09:09:20`** (`770.67` min, `85.63%` of the day).
  3. **`2020-12-19` (`Dec19.csv`)**: Approach 2 cameras (`QueueDensity3/4`, `StopDensity3/4`) froze at **`10:19:29`** (`700.52` min, `77.84%` of the day).

![Clean vs Anomalous](results/figures/v2.7/clean_vs_anomalous.png)
![Sensor Freeze Detection](reports/academic_summary/figures/10_sensor_freeze_detection.png)

### Backward-Looking Freeze Detector & Paired-Camera Fallback (Historical Stage 2.7/2.7.2 vs. Current Protocol X Re-Evaluation)
Implemented originally in `src/stage2_7_reliability.py` and `src/stage2_7_2_correction.py`, and re-evaluated under current `Protocol X` (`results/fault_injection/dec08_real_fault_reevaluation.csv`):
- **Historical 300s detector (`by construction`):** Counted consecutive identical 1s readings strictly backward ($\le t$) with a `300s` threshold, yielding `0` false positives across the 37 clean days (`<= 2s` by construction) and `299s` freeze trigger (`FREEZE_THRESHOLD_SEC - 1` by construction).
- **Current `Protocol X` Dec 08 Re-Evaluation (`n = 1` real fault day, kept strictly separate from synthetic faults):** Under frozen `Train_28d`-calibrated `OR_Combo` detection (`53,882s` flagged on `QueueDensity6`), paired-camera fallback shifts `XGBoost_6Cam` (`68` feats) negligibly from **`0.03170` to `0.03162`** (`diff = -0.000086`, non-independent origin-level CI `[-0.00116, +0.00080]` spanning zero) and leaves `XGBoost_Exp_B_App1_App2` identical at `0.03629` (Approach 3 excluded).
- **Superseded Historical Stage 2.7.2 Reference (`38`-feat Stage 2 XGBoost):** Previously shifted `Dec 08` MAE from `0.03913` to `0.03793` (`7.25% -> 7.02%` WMAPE, no CI; `Clean_Days_Exact = 0.03079` for 38-feat `XGBoost` vs `0.0299` for `Exp_B` in `results/evaluation/metrics_summary.csv`). That earlier improvement is **not supported** by the current `Protocol X` model.

![Camera Fallback Dec 08](reports/academic_summary/figures/11_camera_fallback_dec08.png)

---

## K. Selection-Clean Headline Results & Claims Summary

The **selection-clean CV-locked headline** (`selection_lock.json`, `results/final_test_eval.csv`) is **`SARIMA`** (`0.0429 ± 0.0115` 5-fold CV MAE; **`0.0394` Full Test MAE**, `95%` day-block CI `[0.0344, 0.0455]`, `0.0540` RMSE, `6.90%` WMAPE, `7.47%` sMAPE; `Clean_Days_3d = 0.0415`, `Anomalous_Days_3d = 0.0374`). For reference, descriptive `34d` Protocol X Test scores (`results/inference_v2/protocol_xy_side_by_side.csv`) place `XGBoost_6Cam` (`0.0314 ± 0.0007`), `XGBoost_Exp_B_App1_App2` (`0.0315 ± 0.0002`, CV-tuned `0.0332` single-run; retained strictly as the Appendix B engineering bundle), `RandomForest` (`0.0364 ± 0.0004`), `LSTM_6Node_matched` (`0.0377 ± 0.0033`), and `SARIMA` (`0.0394`) close relative to `6`-day/cross-fold variability. Under `docs/a3_and_inference_patch.md`:
- **`XGBoost` vs. `GRU/GCN_GRU` (matched):** `XGBoost` wins on `26d`/`Test_6d` (`Holm p <= 0.046`), inconclusive on `Folds 4–5` (`p=1.0`).
- **`XGBoost` vs. `LSTM_6Node_matched`:** Inconclusive across all main strata (`p >= 0.853`).
- **`Approach 2` / camera features & `Spatial structure (GCN)`:** Inconclusive / not supported; `"trees gain more from more data"` retired (`P7` sliding curve).

![Actual vs Predicted Trajectories (Protocol X)](results/figures/v2.7/actual_vs_predicted_trajectories.png)
![Stratified Inference Forest Plot](results/figures/v2.7/a2_a4_stratified_inference_forest.png)
![P6 & P7 Sensitivity and Learning Curve](results/figures/v2.7/p6_p7_tuning_and_sliding_curve.png)

---

## K2. Pre-Registered `v4 / v5 / v6` Extensions: Camera Targets, Synthetic Faults & Cleanup

Full technical report in [`docs/camera_targets_and_fault_injection.md`](docs/camera_targets_and_fault_injection.md) under `analysis_plan_v4.json` (`de2ac2e`), `analysis_plan_v5.json` (`04c7327`), and `analysis_plan_v6.json` (`8aab046`).

1. **Part T (`RQ1`, Camera-Level Targets — `results/camera_targets/`):**
   - All `7` targets (`Cam1..Cam6_Queue`, `Approach1_Queue`) decisively beat `TimeOfDay_Profile` (`Holm p <= 0.0020`).
   - Against `Persistence` on `OOF_plus_Test_26d` (`Holm m=8`), **only `Cam1_Queue`** (`SNR = 2.375`) beats Persistence consistently across `XGBoost_OwnCam` (`0.0491`, **`+20.1%` skill**, CI `[+14.1%, +25.4%]`, `p=0.0016`), `XGBoost_6Cam` (`+17.4%`), and `SARIMA` (`+13.8%`), whereas `Approach1_Queue` (`+8.8%` `XGB_OwnCam`, `p=0.294`) and `Cam2_Queue` (`SNR = 0.837`, `p=0.665`) are `inconclusive` (`rq1b_approach_vs_components.csv` diff `-0.1134`, CI `[-0.1825, -0.0528]`). All models are `inconclusive` vs. Persistence on `Test_6d` (`n=6`).
   - Cross-camera ablation (`XGBoost_6Cam` vs `XGBoost_OwnCam`, `Holm m=7`) is `inconclusive` on `6/7` targets over `26d` (`Cam2` `significant but small` `-0.00393`, `p=0.0056`; `Cam3` flips sign to `significantly worse` `+0.01145` on `Test_6d`).
2. **Part F (`54`-Cell Fractional Fault Injection) & `v6` 9-Day Non-Circular Detector Audit (`results/fault_injection/`):**
   - **Non-Circular `Never_Calibrated_9d` Headline (`Val_6d + Clean_Test_3d` under frozen `Train_28d` thresholds):** `OR_Combo` detects `100%` of `dropout` (`0s`), `freeze` (`115s` via `D3`; `D1` `298s` *by construction*), `stuck_zero` (`29s` via `D2` *by construction*), and `noise` (`1s`), `84.3%` of `spike`, and `39.8%` of `drift`. However, **`D3_rolling_var` (`12.04%`, CI `[7.41%, 17.59%]`) and `OR_Combo` (`15.74%`, `[8.33%, 24.07%]`) exceed the `<= 10%` false-alarm budget** (`19.44%` on `Clean_Test_3d`, spread across all 3 days in quiet `07:04–07:31` / `21:39–21:48` channels). Downstream false-alarm MAE cost on healthy days is negligible (`<= +4.53e-5`). (`OOF_20d` is reported as *per-fold out-of-sample, pooled (secondary)* since `14/20` OOF days sit in `TRAIN_28`.)
   - **Causal Fallback Inference (`OOF_20d`, `Holm m=6`):** Helps significantly on `dropout` (`last_known_good` `-0.01607`, `63.5%` recovery) and `stuck_zero` (`paired_fallback` `-0.01520`, `50.1%` recovery), **hurts significantly on `freeze`** under `paired_fallback` (`+0.00657`, `-71.2%` recovery due to weak `Cam 1–2` `r = 0.1403 / 0.2590`) and on `15m`-smoothed `noise` (`+0.01195..+0.02484`; recovery *undefined*, degradation `~1.3e-4`), and is `practically equivalent` on `drift`/`spike` (recovery *undefined*, degradation `~4.2e-6`).
3. **Part C Cleanup (`C1` `N=24` Replay, `C3` Banner & `C4` Exploratory Conformal — `results/inference_v4/`):**
   - **Post-hoc `P6 N=24` Replay (`C1`):** Raw `N=24` predictions were never saved in `results/inference_v2/`; fixed-epoch replay yields `Test_6d` ensemble MAEs of `GRU 0.04188` (logged `0.03860`, `+0.00328`), `LSTM 0.03539` (logged `0.03688`), and `XGB_Exp_B 0.03117` (logged `0.03135`). `"GRU closes much of the gap"` is **not reproduced**; `GRU_6Node_matched_N24` is `significantly worse` than `XGBoost_Exp_B_N24` (`26d`: `+0.00780`, `p=0.0004`), while `LSTM_6Node_matched_N24` remains `inconclusive` (`p >= 0.264`).
   - **Audit Banner (`C3`):** Prepended disclosure banner at the top of `results/reports/evaluation_report.md`.
   - **Exploratory Split-Conformal (`C4`, `alpha=0.10`, `960` OOF residuals):** Clean Test coverage `93.1%–99.0%`; under injected 3h `single_cam` `dropout`/`stuck_zero`, `XGBoost_6Cam` coverage drops to `70.8%–86.8%` (`none`) and recovers to `80.6%–95.8%` (`paired_fallback`).

![Per-Camera Skill Plot](results/figures/v2.7/per_camera_skill_plot.png)
![Fault-Injection Robustness Curve](results/figures/v2.7/fault_injection_robustness_curve.png)
![v4-v6 Pairwise Differences Forest Plot](results/figures/v2.7/v4_pairwise_forest_plot.png)

**Metric Definitions (on the approximate `0`–`1` density scale):**
- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted density.
- **RMSE (Root Mean Squared Error):** Square root of average squared errors; penalizes larger errors more heavily.
- **WMAPE (Weighted Mean Absolute Percentage Error):** Total absolute error divided by total actual density ($\times 100\%$); stable when individual values are near zero.
- **sMAPE (Symmetric Mean Absolute Percentage Error):** Percentage error normalized by the average of actual and predicted magnitudes.

---

## L. Research Limitations & Fair-Comparison Disclosures

### Cases Where Models Cannot Be Compared Strictly on Equal Footing (`results/evaluation/fairness_disclosures.csv`)
1. **Training Sample Count (`Train+Val` Refit vs. `Train`-Only Early Stopping):** Tabular ML models (`Ridge`, `RandomForest`, `XGBoost`, `Exp A/B`) tune on `Train -> Val` and refit on `Train + Val` (`1,632` rows, `2020-09-12`–`2020-11-28`). Deep neural models (`LSTM`, `GRU_Only`, `GCN_GRU`) use `Val` (`288` rows) for early stopping and therefore train only on `Train` (`1,344` rows — 17.6% fewer rows, excluding the week immediately preceding Test).
2. **Asymmetric Feature / Input Scopes:** `XGBoost_Exp_B_App1_App2` (`28` features) explicitly excludes `Approach 3`, avoiding `Dec 08`'s frozen Camera 6, whereas Stage 2 ML models (`38` features) and all neural models retain `Approach 3` / `Cam 6`. Stage 2 tabular models also include 2-hour rolling stats (`roll_mean_8`, `roll_std_8`) that are absent from the `T=5` (1-hour) neural input tensors, while 6-node neural models receive raw camera channels (`QueueDensity1–6`) rather than approach averages.
3. **Univariate & Gap-Concatenation Constraints in `SARIMA`:** `SARIMA` uses only `Approach1_Queue` (no `StopDensity`, `Approach 2/3`, or calendar features), concatenates nonconsecutive 60-interval operating days (`s=60`) across 9-hour overnight closures and up to 37-day gaps (including the 9-day gap before `Dec 08`), and relies on causal rolling `.extend()` state updates across Test origins.
4. **Omission of `SeasonalNaive (24h)`:** `SeasonalNaiveForecaster` (`t - 96` steps) from `src/models/baseline.py` cannot produce predictions for `Dec 08` or `Dec 15` (`96 / 288` test rows) because the preceding calendar days (`Dec 07` and `Dec 14`) are absent from the 40-day dataset.
5. **Test-Set Sensor Freezes (`Dec 08`, `Dec 16`, `Dec 19`):** On `2020-12-16`, all 12 channels lock at `09:09:20`, giving `Persistence` an artificial `0.0017` MAE on that day and lowering its `Full_Test_6d` error below `Clean_Days_3d`. Clean-day rankings (`144` rows) must therefore be inspected alongside full-test metrics.

### General Study Limitations
6. **Single intersection & small sample size:** Only `40` nonconsecutive days (`1,920` valid 15-min rows) from one 3-approach intersection in New Delhi; a `6`-day test set limits statistical power.
7. **Density-only telemetry & correlation graph edges:** Measures normalized `QueueDensity` and `StopDensity` (not direct counts/speeds), and Pearson correlation edges do not represent verified physical turning movements.
8. **Exceeded detector clean false-alarm budget & fractional grid:** Global `Train_28d`-calibrated `D3_rolling_var` (`12.04%`) and `OR_Combo` (`15.74%`) exceed the `10%` clean false-alarm budget on `Never_Calibrated_9d`; Part F covers a `54`-cell fractional grid (not `216` cells) and `15`-minute averaging masks 1s zero-mean noise. Real freezes (`3` events, `Dec 08` fallback null under current `XGBoost_6Cam`) are never pooled with synthetic results.
9. **Unvalidated route optimization & `N=24` replay caveat:** The downstream 4-node Dijkstra prototype (`Appendix B`) has never been validated against GPS travel-time data, and raw `N=24` predictions were absent (`"GRU closes gap"` not reproduced on replay).

---

## M. Current Project Status and Future Work

### Completed
- Dataset exploration, 15-minute continuous calendar-grid alignment (`1,920 × 42`), and complete-day chronological splitting (`28 / 6 / 6` days).
- Selection-clean 5-fold blocked CV (`src/model_selection.py`, `selection_lock.json` `da0b93d`) locking `SARIMA` (`0.0394` Full Test MAE), equal protocols `X`/`Y`, and `A3` negative spatial graph ablations.
- **Part T (`src/part_t_camera_targets.py`, `results/camera_targets/`):** Individual forecasting & persistence skill audits across all `6` cameras + `Approach1_Queue`.
- **Part F & `v6` (`src/part_f_fault_injection.py`, `src/run_v6_detector_9d.py`, `results/fault_injection/`):** 54-cell fractional 1s synthetic fault injection, non-circular `9`-day detector audit, fallback `Holm` inference, and separate `Dec 08` `Protocol X` re-evaluation.
- **Part C (`src/part_c_cleanup.py`, `results/inference_v4/`, `results/figures/v2.7/`):** `P6 N=24` replay verdicts, `evaluation_report.md` banner, exploratory split-conformal intervals, `v2.7` dissertation (`Traffic_Flow_Project_Dissertation_Draft_v2.7.docx`), `v2.7` 11-slide deck (`Traffic_Flow_MSc_Presentation_v2.7.pptx`), `CHANGELOG_v2.7.md`, and **`56/56` passing pytest verification**.

### Future Work / Deferred (Not Demonstrated)
- Time-of-day / per-channel variance detector recalibration to bring `D3` & `OR_Combo` under the `10%` false-alarm budget on clean Test tails.
- Adaptive fault-aware conformal intervals beyond exploratory static OOF residuals.
- Multi-intersection and multi-season external telemetry.
- Real Delhi GPS travel-time validation (decoupled `Appendix B` routing prototype remains unvalidated).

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

All commands execute from the project root using relative paths configured in `configs/config.yaml`:

```text
├── configs/
│   └── config.yaml                     # Master configuration: data paths, splits, logging, model params
├── scripts/                            # Standalone ingestion & inspection CLI scripts
│   ├── ingest_delhi.py
│   ├── data_inspection.py
│   └── one_day_aggregation.py
├── src/                                # Core package (dataset, features, training, evaluation, inference)
│   ├── run_evaluation.py               # Orchestrates full reproducible evaluation & visualization
│   ├── export_pipeline.py              # Trains & exports Train+Val production bundle separately
│   ├── visualize_results.py            # Generates comparison plots strictly from saved results
│   ├── evaluate.py                     # Canonical metrics & fairness-disclosure helpers
│   ├── traffic_service.py              # Shared inference & simulated Dijkstra routing service
│   ├── api/                            # FastAPI REST backend (/health, /status, /timestamps, /forecast, /route)
│   └── utils/
│       ├── run_logger.py               # Configurable RunLogger (.log, _events.jsonl, run_config, run_summary)
│       └── service_logger.py           # Configurable non-sensitive HTTP request & failure logger
│   └── models/                         # LSTM, SARIMA, baseline definitions & Stage 2/2.5/2.8/2.9 runners
├── notebooks/                          # Analysis & interactive notebooks (+ legacy/ originals)
├── tests/                              # Leakage, dataset, split, benchmark & evaluation tests
├── docs/                               # Technical reports (incl. camera_targets_and_fault_injection.md, a3_and_inference_patch.md)
├── data/
│   ├── external/DelhiTrafficDensityDataset/  # 40 raw 1s CSVs (read-only)
│   ├── interim/                        # Pre-existing parquet + reproduced/delhi_15min_density.parquet
│   └── processed/                      # Pre-existing splits + reproduced/ (canonical 1920x42 & splits)
├── artifacts/
│   ├── production/                     # Production bundle & production_manifest.json (Train+Val only)
│   └── evaluation_models/<run_id>/     # Per-run saved Stage 2/SARIMA/NN models & training logs
├── results/
│   ├── camera_targets/                 # Part T per-camera skills, RQ1b/RQ1c & descriptive stats
│   ├── fault_injection/                # Part F 54-cell faults, v6 9d non-circular audit, Dec 08 re-eval
│   ├── inference_v4/                   # Part C1 N=24 replay & C4 exploratory conformal intervals
│   ├── figures/v2.7/                   # Regenerated & v4/v5/v6 publication charts
│   ├── runs/<run_id>/                  # Self-contained shareable run bundle (config, logs, metrics, figs)
│   ├── evaluation/                     # Historical synced predictions.parquet & metrics CSV tables
│   └── reports/                        # evaluation_report.md (with C3 audit disclosure banner)
├── logs/                               # Central pipeline.log & per-run <run_id>.log / _events.jsonl
├── checkpoints/                        # Preserved pre-restructuring checkpoints (untouched)
├── reports/                            # Preserved earlier audit/Stage 2.7/3.0 outputs & figures (untouched)
└── app.py                              # Interactive Streamlit forecasting & route-support UI
```

### Run Instructions

```bash
# 1. Run the full reproducible pipeline (raw ingestion -> dataset -> 28/6/6 split -> 14 models -> figures -> report)
python -m src.run_evaluation --config configs/config.yaml

# 2. Regenerate all comparison figures strictly from saved evaluation outputs
python -m src.visualize_results --eval-dir results/evaluation --figures-dir results/figures

# 3. Export the leakage-free Train+Val Stage 2.5 Exp B production bundle to artifacts/production/
python -m src.export_pipeline --config configs/config.yaml

# 4. Run all verification, API, service, and leakage tests
pytest tests/ -v
```

### Launching the FastAPI Backend & Streamlit Dashboard

Both components share `src/traffic_service.py` (`TrafficIntelligenceService`), load the pre-trained bundle strictly from `artifacts/production/traffic_service_bundle.joblib`, and **never** train models on startup.

#### Configuration Requirements (`configs/config.yaml`)
- Ensure dependencies are installed from `requirements.txt` (includes `fastapi`, `uvicorn`, `pydantic`, `httpx`, `streamlit`, `plotly`, `networkx`).
- Run `python -m src.export_pipeline --config configs/config.yaml` beforehand if `artifacts/production/traffic_service_bundle.joblib` is not yet present.
- Run `python -m src.run_evaluation --config configs/config.yaml` beforehand if `data/processed/reproduced/delhi_forecasting_test.parquet` and `results/evaluation/metrics_summary.csv` are not yet present.
- `configs/config.yaml` controls `artifacts.production_dir`, `service.network` topology/speed-density parameters, `api` host/port/CORS/log filenames, `dashboard` defaults, and `logging` (`logs/api_service.log`, `logs/api_requests.jsonl`).

#### Run Commands

```bash
# Start FastAPI backend (Swagger UI available at http://127.0.0.1:8000/docs)
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000

# Start Streamlit dashboard (in a separate terminal, opens at http://127.0.0.1:8501)
python -m streamlit run app.py --server.port 8501
```

#### FastAPI Endpoint Reference & Examples

| Endpoint | Method | Purpose | Status Codes |
|---|---|---|---|
| `/health` | `GET` | Readiness & artifact/dataset availability (`auto_training_on_startup: false`) | `200` |
| `/status` | `GET` | Production bundle provenance, dataset date range, and simulated network metadata | `200`, `503` |
| `/timestamps` | `GET` | List available holdout IST timestamps (optional `?date=YYYY-MM-DD`) | `200`, `404`, `422`, `503` |
| `/forecast` | `POST` | 15/30/45/60m forecasts + illustrative normalized-density bands via `observation_timestamp` or 28 `features` | `200`, `404`, `422`, `503` |
| `/route` | `POST` | Forecast-coupled Dijkstra route choice across nodes `A`, `B`, `C`, `D` | `200`, `404`, `422`, `503` |

Example requests:

```bash
# Health and model status
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/status

# Forecast using a canonical holdout timestamp (IST)
curl -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"observation_timestamp": "2020-12-18 17:00:00", "history_steps": 8}'

# Route recommendation coupled to the +15 min (or 30/45/60 min) forecast horizon
curl -X POST http://127.0.0.1:8000/route \
  -H "Content-Type: application/json" \
  -d '{"origin": "A", "destination": "D", "horizon_minutes": 15, "observation_timestamp": "2020-12-18 17:00:00"}'
```

#### Dashboard & API Known Limitations
- **Holdout Lookup vs. Live Feed:** Timestamp-based `/forecast` and Streamlit selection query the canonical 288-row holdout parquet (`2020-12-08` to `2020-12-19`). External observations must supply all `28` `Exp_B_App1_App2` features via `POST /forecast` (`features`).
- **Simulated Routing Only:** The 4-node directed graph (`A -> C -> D` vs. `A -> B -> D`) and speed-density formula (`max(10, base_speed * (1 - 0.75 * density))`) are unvalidated illustrative abstractions; edge travel times do not reflect real Delhi GPS travel times.
- **Sensor Freeze Effects in Holdout:** On `2020-12-16` (all sensors frozen from `09:09:20`) and `2020-12-19` (Approach 2 frozen from `10:19:29`), live inference inputs reflect frozen telemetry; both `/forecast` (`date_quality`) and the dashboard flag these dates explicitly.

- **Configurable Run & Service Logging (`src/utils/run_logger.py`, `src/utils/service_logger.py`):** Configured under `logging:` in `configs/config.yaml`. Offline runs save `run_config.yaml`, `run_summary.json`, `.log`, and `_events.jsonl` in `logs/` and `results/runs/<run_id>/`. Runtime HTTP requests and failures log non-sensitive metadata (`request_id`, method, path, status, duration, error code) to `logs/api_service.log` and `logs/api_requests.jsonl`.
- **Preserved Legacy Modules & Outputs:** Raw quality audit (`src/audit_raw_data_quality.py`), Stage 2.7 reliability fallback (`src/stage2_7_reliability.py`, `src/stage2_7_2_correction.py`), Stage 3.0 XGBoost diagnostics (`src/stage3_0_xgboost_diagnostics.py`), prior `.joblib`/`.pt` dumps (`checkpoints/`), and earlier schematic figures (`reports/academic_summary/figures/`) are preserved untouched and cataloged in `docs/previous_artifacts_inventory.md`.
- **Tests:** `pytest tests/ -v` (`56/56` passing across `test_pipeline.py`, `test_forecasting_dataset.py`, `test_split_forecasting_dataset.py`, `test_stage2_benchmarks.py`, `test_stage2_8_spatial_models.py`, `test_unified_evaluation.py`, `test_api_and_service.py`, `test_model_selection.py`, `test_equal_protocol.py`, `test_a3_and_inference_v2.py`, and `test_v4_study.py`).
