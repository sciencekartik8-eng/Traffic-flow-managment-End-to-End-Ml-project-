# Inventory of Pre-Existing Project Artifacts, Checkpoints, Predictions, Metrics, and Reports

This inventory was recorded **before** restructuring the project layout. None of these pre-existing files were overwritten or deleted.

---

## 1. Model Checkpoints & Serialized Model Dumps

| Full Path | Size (Bytes) | Contents | Reproducibility Status from Current Code & Data |
|---|---:|---|---|
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\checkpoints\traffic_service_bundle.joblib` | 1,031,367 | Serialized 4-horizon `XGBoost` (`Exp_B_App1_App2`, 28 features) bundle for `TrafficIntelligenceService`, rebuilt from `src/export_pipeline.py` on `Train+Val` (`1,632` rows). *(Originally overwrote a legacy full-dataset `delhi_features.parquet` bundle during the prior audit.)* | **Reproducible** via `src/export_pipeline.py` (new workflow writes fresh production artifacts to `artifacts/production/`). |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\reports\stage2_baselines\models\ridge_target_h{1..4}.joblib` | 3,297 each | 4 `Pipeline([StandardScaler, Ridge])` models (38 features, `h1..h4`) tuned on Train->Val and refit on Train+Val (`1,632` rows). | **Reproducible** via `src/benchmark_baselines.py` (`random_state=42`, deterministic Ridge). |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\reports\stage2_baselines\models\randomforest_target_h{1..4}.joblib` | 29,777,185 each | 4 `RandomForestRegressor` models (`n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `random_state=42`). | **Reproducible** via `src/benchmark_baselines.py` (`random_state=42`). |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\reports\stage2_baselines\models\xgboost_target_h{1..4}.joblib` | 258,633–503,862 | 4 `XGBRegressor` models (`h1..h3` depth=4, `h4` depth=5, `random_state=42`). | **Reproducible** via `src/benchmark_baselines.py` (`random_state=42`). |

---

## 2. Intermediate & Processed Data Files

| Full Path | Size (Bytes) | Contents | Reproducibility Status |
|---|---:|---|---|
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\data\interim\delhi_15min_density.parquet` | 433,312 | 2,400 rows (`40` days × `60` bins, `07:00–21:45`) × `18` cols (`12` raw camera channels + `6` approach means). | **Reproducible** from the 40 raw CSVs in `data/external/DelhiTrafficDensityDataset/` via `scripts/ingest_delhi.py`. |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\data\processed\delhi_forecasting_dataset.parquet` | 713,345 | Canonical `1,920 × 42` dataset (`38` historical features + `4` targets `target_h1..h4`, continuous grid). | **Reproducible** via `src/build_forecasting_dataset.py`. |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\data\processed\delhi_forecasting_train.parquet` | 521,540 | Canonical Train split (`28` days, `2020-09-12..2020-11-22`, `1,344` rows). | **Reproducible** via `src/split_forecasting_dataset.py`. |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\data\processed\delhi_forecasting_val.parquet` | 132,287 | Canonical Val split (`6` days, `2020-11-23..2020-11-28`, `288` rows). | **Reproducible** via `src/split_forecasting_dataset.py`. |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\data\processed\delhi_forecasting_test.parquet` | 112,663 | Canonical Test split (`6` days, `2020-12-08..2020-12-19`, `288` rows). | **Reproducible** via `src/split_forecasting_dataset.py`. |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\data\processed\delhi_features.parquet` | 515,664 | Legacy prototype dataset (`2,340 × 26`, positional shifts crossing day gaps, raw cameras retained). | **Reproducible (Legacy/Leaky)** via `src/build_features.py`; superseded by canonical dataset. |
| `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\data\processed\intersection_graph.npz` | 163,494 | Legacy 3-node tensor/adjacency archive (`adj (3,3)`, `X_train (1677,4,3,2)`, `X_test (719,4,3,2)`). | **Reproducible (Legacy/Leaky)** via `notebooks/legacy/build_graph.ipynb`; full-dataset `corr()` and `MinMaxScaler` leakage; superseded by Stage 2.8. |

---

## 3. Prediction Files, Metrics Tables, Reports & Figures (Under `reports/`)

### 3A. Unified Evaluation (`reports/evaluation/`) — From Prior Rebuild
- `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\reports\evaluation\predictions.parquet` (484,784 B) — Timestamped predictions across all 14 configurations × 288 test rows × 4 horizons. **Reproducible** via `src/run_evaluation.py`.
- `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\reports\evaluation\metrics_summary.csv` (7,323 B), `metrics_by_horizon.csv` (31,878 B), `metrics_by_day.csv` (9,281 B), `fairness_disclosures.csv` (2,024 B). **Reproducible** via `src/run_evaluation.py`.
- `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\reports\evaluation\lstm\lstm_predictions.parquet` (88,104 B), `lstm_seed_metrics.csv` (10,456 B), `lstm_training_logs.csv` (22,764 B). **Reproducible** via `src/models/train_lstm.py`.
- `C:\Users\KARTIK\OneDrive\Desktop\Master folder\Traffic flow project\reports\evaluation\sarima\sarima_predictions.parquet` (31,890 B), `sarima_metrics.csv` (1,459 B). **Reproducible** via `src/models/train_sarima.py`.

### 3B. Stage 2 Baselines (`reports/stage2_baselines/`)
- `predictions.parquet` (86,680 B), `validation_results.csv` (6,914 B), `selected_hyperparameters.csv` (1,410 B), `test_metrics.csv` (1,652 B), `test_summary.csv` (378 B), `test_metrics_by_day.csv` (11,082 B), `persistence_comparison.csv` (1,265 B), `figures/actual_vs_predicted_horizons.png` (710,094 B), `figures/residuals_by_horizon.png` (542,049 B). **Reproducible** via `src/benchmark_baselines.py`.
- `figures/dec16_investigation.png` (225,683 B, `2026-11-26`) — One-off diagnostic plot from prior session; **not generated by a saved script** (functionality superseded by `src/stage2_5_ablation.py` and `src/audit_raw_data_quality.py`).

### 3C. Stage 2.5 Spatial Ablation (`reports/stage2_5_ablation/`)
- `spatial_ablation_results.csv` (2,798 B), `dec16_sensitivity_results.csv` (3,984 B), `dec16_raw_channel_summary.csv` (898 B), `figures/dec16_raw_queue_density.png` (93,930 B), `figures/dec16_raw_stop_density.png` (93,262 B). **Reproducible** via `src/stage2_5_ablation.py`.

### 3D. Stage 2.6 Subset Evaluation (`reports/stage2_6_evaluation/`)
- `ablation_predictions.parquet` (28,559 B), `ablation_subset_metrics.csv` (4,580 B), `ablation_subset_summary.csv` (1,020 B), `stage2_subset_metrics.csv` (5,785 B), `stage2_subset_summary.csv` (1,266 B), `test_subsets.csv` (11,542 B). **Reproducible** via `src/stage2_6_evaluation.py`.

### 3E. Raw Data Audit & Stage 2.7 / 2.7.2 Sensor Reliability
- `reports/raw_data_audit/`: `raw_data_quality_audit.csv` (67,496 B), `raw_data_quality_daily_summary.csv` (3,338 B), `figures/anomaly_2020-12-{08,16,19}.png`. **Reproducible** via `src/audit_raw_data_quality.py`.
- `reports/stage2_7_reliability/`: `freeze_detection_validation.csv` (19,878 B), `fallback_and_unavailable_counts.csv` (10,100 B), `valid_saved_model_comparison.csv` (2,073 B). **Reproducible** via `src/stage2_7_reliability.py`.
- `reports/stage2_7_reliability/stage2_7_audit_checks.csv` (1,589 B) & `stage2_7_independent_audit.md` (3,953 B) — One-off manual audit artifacts (`2026-11-26`); **not generated by a saved script**.
- `reports/stage2_7_reliability/correction/`: `aggregation_policy_comparison.csv` (498 B), `corrected_four_day_metrics.csv` (3,153 B), `correction_checks.csv` (312 B), `stage2_7_2_correction_report.md` (2,411 B). **Reproducible** via `src/stage2_7_2_correction.py`.

### 3F. Stage 2.8 Spatial Models & Stage 2.9 Temporal Ablation
- `reports/stage2_8_spatial_models/`: `graph_3node_adjacency.csv` (197 B), `graph_6node_adjacency.csv` (557 B), `stage2_8_metrics.csv` (674 B), `stage2_8_per_horizon_metrics.csv` (2,933 B), `stage2_8_predictions.parquet` (21,497 B), `training_logs.csv` (10,887 B). **Reproducible** via `src/stage2_8_spatial_models.py`.
- `reports/stage2_8_spatial_models/stage2_8_1_architecture_audit.md`, `stage2_8_1_tensor_flow.md`, `stage2_8_1_training_diagnostics.csv`, `stage2_8_experiment_report.md` — One-off audit/report docs (`2026-11-26`); **not generated by a saved script**.
- `reports/stage2_9_temporal_ablation/`: `stage2_9_predictions.parquet` (88,103 B), `stage2_9_seed_metrics.csv` (10,748 B), `stage2_9_comparison_summary.csv` (2,697 B), `stage2_9_per_horizon_comparison.csv` (7,300 B), `stage2_9_training_logs.csv` (37,509 B), `figures/stage2_9_training_curves.png` (148,542 B). **Reproducible** via `src/stage2_9_temporal_ablation.py`.
- `reports/stage2_9_temporal_ablation/stage2_9_ablation_report.md` — Static Markdown report (`2026-11-26`).

### 3G. Stage 3.0 Diagnostics & Consolidated Figures/Summaries
- `reports/stage3_0_xgboost_diagnostics/`: `density_range_errors.csv`, `feature_importance.csv`, `per_day_metrics.csv`, `per_horizon_residual_metrics.csv`, `stage3_0_checks.csv`, `diagnostic_plots/*.png`. **Reproducible** via `src/stage3_0_xgboost_diagnostics.py`. (`stage3_0_diagnostic_report.md` is static Markdown).
- `reports/figures/{stage_comparison_metrics,multi_horizon_degradation,actual_vs_predicted_trajectories}.png` — **Reproducible** via `src/visualize_results.py`.
- `reports/academic_summary/`:
  - `tables/{consolidated_model_comparison,horizon_comparison,neural_network_comparison,clean_vs_anomalous_comparison}.csv` & `figures/{05,06,07,08,09,12}*.png`: **Reproducible** via `src/run_evaluation.py` + `src/visualize_results.py`.
  - `tables/{sensor_reliability_summary,spatial_ablation_summary}.csv` & `figures/{01,02,03,04,10,11}*.png` (`2026-11-26`): Static schematic/early consolidated diagrams without a saved generator script.

---

## 4. Log Files
- **Pre-existing `.log` files:** None existed in the workspace prior to adding `src/utils/run_logger.py` and `logs/`. (Only CSV epoch histories existed in `reports/stage2_8_spatial_models/training_logs.csv`, `reports/stage2_9_temporal_ablation/stage2_9_training_logs.csv`, and `reports/evaluation/lstm/lstm_training_logs.csv`.)
