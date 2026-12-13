# Academic Review Summary: Short-Term Urban Traffic Density Forecasting

This document consolidates the verified, leakage-free evaluation results across all model families (`src/run_evaluation.py`) on the IIT Delhi Traffic Density Dataset (`1,920` valid rows across `40` days: `28` Train / `6` Validation / `6` Test).

## 1. Consolidated Model Comparison (Mean Across 15, 30, 45, 60-Min Horizons)

| Model | Family | Seeds | Subset | MAE | RMSE | WMAPE (%) | sMAPE (%) |
|---|---|---:|---|---:|---:|---:|---:|
| **`XGBoost_Exp_B_App1_App2`** | GBDT (Ablation) | 1 | Full Test (288) | **0.0308** | **0.0410** | **5.38** | **5.90** |
| `XGBoost_Exp_A_App1` | GBDT (Ablation) | 1 | Full Test (288) | 0.0314 | 0.0423 | 5.49 | 5.98 |
| `XGBoost` (Stage 2: All 3 Apps) | GBDT | 1 | Full Test (288) | 0.0328 | 0.0427 | 5.74 | 6.30 |
| `RandomForest` (Stage 2) | Tree Ensemble | 1 | Full Test (288) | 0.0358 | 0.0466 | 6.26 | 6.98 |
| `SARIMA` (Causal Rolling) | Statistical | 1 | Full Test (288) | 0.0394 | 0.0540 | 6.90 | 7.47 |
| `Persistence` (`lag0`) | Baseline | 1 | Full Test (288) | 0.0464 | 0.0702 | 8.12 | 8.91 |
| `GRU_Only_3Node` | Recurrent NN | 3 | Full Test (288) | 0.0533 ± 0.0042 | 0.0698 ± 0.0031 | 9.33 ± 0.73 | 10.04 ± 0.81 |
| `Ridge` (Stage 2) | Linear ML | 1 | Full Test (288) | 0.0538 | 0.0742 | 9.40 | 10.05 |
| `GRU_Only_6Node` | Recurrent NN | 3 | Full Test (288) | 0.0548 ± 0.0049 | 0.0710 ± 0.0058 | 9.58 ± 0.86 | 10.15 ± 0.80 |
| `LSTM_6Node` | Recurrent NN | 3 | Full Test (288) | 0.0550 ± 0.0021 | 0.0710 ± 0.0011 | 9.62 ± 0.36 | 10.14 ± 0.43 |
| `LSTM_3Node` | Recurrent NN | 3 | Full Test (288) | 0.0582 ± 0.0027 | 0.0737 ± 0.0026 | 10.18 ± 0.47 | 10.91 ± 0.47 |
| `GCN_GRU_6Node` | Graph RNN | 3 | Full Test (288) | 0.0597 ± 0.0021 | 0.0778 ± 0.0011 | 10.45 ± 0.36 | 11.00 ± 0.35 |
| `GCN_GRU_3Node` | Graph RNN | 3 | Full Test (288) | 0.0613 ± 0.0021 | 0.0792 ± 0.0008 | 10.72 ± 0.36 | 11.50 ± 0.41 |
| `MovingAverage_4` | Baseline | 1 | Full Test (288) | 0.0670 | 0.0927 | 11.71 | 12.66 |

## 2. Clean vs. Anomalous Test-Day Breakdown
- **Clean Days (`2020-12-15`, `17`, `18`; `144` rows)**: `XGBoost_Exp_B_App1_App2` achieves **`0.0299` MAE** (`5.01%` WMAPE) vs. `SARIMA` `0.0415` MAE (`6.94%` WMAPE), `LSTM_6Node` `0.0431 ± 0.0008` MAE (`7.22%` WMAPE), `GRU_Only_6Node` `0.0434 ± 0.0024` MAE (`7.26%` WMAPE), and `Persistence` `0.0526` MAE (`8.81%` WMAPE).
- **Anomalous Days (`2020-12-08`, `16`, `19`; `144` rows)**: `Persistence` drops to `0.0402` MAE because `2020-12-16` freezes all 12 channels at `09:09:20`.

## 3. Sensor Reliability & Fair-Comparison Disclosures
- **Spatial ablation**: Adding Approach 2 (`Exp B`, `0.0308` MAE) improves over Approach 1 alone (`Exp A`, `0.0314` MAE) on Clean Days (`0.0299` vs `0.0315`), whereas adding Approach 3 (`Exp C`, `0.0327` MAE) hurts on Test due to frozen Camera 6 on Dec 8.
- **Stage 2.7.2 fallback**: Backward-only 300s freeze detection produces `0` false positives across 37 clean days, detects all 3 anomalous days, and improves Dec 8 XGBoost MAE from `0.03913` to `0.03793` (`0.03288 → 0.03257` across the exact 4-day valid subset).
- **Comparability caveats**: ML models refit on `Train + Val` (`1,632` rows) while neural models train on `Train` (`1,344` rows) with `Val` early stopping; `SARIMA` is univariate on concatenated 60-interval days with causal rolling `.extend()`; `SeasonalNaive_24h` is omitted because `Dec 08` and `Dec 15` lack prior calendar days. See `reports/evaluation/fairness_disclosures.csv`.
