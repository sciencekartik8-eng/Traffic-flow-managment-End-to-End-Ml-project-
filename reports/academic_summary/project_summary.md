# Academic Review Summary: Short-Term Urban Traffic Density Forecasting

This document consolidates the verified experimental results across Stages 2 through 3.0 on the IIT Delhi Traffic Density Dataset (`1,920` valid rows across `40` days: `28` Train / `6` Validation / `6` Test).

## 1. Consolidated Model Comparison (Mean Across 15, 30, 45, 60-Min Horizons)

| Model | Subset | MAE | RMSE | WMAPE (%) | sMAPE (%) |
|---|---|---:|---:|---:|---:|
| **XGBoost (Stage 2.5 Exp B: App 1+2)** | Full Test (288) | **0.0308** | **0.0410** | **5.38** | **5.90** |
| XGBoost (Stage 2: All 3 Apps) | Full Test (288) | 0.0328 | 0.0427 | 5.74 | 6.30 |
| Random Forest (Stage 2) | Full Test (288) | 0.0358 | 0.0466 | 6.26 | 6.98 |
| Persistence (`lag0`) | Full Test (288) | 0.0464 | 0.0702 | 8.12 | 8.91 |
| `GRU_Only_3Node` (3 seeds) | Full Test (288) | 0.0533 ± 0.0042 | 0.0698 ± 0.0031 | 9.33 ± 0.73 | 10.04 ± 0.81 |
| Ridge Regression (Stage 2) | Full Test (288) | 0.0538 | 0.0742 | 9.40 | 10.05 |
| `GRU_Only_6Node` (3 seeds) | Full Test (288) | 0.0548 ± 0.0049 | 0.0710 ± 0.0058 | 9.58 ± 0.86 | 10.15 ± 0.80 |
| `GCN_GRU_6Node` (Stage 2.8) | Full Test (288) | 0.0579 | 0.0772 | 10.13 | 10.70 |
| `GCN_GRU_3Node` (Stage 2.8) | Full Test (288) | 0.0618 | 0.0790 | 10.80 | 11.59 |

## 2. Clean vs. Anomalous Test-Day Breakdown
- **Clean Days (`2020-12-15`, `17`, `18`; `144` rows)**: `Exp B XGBoost` achieves **`0.0299` MAE** (`5.01%` WMAPE) vs. `Persistence` `0.0526` MAE (`8.81%` WMAPE) and `GRU_Only_6Node` `0.0434` MAE (`7.26%` WMAPE).
- **Anomalous Days (`2020-12-08`, `16`, `19`; `144` rows)**: `Persistence` drops to `0.0402` MAE because `2020-12-16` freezes all 12 channels at `09:09:20`.

## 3. Sensor Reliability & Spatial Ablation Takeaways
- **Spatial ablation**: Adding Approach 2 (`Exp B`, `0.0308` MAE) improves over Approach 1 alone (`Exp A`, `0.0314` MAE) on Clean Days (`0.0299` vs `0.0315`), whereas adding Approach 3 (`Exp C`, `0.0327` MAE) hurts on Test due to frozen Camera 6 on Dec 8.
- **Stage 2.7.2 fallback**: Backward-only 300s freeze detection produces `0` false positives across 37 clean days, detects all 3 anomalous days, and improves Dec 8 XGBoost MAE from `0.03913` to `0.03793` (`0.03288 → 0.03257` across the exact 4-day valid subset).

See `reports/academic_summary/tables/` for all 6 CSV tables and `reports/academic_summary/figures/` for all 12 figures.
