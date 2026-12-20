> **[AUDIT DISCLOSURE — READ BEFORE CITING]** The `Best Overall Model` line (`XGBoost_Exp_B_App1_App2`, `MAE = 0.0308`) and rankings below reflect the **earlier Test-selected, unequal-protocol evaluation (`eval_20261214_002821_b3e854`)**. Under the selection-clean 5-fold blocked cross-validation protocol locked prior to Test (`selection_lock.json`, `results/final_test_eval.csv`), the official headline model is **`SARIMA` (`MAE = 0.0394`, 95% day-block CI `[0.0344, 0.0455]`)**.

# Reproducible Forecasting Evaluation Report (`eval_20261214_002821_b3e854`)

- **Target Variable:** `Approach1_Queue` (proportioned queue density `[0, 1]`)
- **Forecast Horizons:** `15`, `30`, `45`, and `60` minutes ahead (`target_h1`..`target_h4`)
- **Chronological Split:**
  - Train: `2020-09-12 .. 2020-11-22` (`28` days, `1344` rows)
  - Validation: `2020-11-23 .. 2020-11-28` (`6` days, `288` rows)
  - Test Holdout: `2020-12-08 .. 2020-12-19` (`6` days, `288` rows)
- **Best Overall Model:** `XGBoost_Exp_B_App1_App2` (`MAE = 0.0308`, `RMSE = 0.0410`, `WMAPE = 5.38%`, `sMAPE = 5.90%`)

---

## 1. Full Chronological Holdout Results (288 Rows, Mean Across 4 Horizons)

| Model | Family | Seeds | MAE | RMSE | WMAPE (%) | sMAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| `XGBoost_Exp_B_App1_App2` | Gradient Boosted Trees (Ablation) | 1 | 0.0308 | 0.0410 | 5.38 | 5.90 |
| `XGBoost_Exp_A_App1` | Gradient Boosted Trees (Ablation) | 1 | 0.0314 | 0.0423 | 5.49 | 5.98 |
| `XGBoost` | Gradient Boosted Trees | 1 | 0.0328 | 0.0427 | 5.74 | 6.30 |
| `RandomForest` | Tree Ensemble | 1 | 0.0357 | 0.0464 | 6.25 | 6.96 |
| `SARIMA` | Statistical | 1 | 0.0394 | 0.0540 | 6.90 | 7.47 |
| `Persistence` | Baseline | 1 | 0.0464 | 0.0702 | 8.12 | 8.91 |
| `GRU_Only_3Node` | Recurrent Neural Net | 3 | 0.0533 ± 0.0042 | 0.0698 ± 0.0031 | 9.33 ± 0.73 | 10.04 ± 0.81 |
| `Ridge` | Linear ML | 1 | 0.0538 | 0.0742 | 9.40 | 10.05 |
| `GRU_Only_6Node` | Recurrent Neural Net | 3 | 0.0548 ± 0.0049 | 0.0710 ± 0.0058 | 9.58 ± 0.86 | 10.15 ± 0.80 |
| `LSTM_6Node` | Recurrent Neural Net | 3 | 0.0550 ± 0.0021 | 0.0710 ± 0.0011 | 9.62 ± 0.36 | 10.14 ± 0.43 |
| `LSTM_3Node` | Recurrent Neural Net | 3 | 0.0582 ± 0.0027 | 0.0737 ± 0.0026 | 10.18 ± 0.47 | 10.91 ± 0.47 |
| `GCN_GRU_6Node` | Graph Recurrent Neural Net | 3 | 0.0597 ± 0.0021 | 0.0778 ± 0.0011 | 10.45 ± 0.36 | 11.00 ± 0.35 |
| `GCN_GRU_3Node` | Graph Recurrent Neural Net | 3 | 0.0613 ± 0.0021 | 0.0792 ± 0.0008 | 10.72 ± 0.36 | 11.50 ± 0.41 |
| `MovingAverage_4` | Baseline | 1 | 0.0670 | 0.0927 | 11.71 | 12.66 |

---

## 2. Clean Test Days Only (`2020-12-15`, `2020-12-17`, `2020-12-18`; 144 Rows)

| Model | Family | Seeds | MAE | RMSE | WMAPE (%) | sMAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| `XGBoost_Exp_B_App1_App2` | Gradient Boosted Trees (Ablation) | 1 | 0.0299 | 0.0400 | 5.01 | 5.43 |
| `XGBoost` | Gradient Boosted Trees | 1 | 0.0308 | 0.0405 | 5.15 | 5.58 |
| `XGBoost_Exp_A_App1` | Gradient Boosted Trees (Ablation) | 1 | 0.0315 | 0.0422 | 5.26 | 5.74 |
| `RandomForest` | Tree Ensemble | 1 | 0.0320 | 0.0421 | 5.35 | 5.78 |
| `SARIMA` | Statistical | 1 | 0.0415 | 0.0570 | 6.94 | 7.55 |
| `LSTM_6Node` | Recurrent Neural Net | 3 | 0.0431 ± 0.0008 | 0.0594 ± 0.0017 | 7.22 ± 0.13 | 7.57 ± 0.12 |
| `GRU_Only_6Node` | Recurrent Neural Net | 3 | 0.0434 ± 0.0024 | 0.0598 ± 0.0022 | 7.26 ± 0.40 | 7.61 ± 0.39 |
| `GRU_Only_3Node` | Recurrent Neural Net | 3 | 0.0469 ± 0.0011 | 0.0621 ± 0.0011 | 7.85 ± 0.18 | 8.44 ± 0.19 |
| `Ridge` | Linear ML | 1 | 0.0483 | 0.0648 | 8.09 | 8.65 |
| `LSTM_3Node` | Recurrent Neural Net | 3 | 0.0497 ± 0.0010 | 0.0659 ± 0.0020 | 8.32 ± 0.17 | 8.94 ± 0.22 |
| `Persistence` | Baseline | 1 | 0.0526 | 0.0739 | 8.81 | 9.83 |
| `GCN_GRU_6Node` | Graph Recurrent Neural Net | 3 | 0.0552 ± 0.0029 | 0.0757 ± 0.0032 | 9.24 ± 0.48 | 9.78 ± 0.55 |
| `GCN_GRU_3Node` | Graph Recurrent Neural Net | 3 | 0.0568 ± 0.0055 | 0.0755 ± 0.0067 | 9.50 ± 0.92 | 10.23 ± 0.94 |
| `MovingAverage_4` | Baseline | 1 | 0.0748 | 0.0969 | 12.51 | 13.67 |

---

## 3. Fair-Comparison Disclosures

| Model Group | Train Rows | Early-Stop Val Used | Input Scope | Notes |
|---|---|---|---|---|
| `Persistence` | 0 | No | Approach1_Queue(t) only (1 feature) | Naive no-skill baseline; achieves artificial 0.0017 MAE on Dec 16 due to sensor freeze. |
| `MovingAverage_4` | 0 | No | Approach1_Queue [t-45m..t] (4 lags) | Deterministic baseline from src/models/baseline.py; SeasonalNaive_24h omitted because Dec 08 and Dec 15 lack a prior calendar day. |
| `SARIMA` | 2040 | No (Train+Val fit) | Univariate Approach1_Queue only (no StopDensity, App 2/3, or calendar) | Fitted strictly on Train+Val interim series; s=60 concatenates nonconsecutive days across 9h overnight and up to 37d gaps; causal rolling extend() updates state at Test origins. |
| `Ridge / RandomForest / XGBoost (Stage 2)` | 1632 | Val used for tuning, then refit on Train+Val | 38 canonical features (all 3 approaches + rolling + calendar) | Trained on 21.4% more rows (1,632 vs 1,344) than neural models due to Train+Val refit; includes Approach 3 (frozen Cam 6 on Dec 8). |
| `XGBoost_Exp_A_App1 / XGBoost_Exp_B_App1_App2` | 1632 | Val used for tuning, then refit on Train+Val | Exp A: 18 App1 feats; Exp B: 28 App1+App2 feats | Exp B drops Approach 3 (avoids Dec 8 Cam 6 freeze) while still refitting on 1,632 Train+Val rows. |
| `LSTM_3Node / GRU_Only_3Node / GCN_GRU_3Node` | 1344 | Yes (Val used for early stopping; no Train+Val refit) | T=5 lags [t-60m..t] x 3 approaches (Queue, Stop) + 4 calendar feats | Sees 1,344 Train rows only (excludes Nov 23-28 Val week) and omits 2h rolling stats; directly comparable to each other and 6-Node neural variants. |
| `LSTM_6Node / GRU_Only_6Node / GCN_GRU_6Node` | 1344 | Yes (Val used for early stopping; no Train+Val refit) | T=5 lags [t-60m..t] x 6 cameras (Queue, Stop) + 4 calendar feats | Uses individual camera channels (preserving front/back asymmetry) instead of approach averages; 1,344 Train rows only. |
