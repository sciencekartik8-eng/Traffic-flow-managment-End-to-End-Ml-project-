# Model Selection Protocol (Selection-Clean A1 Methodology & Comparison)

## 1. Disclosure of Prior Test-Set Selection Bias

As documented in [`AUDIT.md`](../AUDIT.md), the previously reported benchmark winner (`XGBoost_Exp_B_App1_App2`, `Full_Test_6d` MAE = `0.0308`) and supporting production configuration (`configs/config.yaml:99-104`, `src/export_pipeline.py:66`) were produced under a procedure that used the 288-row Test set (`2020-12-08`..`2020-12-19`) for cross-model and cross-ablation selection:

1. **Cross-model & cross-ablation selection on Test:** `src/run_evaluation.py:295,394,412` ranked all 14 models by `Full_Test_6d` MAE (`XGBoost_Exp_B_App1_App2` = `0.0308`), and `src/stage2_5_ablation.py` compared `Exp A / B / C` on Test without a cross-experiment Validation winner rule. In fact, on the single 6-day Validation split (`reports/stage2_5_ablation/spatial_ablation_results.csv`), `Exp_C_All_Apps` achieved lower mean Validation MAE (`0.044950`) than `Exp_B_App1_App2` (`0.045561`), meaning `Exp_B_App1_App2` was promoted primarily due to Test performance and Test-day Camera 6 anomalies on `2020-12-08`.
2. **Test days already observed:** Because the 6 Test days (`2020-12-08..2020-12-19`) were inspected prior to this A1 remediation, the Test holdout cannot be treated as a pristine, never-seen dataset; any new selection-clean estimate remains subject to historical researcher awareness of Test properties.
3. **Post-hoc Test subset partition (`Clean_Days_3d` vs. `Anomalous_Days_3d`):** The split of the 6 Test days into Clean (`2020-12-15, 17, 18`) and Anomalous (`2020-12-08, 16, 19`) subsets (`src/stage2_6_evaluation.py:34-35`) was defined *after* inspecting Test sensor freezes (`src/audit_raw_data_quality.py`, `reports/stage2_5_ablation/`) and Stage 2 Test errors (`0.0017` Persistence MAE on `Dec 16`). This post-hoc diagnostic stratification is explicitly disclosed as a limitation rather than a pre-registered test split.

---

## 2. Selection-Clean Expanding-Window Blocked CV Protocol

Implemented in [`src/model_selection.py`](../src/model_selection.py) and pre-registered in `configs/config.yaml` (`model_selection:`):

- **Strict Train+Validation Isolation:** CV uses **only** the 34 Train+Validation days (`2020-09-12`..`2020-11-28`, `1,632` rows). The 6 Test days (`2020-12-08`..`2020-12-19`) are excluded from CV loading (`load_train_val_only`), all folds, all scalers, all correlation adjacencies, and all hyperparameter searches.
- **Expanding-Window Day-Blocked Folds with Purge Gap:**
  - `5` expanding folds (`val_block_days = 4` days = `192` rows per fold, `gap_days = 1` whole purged observed day between training end and validation start, giving `>= 2` calendar days separation).
  - Fold 1 trains on `13` days (`0..12`), purges day `13`, validates on days `14..17`; expanding by `+4` days/fold up to Fold 5 (`29` train days, `1` purged day, `4` val days `30..33`).
  - Inside each fold's training block, `inner_val_days = 2` (after `inner_gap_days = 1`) is carved strictly from the fold's training days for tabular hyperparameter selection (`Ridge`, `RandomForest`, `XGBoost` across `Exp A/B/C`) and DL early stopping (`max_epochs = 80`, `patience = 15`). All scalers (`StandardScaler`, `fit_transform_node_scaler`) and Pearson adjacency matrices fit strictly on training data inside each fold.
- **Fixed Selection Rule & Tie-Breakers:** Choose per-family winners and overall winner by minimum 5-fold mean CV MAE averaged over the 4 horizons (`15m`, `30m`, `45m`, `60m`), tie-broken by lower fold-to-fold MAE SD (`cv_mae_std`), then simpler model (`model_complexity_rank`).
- **DL Search Scope Disclosure:** Because CPU training requires ~20s per single-seed fit (`CUDA=False`), DL inner CV tuned a compact 2-config grid (`learning_rate` in `{0.003, 0.001}`) at `seed=42` across all 6 neural architectures, then ran 3-seed confirmation (`[42, 100, 2024]`) on the winning DL architecture (`LSTM_3Node`).
- **Pre-Test Lock Guard:** CV selection wrote `selection_lock.json` and committed it (`da0b93d`) **prior** to running Test evaluation once (`evaluate_locked_test`, which refuses to run without `selection_lock.json` and accepts no override parameters).
- **Refit Policy:** Refit the locked configuration (`SARIMA`, order `(2,0,1)(1,0,0,60)`) with its locked parameters strictly on all 34 Train+Validation days (`2,040` interim rows) and roll causally across Test via `.extend()` without refitting parameters on Test.

---

## 3. CV Ranking vs. Final Test Evaluation & Old-vs-New Comparison

### 3A. 5-Fold Train+Validation CV Winner & Ablation (`results/cv_selection_summary.csv`)

- **Overall CV Winner:** `SARIMA` (`cv_mae_mean = 0.0429 ± 0.0115`, `cv_rmse_mean = 0.0587`, `cv_wmape_mean = 7.73%`).
- **GBDT & Spatial Ablation Winner (CV):** `XGBoost_Exp_B_App1_App2` (`0.0443 ± 0.0097`), beating `RandomForest` (`0.0445 ± 0.0098`), `XGBoost_Exp_A_App1` (`0.0446 ± 0.0110`), `XGBoost_Exp_C_All_Apps` (`0.0458 ± 0.0105`), and Stage 2 `XGBoost` (`0.0460 ± 0.0112`) on Train+Val CV without Test access.
- **DL CV Winner:** `LSTM_3Node` (`0.0459` at `seed=42`; `0.0471 ± 0.0121` confirmed across seeds `[42, 100, 2024]`).

### 3B. Comparison: Previously Reported Test Winner vs. New Selection-Clean Locked Test Winner

*(Values are `Mean_15_60m` across 15m, 30m, 45m, 60m horizons from `results/evaluation/metrics_summary.csv` vs. `results/final_test_eval.csv` and `results/descriptive_all_models_test.csv`.)*

| Comparison Case | Model | Selection Basis | Subset | MAE | RMSE | WMAPE (%) | sMAPE (%) |
|---|---|---|---|---:|---:|---:|---:|
| **Old Reported Overall Winner** | `XGBoost_Exp_B_App1_App2` | Test `Full_Test_6d` MAE & Test ablation | `Full_Test_6d` (`288`) | `0.0308` | `0.0410` | `5.38` | `5.90` |
| **New Selection-Clean Locked Winner** | `SARIMA` | 5-fold Train+Val blocked CV (`0.0429` MAE) | `Full_Test_6d` (`288`) | `0.0394` | `0.0540` | `6.90` | `7.47` |
| **Difference (New Locked − Old Reported)** | — | Removes Test-selection bias | `Full_Test_6d` (`288`) | **`+0.0086`** | **`+0.0130`** | **`+1.52 pp`** | **`+1.57 pp`** |
| Old Reported Winner (`Clean_Days_3d`) | `XGBoost_Exp_B_App1_App2` | Test-selected | `Clean_Days_3d` (`144`) | `0.0299` | `0.0400` | `5.01` | `5.43` |
| New Locked Winner (`Clean_Days_3d`) | `SARIMA` | CV-selected | `Clean_Days_3d` (`144`) | `0.0415` | `0.0570` | `6.94` | `7.55` |
| Difference (`Clean_Days_3d`) | — | — | `Clean_Days_3d` (`144`) | `+0.0116` | `+0.0170` | `+1.93 pp` | `+2.12 pp` |
| Old Reported Winner (`Anomalous_Days_3d`) | `XGBoost_Exp_B_App1_App2` | Test-selected | `Anomalous_Days_3d` (`144`) | `0.0316` | `0.0418` | `5.79` | `6.37` |
| New Locked Winner (`Anomalous_Days_3d`) | `SARIMA` | CV-selected | `Anomalous_Days_3d` (`144`) | `0.0374` | `0.0507` | `6.85` | `7.39` |
| Difference (`Anomalous_Days_3d`) | — | — | `Anomalous_Days_3d` (`144`) | `+0.0058` | `+0.0089` | `+1.06 pp` | `+1.02 pp` |
| **Old `Exp_B` (Val-tuned HPs)** | `XGBoost_Exp_B_App1_App2` | Single 6d Val + Test ablation | `Full_Test_6d` (`288`) | `0.0308` | `0.0410` | `5.38` | `5.90` |
| **Descriptive CV-HP `Exp_B` (`descriptive only`)** | `XGBoost_Exp_B_App1_App2` | CV modal HPs, Train+Val refit | `Full_Test_6d` (`288`) | `0.0332` | `0.0439` | `5.81` | `6.41` |
| Difference (`Exp_B` CV-HPs − Old Val-HPs) | — | Hyperparameter shift (`depth 3/4/5` vs `4`) | `Full_Test_6d` (`288`) | `+0.0024` | `+0.0029` | `+0.43 pp` | `+0.51 pp` |

### 3C. Honest Disclosure on CV-vs-Test Rank Reversal

In the separate post-lock descriptive benchmark (`results/descriptive_all_models_test.csv`, strictly **descriptive only, not used for selection**), Test-set ranking differs from CV ranking:

- On Test (`Full_Test_6d`), `XGBoost_Exp_A_App1` (`0.0320` MAE), `XGBoost_Exp_C_All_Apps` (`0.0328`), `XGBoost` (`0.0328`), `XGBoost_Exp_B_App1_App2` (`0.0332`), and `RandomForest` (`0.0363`) all outrank the CV winner `SARIMA` (`0.0394`, rank `#6` on Test).
- **Why ranking flipped:** In 5-fold expanding CV (`13..29` training days = `624..1,392` rows), univariate causal `SARIMA` generalized slightly better on shorter early blocks (`0.0429` vs. `0.0443`), whereas multi-approach tree ensembles benefit substantially once refitted on the full 34-day (`1,632`-row) Train+Val block. Per strict selection-clean protocol, `SARIMA` remains the single locked final Test model (`0.0394` MAE) and **is not re-selected** after observing Test.
- **Downstream A1 Dependency Note:** `artifacts/production/traffic_service_bundle.joblib` and existing API tests (`tests/test_unified_evaluation.py:160-166`, `tests/test_api_and_service.py`) remain coupled to the 28-feature `Exp_B` schema and were preserved unchanged to keep all 32 existing tests passing within A1 scope.
