# Changelog: v2.6 to v2.7 (v4 / v5 / v6 Pre-Registered Study Completion)

**Author:** Claude edit  
**Date:** 2026-12-20  
**Base Artifacts (Untouched):** `Traffic_Flow_Project_Dissertation_Draft_v2.6.docx`, `Traffic_Flow_MSc_Presentation.pptx`, `Traffic_Flow_MSc_Presentation_v2.6.pptx`, `selection_lock.json` (`da0b93d`), `analysis_plan.json` (`7ab6149`), `analysis_plan_v2.json` (`ef93d68`), `analysis_plan_v3.json` (`1d9da50`), `analysis_plan_v4.json` (`de2ac2e`), `analysis_plan_v5.json` (`04c7327`), `analysis_plan_v6.json` (`8aab046`).

---

## 1. Git Commit Lineage & Single Locked-File Disclosure
- **`8aab046`** (`analysis_plan_v6.json`, `src/run_v6_detector_9d.py`): Pre-registered detector-only 9-day never-calibrated audit (`Val_6d` + `Clean_Test_3d` under frozen `Train_28d` thresholds), committed prior to running `detector_9d_never_calibrated.csv`. (`v4 -> v5` schema key fix `04c7327` occurred after Part T training and 628,992-row prediction generation and before any inference.)
- **`4d66bda`** (`src/part_f_fault_injection.py`): Execution-only speed-ups verified at `0.000e+00` equivalence against unmodified code (`src/part_c_cleanup.py` already clean at `04c7327`).
- **`2c2258e`** (`results/camera_targets/`, `results/fault_injection/`, `results/inference_v4/`, `results/figures/v2.7/`): All study outputs and regenerated charts.
- **`e3eb4a9`** (`results/reports/evaluation_report.md`): **Single disclosed edit to a previously locked file (Part C3)** — prepended `[AUDIT DISCLOSURE]` banner clarifying that `XGBoost_Exp_B_App1_App2 (0.0308)` reflects the historical Test-selected run while `SARIMA (0.0394)` is the selection-clean locked headline (`selection_lock.json`, `results/final_test_eval.csv`).

---

## 2. Number-to-Source Registry (Every Number Logged in v2.7)

### Part T: Camera-Level Targets (`results/camera_targets/`)
- **`Cam1_Queue` vs `Cam2_Queue` correlation:** Clean Test `r = 0.1403` (verified data audit), Train+Val all-day `r = 0.2590` (`0.5594` morning, `0.6121` midday, `0.3416` evening) -> `results/camera_targets/descriptive_camera_diagnostics.csv`.
- **SNR & ACF (`15/30/60m`):** `Cam1_Queue` SNR `2.375` (`0.941/0.888/0.766`), `Cam2_Queue` SNR `0.837` (`0.938/0.904/0.795`), `Approach1_Queue` SNR `1.442`, `Cam3` `2.060`, `Cam4` `0.371`, `Cam5` `0.959`, `Cam6` `0.228` -> `results/camera_targets/descriptive_camera_diagnostics.csv`.
- **Per-Camera `26d` Skill & `Holm m=8` Verdicts:** `Cam1_Queue` `XGB_OwnCam` `0.0491` (`+0.201` skill vs Persistence `0.0615`, CI `[+0.141, +0.254]`, `p=0.0016`), `SARIMA` `+0.138` (`p=0.0016`), `XGB_6Cam` `+0.174` (`p=0.0016`); `Cam2_Queue` `XGB_6Cam` `0.0408` (`+0.126`, `p=0.6647`); `Approach1_Queue` `SARIMA` `0.0421` (`+0.097`, `p=0.0888`), `XGB_OwnCam` `0.0425` (`+0.088`, `p=0.2940`); all 7 targets beat `TimeOfDay_Profile` (`p <= 0.0020`); all models inconclusive vs Persistence on `Test_6d` (`p >= 0.0808`) -> `results/camera_targets/camera_targets_skill_ci.csv`.
- **Approach1 vs Component (`RQ1b`):** `XGB_OwnCam` persistence skill `Approach1 - Cam1 = -0.1134` (CI `[-0.1825, -0.0528]`), `SARIMA -0.0409` (`[-0.0801, -0.0063]`) -> `results/camera_targets/rq1b_approach_vs_components.csv`.
- **Cross-Camera Ablation (`RQ1c`, `Holm m=7`):** `Cam2_Queue` `26d` `-0.00393` (`p=0.0056`, significant but small); 6/7 targets `inconclusive` on `26d`; `Cam3_Queue` flips `-0.01104` (`Folds 4–5`, `p=0.0014`) to `+0.01145` (`Test_6d`, `p=0.0014`, significantly worse) -> `results/camera_targets/rq1c_cross_camera_ablation.csv`.

### Part F & v6: 54-Cell Synthetic Fault Injection & Detector Audit (`results/fault_injection/`)
- **Calibration overlap:** `14/20` `OOF_20d` days belong to `TRAIN_28` (`2020-09-12..2020-11-22`); `Never_Calibrated_9d` = `Val_6d` (`2020-11-23..28`) + `Clean_Test_3d` (`2020-12-15, 17, 18`) under frozen `Train_28d` thresholds -> `analysis_plan_v6.json`, `results/fault_injection/detector_calibration_thresholds.csv`.
- **`Never_Calibrated_9d` Clean False-Alarm Rates (10% budget, day-block CIs):** `D1` `0.00%` `[0.00%, 0.00%]`, `D2` `0.00%` `[0.00%, 0.00%]`, `D4` `3.70%` `[0.00%, 11.11%]`, `D3` **`12.04%`** `[7.41%, 17.59%]` (**exceeded**; `19.44%` `[8.33%, 25.00%]` on `Clean_Test_3d`), `OR_Combo` **`15.74%`** `[8.33%, 24.07%]` (**exceeded**; `13.89%` `Val_6d`, `19.44%` `Clean_Test_3d`); `7` Clean-Test FAs spread across all `3` days (`Dec 15/17/18: 3/3/1`) in `QueueDensity5`, `StopDensity5`, `StopDensity1` -> `results/fault_injection/detector_9d_never_calibrated.csv`.
- **`OOF_20d` Secondary False Alarms & MAE Cost (`F6`):** `D3` `5.42%`, `D4` `5.83%`, `OR_Combo` `11.25%`; false-alarm MAE cost `<= +4.53e-5` (`OOF_20d`) and `<= +1.26e-6` (`Clean_Test_3d`) -> `results/fault_injection/detector_false_alarms.csv`, `results/fault_injection/false_alarm_mae_cost.csv`.
- **`Never_Calibrated_9d` Detection Rate & Med (IQR) Delay:** `dropout` `100%` (`0.0s / 0.0`), `freeze` `100%` (`115.0s / 11.0` `D3`; `D1` `298.0s / 0.0` **by construction**), `stuck_zero` `100%` (`29.0s / 0.0` `D2` **by construction**), `noise` `100%` (`1.0s / 2.0`), `spike` `84.3%` (`391.0s / 1233.0`), `drift` `39.8%` (`7178.0s / 7267.25`) -> `results/fault_injection/detector_9d_never_calibrated.csv`, `results/fault_injection/detector_performance.csv`.
- **Fallback Inference (`OOF_20d`, `Holm m=6`, Control `0.04560`):** `ALL_FAULTS` `lkg` `-0.00151` (`12.8%`), `switch_tod_profile` `+0.00597` (`-50.8%` worse); `dropout` `lkg` `-0.01607` (`63.5%`, `p=0.0012`); `stuck_zero` `paired` `-0.01520` (`50.1%`, `p=0.0012`); `freeze` `paired` `+0.00657` (`-71.2%` worse, `p=0.0030`); `noise` degradation `~1.3e-4` -> recovery **undefined** (all fallbacks `+0.01195..+0.02484` worse, `[-2.0, -2.0]` CIs clipped); `spike` degradation `~4.2e-6` -> recovery **undefined** -> `results/fault_injection/fallback_inference_oof20d.csv`.
- **`Dec 08` Real-Fault Re-Evaluation (`n=1`, strictly separate):** Protocol X `XGBoost_6Cam` `0.03170 -> 0.03162` (`diff = -0.000086`, CI `[-0.00116, +0.00080]`); `XGBoost_Exp_B` `0.03629` (`diff = 0.0`); superseded 38-feat Stage 2 XGBoost (`0.03913 -> 0.03793`) labeled historical / not supported -> `results/fault_injection/dec08_real_fault_reevaluation.csv`, `reports/stage2_7_reliability/correction/corrected_four_day_metrics.csv`.
- **Clean-MAE Reconciliation (`0.0299` vs `0.03079`):** On `Clean_Days_3d`, `XGBoost_Exp_B_App1_App2 = 0.02991`, 38-feat `XGBoost = 0.03079` -> `results/evaluation/metrics_summary.csv` (lines 16–17).

### Part C Cleanup & Verification (`results/inference_v4/`, `results/figures/v2.7/`)
- **`C1 P6 N=24` Replay vs Logged:** Replayed Test ens (`GRU` `0.04188`, `LSTM` `0.03539`, `XGB_Exp_B` `0.03117`) vs logged (`0.03860`, `0.03688`, `0.03135`); `GRU` `"closes much of the gap"` marked not reproduced (`26d` `+0.00780`, `p=0.0004` worse; `LSTM` inconclusive `p>=0.264`) -> `results/inference_v4/p6_n24_pairwise_verdicts.csv`, `results/inference_v2/tuning_sensitivity_n24.csv`.
- **`C4` Exploratory Split Conformal (`alpha=0.10`):** Clean Test coverage `93.1%–99.0%`; 3h `single_cam` faulted `XGB_6Cam` `dropout` `72.2%–86.8%` (`none`) -> `92.4%–95.8%` (`paired`), `stuck_zero` `70.8%–75.7%` -> `80.6%–88.2%` -> `results/inference_v4/split_conformal_summary.csv`.
- **Regenerated & New Figures (`results/figures/v2.7/`):** Swapped `Figure 1` (`workflow_diagram_v27.png`) and `Figures 5–10`; added `Figure 13` (`per_camera_skill_plot.png`), `Figure 14` (`fault_injection_robustness_curve.png`), `Figure 15` (`v4_pairwise_forest_plot.png`).
- **Verification:** `pytest tests/ -v` -> `56 passed, 0 failed, 0 skipped`; `Traffic_Flow_Project_Dissertation_Draft_v2.7.docx` opened and converted cleanly via Word COM (`62` pages).
