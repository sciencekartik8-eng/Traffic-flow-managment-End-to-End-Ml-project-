# Pre-Registered v4 / v5 / v6 Extensions: Camera-Level Targets, Synthetic Fault Injection & Cleanup Audit

## 1. Pre-Registration Lineage and Protocol Integrity

This technical report documents the pre-registered extensions under `analysis_plan_v4.json`, `analysis_plan_v5.json`, and `analysis_plan_v6.json`, executed strictly atop the locked A1/A2/A3/A4 benchmark protocol:

| Artifact | Git Commit | Scope & Role | Status |
|---|---|---|---|
| `selection_lock.json` | `da0b93d` | Locks winning 5-fold blocked CV model (`SARIMA`, Full Test MAE `0.0394`) | Byte-identical (untouched) |
| `analysis_plan.json` | `7ab6149` | A1 selection-clean protocol & A2/A4 Protocol X/Y | Byte-identical (untouched) |
| `analysis_plan_v2.json` | `ef93d68` | Stratified inference (`26d`, `Folds 4–5`, `Test_6d`, `Clean_3d`) & P5–P7 sensitivity | Byte-identical (untouched) |
| `analysis_plan_v3.json` | `1d9da50` | A3 single-factor GCN ablation & over-smoothing diagnostics | Byte-identical (untouched) |
| `analysis_plan_v4.json` | `de2ac2e` | Original pre-registration for Part T (7 camera targets), Part F (54-cell synthetic faults), and Part C (`C1–C4`) | Byte-identical (superseded by `v5`) |
| `analysis_plan_v5.json` | `04c7327` | Constraint 7 schema/key bugfix (`mae_diff_m1_minus_m2`, `n_days_effective`, bootstrap p alignment) | Byte-identical |
| `analysis_plan_v6.json` | `8aab046` | Detector-only addition: frozen `Train_28d` `D1–D4`/`OR_Combo` audit on the 9 never-calibrated days (`Val_6d` + `Clean_Test_3d`) | Byte-identical |

**Protocol Transition Disclosures (`v4 -> v5 -> v6`):**
1. **`v4` to `v5` (`04c7327`):** `src/part_t_camera_targets.py` raised a `KeyError` during post-processing inference wrapper lookup (`point_diff_mae`/`n_days` vs. `_compute_pair_stats`'s actual keys `mae_diff_m1_minus_m2`/`n_days_effective`). This occurred **after** all Part T models had already trained and written the complete 628,992-row prediction table (`results/camera_targets/camera_targets_predictions.parquet`, 0 NaNs) and **before** any Part T statistical inference or Part F/C outputs existed. No empirical result influenced `v5`.
2. **`v5` to `v6` (`8aab046`):** Because Part F checkpoints (`results/fault_injection/checkpoints/cell_01..54.joblib`) stored pre-aggregated `OOF_20d` and `Clean_3d` detector summaries without per-day `Val_6d` flags, `analysis_plan_v6.json` added strictly one detector-only evaluation applying the frozen `Train_28d` thresholds (`detector_calibration_thresholds.csv`) across the 9 never-calibrated days (`Val_6d`: `2020-11-23..28`; `Clean_Test_3d`: `2020-12-15, 17, 18`), outputting `results/fault_injection/detector_9d_never_calibrated.csv` without modifying thresholds, models, fallbacks, or any `v5` result file.

**Methodological Fractional Design Disclosure (Part F2):** Because the full factorial design (`6 fault types x 4 durations x 3 onsets x 3 scopes = 216 cells x 23 days = 4,968 injections`) exceeded the 90-minute runtime budget, Part F executed a balanced **54-cell fractional design** (`build_f2_fractional_grid()`, `analysis_plan_v5.json`): (i) all `6` fault types x `3` scopes at `12:00 / 3h` (`18` cells); (ii) full 4-duration curve `{15m, 1h, 3h, rest_of_day}` at `12:00` for `{freeze, dropout, drift} x {single_cam, both_app1}` plus `{15m, rest_of_day}` for `{stuck_zero, noise, spike} x single_cam` (`+24` cells); and (iii) onset sensitivity `{09:30, 15:00}` across all `6` types at `1h / single_cam` (`+12` cells). Claims are bounded strictly to this fractional design.

---

## 2. Part T: Camera-Level Targets & Descriptive Diagnostics (`RQ1`, `RQ2`)

**Sources:** `results/camera_targets/descriptive_camera_diagnostics.csv`, `results/camera_targets/camera_targets_summary.csv`, `results/camera_targets/camera_targets_skill_ci.csv`, `results/camera_targets/rq1b_approach_vs_components.csv`, `results/camera_targets/rq1c_cross_camera_ablation.csv`.

### 2.1 Descriptive Per-Camera Signal Structure (`Train+Val`, `N = 1,632` Origins)
- **Cam1 vs. Cam2 correlation:** Across canonical `Train+Val` (`09:00–20:45 IST`), `Cam1_Queue` and `Cam2_Queue` correlate at `r = 0.2590` all-day (`r = 0.5594` morning `09:00–12:00`, `r = 0.6121` midday `12:00–16:00`, `r = 0.3416` evening `16:00–20:45`), compared with `r = 0.1403` on the `3` Clean Test days (`n = 144` rows). Note: these statistics describe empirical heterogeneity across windows; underlying physical causes are not tested (**cause untested**).
- **Signal-to-Noise Ratio (`Var(15-min bin means) / mean(1s within-bin var)`) and ACF (`15/30/60m`):**
  - `Cam1_Queue`: `mean = 0.5554`, `SD = 0.1842`, **`SNR = 2.375`**, `ACF = 0.941 / 0.888 / 0.766`
  - `Cam2_Queue`: `mean = 0.5365`, `SD = 0.1138`, **`SNR = 0.837`**, `ACF = 0.938 / 0.904 / 0.795`
  - `Approach1_Queue`: `mean = 0.5460`, `SD = 0.1202`, `SNR = 1.442`, `ACF = 0.930 / 0.879 / 0.752`
  - `Cam3_Queue`: `SNR = 2.060`, `ACF = 0.925 / 0.829 / 0.646`; `Cam4_Queue`: `SNR = 0.371`, `ACF = 0.854 / 0.730 / 0.494`
  - `Cam5_Queue`: `SNR = 0.959`, `ACF = 0.927 / 0.878 / 0.791`; `Cam6_Queue`: `SNR = 0.228`, `ACF = 0.869 / 0.799 / 0.642`

### 2.2 Per-Camera Skill Scores & `RQ1a` Verdicts (`Mean_15_60m`, `OOF_plus_Test_26d`)

Every target beats `TimeOfDay_Profile` (`Holm p <= 0.0020`, `significantly better`, skill `+0.352` to `+0.597`). Against the stronger naive **`Persistence`** baseline (`Holm m = 8` within target):

| Target | Best Model (26d MAE) | Persist. MAE | Skill vs. Persist. (95% CI) | `Holm p` vs. Persist. | Verdict (`RQ1a` on `26d`) |
|---|---|---:|---:|---:|---|
| **`Cam1_Queue`** | `XGBoost_OwnCam` (`0.0491`) | `0.0615` | **`+0.201`** `[+0.141, +0.254]` | `0.0016` | **`significantly better`** (`SARIMA +0.138`, `XGB_6Cam +0.174` also pass) |
| **`Cam2_Queue`** | `XGBoost_6Cam` (`0.0408`) | `0.0466` | `+0.126` `[-0.102, +0.277]` | `0.6647` | `inconclusive` (`SARIMA +0.115`, `p=0.126`; `XGB_OwnCam +0.042`, `p=0.665`) |
| **`Approach1_Queue`** | `SARIMA` (`0.0421`) | `0.0466` | `+0.097` `[+0.016, +0.164]` | `0.0888` | `inconclusive` (`XGB_OwnCam +0.088`, `XGB_6Cam +0.082`, `LSTM +0.081`, `p=0.294`) |
| **`Cam3_Queue`** | `XGBoost_OwnCam` (`0.0524`) | `0.0535` | `+0.021` `[-0.149, +0.171]` | `1.0000` | `inconclusive` (`SARIMA` `-0.167`, `LSTM` `-0.035`) |
| **`Cam4_Queue`** | `SARIMA` (`0.0388`) / `XGB_OwnCam` (`0.0403`) | `0.0466` | `+0.167` / `+0.136` `[+0.042, +0.211]` | `0.0648` / `0.0400` | `SARIMA inconclusive`; `XGB_OwnCam significant but small` |
| **`Cam5_Queue`** | `SARIMA` (`0.0643`) | `0.0649` | `+0.009` `[-0.100, +0.096]` | `1.0000` | `inconclusive` (`XGB`/`LSTM` negative skill) |
| **`Cam6_Queue`** | `SARIMA` (`0.0413`) | `0.0438` | `+0.057` `[-0.045, +0.127]` | `0.8503` | `inconclusive` (`XGB`/`LSTM` negative skill) |

- **`Test_6d` Stratum Caveat:** On `Test_6d` (`n = 6`), **every learned model across all 7 targets is `inconclusive` against `Persistence`** after Holm correction (`p >= 0.0808`), reflecting low day-cluster power (`n = 6`) and anomalies on half the Test days.

### 2.3 `RQ1b`: Does `Approach1_Queue` Hide a Predictable Component?
From `results/camera_targets/rq1b_approach_vs_components.csv` (`OOF_plus_Test_26d`):
- **Yes, relative to `Persistence`:** Averaging `Cam1_Queue` (`SNR = 2.375`) with `Cam2_Queue` (`SNR = 0.837`) masks a clearly predictable component (`Cam1_Queue`) inside an `inconclusive` aggregate (`Approach1_Queue`):
  - `XGBoost_OwnCam` persistence skill on `Cam1_Queue` is **`+0.2014`**, vs. **`+0.0879`** on `Approach1_Queue` (**`diff = -0.1134`, 95% CI `[-0.1825, -0.0528]`**; statistically larger skill on `Cam1_Queue`).
  - `SARIMA` persistence skill on `Cam1_Queue` is **`+0.1380`**, vs. **`+0.0971`** on `Approach1_Queue` (**`diff = -0.0409`, 95% CI `[-0.0801, -0.0063]`**).
  - `XGBoost_6Cam` persistence skill on `Cam1_Queue` is **`+0.1738`**, vs. **`+0.0825`** on `Approach1_Queue` (**`diff = -0.0913`, 95% CI `[-0.1763, -0.0234]`**).
  - By contrast, `Cam2_Queue` vs. `Approach1_Queue` persistence skill differences straddle zero for all models (`diff = -0.0438` to `+0.0459`, 95% CIs include `0`), and `LSTM_6Node_matched` fails to beat Persistence on `Cam1_Queue` (`+0.0035`, `p = 0.8855`).
- Relative to `TimeOfDay_Profile`, `Approach1_Queue` achieves lower raw MAE (`0.0421–0.0428`) due to variance cancellation from averaging two streams, so its diurnal skill (`+0.540` to `+0.548`) exceeds or matches `Cam1_Queue` (`+0.419` to `+0.535`).

### 2.4 `RQ1c`: Per-Target Cross-Camera Spatial Ablation (`XGBoost_6Cam` vs. `XGBoost_OwnCam`, Holm `m = 7`)
From `results/camera_targets/rq1c_cross_camera_ablation.csv`:
- **`OOF_plus_Test_26d` (primary multi-day check):** `Cam2_Queue` shows **`significant but small`** gain (`0.04076` vs `0.04468`, `diff = -0.00393`, CI `[-0.00696, -0.00142]`, `Holm p = 0.0056`). All other 6 targets (`Cam1_Queue`, `Approach1_Queue`, `Cam3_Queue`, `Cam4_Queue`, `Cam5_Queue`, `Cam6_Queue`) are **`inconclusive`** (`Holm p >= 0.312`).
- **Stratum Instability (`verdict_changes_across_strata = True` for 5 of 7 targets):** On `OOF_Folds4_5_8d`, `Cam2_Queue` (`-0.00986`, `p = 0.0014`) and `Cam3_Queue` (`-0.01104`, `p = 0.0014`) are `significantly better`, while on **`Test_6d`**, `Cam3_Queue` flips sign to **`significantly worse`** (`+0.01145`, `p = 0.0014`) and all other 6 targets are `inconclusive`. Thus cross-camera features provide no robust, transferable benefit across targets and strata.

---

## 3. Part F & `v6`: Detector Calibration Overlap, Non-Circular Audit & Fallback Inference (`RQ3`)

**Sources:** `results/fault_injection/detector_calibration_thresholds.csv`, `results/fault_injection/detector_9d_never_calibrated.csv`, `results/fault_injection/detector_performance.csv`, `results/fault_injection/detector_false_alarms.csv`, `results/fault_injection/false_alarm_mae_cost.csv`, `results/fault_injection/fallback_inference_oof20d.csv`, `results/fault_injection/dec08_real_fault_reevaluation.csv`.

### 3.1 Calibration Overlap Accounting & Stratum Labeling Discipline
- `TRAIN_28` (`28` days: `2020-09-12..2020-11-22`) overlaps **`14` of the `20` `OOF_20d` days** (`2020-10-01..10`, `2020-11-16..18`, `2020-11-22`). Inside Part F, `OOF_20d` did not use `TRAIN_28`; each CV fold `k` (`1..5`) calibrated strictly on earlier expanding `f.train_dates` (`13..29` days, zero self-overlap with `f.val_dates`, though Fold 5 included `2020-11-23` from `Val_6d`).
- Accordingly, all detector reporting observes strict labels:
  - **`Never_Calibrated_9d` (`Val_6d` `2020-11-23..28` + `Clean_Test_3d` `2020-12-15, 17, 18` under frozen `Train_28d` thresholds):** **non-circular headline** (0 overlap between `Train_28d` and any evaluated day).
  - **`Clean_Test_3d` (`Dec 15, 17, 18`) / `Val_6d` (`Nov 23..28`):** subsets of the `9`-day non-circular set.
  - **`OOF_20d` (`n = 20`):** **per-fold out-of-sample, pooled (secondary)**.
  - **`D1_run_length` `freeze` delay (`298.0s`) and `D2_range_zero` `stuck_zero` delay (`29.0s`):** **by construction** (equal to fixed `300s` run-length threshold minus `2`, and Train-calibrated `k_zero_cal=30` minus `1`).

### 3.2 Non-Circular Detector Performance & Clean-Day False Alarms (`Never_Calibrated_9d` Headline)

**False-Alarm Rates per Camera-Day vs. Pre-Registered `<= 10%` Budget (Day-Block 95% CIs):**

| Detector | `Never_Calibrated_9d` (`n=9`, 108 cam-d) | `Val_6d` Subset (`n=6`, 72 cam-d) | `Clean_Test_3d` Subset (`n=3`, 36 cam-d) | `OOF_20d` Secondary (`n=20`, 240 cam-d) | `9d` Budget (`<= 10%`) |
|---|---:|---:|---:|---:|---|
| `D1_run_length` | `0.00%` `[0.00%, 0.00%]` (`0`) | `0.00%` `[0.00%, 0.00%]` | `0.00%` `[0.00%, 0.00%]` | `0.00%` (`0`) | **Met** |
| `D2_range_zero` | `0.00%` `[0.00%, 0.00%]` (`0`) | `0.00%` `[0.00%, 0.00%]` | `0.00%` `[0.00%, 0.00%]` | `0.00%` (`0`) | **Met** |
| `D4_pair_divergence` | `3.70%` `[0.00%, 11.11%]` (`4`) | `5.56%` `[0.00%, 16.67%]` (`2020-11-27`) | `0.00%` `[0.00%, 0.00%]` | `5.83%` (`14`) | **Met** |
| `D3_rolling_var` | **`12.04%`** `[7.41%, 17.59%]` (`13`) | `8.33%` `[4.17%, 12.50%]` | **`19.44%`** `[8.33%, 25.00%]` (`7`) | `5.42%` (`13`) | **EXCEEDED on `9d`** |
| `OR_Combo` | **`15.74%`** `[8.33%, 24.07%]` (`17`) | **`13.89%`** `[5.56%, 25.00%]` | **`19.44%`** `[8.33%, 25.00%]` (`7`) | **`11.25%`** (`27`) | **EXCEEDED on `9d`** |

- **Clean Test `7` False-Alarm Spread (`D3_rolling_var` / `OR_Combo`):** Not caused by a single anomalous day. Spread across **all 3 Clean Test days**: `2020-12-15` (`3`: `QueueDensity5` `70s @ 21:48:35`, `StopDensity1` `4s @ 07:04:03`, `StopDensity5` `523s @ 07:06:04`), `2020-12-17` (`3`: `QueueDensity5` `16s @ 21:39:42`, `StopDensity1` `12s @ 07:06:39`, `StopDensity5` `425s @ 07:08:55`), and `2020-12-18` (`1`: `StopDensity5` `10s @ 07:31:42`).
- **False-Alarm Downstream MAE Cost (`F6`):** On fault-free days under `OR_Combo`, worst-case MAE shift is **`+0.000045` (`+4.53e-5`)** on `OOF_20d` (`0.04560` control) and **`+0.0000013` (`+1.26e-6`)** on `Clean_Test_3d` (`0.02901` control).

**Detection Rate & Median (IQR) Delay on `Never_Calibrated_9d` (Non-Circular Headline):**

| Fault Type | `OR_Combo` Rate (`9d`) | `OR_Combo` Delay Med (IQR) s | Primary Active Detectors (`9d` Rate, Med / IQR Delay s) |
|---|---:|---:|---|
| `dropout` | `1.000` | `0.0` (`0.0`) | `D2_range_zero` (`1.000`, `0.0 / 0.0`) |
| `freeze` | `1.000` | `115.0` (`11.0`) | `D3_rolling_var` (`1.000`, `115.0 / 11.0`, empirical); `D1_run_length` (`1.000`, `298.0 / 0.0`, **by construction**) |
| `stuck_zero` | `1.000` | `29.0` (`0.0`) | `D2_range_zero` (`1.000`, `29.0 / 0.0`, **by construction**); `D3` (`1.000`, `119.0 / 0.0`); `D1` (`1.000`, `299.0 / 0.0`); `D4` (`0.349`, `306.0`) |
| `noise` | `1.000` | `1.0` (`2.0`) | `D2_range_zero` (`1.000`, `1.0 / 2.0`); `D3_rolling_var` (`1.000`, `5.0 / 5.0`); `D4` (`0.611`, `237.0`) |
| `spike` | `0.843` | `391.0` (`1233.0`) | `D2_range_zero` (`0.843`, `391.0 / 1233.0`); `D3_rolling_var` (`0.044`, `17872.0`) |
| `drift` | `0.398` | `7178.0` (`7267.25`) | `D2_range_zero` (`0.388`, `7289.0`, only when value `> 1.0`); `D4_pair_divergence` (`0.020`, `2299.5`) |

*(Subset consistency: on `Val_6d` vs. `Clean_Test_3d`, `OR_Combo` rates are `1.000/1.000` for `freeze`/`dropout`/`stuck_zero`/`noise`, `0.827/0.873` for `spike`, and `0.369/0.457` for `drift`.)*

### 3.3 Causal Fallback Comparison by Fault Type (`OOF_20d`, Holm `m = 6`)
From `results/fault_injection/fallback_inference_oof20d.csv` (Control MAE `= 0.04560`; models never retuned per fault):

| Fault Group | Comparison (`S1` vs `S2`) | MAE `S1` vs `S2` | Diff `S1 - S2` (95% CI) | Holm `p` | Recovery Fraction (CI) | Verdict |
|---|---|---:|---:|---:|---:|---|
| **`ALL_FAULTS`** | `last_known_good` vs `none` | `0.05582` vs `0.05733` | `-0.00151` `[-0.00280, -0.00027]` | `0.0480` | `12.8%` `[2.4%, 23.3%]` | `significant but small` |
| **`ALL_FAULTS`** | `paired_fallback` vs `none` | `0.05635` vs `0.05733` | `-0.00098` `[-0.00164, -0.00025]` | `0.0440` | `8.3%` `[2.1%, 13.9%]` | `practically equivalent` |
| **`ALL_FAULTS`** | `switch_own_app` vs `none` | `0.05631` vs `0.05733` | `-0.00102` `[-0.00168, -0.00028]` | `0.0440` | `8.7%` `[2.4%, 14.2%]` | `practically equivalent` |
| **`ALL_FAULTS`** | `switch_tod_profile` vs `none` | `0.06329` vs `0.05733` | **`+0.00597`** `[+0.00340, +0.00882]` | `0.0012` | `-50.8%` `[-72.8%, -30.5%]` | **`significantly worse`** |
| **`dropout`** | `last_known_good` vs `none` | `0.05482` vs `0.07089` | **`-0.01607`** `[-0.02245, -0.00984]` | `0.0012` | **`63.5%`** `[46.6%, 75.9%]` | **`significantly better`** |
| **`dropout`** | `paired_fallback` vs `none` | `0.06145` vs `0.07089` | `-0.00944` `[-0.01275, -0.00629]` | `0.0012` | `37.3%` `[30.8%, 42.1%]` | `significantly better` |
| **`stuck_zero`** | `paired_fallback` vs `none` | `0.06074` vs `0.07594` | **`-0.01520`** `[-0.02131, -0.00815]` | `0.0012` | **`50.1%`** `[34.9%, 59.4%]` | **`significantly better`** (`switch_own_app` `50.2%`) |
| **`stuck_zero`** | `last_known_good` vs `none` | `0.07598` vs `0.07594` | `+0.00004` `[-0.00007, +0.00015]` | `0.8483` | `-0.1%` `[-0.5%, +0.2%]` | `practically equivalent` (holds pre-trigger `0.0`) |
| **`freeze`** | `paired_fallback` vs `none` | `0.06139` vs `0.05482` | **`+0.00657`** `[+0.00287, +0.01009]` | `0.0030` | `-71.2%` `[-147.2%, -24.0%]` | **`significantly worse`** (`switch_tod` `-174.8%`, **CI low clipped at `[-2.0, -0.88]`**) |
| **`freeze`** | `last_known_good` vs `none` | `0.05482` vs `0.05482` | `-0.0000005` `[-1.4e-6, +1.8e-7]` | `0.4332` | `0.0%` | `practically equivalent` |
| **`drift`** | All 4 fallbacks vs `none` | `0.04927–0.04997` vs `0.04928` | `-3e-6` to `+0.00069` | `>= 0.036` | `<= +0.1%` to `-18.8%` | `practically equivalent` |
| **`noise`** | `paired` / `lkg` / `tod` vs `none` | `0.05768` / `0.05933` / `0.07058` vs `0.04573` | **`+0.01195` to `+0.02484`** | `0.0012` | **`undefined (degradation ~ 0)`** (`none-ctrl ≈ 1.3e-4`; **CI bounds clipped at `[-2.0, -2.0]`**) | **`significantly worse`** |
| **`spike`** | All 4 fallbacks vs `none` | `0.04561–0.04565` vs `0.04560` | `+0.00001` to `+0.00005` | `1.0000` | **`undefined (degradation ~ 0)`** (`none-ctrl ≈ 4.2e-6`; **CI bounds clipped low at `-2.0`**) | `practically equivalent` |

### 3.4 Real-Fault Re-Evaluation: `2020-12-08` (Kept Strictly Separate, `n = 1` Day)
From `results/fault_injection/dec08_real_fault_reevaluation.csv` (Train_28d-calibrated `OR_Combo` flags `53,882s` on `QueueDensity6`):
- **Protocol X `XGBoost_6Cam` (`68` features, `Dec_08_Only`, `n = 1` day / `48` origins):** `mae_original = 0.03170`, `mae_paired_fallback = 0.03162`, `diff = -0.000086` (non-independent origin-level CI `[-0.00116, +0.00080]`, spanning zero). On `Valid_4_Days` (`n = 4` days): `0.02969 -> 0.02967` (`diff = -0.000021`).
- **Protocol X `XGBoost_Exp_B_App1_App2` (`28` features):** `0.03629` unchanged (`diff = 0.0`, Approach 3 excluded).
- **Superseded Historical Reference:** Earlier Stage 2.7.2 (`38`-feature model) reported `Dec 08` MAE `0.03913 -> 0.03793` (`7.25% -> 7.02%` WMAPE). That earlier improvement is **not supported** by the current Protocol X `XGBoost_6Cam` model (`diff = -0.000086`).

---

## 4. Part C Cleanup: `P6 N=24` Replay & Exploratory Conformal Intervals

### 4.1 `C1`: Post-Hoc `P6 N=24` Replay vs. Logged Results (`Holm m = 2`)
Sources: `results/inference_v2/tuning_sensitivity_n24.csv`, `results/inference_v4/p6_n24_pairwise_verdicts.csv`, `results/inference_v4/p6_n24_predictions.parquet`.
- **Mandatory Missing-Predictions & Replay Mismatch Disclosure:** Raw per-origin predictions from the earlier `N=24` sweep were never saved in `results/inference_v2/`. Replaying logged winning modal configs (`XGB_Exp_B` `max_depth=4, n_estimators=150->250`, `GRU` `median_epoch=41`, `LSTM` `median_epoch=33`) produced the following `Test_6d` MAEs vs. logged `tuning_sensitivity_n24.csv` values:
  - `XGBoost_Exp_B_App1_App2`: **replayed** `0.03117` ens (`0.03184 ± 0.00030` seed mean) vs. **logged** `0.03135` ens (`0.03212 ± 0.00043`), offset `-0.00018` ens.
  - `GRU_6Node_matched`: **replayed** `0.04188` ens (`0.04469 ± 0.00322` seed mean) vs. **logged** `0.03860` ens (`0.04291 ± 0.00216`), offset **`+0.00328`** ens.
  - `LSTM_6Node_matched`: **replayed** `0.03539` ens (`0.03769 ± 0.00331` seed mean) vs. **logged** `0.03688` ens (`0.03986 ± 0.00622`), offset `-0.00149` ens.
  - Consequently, the earlier claim that *"at `N=24`, `GRU_6Node_matched` closes much of the gap"* is marked **not reproduced** under fixed-epoch replay.
- **Reproducible Replay Pairwise Verdicts vs. `XGBoost_Exp_B_N24`:**
  - `GRU_6Node_matched_N24`: **`significantly worse`** on `OOF_plus_Test_26d` (`diff = +0.00780`, CI `[+0.00499, +0.01133]`, `Holm p = 0.0004`) and `Test_6d` (`+0.01071`, `Holm p = 0.0012`); **`significant but small`** on `OOF_Folds4_5_8d` (`+0.00487`, `Holm p = 0.0032`).
  - `LSTM_6Node_matched_N24`: **`inconclusive`** across all 3 strata (`26d`: `+0.00118`, CI `[-0.00103, +0.00369]`, `p = 0.310`; `Folds 4–5`: `-0.00008`, `p = 0.961`; `Test_6d`: `+0.00422`, `p = 0.264`).

### 4.2 `C4`: Exploratory Split-Conformal Intervals (`alpha = 0.10`, Nominal `90%`)
Source: `results/inference_v4/split_conformal_summary.csv` (calibrated strictly on `960` `OOF_20d` residuals per horizon from `Train+Val`):
- **Clean Canonical Test (`Full_Test_6d`, `288` origins / `Clean_Test_3d`, `144` origins):**
  - `SARIMA`: half-widths `0.0699..0.1256` (`15–60m`), coverage `93.4%–94.4%` (`Full_Test_6d`) and `93.1%–95.1%` (`Clean_Test_3d`).
  - `LSTM_6Node_matched`: half-widths `0.0752..0.1156`, coverage `93.1%–94.4%` (`Full_Test_6d`) and `96.5%–99.3%` (`Clean_Test_3d`).
  - `XGBoost_6Cam`: half-widths `0.0764..0.1251`, coverage `97.6%–99.0%` (`Full_Test_6d`) and `98.6%` (`Clean_Test_3d`).
- **Under Injected `3h 12:00 single_cam` Faults (`XGBoost_6Cam`, `Clean_Test_3d`):** Under unmitigated `none`, empirical coverage falls below nominal `90%` for `dropout` (`72.2%–86.8%`), `stuck_zero` (`70.8%–75.7%`), and `freeze` (`88.9%–89.6%`); `paired_fallback` restores nominal coverage for `dropout` (`92.4%–95.8%`) and `freeze` (`92.4%–95.8%`), and partially restores `stuck_zero` (`80.6%–88.2%`). Coverage remains conservative for `drift`, `noise`, and `spike` (`>= 91.0%`).

---

## 5. Limitations
1. **Single-intersection COVID-era sample:** All findings come from one 3-approach intersection over `40` non-consecutive days (`Sep–Dec 2020`); transfer to other intersections, regimes, or seasons is untested.
2. **Train-only calibration horizon (`28` days):** Out-of-sample `D3_rolling_var` (`12.04%` `9d`, `19.44%` `Clean_Test_3d`) and `OR_Combo` (`15.74%` `9d`) exceeded the pre-registered `10%` clean false-alarm budget because global thresholds learned on `28` Train days were too tight for December early-morning/late-evening quiet periods.
3. **Synthetic vs. real failure modes:** Synthetic 1s injections (`freeze`, `dropout`, `stuck_zero`, `+0.20` `drift`, `3x SD` `noise`, `1% +0.30` `spike`) test isolated rules and do not exhaust real-world CCTV/compression failures; only `3` real freeze days (`Dec 08, 16, 19`) exist (`1` single-camera fallback day) and are never pooled with synthetic results.
4. **Fractional design (`54 / 216` cells) and `n = 3` clean Test days:** Duration and onset effects outside the 54-cell design remain untested, and `Clean_Test_3d` (`n = 3`) is post-hoc and low power.
5. **Pre-audit Test visibility:** The `6` Test days were seen prior to A1 locking (`selection_lock.json`), preserving Test-era awareness as a residual threat to strict confirmability despite subsequent locked CV selection.
6. **15-minute averaging masks 1s zero-mean noise:** Zero-mean Gaussian 1s `noise` (`3x SD`) is smoothed out before feature assembly (`none` MAE `0.04573` vs `0.04560` control), causing aggressive detector-triggered fallback substitutions to degrade forecasts instead of helping.
