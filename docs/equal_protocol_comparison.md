# Equal-Protocol Comparison & Statistical Inference Report (A2 + A4)

**Pre-Registered Plan:** [`analysis_plan.json`](../analysis_plan.json) committed at git hash **`7ab6149`** (`7ab6149e97dff23bdaaa3df70500bbb1d411366b`) **prior to all experiment runs and inference outputs**.  
**Lock & Role Disclosure:** The A1 model-selection lock ([`selection_lock.json`](../selection_lock.json), commit `da0b93d`, locked winner `SARIMA`) remains byte-identical and unmodified. All Test results below are **descriptive/confirmatory, not used for selection**.

---

## 1. Equal-Protocol Matrix: What Is Identical vs. What Remains Different

| Experimental Dimension | Prior Unequal Benchmark (`eval_20261214_002821_b3e854`) | New Protocol X ("Equal Refit", Primary) | New Protocol Y ("Equal Train-Only", Secondary) |
|---|---|---|---|
| **Training Days / Rows** | `XGB/RF/SARIMA`: `34d` (`1,632` rows); DL: `28d` (`1,344` rows) | **Identical for all models:** `34d` (`1,632` rows; `2,040` interim for SARIMA) in final refit; expanding `13..29d` in 5-fold CV | **Identical for all models:** `28d` (`1,344` rows) training; `6d` (`288` rows) validation |
| **Feature Scope (Matched Set)** | `XGB` had `roll_{mean,std}_{4,8}` + `cal`; DL lacked rolling stats and only concatenated `cal` at head | **Identical `68` cols** for `XGBoost_6Cam`, `GRU_6Node_matched`, `LSTM_6Node_matched`, `GCN_GRU_6Node_matched` (12 camera lags `0..4` + 4 rolling stats + 4 calendar cols); `native` DL preserves `T=5` + head `cal` for direct ablation | Same **identical `68` cols** for `XGBoost_6Cam` and all `matched` DL variants |
| **Tuning Budget & Objective** | `XGB/RF`: `3` fixed configs/horizon (`Train->Val`); DL: `0` tuning trials; `SARIMA`: fixed | **Identical `N=6` random-search trials** (`sampler_seed=42`) minimizing unified 4-horizon MAE on inner CV (`2d` inner val, `1d` inner gap); `SARIMA` & baselines fixed | **Identical `N=6` random-search trials** minimizing unified 4-horizon MAE on `6d` Val |
| **Early Stopping vs. Refit** | `XGB/RF`: refit on `34d`; DL: `28d` stopped on `Val` | **Zero Val/Test leakage at refit:** DL refits on all `34d` for fixed **median CV `best_epoch`** (`XGB/RF` refit on `34d`) | **Identical:** all models trained on `28d` (`Train` only); DL checkpoints at `Val` best epoch |
| **Random Seeds** | `XGB/RF`: `1` seed (`42`); DL: `3` seeds (`42, 100, 2024`) | **Identical `5` seeds** (`[42, 100, 2024, 7, 13]`) across all stochastic models (`XGBoost*`, `RF`, all DL) | **Identical `5` seeds** across all stochastic models |
| **Evaluation Origins** | `288` Test origins | **Identical `960` OOF CV origins (`20d`) + `288` Test origins (`6d`) = `1,248` (`26d`)** | **Identical `288` Test origins (`6d`)** |
| **Remaining Structural Differences** | — | **Model architecture & parameterization:** 4 separate per-horizon trees (`XGB/RF`) vs. 1 joint 4-output neural network (`L1Loss`, `AdamW`) vs. univariate Gaussian MLE (`SARIMAX`); correlation adjacency $\hat{A}$ in `GCN_GRU` vs. learned gating | Same inherent model-family structural differences |

---

## 2. Step 2: GCN Identity-Adjacency Sanity Gate Result

Verified in [`COMPARISON_AUDIT.md`](../COMPARISON_AUDIT.md) Section 3 across 5 expanding Train+Val CV folds × 5 seeds (`[42, 100, 2024, 7, 13]`):

- **Outcome:** **PASS (`|ΔMAE| = 0.0 < GRU seed SD = 0.003081`, max single `(fold, seed)` difference = `0.0`).**
- `GRU_Only_6Node_Gate` mean CV MAE = `0.057158` (`seed SD = 0.003081`); `GCN_GRU_6Node_IdentityGate` mean CV MAE = `0.057158`.
- **Verified GCN Properties:** `1` GCN layer (`gcn_lin: Linear(2 -> 16)`), **no residual/skip path**, raw Pearson correlation min on 6-Node Train = `-0.154243` **clipped to `0.0`** (`negative_weights_clipped_to_zero = True`), symmetric normalisation $D^{-1/2}\tilde{A}D^{-1/2}$ with self-loops `1.0` yielding entry range `[0.0000, 0.4701]` (diagonal `0.3357..0.4701`).

---

## 3. Protocol X vs. Protocol Y Results & Old-vs-New Comparison

### 3A. Old Unequal vs. New Equal-Protocol Headline Results (`Test_6d`, `288` Origins)

*(All Test values are **descriptive/confirmatory, not used for selection**. Individual-seed mean ± `seed_mae_std` from `results/equal_protocol/equal_protocol_summary.csv`; seed-averaged ensemble `mae_seed_avg` in Section 4.)*

| Model | Old Reported MAE (`1`/`3` seeds, unequal) | Protocol X MAE (Mean ± Seed SD, `34d` equal refit) | Protocol Y MAE (Mean ± Seed SD, `28d` train-only) | Protocol X − Old MAE |
|---|---:|---:|---:|---:|
| `XGBoost_6Cam` | *Not tested* | **`0.0314 ± 0.0007`** | **`0.0353 ± 0.0005`** | — |
| `XGBoost_Exp_B_App1_App2` | `0.0308` (`1` seed) | `0.0315 ± 0.0002` | `0.0378 ± 0.0009` | `+0.0007` |
| `XGBoost_Exp_A_App1` | `0.0314` (`1` seed) | `0.0320 ± 0.0002` | `0.0401 ± 0.0005` | `+0.0006` |
| `RandomForest` | `0.0357` (`1` seed) | `0.0364 ± 0.0004` | `0.0382 ± 0.0003` | `+0.0007` |
| `LSTM_6Node_matched` | *Not tested* (`0.0550` native) | **`0.0377 ± 0.0033`** | `0.0484 ± 0.0040` | **`-0.0173` vs old native** |
| `SARIMA` | `0.0394` (`1` run) | `0.0394` (`34d` fit) | `0.0420` (`28d` fit) | `0.0000` |
| `GCN_GRU_6Node_matched` | *Not tested* (`0.0597` native) | **`0.0447 ± 0.0066`** | `0.0503 ± 0.0036` | **`-0.0150` vs old native** |
| `Persistence` | `0.0464` | `0.0464` | `0.0464` | `0.0000` |
| `GRU_6Node_native` | `0.0548 ± 0.0049` (`3` seeds) | `0.0469 ± 0.0041` | `0.0514 ± 0.0033` | `-0.0079` |
| `LSTM_6Node_native` | `0.0550 ± 0.0021` (`3` seeds) | `0.0481 ± 0.0035` | `0.0521 ± 0.0038` | `-0.0069` |
| `GRU_6Node_matched` | *Not tested* (`0.0548` native) | `0.0510 ± 0.0032` | `0.0453 ± 0.0022` | `-0.0038` vs old native |
| `GCN_GRU_6Node_native` | `0.0597 ± 0.0021` (`3` seeds) | `0.0530 ± 0.0042` | `0.0554 ± 0.0024` | `-0.0067` |
| `TimeOfDay_Profile` | *Not tested* | `0.0753` (`34d` fit) | `0.0768` (`28d` fit) | — |

### 3B. Key Findings Under Equal Protocols (X & Y)

1. **Equalizing training data (`28d` -> `34d`) and engineered features (`68` matched features) transforms DL performance:** Previously, native `LSTM_6Node` (`0.0550`) and `GCN_GRU_6Node` (`0.0597`) trailed `Persistence` (`0.0464`) on `Full_Test_6d`. Under Protocol X with matched 68 features and 34-day refits, `LSTM_6Node_matched` drops by `-0.0173` MAE to **`0.0377 ± 0.0033`** (ensemble `0.0354`), beating `SARIMA` (`0.0394`) and `Persistence` (`0.0464`), and `GCN_GRU_6Node_matched` drops by `-0.0150` MAE to **`0.0447 ± 0.0066`** (ensemble `0.0409`).
2. **Protocol Y ("equal train-only", `28` days) hurts tree models heavily too:** Restricting `XGBoost_Exp_B` to `28d` raises its Test MAE from `0.0315` to **`0.0378`**, nearly tying `RandomForest` (`0.0382`). Meanwhile `GRU_6Node_matched` improves slightly under Protocol Y Val early stopping (`0.0453`) relative to Protocol X's fixed median CV epoch (`0.0510`) — cause of that GRU epoch sensitivity is **cause untested**.
3. **Seed stochasticity differs by an order of magnitude:** Across `5` seeds, `XGBoost_Exp_B` (`0.0002` SD) and `RandomForest` (`0.0004` SD) are highly stable, whereas DL seed SD is `10×–30×` larger (`0.0032` to `0.0066`).
4. **Exploratory Learning Curve (`results/equal_protocol/learning_curve_exploratory.csv`, `14/21/28/34` days -> Test `288` origins):**
   - `XGBoost_Exp_B_App1_App2`: `0.0623 (14d) -> 0.0513 (21d) -> 0.0381 (28d) -> 0.0313 (34d)` (`-0.0310` total, `-0.0068` from `28d -> 34d`).
   - `GRU_6Node_matched`: `0.1031 (14d) -> 0.0802 (21d) -> 0.0514 (28d) -> 0.0427 (34d)` (`-0.0604` total, `-0.0087` from `28d -> 34d`).
   - `GCN_GRU_6Node_matched`: `0.0789 (14d) -> 0.0646 (21d) -> 0.0498 (28d) -> 0.0447 (34d)` (`-0.0342` total, `-0.0051` from `28d -> 34d`).
   Both families gain substantially from adding days `29–34` (`Nov 23–28`, immediately preceding December Test); the prior assertion that tree models uniquely benefit from extra data is **not supported**.

---

## 4. Statistical Inference: Per-Model Day-Block CIs & Pairwise Tests (A4)

Inference uses **seed-averaged predictions** across all 5 seeds per `(model, origin, horizon)`. Resampling is strictly at the **whole calendar day** level (`10,000` replicates, `seed=42`, `delta_min = 0.0020` MAE).

- **Effective Sample Sizes (Distinct Days):** `Protocol_X_OOF_plus_Test_26d` (**primary inference sample**, `n = 26` distinct days, `1,248` origins); `Protocol_X_OOF_20d` (`n = 20` days, `960` origins); `Protocol_X_Test_6d` / `Protocol_Y_Test_6d` (`n = 6` days, `288` origins); `Protocol_X_Clean_3d` (`n = 3` post-hoc clean Test days, `144` origins — extremely low power and wide intervals).
- **Autocorrelation Check:** Lag-1 autocorrelation of per-origin loss differentials ranges from **`ρ₁ = 0.54` to `0.96`** (`median ~0.71`), proving rows within a day are strongly correlated and naive row-level confidence intervals would severely understate variance.

### 4A. Per-Model Uncertainty (`Protocol_X_OOF_plus_Test_26d`, `n = 26` Days, and `Protocol_X_Test_6d`, `n = 6` Days)

| Model | OOF+Test 26d Ensemble MAE | 26d Day-Block 95% CI | 26d Stationary Boot 95% CI | CV Fold SD (`5` folds) | Test 6d Ensemble MAE | Test 6d Day-Block 95% CI | Clean 3d Day-Block 95% CI |
|---|---:|---|---|---:|---:|---|---|
| `XGBoost_Exp_B_App1_App2` | **`0.0410`** | `[0.0361, 0.0463]` | `[0.0350, 0.0473]` | `0.0094` | `0.0314` | `[0.0277, 0.0350]` | `[0.0255, 0.0373]` |
| `SARIMA` | `0.0421` | `[0.0373, 0.0473]` | `[0.0361, 0.0485]` | `0.0115` | `0.0394` | `[0.0344, 0.0455]` | `[0.0350, 0.0529]` |
| `XGBoost_Exp_A_App1` | `0.0425` | `[0.0371, 0.0481]` | `[0.0358, 0.0492]` | `0.0108` | `0.0319` | `[0.0268, 0.0367]` | `[0.0280, 0.0389]` |
| `RandomForest` | `0.0428` | `[0.0377, 0.0482]` | `[0.0372, 0.0483]` | `0.0100` | `0.0362` | `[0.0312, 0.0414]` | `[0.0269, 0.0378]` |
| `XGBoost_6Cam` | `0.0428` | `[0.0370, 0.0488]` | `[0.0363, 0.0491]` | `0.0106` | **`0.0307`** | `[0.0273, 0.0338]` | `[0.0236, 0.0360]` |
| `LSTM_6Node_matched` | `0.0428` | `[0.0377, 0.0485]` | `[0.0368, 0.0490]` | `0.0096` | `0.0354` | `[0.0278, 0.0445]` | `[0.0228, 0.0357]` |
| `LSTM_6Node_native` | `0.0456` | `[0.0411, 0.0506]` | `[0.0402, 0.0511]` | `0.0089` | `0.0440` | `[0.0369, 0.0520]` | `[0.0327, 0.0424]` |
| `GRU_6Node_matched` | `0.0465` | `[0.0413, 0.0524]` | `[0.0413, 0.0524]` | `0.0069` | `0.0474` | `[0.0340, 0.0627]` | `[0.0290, 0.0363]` |
| `Persistence` | `0.0466` | `[0.0403, 0.0525]` | `[0.0395, 0.0537]` | `0.0125` | `0.0464` | `[0.0278, 0.0575]` | `[0.0513, 0.0538]` |
| `GCN_GRU_6Node_matched` | `0.0468` | `[0.0413, 0.0530]` | `[0.0404, 0.0535]` | `0.0110` | `0.0409` | `[0.0321, 0.0519]` | `[0.0335, 0.0396]` |
| `GRU_6Node_native` | `0.0473` | `[0.0424, 0.0529]` | `[0.0414, 0.0536]` | `0.0092` | `0.0436` | `[0.0350, 0.0555]` | `[0.0353, 0.0415]` |
| `GCN_GRU_6Node_native` | `0.0534` | `[0.0480, 0.0592]` | `[0.0473, 0.0599]` | `0.0088` | `0.0507` | `[0.0390, 0.0624]` | `[0.0426, 0.0576]` |
| `TimeOfDay_Profile` | `0.0931` | `[0.0811, 0.1061]` | `[0.0802, 0.1059]` | `0.0185` | `0.0753` | `[0.0618, 0.0895]` | `[0.0516, 0.1003]` |

### 4B. Pre-Specified Pairwise Comparisons (`Protocol_X_OOF_plus_Test_26d`, `n = 26` Days, Holm-Bonferroni Across `34` Pairs)

| Model 1 vs. Model 2 | MAE Diff (`M1 − M2`) | 95% Day-Block CI | P(`M1 < M2`) | `raw_p_boot` | `holm_p_boot` | `DM_HLN` (`holm_p_dm`) | `wilcox_p` | Verdict (`δ = 0.0020`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `XGB_Exp_B` vs `XGB_Exp_A` | `-0.00149` | `[-0.00275, -0.00034]` | `0.995` | `0.0100` | `0.1700` | `-2.82` (`0.0791`) | `0.0140` | **inconclusive** |
| `XGB_Exp_B` vs `XGB_6Cam` | `-0.00174` | `[-0.00424, +0.00044]` | `0.935` | `0.1294` | `1.0000` | `-1.69` (`0.7372`) | `0.5153` | **inconclusive** |
| `XGB_Exp_B` vs `GRU_6Node_native` | `-0.00629` | `[-0.01004, -0.00287]` | `1.000` | `0.0004` | `0.0080` | `-4.18` (`0.0006`) | `0.0008` | **significantly better (`M1`)** |
| `XGB_Exp_B` vs `GRU_6Node_matched` | `-0.00549` | `[-0.01029, -0.00158]` | `0.999` | `0.0020` | `0.0380` | `-3.37` (`0.0138`) | `0.0073` | **significantly better (`M1`)** |
| `XGB_Exp_B` vs `GCN_GRU_native` | `-0.01240` | `[-0.01644, -0.00870]` | `1.000` | `0.0002` | `0.0068` | `-6.83` (`<1e-9`) | `<1e-6` | **significantly better (`M1`)** |
| `XGB_Exp_B` vs `GCN_GRU_matched` | `-0.00581` | `[-0.00866, -0.00325]` | `1.000` | `0.0002` | `0.0068` | `-4.31` (`0.0004`) | `6e-5` | **significantly better (`M1`)** |
| `GRU_6Node_native` vs `GCN_GRU_native` | `-0.00610` | `[-0.00850, -0.00388]` | `1.000` | `0.0002` | `0.0068` | `-5.45` (`1e-6`) | `1.3e-5` | **significantly better (`M1`)** |
| `GRU_6Node_matched` vs `GCN_GRU_matched` | `-0.00032` | `[-0.00378, +0.00385]` | `0.588` | `0.8249` | `1.0000` | `-0.26` (`1.0000`) | `0.2687` | **inconclusive** |
| `GRU_6Node_native` vs `LSTM_6Node_native` | `+0.00173` | `[-0.00004, +0.00364]` | `0.029` | `0.0584` | `0.7591` | `+2.49` (`0.1688`) | `0.1227` | **inconclusive** |
| `GRU_6Node_matched` vs `LSTM_6Node_matched` | `+0.00368` | `[+0.00049, +0.00740]` | `0.011` | `0.0216` | `0.3456` | `+3.24` (`0.0207`) | `0.0176` | **inconclusive** |
| `XGB_Exp_B` vs `SARIMA` | `-0.00106` | `[-0.00458, +0.00237]` | `0.729` | `0.5423` | `1.0000` | `-0.67` (`1.0000`) | `0.6171` | **inconclusive** |
| `XGB_Exp_B` vs `RandomForest` | `-0.00173` | `[-0.00436, +0.00059]` | `0.918` | `0.1636` | `1.0000` | `-1.90` (`0.6877`) | `0.2079` | **inconclusive** |
| `XGB_Exp_B` vs `Persistence` | `-0.00559` | `[-0.01032, -0.00066]` | `0.987` | `0.0260` | `0.3640` | `-2.81` (`0.0791`) | `0.0236` | **inconclusive** |
| `SARIMA` vs `Persistence` | `-0.00453` | `[-0.00802, -0.00070]` | `0.989` | `0.0222` | `0.3456` | `-3.68` (`0.0046`) | `0.0024` | **inconclusive** |
| `GCN_GRU_native` vs `Persistence` | `+0.00681` | `[+0.00250, +0.01116]` | `0.001` | `0.0026` | `0.0468` | `+2.71` (`0.0950`) | `0.0110` | **significantly better (`Persistence`)** |
| All `11` models vs `TimeOfDay_Profile` | `-0.0397 .. -0.0521` | Entire 95% CIs `< -0.029` | `1.000` | `0.0002` | `0.0068` | `<-9.3` (`0.0`) | `<5e-7` | **significantly better (`model_1`)** |

*(Full 170-row multi-regime table across `OOF_plus_Test_26d`, `OOF_20d`, `Test_6d`, `Clean_3d`, and `Protocol_Y_Test_6d` saved in `results/inference/pairwise_tests.csv`; skill CIs by horizon in `results/inference/skill_scores.csv`.)*

### 4C. Skill vs. `Persistence` and `TimeOfDay_Profile` (`Protocol_X_OOF_plus_Test_26d`, `n = 26` Days)

- **vs. `TimeOfDay_Profile` (`Mean_15_60m`):** Every model achieves large, statistically significant positive skill: `XGBoost_Exp_B` **`+0.559` (`95% CI [0.508, 0.604]`)**, `SARIMA` `+0.548 [0.473, 0.611]`, `LSTM_6Node_matched` `+0.540 [0.479, 0.593]`, `RandomForest` `+0.541 [0.480, 0.596]`, `XGBoost_6Cam` `+0.541 [0.485, 0.591]`, `GCN_GRU_6Node_matched` `+0.497 [0.424, 0.559]`.
- **vs. `Persistence` (`Mean_15_60m` & Horizon Trend):** Overall `Mean_15_60m` skill is modest because `Persistence` is strong at 15–30 minutes (and artificially near zero error on the `Dec 16` frozen day): `XGBoost_Exp_B` `+0.120 [0.015, 0.210]`, `SARIMA` `+0.097 [0.016, 0.164]`, `XGBoost_Exp_A` `+0.088 [-0.020, 0.180]`, `RandomForest` `+0.083 [-0.057, 0.191]`, `LSTM_6Node_matched` `+0.081 [-0.029, 0.175]`. At the **60-minute horizon (`target_h4`)**, positive skill vs. `Persistence` clearly emerges across top models (`XGBoost_6Cam` `+0.223 [0.105, 0.328]`, `XGBoost_Exp_B` `+0.213 [0.099, 0.306]`, `LSTM_6Node_matched` `+0.196 [0.094, 0.286]`, `SARIMA` `+0.156 [0.072, 0.225]`).

---

## 5. Honest Re-Assessment of Earlier Project Claims

| Earlier Claim | New Status | Evidence (`Protocol_X` + `A4 Inference`) |
|---|---|---|
| **"XGB outperforms GCN_GRU"** | **Supported** | `XGBoost_Exp_B` beats both `GCN_GRU_6Node_native` (`-0.0124`, `holm_p=0.0068`) and `GCN_GRU_6Node_matched` (`-0.0058`, `holm_p=0.0068`) significantly on `26d OOF+Test`, `20d OOF`, `6d Test`, and `Protocol Y`. Gap halves once features and protocols match. |
| **"Approach 2 features help (`Exp B > Exp A`)"** | **Inconclusive** | On `26d OOF+Test`, `Exp_B − Exp_A = -0.00149` (`95% CI [-0.00275, -0.00034]`, `holm_p_boot = 0.1700`, `holm_p_dm = 0.0791`); on `Test 6d`, `-0.00053` (`holm_p = 1.0`). Point estimate favors `Exp_B`, but significance fails Holm control. |
| **"6-node beats 3-node"** | **Untested (A2) / Inconclusive** | A2 constrained equal-protocol evaluation to 6-node DL variants (`analysis_plan.json`). In A1 CV (`34d`), `3-node` actually outperformed `6-node` on CV MAE (`0.0471` vs `0.0518` LSTM), and on `XGB_6Cam` vs `XGB_Exp_B` the difference is **inconclusive** (`26d` `holm_p = 1.0`). Cause/comparison under Protocol X/Y for 3-node DL is **cause untested**. |
| **"GCN over-smooths (`GRU > GCN_GRU`)"** | **Supported only for `native`; Inconclusive for `matched`** | Sanity gate passed (`0.0` diff for `I`). For `native` (no rolling stats), `GRU_6Node_native` beats `GCN_GRU_6Node_native` (`-0.0061`, `holm_p=0.0068`). Once matched (`68` features), `GRU_6Node_matched vs GCN_GRU_6Node_matched` is **`inconclusive`** (`26d` diff `-0.00032`, `holm_p = 1.0`), and `GCN_GRU_6Node_matched` slightly outperforms `GRU_6Node_matched` at `14–28d` learning curves and `6d` Test (`0.0409` vs `0.0474`). Deeper A3 ablations (`skip/depth/learned adj`) are **cause untested**. |

---

## 6. Methodological Limitations

1. **Single intersection, 40 non-consecutive days:** External validity to other intersections or cities is unverified.
2. **Test days seen prior to A1:** The 6 Test days (`Dec 08..19`) were inspected before A1/A2/A4 remediation; Test-only estimates carry exploratory history awareness.
3. **Post-hoc `Clean_Days_3d` / `Anomalous_Days_3d` partition:** Defined only after observing `Dec 08/16/19` raw sensor freezes and Test errors, and `n = 3` clean days yields wide confidence intervals and very low statistical power (`min Wilcoxon p = 0.25` for `n=3`).
4. **Small early CV folds:** Expanding Fold 1 trains on only `13` days (`624` rows, with `10` inner-train days = `480` rows), favoring simpler low-variance models (`SARIMA`, shallow trees) and inflating cross-fold variance (`CV Fold SD ≈ 0.007–0.012`).
5. **High intra-day loss autocorrelation (`ρ₁ ≈ 0.54–0.96`):** Row-level inference (`n = 288` or `n = 144`) is invalid; all CIs and primary significance tests therefore aggregate strictly over whole calendar days (`n = 26` / `20` / `6`).
6. **Reduced tuning budget (`N=6` trials, `5` seeds):** Necessary to complete CPU runs in ~48 minutes without cutting across protocols; wider hyperparameter tuning could shift DL or GBDT absolute scores (`cause untested`).
