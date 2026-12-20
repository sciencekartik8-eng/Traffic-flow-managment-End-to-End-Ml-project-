# Inference Patches (P1–P7), Gate Non-Vacuity (G), & GCN Ablation (A3) Report

**Pre-Registered Plans:**
- **`analysis_plan_v2.json`** committed at **`ef93d68`** (`ef93d68a7971d35d5dd275eb7dcc05fabe547910`) prior to `P1–P4` (`results/inference_v2/`) and `Part G`.
- **`analysis_plan_v3.json`** committed at **`1d9da50`** (`v2` vs `v3` diff: only version metadata and `revision_reason` documenting a `NameError` at `src/a3_gcn_ablation.py:615` before any `results/a3/` file was written; zero changes to variants, hyperparameters, seeds, strata, or Holm families).
- **Immutability & Role Disclosure:** `selection_lock.json` (`da0b93d`), `analysis_plan.json` (`7ab6149`), and `analysis_plan_v2.json` (`ef93d68`) remain **byte-identical**. All Test metrics are **descriptive/confirmatory, not used for selection**; Test days (`Dec 08–19`) were seen prior to A1, and the `Clean_Days_3d` / `Anomalous_Days_3d` split was defined post hoc.

---

## 1. Summary of Pre-Registered Inference Logic, Strata, & Families (P1–P3)

- **Explicit 4-Way Verdict Rule (`delta_min = 0.0020` MAE, `10,000` whole-day bootstrap replicates, `seed = 42`):**
  - `"practically equivalent"`: 95% day-block CI lies fully inside `[-0.0020, +0.0020]`.
  - `"significantly better"` / `"significantly worse"`: Holm-adjusted $p < 0.05$ **AND** 95% CI lies strictly outside `[-0.0020, +0.0020]` (`ci_high < -0.0020` or `ci_low > +0.0020`).
  - `"significant but small"`: Holm-adjusted $p < 0.05$ **AND** 95% CI overlaps `[-0.0020, +0.0020]`.
  - `"inconclusive"`: otherwise.
- **Holm Families (`v1` vs. `v2`):**
  - **Original `v1` family (`m = 34`):** Exact 34 pairs from `analysis_plan.json`. Under `v2` extended Holm (`m = 40` unique unordered hypotheses), every `v1` verdict across all strata remains identical **except** `GCN_GRU_6Node_native vs Persistence` on `26d`, which shifts from `holm_p_v1 = 0.0468` (`significantly worse`) to `holm_p_ext = 0.0572` (`inconclusive`).
  - **Extended `v2/v3` family (`m = 40` unique pairs):** Adds `5` brand-new `LSTM_6Node_matched` comparisons (`vs XGB_B`, `vs XGB_6Cam`, `vs SARIMA`, `vs RandomForest`, `vs GCN_GRU_matched`, all labeled **`post-hoc extension`**), the reversed orientation `LSTM_6Node_matched vs GRU_6Node_matched` (mapped to the same unordered hypothesis as `v1 #10`), `LSTM_6Node_matched vs Persistence` (already `v1 #22`), and `Persistence vs TimeOfDay_Profile` (`post-hoc extension`).
  - **Reconciliation of `"all 11 models beat TimeOfDay_Profile"`:** `12` non-`TimeOfDay_Profile` models exist (`Persistence` + `11` learned/statistical models). `analysis_plan.json` omitted `Persistence vs TimeOfDay_Profile` because `Persistence` served as the other reference baseline. Tested post hoc in `v2`, `Persistence` also beats `TimeOfDay_Profile` significantly on `26d` (`-0.04650`, 95% CI `[-0.05911, -0.03432]`, `holm_p = 0.0080`), `Folds 4–5` (`-0.05209`, `holm_p = 0.0080`), and `Test_6d` (`-0.02895`, `holm_p = 0.0162`).
- **Strata (Day Counts & Intra-Day Autocorrelation):**
  - `(a) Test_6d`: `6` days (`288` origins, models refit on `34d`), mean loss-diff $\rho_1 = 0.7907$ *(Test days seen before A1)*.
  - `(b) OOF_Folds4_5_8d`: `8` days (`384` origins, late CV folds trained on `25d` and `29d`), mean $\rho_1 = 0.6796$.
  - `(c) OOF_plus_Test_26d`: `26` days (`1,248` origins, primary pooled sample), mean $\rho_1 = 0.7618$.
  - `(d) Clean_3d`: `3` days (`144` origins, **descriptive only — very low power**, post-hoc split), mean $\rho_1 = 0.6931$.

---

## 2. Stratified Verdict Table & Post-Hoc Extended Pairs (`P1–P3`)

All values from [`results/inference_v2/pairwise_tests_extended.csv`](../results/inference_v2/pairwise_tests_extended.csv) and [`results/inference_v2/stratified_verdicts.csv`](../results/inference_v2/stratified_verdicts.csv), using 5-seed ensemble predictions (`m_ext = 40`).

| Model 1 vs. Model 2 | Origin | Pooled `26d` Diff (95% CI, Holm $p$) -> **Verdict** | `Folds 4–5` (`8d`) Diff (Holm $p$) -> **Verdict** | `Test 6d` Diff (Holm $p$) -> **Verdict** | `Clean 3d` (Descriptive, Low Power) -> **Verdict** | Agrees w/ Pooled? |
|---|---|---|---|---|---|---|
| `XGB_B vs XGB_A` | `v1` | `-0.00149` `[-0.00275, -0.00034]`, $p=0.210$ -> **inconclusive** | `-0.00320`, $p=0.017$ -> **sig. but small** | `-0.00053`, $p=1.0$ -> **inconclusive** | `-0.00163`, $p=0.008$ -> sig. but small | F4-5: **No**; T6: Yes |
| `XGB_B vs XGB_6Cam` | `v1` | `-0.00174` `[-0.00424, +0.00044]`, $p=1.0$ -> **inconclusive** | `-0.00110`, $p=1.0$ -> **inconclusive** | `+0.00064`, $p=1.0$ -> **inconclusive** | `+0.00208`, $p=0.008$ -> sig. but small | F4-5: Yes; T6: Yes |
| `XGB_B vs SARIMA` | `v1` | `-0.00106` `[-0.00458, +0.00237]`, $p=1.0$ -> **inconclusive** | `-0.00086`, $p=1.0$ -> **inconclusive** | `-0.00806`, $p=0.008$ -> **significantly better** | `-0.01054`, $p=0.494$ -> inconclusive | F4-5: Yes; T6: **No** |
| `XGB_B vs RandomForest` | `v1` | `-0.00173` `[-0.00436, +0.00059]`, $p=1.0$ -> **inconclusive** | `+0.00076`, $p=1.0$ -> **inconclusive** | `-0.00484`, $p=0.008$ -> **sig. but small** | `-0.00122`, $p=0.008$ -> prac. equiv. | F4-5: Yes; T6: **No** |
| `XGB_B vs GRU_6Node_matched` | `v1` | `-0.00549` `[-0.01029, -0.00158]`, $p=0.046$ -> **sig. but small** | `+0.00003`, $p=1.0$ -> **inconclusive** | `-0.01608`, $p=0.020$ -> **significantly better** | `-0.00168`, $p=0.494$ -> inconclusive | F4-5: **No**; T6: **No** (stronger) |
| `XGB_B vs GCN_GRU_matched` | `v1` | `-0.00581` `[-0.00866, -0.00325]`, $p=0.008$ -> **significantly better** | `-0.00047`, $p=1.0$ -> **inconclusive** | `-0.00956`, $p=0.016$ -> **significantly better** | `-0.00571`, $p=0.008$ -> sig. better | F4-5: **No**; T6: Yes |
| `XGB_B vs GCN_GRU_native` | `v1` | `-0.01240` `[-0.01644, -0.00870]`, $p=0.008$ -> **significantly better** | `-0.01143`, $p=0.008$ -> **significantly better** | `-0.01931`, $p=0.008$ -> **significantly better** | `-0.01720`, $p=0.008$ -> sig. better | **Yes (all strata)** |
| `GRU_matched vs GCN_GRU_matched` | `v1` | `-0.00032` `[-0.00378, +0.00385]`, $p=1.0$ -> **inconclusive** | `-0.00050`, $p=1.0$ -> **inconclusive** | `+0.00651`, $p=1.0$ -> **inconclusive** | `-0.00403`, $p=0.008$ -> sig. better | F4-5: Yes; T6: Yes |
| `GRU_native vs GCN_GRU_native` | `v1` | `-0.00610` `[-0.00850, -0.00388]`, $p=0.008$ -> **significantly better** | `-0.00548`, $p=0.068$ -> **inconclusive** | `-0.00705`, $p=0.204$ -> **inconclusive** | `-0.01049`, $p=0.008$ -> sig. better | F4-5: **No**; T6: **No** |
| **`LSTM_matched vs XGB_B`** | **post-hoc** | `+0.00181` `[+0.00000, +0.00396]`, $p=0.853$ -> **inconclusive** | `-0.00098`, $p=1.0$ -> **inconclusive** | `+0.00403`, $p=1.0$ -> **inconclusive** | `-0.00184`, $p=0.008$ -> sig. but small | F4-5: Yes; T6: Yes |
| **`LSTM_matched vs XGB_6Cam`** | **post-hoc** | `+0.00006` `[-0.00254, +0.00300]`, $p=1.0$ -> **inconclusive** | `-0.00208`, $p=1.0$ -> **inconclusive** | `+0.00467`, $p=1.0$ -> **inconclusive** | `+0.00024`, $p=1.0$ -> prac. equiv. | F4-5: Yes; T6: Yes |
| **`LSTM_matched vs SARIMA`** | **post-hoc** | `+0.00075` `[-0.00304, +0.00447]`, $p=1.0$ -> **inconclusive** | `-0.00184`, $p=1.0$ -> **inconclusive** | `-0.00403`, $p=1.0$ -> **inconclusive** | `-0.01237`, $p=0.008$ -> sig. but small | F4-5: Yes; T6: Yes |
| **`LSTM_matched vs RandomForest`** | **post-hoc** | `+0.00008` `[-0.00258, +0.00268]`, $p=1.0$ -> **inconclusive** | `-0.00022`, $p=1.0$ -> **inconclusive** | `-0.00080`, $p=1.0$ -> **inconclusive** | `-0.00305`, $p=0.008$ -> sig. better | F4-5: Yes; T6: Yes |
| **`LSTM_matched vs GRU_matched`** | rev. `v1 #10` | `-0.00368` `[-0.00740, -0.00049]`, $p=0.432$ -> **inconclusive** | `-0.00095`, $p=1.0$ -> **inconclusive** | `-0.01205`, $p=0.008$ -> **significantly better** | `-0.00352`, $p=0.008$ -> sig. but small | F4-5: Yes; T6: **No** |
| **`LSTM_matched vs GCN_GRU_matched`** | **post-hoc** | `-0.00400` `[-0.00566, -0.00235]`, $p=0.008$ -> **significantly better** | `-0.00145`, $p=1.0$ -> **inconclusive** | `-0.00553`, $p=0.145$ -> **inconclusive** | `-0.00755`, $p=0.008$ -> sig. better | F4-5: **No**; T6: **No** |
| `LSTM_matched vs Persistence` | `v1 #22` | `-0.00378` `[-0.00860, +0.00129]`, $p=1.0$ -> **inconclusive** | `-0.00921`, $p=0.008$ -> **significantly better** | `-0.01100`, $p=1.0$ -> **inconclusive** | `-0.02352`, $p=0.008$ -> sig. better | F4-5: **No**; T6: Yes |

**Key P2 Findings:**
1. **`XGB_B` vs. `GRU_6Node_matched` / `GCN_GRU_6Node_matched`:** Both survive on **`Test_6d`** (`significantly better`, $p = 0.020$ and $0.016$), **but NEITHER survives on late CV folds `OOF_Folds4_5_8d`** (`+0.00003` and `-0.00047`, both $p = 1.0$, **inconclusive**). Thus the pooled `26d` significance relies partly on early folds `1–3` (`13–21` training days) and the `Test_6d` anomaly/epoch regime (`median_epoch=25` for `GRU_matched`).
2. **`LSTM_6Node_matched` (`post-hoc extension`):** Difference against `XGBoost_Exp_B_App1_App2` (`+0.00181`, $p = 0.853$ on `26d`; `-0.00098` on `Folds 4–5`), `XGBoost_6Cam`, `SARIMA`, and `RandomForest` is **`inconclusive`** across `26d`, `Folds 4–5`, and `Test_6d`!

---

## 3. Protocol X vs. Protocol Y Side-by-Side Table, Per-Seed Sensitivity, & P5 Disclosures (`P4–P5`)

From [`results/inference_v2/protocol_xy_side_by_side.csv`](../results/inference_v2/protocol_xy_side_by_side.csv) (`Test_6d`, `288` origins — *descriptive/confirmatory only; Test days seen before A1*):

| Model | Protocol X Mean ± SD (`34d` Refit) | Prot. X 5-Seed Ens | Rank X | Protocol Y Mean ± SD (`28d` Train) | Prot. Y 5-Seed Ens | Rank Y | Ranking Disagrees? |
|---|---:|---:|---:|---:|---:|---:|---|
| `XGBoost_6Cam` | `0.0314 ± 0.0007` | `0.0307` | 1 | `0.0353 ± 0.0005` | `0.0350` | 1 | No (`0`) |
| `XGBoost_Exp_B_App1_App2` | `0.0315 ± 0.0002` | `0.0314` | 2 | `0.0378 ± 0.0009` | `0.0369` | 2 | No (`0`) |
| `XGBoost_Exp_A_App1` | `0.0320 ± 0.0002` | `0.0319` | 3 | `0.0401 ± 0.0005` | `0.0396` | 4 | No (`-1`) |
| `RandomForest` | `0.0364 ± 0.0004` | `0.0362` | 4 | `0.0382 ± 0.0003` | `0.0378` | 3 | No (`+1`) |
| `LSTM_6Node_matched` | `0.0377 ± 0.0033` | `0.0354` | 5 | `0.0484 ± 0.0040` | `0.0451` | 8 | **Yes (`-3`)** |
| `SARIMA` | `0.0394` | `0.0394` | 6 | `0.0420` | `0.0420` | 5 | No (`+1`) |
| `GCN_GRU_6Node_matched` | `0.0447 ± 0.0066` | `0.0409` | 7 | `0.0503 ± 0.0036` | `0.0488` | 9 | **Yes (`-2`)** |
| `Persistence` | `0.0464` | `0.0464` | 8 | `0.0464` | `0.0464` | 7 | No (`+1`) |
| `GRU_6Node_native` | `0.0469 ± 0.0041` | `0.0436` | 9 | `0.0514 ± 0.0033` | `0.0482` | 10 | No (`-1`) |
| `LSTM_6Node_native` | `0.0481 ± 0.0035` | `0.0440` | 10 | `0.0521 ± 0.0038` | `0.0478` | 11 | No (`-1`) |
| `GRU_6Node_matched` | **`0.0510 ± 0.0032`** | `0.0474` | **11** | **`0.0453 ± 0.0022`** | `0.0440` | **6** | **Yes (`+5`)** |
| `GCN_GRU_6Node_native` | `0.0530 ± 0.0042` | `0.0507` | 12 | `0.0554 ± 0.0024` | `0.0530` | 12 | No (`0`) |
| `TimeOfDay_Profile` | `0.0753` | `0.0753` | 13 | `0.0768` | `0.0768` | 13 | No (`0`) |

- **Per-Seed (Non-Ensemble) Sensitivity (`results/inference_v2/per_seed_sensitivity.csv`):** Primary pairwise tests compare a **5-seed averaged DL ensemble** against near-deterministic `XGBoost`. Ensembling 5 seeds trims `LSTM_6Node_matched` Test MAE by **`0.0023`** (`0.0377 -> 0.0354`) and `GCN_GRU_matched` by **`0.0038`** (`0.0447 -> 0.0409`), vs. **`0.0001`** for `XGB_B`. On `26d`, individual single-seed mean diff for `XGB_B - LSTM_6Node_matched` is **`-0.00441`** (mean raw boot $p = 0.0430$, range `[-0.00734, -0.00140]`) vs. **`-0.00181`** ($p = 0.0502$) for the 5-seed ensemble.
- **P5 Methodological Disclosures:**
  1. Pooled OOF predictions evaluate on the same CV outer validation folds whose inner splits selected modal hyperparameters (`mildly optimistic`), and the neural hyperparameter space (`864` combinations) is wider than XGBoost (`720`) despite identical `N=6` trials.
  2. Equal trial count (`N=6`) does **not** guarantee equal optimization quality; DL models are much more sensitive to hyperparameters and epoch budgets than shallow GBDTs.
  3. Protocol X sets the 34-day DL refit epoch count to the median `best_epoch` from CV folds trained on only `13–29` days (`e.g., 25` for `GRU_6Node_matched`), which may handicap larger 34-day DL fits.

---

## 4. Exploratory Symmetric Tuning Sensitivity: `N = 6` (Primary) vs. `N = 24` (`P6`)

From [`results/inference_v2/tuning_sensitivity_n24.csv`](../results/inference_v2/tuning_sensitivity_n24.csv) under Protocol X (identical 5 folds, `sampler_seed=42`; `[0..5]` exact subset of `[0..23]`):

| Model | Budget (`N`) | Modal Trial (Epoch) | `OOF 20d` Ens MAE | `Test 6d` Mean ± SD | `Test 6d` Ens MAE |
|---|---:|---|---:|---:|---:|
| `XGBoost_Exp_B_App1_App2` | `6` *(Primary)* | `trial 4` | `0.0439` | `0.0315 ± 0.0002` | `0.0314` |
| `XGBoost_Exp_B_App1_App2` | `24` *(Exploratory)* | `trial 9` | `0.0447` | `0.0321 ± 0.0004` | `0.0313` |
| `XGBoost_6Cam` | `6` *(Primary)* | `trial 1` | `0.0464` | `0.0314 ± 0.0007` | `0.0307` |
| `XGBoost_6Cam` | `24` *(Exploratory)* | `trial 10` | `0.0461` | `0.0310 ± 0.0005` | `0.0308` |
| `GRU_6Node_matched` | `6` *(Primary)* | `trial 2` (`ep=25`) | `0.0463` | `0.0510 ± 0.0032` | `0.0474` |
| `GRU_6Node_matched` | `24` *(Exploratory)* | `trial 16` (`ep=41`) | `0.0460` | **`0.0429 ± 0.0022`** | **`0.0386`** |
| `LSTM_6Node_matched` | `6` *(Primary)* | `trial 5` (`ep=32`) | `0.0451` | `0.0377 ± 0.0033` | `0.0354` |
| `LSTM_6Node_matched` | `24` *(Exploratory)* | `trial 5` (`ep=33`) | `0.0465` | `0.0399 ± 0.0062` | `0.0369` |

- `XGBoost_Exp_B` and `XGBoost_6Cam` were already saturated at `N = 6` (`Test ens 0.0314 -> 0.0313` and `0.0307 -> 0.0308`).
- **`GRU_6Node_matched` closes much of its Test gap under `N = 24`** (`0.0510 -> 0.0429` per-seed, `0.0474 -> 0.0386` ens, `Δ = -0.0088`), shrinking `XGB_B - GRU_matched` on Test ensemble from `-0.0161` down to `-0.0073` (and `0.0013` on `OOF 20d`). Meanwhile `LSTM_6Node_matched` already hit its best modal config (`trial 5`) at `N = 6`, so `N = 24` did not further shrink the `LSTM` gap (`Test ens 0.0354 -> 0.0369`).

---

## 5. Sliding-Window Learning Curve (`P7`) vs. Old Confounded Curve

Old expanding-from-start (`v1`): `XGB_B` `0.0623 (14d) -> 0.0313 (34d)` (`-49.8%`); `GRU_matched` `0.1031 (14d) -> 0.0427 (34d)` (`-58.6%`). Because early `14d` ended in late September while `34d` reached `Nov 28`, **data size was confounded with recency**. New sliding-window curve ending `2020-11-28` ([`results/a3/sliding_window_learning_curve.csv`](../results/a3/sliding_window_learning_curve.csv)):

| Last `n` Days (`Date Span`) | `XGBoost_Exp_B` (`±SD`) | `LSTM_matched` (`±SD`) | `GRU_matched` (`±SD`) | `GCN_GRU_matched` (`±SD`) |
|---|---:|---:|---:|---:|
| **`14d`** (`Oct 07..Nov 28`) | **`0.0298 ± 0.0001`** | `0.0418 ± 0.0082` | `0.0596 ± 0.0089` | `0.0603 ± 0.0040` |
| **`21d`** (`Sep 30..Nov 28`) | `0.0317 ± 0.0001` | `0.0394 ± 0.0034` | `0.0500 ± 0.0078` | `0.0478 ± 0.0099` |
| **`28d`** (`Sep 18..Nov 28`) | `0.0312 ± 0.0001` | `0.0403 ± 0.0027` | `0.0459 ± 0.0041` | `0.0428 ± 0.0035` |
| **`34d`** (`Sep 12..Nov 28`) | `0.0315 ± 0.0002` | **`0.0377 ± 0.0033`** | `0.0510 ± 0.0032` | `0.0447 ± 0.0066` |
| **Rel. Gain `14d -> Best/34d`** | **`-5.6%` (`no gain >14d`)** | **`+9.7%`** | **`+22.9% (28d)` / `+14.4% (34d)`** | **`+29.0% (28d)` / `+25.8% (34d)`** |

- **Claim Retired:** `"Trees gain more from more data"` is **false / retired**. On recent data alone (`14d`), `XGBoost` already attains `0.0298`, whereas matched DL models gain `+9.7%` to `+29.0%` from expanding back to `28–34` days.

---

## 6. Part G (Gate Non-Vacuity) & Part A3 (Pre-Registered GCN Ablation + Over-Smoothing)

- **Gate Non-Vacuity (`COMPARISON_AUDIT.md` Section 4):** `gcn_lin` executes cleanly in `forward()` (`2` hook calls), receives non-zero gradients (`‖∇W‖ = 0.1172`), equals `node_proj(x)` element-wise at $I_6$ (`0.00` diff), and swapping $I_6 \to \hat{A}_{\text{corr}}$ alters fixed-batch predictions by `0.0620` (native) and `0.0389` (matched) MAE.
- **Physical Approach-Block Topology Source:** `README.md:71-75` (`Cam 1-2` App 1, `Cam 3-4` App 2, `Cam 5-6` App 3); exact undirected edges `[(1,2), (3,4), (5,6)]` + self-loops. Zero cross-approach topology exists in the repository.

From [`results/a3/a3_variant_summary.csv`](../results/a3/a3_variant_summary.csv), [`results/a3/a3_oversmoothing_by_layer.csv`](../results/a3/a3_oversmoothing_by_layer.csv), and [`results/a3/pairwise_tests_a3.csv`](../results/a3/pairwise_tests_a3.csv) (fixed base `hp = trial 2`, `29` epochs; separate `m = 16` Holm family):

| Variant (Factor Changed vs Base) | `Test 6d` Mean ± SD | `Test 6d` Ens | `26d` Ens | Across-Node Var (`Final L`) | Cosine Sim (`Final L`) | `26d` vs `Base` (`Holm p`) | `Test 6d` vs `GRU_Only_ref` (`Holm p`) | `26d` vs `GRU_Only_ref` (`Holm p`) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `A3_Depth3_Corr` (`depth 1->3`) | **`0.0420 ± 0.0037`** | **`0.0373`** | `0.0451` | **`0.0017`** | **`0.9933`** | `+0.00118` (`1.0`, inconcl.) | **`-0.00977` (`0.024`, sig. small)** | `+0.00032` (`1.0`, inconcl.) |
| `A3_Depth2_Corr` (`depth 1->2`) | `0.0440 ± 0.0020` | `0.0391` | `0.0452` | `0.0123` | `0.9615` | `+0.00132` (`1.0`, inconcl.) | `-0.00798` (`1.0`, inconcl.) | `+0.00046` (`1.0`, inconcl.) |
| `A3_Depth1_Corr_Base` (`base`) | `0.0447 ± 0.0066` | `0.0409` | `0.0439` | `0.1807` | `0.9098` | *(Base)* | `-0.00619` (`1.0`, inconcl.) | `-0.00086` (`1.0`, inconcl.) |
| `A3_Res2_Corr` (`2L + residual`) | `0.0449 ± 0.0030` | `0.0418` | `0.0457` | `1.0230` | `0.5891` | `+0.00178` (`1.0`, inconcl.) | **`-0.00534` (`0.016`, sig. small)** | `+0.00093` (`1.0`, inconcl.) |
| `A3_Res1_Corr` (`residual True`) | `0.0449 ± 0.0019` | `0.0417` | `0.0452` | `1.8247` | `0.6690` | `+0.00126` (`1.0`, inconcl.) | **`-0.00546` (`0.006`, sig. small)** | `+0.00040` (`1.0`, inconcl.) |
| `A3_Adj_Learned` (`sym + L1=1e-3`) | `0.0475 ± 0.0052` | `0.0448` | **`0.0438`** | `1.7298` | `0.6792` | `-0.00007` (`1.0`, inconcl.) | **`-0.00232` (`0.003`, sig. small)** | **`-0.00093` (`0.015`, prac. equiv.)** |
| `A3_Adj_UniformFC` *(pos. control)* | `0.0491 ± 0.0053` | `0.0456` | `0.0470` | **`0.0000`** | **`1.0000`** | **`+0.00308` (`0.003`, sig. small worse)** | `-0.00152` (`1.0`, inconcl.) | `+0.00222` (`1.0`, inconcl.) |
| `A3_Adj_Identity` (`adj = I_6`) | `0.0494 ± 0.0085` | `0.0471` | `0.0448` | `1.7563` | `0.6765` | `+0.00086` (`1.0`, inconcl.) | `0.00000` *(bit-exact control)* | `0.00000` *(bit-exact control)* |
| `A3_GRU_Only_ref` *(no-graph ref)* | `0.0494 ± 0.0085` | `0.0471` | `0.0448` | `1.7563` | `0.6765` | `-0.00086` (`1.0`, inconcl.) | *(Reference)* | *(Reference)* |
| `A3_Adj_PhysicalBlock` | `0.0510 ± 0.0064` | `0.0485` | `0.0442` | `0.9999` | `0.7705` | `+0.00026` (`1.0`, inconcl.) | `+0.00136` (`1.0`, inconcl.) | `-0.00059` (`1.0`, inconcl.) |

- **Over-Smoothing Diagnostic Interpretation:**
  - Across depth (`1 -> 2 -> 3`, no residual), geometric embedding smoothing is **unmistakably observed**: `across_node_var` collapses (`0.1807 -> 0.0123 -> 0.0017`) and `mean_node_cosine_sim` rises (`0.9098 -> 0.9615 -> 0.9933`). **However, Test MAE improves (`0.0447 -> 0.0420`, ensemble `0.0409 -> 0.0373`) rather than degrading**, and `26d` difference is `inconclusive` (`+0.00118`, $p=1.0$). Therefore, our strict pre-registered criterion for *error degradation caused by over-smoothing* (`cosine_sim` rises AND `var` falls AND `MAE` degrades) is **not triggered by depth**.
  - On the **positive control** (`A3_Adj_UniformFC`), representations collapse completely (`var = 3.7e-15`, `cos = 1.0000`), and MAE degrades relative to `Base` on `26d` (`+0.00308`, `holm_p = 0.0032`, **`significant but small`** worse) and `Folds 4–5` (`+0.00257`, `holm_p = 0.0032`), though `UniformFC vs GRU_Only_ref` remains `inconclusive`.
  - Residual connections (`A3_Res1_Corr`, `A3_Res2_Corr`) preserve node diversity (`var = 1.8247 / 1.0230`, `cos = 0.6690 / 0.5891`) and beat `A3_GRU_Only_ref` on `Test_6d` (`significant but small`), while differing inconclusively on `26d` and `Folds 4–5`.
  - Note: on `A3_GRU_Only_ref` (`29` epochs), Test MAE is `0.0494` (`0.0471` ens) vs. `0.0453` (`0.0440` ens) under `Protocol Y` and `0.0429` (`0.0386` ens) under `P6 N=24`, so A3 fixed-config `Test_6d` gains over `A3_GRU_Only_ref` do not outperform well-tuned `GRU_6Node_matched` (`P6`) or `LSTM_6Node_matched`.
- **Why Does `GCN_GRU_native` (`0.0530`) Trail `GRU_native` (`0.0469`) by ~`0.006` While Matched Differs by ~`0.0003`?** *(from code inspection & test results)*:
  1. **Graph multiplication $\hat{A}_{\text{corr}} X$ before `node_proj` at `F=2` with NO skip path (`SpatialGCNGRU` vs `TemporalOnlyGRU`):** **Tested** (`Part G` proves `SpatialGCNGRU(I) == TemporalOnlyGRU` bit-for-bit; `GRU_native > GCN_GRU_native` is `significantly better` on `26d`, `-0.00610`, $p = 0.008$).
  2. **Injection of `8` global context features (`roll_mean_{4,8}`, `roll_std_{4,8}` + `time/day sin/cos`) at EVERY recurrent step and head (`MatchedMultiHorizonNet`) vs. `4` head-only calendar features (`native`):** **Tested jointly** (shrinking the `26d` `GRU - GCN_GRU` difference from `-0.00610` to `-0.00032` `inconclusive`; rolling stats & per-step calendar give the GRU unmixed Approach 1 summary dynamics). **Untested separately:** isolating rolling stats alone vs. moving calendar from head to recurrent steps.
  3. **Median best epochs (`GRU_native`: `32`, `GCN_GRU_native`: `36` vs `GRU_matched`: `25`, `GCN_GRU_matched`: `29` on same `trial 2`) & seed variance:** **Partially tested** via P6 (`N=24` selects `trial 16, ep=41` for `GRU_matched`, dropping Test MAE `0.0510 -> 0.0429`), showing `GRU_matched`'s Protocol X epoch/trial was suboptimal rather than spatial smoothing helping (`cause untested` for why `native` correlation mixing degrades without rolling context).

---

## 7. Updated Claims Table & Limitations

| Project Claim | Updated Verdict | Stratum Basis |
|---|---|---|
| **"XGBoost beats `GRU_6Node_matched`"** | **Supported (`Test_6d` / `26d` small); Inconclusive (`Folds 4–5`)** | `Test_6d`: significantly better (`-0.0161`, $p=0.020$, though P6 `N=24` shrinks gap to `-0.0073` ens); `26d`: significant but small (`-0.0055`, $p=0.046$); **`Folds 4–5`: inconclusive** (`+0.00003`, $p=1.0$). |
| **"XGBoost beats `LSTM_6Node_matched`"** *(post hoc)* | **Inconclusive (`not supported statistically`)** | **`26d` (`+0.00181`, $p=0.853$), `Folds 4–5` (`-0.00098`, $p=1.0$), and `Test_6d` (`+0.00403`, $p=1.0$)** are all inconclusive (single-seed mean diff on `26d` is `-0.00441` without Holm). |
| **"XGBoost beats all deep models"** | **Not supported** | Holds vs. `GRU` and `GCN_GRU` on `26d`/`Test_6d`, **fails** vs. **`LSTM_6Node_matched`** (`inconclusive` across all 3 main strata) and vs. `GRU/GCN_GRU matched` on `Folds 4–5` (`inconclusive`). |
| **"Approach 2 / camera-level features help"** | **Inconclusive** | `XGB_B vs XGB_A` is inconclusive on `26d` ($p=0.210$) and `Test_6d` ($p=1.0$), `significant but small` on `Folds 4–5` (`-0.00320`, $p=0.017$); `XGB_B vs XGB_6Cam` is inconclusive on `26d`, `Folds 4–5`, and `Test_6d` ($p=1.0$). |
| **"GCN over-smooths"** | **Supported (`native` & `UniformFC` pos. control); Not supported as error-degradation mechanism across matched `depth 1->3`** | Geometric embedding collapse occurs with depth (`var 0.1807->0.0017`, `cos 0.9098->0.9933`) and `UniformFC` collapses completely (`cos=1.0`, `var≈0`, degrading `26d` by `+0.00308`, $p=0.003$), **but `Depth 3` improves Test MAE** (`0.0447 -> 0.0420`, $p=0.003$ vs `Base`) with `26d` inconclusive. |
| **"Spatial structure (any adjacency) helps"** | **Inconclusive (`26d` & `Folds 4–5`) / Weak-to-mixed (`Test_6d`)** | Against `A3_GRU_Only_ref`, **zero adjacency/depth variant is significantly better on `26d` or `Folds 4–5`** (`A3_Adj_Learned` is `practically equivalent` on `26d`, `-0.00093`); `Depth3`, `Res1`, `Res2`, and `Learned` reach `significant but small` on `Test_6d` against `A3_GRU_Only_ref` (`0.0471` ens), which itself lags `LSTM_6Node_matched` (`0.0354`) and `P6 N=24` `GRU_matched` (`0.0386`). |
| **"Trees gain more from more data"** | **Not supported (retired)** | Sliding-window learning curve (`P7`) proves `XGB_B` saturates at the last **`14` days (`0.0298`)** (`-5.6%` at `34d`), whereas matched DL models gain **`+9.7%` to `+29.0%`** from `28–34` days once recency is controlled. |

### Limitations Disclosure
This study evaluates telemetry from a **single signalized intersection** in New Delhi over **40 non-consecutive days**, limiting geographic and seasonal generalization. The **6 Test days (`Dec 08–19`) were inspected prior to A1**, and the **`Clean_Days_3d` / `Anomalous_Days_3d` split was defined post hoc**, leaving `Clean_3d` (`n = 3` days) with near-zero statistical power (minimum two-sided Wilcoxon $p = 0.25$). Pooled `OOF_CV` predictions (`20` days) come from the same 5 expanding CV folds used for inner tuning (causing mild optimism) and combine models trained on `13–29` days with `34`-day Test refits (`resolved partly via Folds 4–5 stratification`). While Protocol X equalizes `N = 6` random-search trials, DL has a larger search space and was disadvantaged by fixing 34-day refits to the median CV `best_epoch` (`confirmed by P6 N=24` where `GRU_matched` dropped by `0.0088` MAE on Test). Finally, primary pairwise tests compare a **5-seed DL ensemble** against near-deterministic `XGBoost` (yielding a ~`0.002–0.004` ensemble smoothing benefit for DL over single-seed runs), and exact causes of why depth `3` correlation mixing improves Test MAE without hurting representation usefulness on clean regimes remain **cause untested**.
