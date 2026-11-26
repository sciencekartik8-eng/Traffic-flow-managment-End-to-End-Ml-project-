# Stage 2.7 Independent Audit Report

**Scope**: Independent verification of [stage2_7_reliability.py](file:///C:/Users/KARTIK/OneDrive/Desktop/Master%20folder/Traffic%20flow%20project/src/stage2_7_reliability.py) and outputs under `reports/stage2_7_reliability/`. No existing code, datasets, models, or experiment results were modified.

---

## Audit Summary

| Check ID | Category | Description | Status |
|---|---|---|---|
| `1.1` | Detector Timing | 300th consecutive identical sample triggers flag (`299th` does not) | **PASS** |
| `1.2` | Detector Timing | Exact timestamp convention and 299s (300-sample) detection delay | **PASS** |
| `1.3` | Detector Timing | No future samples (`> t`) affect freeze flag at `t` | **PASS** |
| `2.1` | Paired-Camera Fallback | Both-frozen intervals marked `NaN` (unavailable), never zero-filled | **PASS** |
| `2.2` | Paired-Camera Fallback | Single-camera freeze uses only healthy partner before 15m aggregation | **PASS** |
| `3.1` | Saved-Model Comparison | Clean-day predictions identical (`0` frozen samples → identical inputs & model) | **PASS** |
| `3.2` | Saved-Model Comparison | `Valid_4_Days (192)` row count matches `144` clean + `48` Dec 8 | **FAIL** |
| `4.1` | Stage 2.5 Compatibility | Camera-to-approach mapping and 38-feature schema match Stage 2.5 Exp C | **PASS** |
| `4.2` | Stage 2.5 Compatibility | Partial-freeze 15m bin aggregation (`>= 450` valid 1s samples) vs full-bin mean | **NEEDS REVIEW** |

---

## Detailed Findings

### 1. Detector Timing (`1.1`–`1.3`: PASS)
- In `backward_run_lengths`, consecutive identical values are counted strictly backward (`<= i`). Synthetic verification confirms `run[308] = 299` (`False`) and `run[309] = 300` (`True`) for `FREEZE_THRESHOLD_SEC = 300`.
- On `Dec16.csv`, the synchronized freeze begins at `09:09:20` (sample 1) and the 300th consecutive identical sample is flagged at `09:14:19` (exact 299-second detection delay).
- Perturbing all samples after `09:15:00` leaves all flags `<= 09:15:00` bit-for-bit identical.

### 2. Paired-Camera Fallback (`2.1`–`2.2`: PASS)
- `apply_paired_fallback_15min` operates on 1-second samples prior to `.resample("15min")`.
- On `Dec16.csv` (`>= 09:15:00`), all 6 approach columns are `NaN` (zero occurrences of `0.0`).
- On `Dec8.csv` (`>= 07:15:00`), `Approach3_Queue` matches the 15-minute mean of healthy `QueueDensity5` (`allclose = True`).

### 3. Saved-Model Comparison (`3.1`: PASS, `3.2`: FAIL)
- **Clean-day identity (`PASS`)**: `freeze_detection_validation.csv` confirms `0` frozen samples across `2020-12-15`, `2020-12-17`, and `2020-12-18` (`144` rows), and the saved `xgboost_target_h{1..4}.joblib` models produce bit-for-bit identical predictions (`max |diff| = 0.0`).
- **Subset row-count mismatch (`FAIL`)**: In `src/stage2_7_reliability.py` (line 206), `valid_mask = df_corr_feats.notna().all(axis=1)` was labeled `"Valid_4_Days (192)"`, but actually selected **`199` rows** (`144` clean-day rows + `48` Dec 8 rows + `1` pre-freeze row on Dec 16 `09:00` + `6` pre-freeze rows on Dec 19 `09:00`–`10:15`).
  - Independent recalculation on the exact `192` rows (`144` clean + `48` Dec 8) differs from `valid_saved_model_comparison.csv` by up to **`0.0335`** (`3.35e-02` in WMAPE/sMAPE).
  - *Note*: The `Dec_08_Only (48)` subset in `valid_saved_model_comparison.csv` is unaffected and matches independent recalculation.

### 4. Stage 2.5 Compatibility (`4.1`: PASS, `4.2`: NEEDS REVIEW)
- `CAMERA_PAIRS` and `APPROACH_COLS` match `ingest_delhi.py` and Stage 2.5 Experiment C (`38` features).
- **Aggregation difference (`NEEDS REVIEW`)**: `_mean_if_majority_valid` requires `>= 450` valid 1-second samples (`50%` of 900s) and averages only valid samples, whereas `ingest_delhi.py` (used by Stage 2.5) averaged all 900 samples. On `Dec 16 09:00` (`859` valid + `41` frozen `NaN`s), Stage 2.7 averages the `859` pre-freeze samples while Stage 2.5 included the `41` frozen samples.
