# Stage 2.7.2 — Corrected Saved-Model Evaluation Report

## 1. Status Classification
- **Verified results**: `Dec_08_Only (48)` (identical to Stage 2.7, max diff `0.00e+00`), `Clean_Days_Exact (144)` (`A` and `B` bit-for-bit identical, max diff `0.00e+00`), and `Valid_4_Days_Exact (192)`.
- **Results superseded by this correction**: Stage 2.7's `Valid_4_Days (192)` rows in `valid_saved_model_comparison.csv` (which inadvertently included 7 pre-freeze rows from `2020-12-16` and `2020-12-19`, i.e., 199 rows).
- **Results unavailable due to missing inputs**: `2020-12-16` (`47/48` rows `NaN`) and `2020-12-19` (`42/48` rows `NaN`) under paired-camera freezes; saved XGBoost predictions are not forced on `NaN` inputs.

## 2. Corrected Mean Metrics Across Horizons
| subset | input_type | mae | rmse | wmape | smape |
| --- | --- | --- | --- | --- | --- |
| Clean_Days_Exact (144) | A_Original | 0.03079 | 0.04046 | 5.15154 | 5.57693 |
| Clean_Days_Exact (144) | B_Reliability_Fallback | 0.03079 | 0.04046 | 5.15154 | 5.57693 |
| Dec_08_Only (48) | A_Original | 0.03913 | 0.04919 | 7.24655 | 7.87172 |
| Dec_08_Only (48) | B_Reliability_Fallback | 0.03793 | 0.04825 | 7.02397 | 7.64743 |
| Valid_4_Days_Exact (192) | A_Original | 0.03288 | 0.04285 | 5.63649 | 6.15063 |
| Valid_4_Days_Exact (192) | B_Reliability_Fallback | 0.03257 | 0.04258 | 5.58497 | 6.09456 |

## 3. Partial-Freeze Aggregation Policy Comparison
| policy | usable_15m_bins_of_360 | complete_test_rows_of_288 | dec16_0900_App1_Queue | dec19_1015_App2_Queue | saved_model_compatibility |
| --- | --- | --- | --- | --- | --- |
| A_Original_Full_Bin | 360 | 288 | 0.399836 | 0.540838 | Compatible (360/360 bins, 288/288 test rows; includes frozen constants) |
| B_Majority_Valid_450 | 263 | 199 | 0.395862 | 0.544981 | Compatible on 199/288 rows (excludes frozen tails; partial 09:00 Dec 16 & 10:15 Dec 19 kept) |
| C_Strict_Complete_Bin | 261 | 197 | nan | nan | Compatible on 197/288 rows (drops partial Dec 16 09:00 & Dec 19 10:15 bins) |

- **Effect on Valid 4-Day Subset**: Policy B (`>= 450` valid) and Policy C (strict complete-bin) produce **identical** features and predictions (`max |diff| = 0.00e+00`) across all 192 rows because Camera 5 fallback on `2020-12-08` yields `900/900` valid samples per bin. They differ only on `Dec 16 09:00` and `Dec 19 10:15`, neither of which is in the 4-day valid subset.
