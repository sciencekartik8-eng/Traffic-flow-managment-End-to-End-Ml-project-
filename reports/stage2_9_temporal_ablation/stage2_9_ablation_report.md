# Stage 2.9 — GRU vs. GCN-GRU Controlled Ablation Report

## 1. Experimental Design
- **Controlled baseline**: `TemporalOnlyGRU` (`src/stage2_9_temporal_ablation.py`) uses the exact same `T=5` intraday steps, Train/Val/Test splits (`1,344 / 288 / 288`), unscaled `[0, 1]` targets, 4 calendar features, Train-only `StandardScaler`, `L1Loss`, `AdamW(lr=3e-3, weight_decay=1e-3)`, `Dropout(0.2)`, and `patience=20` early stopping as Stage 2.8 `SpatialGCNGRU`, removing only $\hat{A}$ graph convolution.
- **Node aggregation**: Per-node `Linear(2 -> 16)` projection + ordered node concatenation into `GRU(V*16 -> 32)` (`8,068` params for 3-Node; `12,676` params for 6-Node).
- **Multi-seed protocol**: `GRU_Only_3Node` and `GRU_Only_6Node` trained across 3 fixed seeds (`[42, 100, 2024]`). Stage 2.8, Stage 2.5 Exp B, and Stage 2 Persistence results are preserved unmodified.

---

## 2. Comparison Summary (Mean Across 4 Horizons; GRU-Only = Mean ± Std over 3 Seeds)

| Subset | Model | MAE (Mean ± Std) | RMSE (Mean ± Std) | WMAPE % (Mean ± Std) | sMAPE % (Mean ± Std) |
|---|---|---|---|---|---|
| **Full Test (6d, 288)** | **Exp B XGBoost (Stage 2.5)** | **0.0308** | **0.0410** | **5.38** | **5.90** |
| | Persistence (Stage 2) | 0.0464 | 0.0702 | 8.12 | 8.91 |
| | `GRU_Only_3Node` | 0.0533 ± 0.0042 | 0.0698 ± 0.0031 | 9.33 ± 0.73 | 10.04 ± 0.81 |
| | `GRU_Only_6Node` | 0.0548 ± 0.0049 | 0.0710 ± 0.0058 | 9.58 ± 0.86 | 10.15 ± 0.80 |
| | `GCN_GRU_6Node` (Stage 2.8) | 0.0579 | 0.0772 | 10.13 | 10.70 |
| | `GCN_GRU_3Node` (Stage 2.8) | 0.0618 | 0.0790 | 10.80 | 11.59 |
| **Clean Days (3d, 144)** | **Exp B XGBoost (Stage 2.5)** | **0.0299** | **0.0400** | **5.01** | **5.43** |
| | `GRU_Only_6Node` | 0.0434 ± 0.0024 | 0.0598 ± 0.0023 | 7.26 ± 0.40 | 7.61 ± 0.39 |
| | `GRU_Only_3Node` | 0.0469 ± 0.0011 | 0.0621 ± 0.0011 | 7.85 ± 0.18 | 8.44 ± 0.19 |
| | Persistence (Stage 2) | 0.0526 | 0.0739 | 8.81 | 9.83 |
| | `GCN_GRU_6Node` (Stage 2.8) | 0.0586 | 0.0795 | 9.80 | 10.42 |
| | `GCN_GRU_3Node` (Stage 2.8) | 0.0586 | 0.0774 | 9.81 | 10.53 |
| **Anomalous Days (3d, 144)** | **Exp B XGBoost (Stage 2.5)** | **0.0316** | **0.0418** | **5.79** | **6.37** |
| | Persistence (Stage 2) | 0.0402 | 0.0662 | 7.36 | 7.98 |
| | `GCN_GRU_6Node` (Stage 2.8) | 0.0573 | 0.0747 | 10.50 | 10.99 |
| | `GRU_Only_3Node` | 0.0598 ± 0.0093 | 0.0765 ± 0.0066 | 10.95 ± 1.70 | 11.64 ± 1.77 |
| | `GCN_GRU_3Node` (Stage 2.8) | 0.0649 | 0.0803 | 11.89 | 12.64 |
| | `GRU_Only_6Node` | 0.0662 ± 0.0098 | 0.0804 ± 0.0099 | 12.12 ± 1.79 | 12.69 ± 1.68 |

---

## 3. Answers to Interpretation Questions
1. **Does temporal learning improve over persistence?** On **Clean Days**, yes: `GRU_Only_6Node` (`0.0434` MAE) and `GRU_Only_3Node` (`0.0469` MAE) both outperform `Persistence` (`0.0526` MAE). On Full Test, `Persistence` (`0.0464` MAE) is lower due to `2020-12-16`'s flatlined sensor.
2. **Does adding graph convolution improve over GRU alone?** **No.** Removing $\hat{A}$ improves performance for both 3-node (`0.0618 → 0.0533` Full Test MAE) and 6-node (`0.0579 → 0.0548` Full Test MAE) models, and improves Clean-Day MAE by `0.0117`–`0.0152`, indicating that correlation-based spatial smoothing blurs Approach 1's own signal.
3. **Does six-node representation remain better than three-node?** On **Clean Days**, yes (`GRU_Only_6Node` `0.0434` vs `GRU_Only_3Node` `0.0469` MAE), consistent with front/back camera asymmetry (`r = 0.14`). On Anomalous Days, 6-node GRU exhibits higher error (`0.0662` vs `0.0598`).
4. **Is the neural architecture competitive with XGBoost?** **No.** `Stage 2.5 Exp B XGBoost` (`0.0308` Full Test MAE, `0.0299` Clean Days MAE) substantially outperforms all GRU and GCN-GRU variants.
5. **Does the available dataset justify further graph-model complexity?** **No.** With `1,344` training rows and a 3–6 node single-intersection graph, added graph/attention complexity is not justified over tabular GBDTs (`XGBoost`) or temporal-only `GRU`. *(Note: No statistical significance is claimed given the 6-day test set.)*
