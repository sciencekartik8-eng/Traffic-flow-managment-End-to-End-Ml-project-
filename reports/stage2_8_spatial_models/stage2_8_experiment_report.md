# Stage 2.8 — Spatial Graph Architecture & Experimental Report

## 1. Environment & Tensor Dimensions
- **Hardware / Environment**: Python `3.14.0`, PyTorch `2.15.0+cpu`, CPU (`8` cores, `CUDA=False`), NumPy `2.5.4`, Pandas `3.1.1`.
- **Canonical Splits**: Train `1,344` rows (`28` days), Val `288` rows (`6` days), Test `288` rows (`6` days).
- **3-Node Representation (`GCN_GRU_3Node`)**: Input tensor `(N, T=5, V=3, F=2)` + calendar `(N, 4)` → `8,068` parameters.
- **6-Node Representation (`GCN_GRU_6Node`)**: Input tensor `(N, T=5, V=6, F=2)` + calendar `(N, 4)` → `12,676` parameters.

## 2. Correlation-Based Graph Construction (Train-Only)
- **Method**: Pearson correlation of `QueueDensity` computed **strictly on Train dates** (`2020-09-12` to `2020-11-22`), clipped at `> 0.0`, self-loops set to `1.0`, normalized via symmetric $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$.
- **Physical Caveat**: Graph edges represent empirical correlation only, not verified turning-movement connectivity.
- **Information Loss in 3-Node Aggregation**: Averaging `(Cam1+Cam2)/2` merges front-facing and back-facing cameras on Approach 1 (`r = 0.1403` for Queue, `0.0419` for Stop on clean Train+Val days).

## 3. Experimental Results (Test Set Mean Across Horizons)

| Model | Full Test (`288`) MAE | Full Test RMSE | Full Test WMAPE (%) | Clean Days (`144`) MAE | Anomalous Days (`144`) MAE |
|---|---|---|---|---|---|
| **Stage 2 XGBoost (38 tabular)** | **0.0328** | **0.0427** | **5.74** | **0.0308** | **0.0348** |
| **Stage 2.5 Exp B (App 1+2)** | **0.0308** | **0.0410** | **5.38** | **0.0299** | 0.0316 |
| **Stage 2 Persistence** | 0.0464 | 0.0702 | 8.12 | 0.0526 | 0.0402 |
| **GCN_GRU_6Node (Stage 2.8)** | 0.0579 | 0.0772 | 10.13 | 0.0586 | 0.0573 |
| **GCN_GRU_3Node (Stage 2.8)** | 0.0618 | 0.0790 | 10.80 | 0.0586 | 0.0649 |

## 4. Key Conclusions & Reliability Notes
1. **6-Node outperforms 3-Node**: Preserving all 6 camera channels (`GCN_GRU_6Node`, Val MAE `0.05874`, Test MAE `0.05791`) outperforms 3-node approach averaging (`GCN_GRU_3Node`, Val MAE `0.06238`, Test MAE `0.06175`), consistent with front/back camera asymmetry.
2. **Tabular GBDTs remain superior on 1,344 training samples**: Neither neural graph model beats `XGBoost`, `RandomForest`, or `Persistence` on this small 28-day training set.
3. **Reliability**: Graph models were evaluated on the primary uncleaned inputs without Stage 2.7 fallback; frozen sensor values on Dec 8, Dec 16, and Dec 19 are not silently treated as valid in clean-day diagnostics (`Clean_Days_3d`).
