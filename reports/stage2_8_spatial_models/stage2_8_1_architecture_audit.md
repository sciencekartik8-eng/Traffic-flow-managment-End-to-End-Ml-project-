# Stage 2.8.1 — Independent Architecture & Training Audit

**Scope**: Read-only audit of [stage2_8_spatial_models.py](file:///C:/Users/KARTIK/OneDrive/Desktop/Master%20folder/Traffic%20flow%20project/src/stage2_8_spatial_models.py), [training_logs.csv](file:///C:/Users/KARTIK/OneDrive/Desktop/Master%20folder/Traffic%20flow%20project/reports/stage2_8_spatial_models/training_logs.csv), and [stage2_8_predictions.parquet](file:///C:/Users/KARTIK/OneDrive/Desktop/Master%20folder/Traffic%20flow%20project/reports/stage2_8_spatial_models/stage2_8_predictions.parquet).

---

## Audit Checks

| Check | Description | Status | Evidence |
|---|---|---|---|
| **1.1** | Tensor flow & dimensions | **PASS** | All shapes verified from `(B, 5, V, 2)` to `(B, 4)` (see `stage2_8_1_tensor_flow.md`). |
| **1.2** | GRU sequence dimension | **PASS** | `nn.GRU(..., batch_first=True)` receives `(B, 5, V*16)` and processes the `5` historical time steps. |
| **2.1** | Training stability & convergence | **PASS** | Smooth `L1Loss` convergence; `3Node` early-stopped at epoch 50 (best `30`), `6Node` best at `111`. |
| **2.2** | Parameter count vs. `1,344` rows | **NEEDS REVIEW** | `8,068` (`6.0×`) & `12,676` (`9.4×`) params > sample count; `+0.014` to `+0.021` train–val MAE gap. |
| **3.1** | Target scaling & metric scale | **PASS** | Targets `Y` are unscaled (`[0, 1]`); predictions (`[0.2103, 0.7207]`) & metrics are on original scale. |
| **4.1** | Per-step GCN & symmetric $\hat{A}$ | **PASS** | `reshape(b*t_len, v, f)` applies $\hat{A} X_t$ per step; `adj` is symmetric (`allclose=True`) with self-loops. |
| **4.2** | Node ordering & calendar origin | **PASS** | Node order `(0..V-1)` preserved across flatten; `x_cal` taken at forecast origin `t`. |

---

## Detailed Findings

### 1. Training Behaviour (`stage2_8_1_training_diagnostics.csv`)
- **`GCN_GRU_3Node` (`8,068` params)**:
  - Epoch 1: `train_mae = 0.21917`, `val_mae = 0.10069`.
  - Best epoch: **`30`** (`train_mae = 0.04794`, `val_mae = 0.06238`, gap `+0.01444`).
  - Early-stopped at epoch **`50`** (`patience = 20`; `train_mae = 0.04314`, `val_mae = 0.06351`, gap `+0.02037`).
- **`GCN_GRU_6Node` (`12,676` params)**:
  - Epoch 1: `train_mae = 0.24915`, `val_mae = 0.11947`.
  - Best epoch: **`111`** (`train_mae = 0.03798`, `val_mae = 0.05874`, gap `+0.02076`).
  - Ran full **`120`** epochs (`train_mae = 0.03692`, `val_mae = 0.05933`, gap `+0.02241`).
- **Assessment (`NEEDS REVIEW`)**: Training is stable without loss spikes, and `Dropout(0.2)` + `AdamW(weight_decay=1e-3)` + early stopping prevent severe divergence. However, having `6.0×`–`9.4×` more parameters than training rows (`1,344`) leaves a persistent `+0.014` to `+0.021` train–val gap while still underfitting relative to `XGBoost` (`val_mae = 0.0345–0.0550`).

### 2. Target Scaling
- In `main()` ([L250-L252](file:///C:/Users/KARTIK/OneDrive/Desktop/Master%20folder/Traffic%20flow%20project/src/stage2_8_spatial_models.py#L250-L252)), `y_train`, `y_val`, and `y_test` are extracted directly in original `[0, 1]` density units without scaling, so no inverse transform is needed and all reported metrics are on the original density scale.

### 3. Architecture Assumptions
- **Per-step GCN**: `x_seq.reshape(b * t_len, v, f)` applies `self.adj` independently at each of the 5 time steps.
- **Symmetry & self-loops**: Both `graph_3node_adjacency.csv` (`diag = [0.5143, 0.4756, 0.5288]`) and `graph_6node_adjacency.csv` (`diag = [0.4701..0.2818]`) are verified symmetric (`np.allclose(adj, adj.T) == True`).
- **Node ordering & calendar origin**: Node order is preserved deterministically in `h_gcn.reshape(b, t_len, v * 16)`, and `x_cal` is concatenated at `t` (`gru_out[:, -1, :]`).
