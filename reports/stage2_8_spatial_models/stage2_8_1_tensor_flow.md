# Stage 2.8.1 — Exact Tensor Flow of `SpatialGCNGRU`

Source: [`SpatialGCNGRU.forward`](file:///C:/Users/KARTIK/OneDrive/Desktop/Master%20folder/Traffic%20flow%20project/src/stage2_8_spatial_models.py#L136-L147) (`V = 3` for `GCN_GRU_3Node`, `V = 6` for `GCN_GRU_6Node`, `T = 5`, `F = 2`, `gcn_hidden = 16`, `gru_hidden = 32`, `cal_dim = 4`, `out_horizons = 4`).

| Step | Operation / Line | 3-Node Shape (`V=3`) | 6-Node Shape (`V=6`) | Notes |
|---|---|---|---|---|
| 1 | Input `x_seq` | `(B, 5, 3, 2)` | `(B, 5, 6, 2)` | `T=5` chronological steps `[t-60m .. t]` |
| 2 | Input `x_cal` | `(B, 4)` | `(B, 4)` | `[time_sin, time_cos, day_sin, day_cos]` at `t` |
| 3 | `x_seq.reshape(b * t_len, v, f)` | `(B*5, 3, 2)` | `(B*5, 6, 2)` | Merges batch & time so GCN runs per step |
| 4 | `ax = torch.matmul(self.adj, x_flat)` | `(B*5, 3, 2)` | `(B*5, 6, 2)` | Spatial propagation $\hat{A} X_t$ |
| 5 | `self.gcn_lin(ax)` | `(B*5, 3, 16)` | `(B*5, 6, 16)` | Linear projection `2 -> 16` |
| 6 | `self.drop(self.act(...))` | `(B*5, 3, 16)` | `(B*5, 6, 16)` | `ReLU` + `Dropout(0.2)` |
| 7 | `h_gcn.reshape(b, t_len, v * 16)` | `(B, 5, 48)` | `(B, 5, 96)` | Flattens nodes into feature dim (no pooling) |
| 8 | `gru_out, _ = self.gru(h_seq)` | `(B, 5, 32)` | `(B, 5, 32)` | `batch_first=True`: **seq_len = 5 (time)** |
| 9 | `h_last = self.drop(gru_out[:, -1, :])` | `(B, 32)` | `(B, 32)` | Hidden state at final step `t` + `Dropout(0.2)` |
| 10 | `torch.cat([h_last, x_cal], dim=-1)` | `(B, 36)` | `(B, 36)` | Appends calendar features at origin `t` |
| 11 | `self.head(combined)` | `(B, 4)` | `(B, 4)` | Predicts `[target_h1..target_h4]` in `[0, 1]` |

### Sequence Dimension Verification
Because `nn.GRU(..., batch_first=True)` expects `(batch, seq_len, input_size)`, passing `h_seq` of shape `(B, T=5, V*16)` means the GRU processes the **5 historical time steps** (`[t-60m, t-45m, t-30m, t-15m, t]`), **not** the 3 or 6 nodes.
