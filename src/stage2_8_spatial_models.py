"""
Stage 2.8: Controlled Spatial Graph Architecture Design & Experimental Implementation.

Compares two correlation-based spatial graph representations on the exact
canonical chronological splits (Train: 1,344 / Val: 288 / Test: 288):
  A. 3-Node Approach Representation: (N, T=5, V=3, F=2)
  B. 6-Node Camera Representation:   (N, T=5, V=6, F=2)

Adjacency matrices and feature scalers are estimated strictly on Train data only.
Models are trained on Train, early-stopped/checkpointed on Val MAE, and
evaluated on Full Test (288), Clean Days (144), and Anomalous Days (144).
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.benchmark_baselines import (
    HORIZON_MINUTES,
    HORIZONS,
    PROCESSED_DIR,
    compute_metrics,
)
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "delhi_15min_density.parquet"
OUT_DIR = PROJECT_ROOT / "reports" / "stage2_8_spatial_models"

APPROACH_NODE_COLS: List[Tuple[str, str]] = [
    ("Approach1_Queue", "Approach1_Stop"),
    ("Approach2_Queue", "Approach2_Stop"),
    ("Approach3_Queue", "Approach3_Stop"),
]
CAMERA_NODE_COLS: List[Tuple[str, str]] = [
    (f"QueueDensity{i}", f"StopDensity{i}") for i in range(1, 7)
]
CALENDAR_COLS: List[str] = ["time_sin", "time_cos", "day_sin", "day_cos"]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_correlation_adjacency(
    df_train_series: pd.DataFrame,
    node_queue_cols: List[str],
    corr_threshold: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build symmetric normalized correlation-based adjacency strictly from Train data.

    Edge weights use Pearson correlation clipped below `corr_threshold` to 0.0,
    with diagonal self-loops = 1.0, normalized via D^{-1/2} A D^{-1/2}.
    """
    corr_df = df_train_series[node_queue_cols].corr(method="pearson")
    adj_raw = corr_df.to_numpy(dtype=np.float32).copy()
    adj_raw = np.where(adj_raw > corr_threshold, adj_raw, 0.0)
    np.fill_diagonal(adj_raw, 1.0)

    deg = adj_raw.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    d_inv_sqrt[deg <= 0] = 0.0
    adj_norm = (d_inv_sqrt[:, None] * adj_raw) * d_inv_sqrt[None, :]

    adj_norm_df = pd.DataFrame(adj_norm, index=node_queue_cols, columns=node_queue_cols)
    return corr_df, adj_norm_df


def build_intraday_node_tensors(
    df_interim: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    node_col_pairs: List[Tuple[str, str]],
    window_steps: int = 5,
) -> np.ndarray:
    """Construct (N, T=window_steps, V=num_nodes, F=2) tensors on continuous 15m grid.

    Lags are ordered chronologically [t-(T-1)*15m, ..., t-15m, t] without ever
    crossing overnight or missing-day gaps.
    """
    all_cols = [c for pair in node_col_pairs for c in pair]
    df_sorted = df_interim[all_cols].sort_index()
    full_grid = pd.date_range(df_sorted.index.min(), df_sorted.index.max(), freq="15min")
    df_grid = df_sorted.reindex(full_grid)

    n_samples = len(target_index)
    n_nodes = len(node_col_pairs)
    tensor = np.zeros((n_samples, window_steps, n_nodes, 2), dtype=np.float32)

    for t_idx, lag_k in enumerate(range(window_steps - 1, -1, -1)):
        shifted = df_grid if lag_k == 0 else df_grid.shift(lag_k)
        aligned = shifted.loc[target_index]
        if aligned.isna().any().any():
            raise ValueError(f"NaNs detected at lag {lag_k} for target_index.")
        for v_idx, (q_col, s_col) in enumerate(node_col_pairs):
            tensor[:, t_idx, v_idx, 0] = aligned[q_col].to_numpy(dtype=np.float32)
            tensor[:, t_idx, v_idx, 1] = aligned[s_col].to_numpy(dtype=np.float32)

    return tensor


def fit_transform_node_scaler(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardize each (node, feature) channel using Train statistics only."""
    # X shape: (N, T, V, F) -> compute mean/std over (N, T)
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        (X_train - mean) / std,
        (X_val - mean) / std,
        (X_test - mean) / std,
        mean.squeeze(),
        std.squeeze(),
    )


class SpatialGCNGRU(nn.Module):
    """Compact 1-layer Graph Convolution + GRU + Calendar Head for multi-horizon forecasting."""

    def __init__(
        self,
        adj_norm: np.ndarray,
        in_features: int = 2,
        gcn_hidden: int = 16,
        gru_hidden: int = 32,
        cal_dim: int = 4,
        out_horizons: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.register_buffer("adj", torch.tensor(adj_norm, dtype=torch.float32))
        self.num_nodes = adj_norm.shape[0]
        self.gcn_lin = nn.Linear(in_features, gcn_hidden)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=self.num_nodes * gcn_hidden,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(gru_hidden + cal_dim, out_horizons)

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, V, F)
        b, t_len, v, f = x_seq.shape
        x_flat = x_seq.reshape(b * t_len, v, f)
        # Spatial propagation: A_hat @ X @ W + b
        ax = torch.matmul(self.adj, x_flat)  # (B*T, V, F)
        h_gcn = self.drop(self.act(self.gcn_lin(ax)))  # (B*T, V, gcn_hidden)
        h_seq = h_gcn.reshape(b, t_len, v * h_gcn.shape[-1])
        gru_out, _ = self.gru(h_seq)
        h_last = self.drop(gru_out[:, -1, :])
        combined = torch.cat([h_last, x_cal], dim=-1)
        return self.head(combined)


def train_and_evaluate_graph_model(
    model_label: str,
    adj_norm: np.ndarray,
    X_train: np.ndarray,
    cal_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    cal_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    cal_test: np.ndarray,
    y_test: np.ndarray,
    test_index: pd.DatetimeIndex,
    epochs: int = 120,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    patience: int = 20,
    batch_size: int = 64,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on Train, select best checkpoint by Val MAE, evaluate on Test."""
    set_seed(seed)
    model = SpatialGCNGRU(adj_norm=adj_norm)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.L1Loss()

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(cal_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    cal_val_t = torch.tensor(cal_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    cal_test_t = torch.tensor(cal_test, dtype=torch.float32)

    best_val_mae = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0
    logs: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, bc, by in train_loader:
            optimizer.zero_grad()
            preds = model(bx, bc)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        train_mae = total_loss / len(X_train)

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t, cal_val_t).numpy()
        val_mae = float(np.mean(np.abs(y_val - val_preds)))
        logs.append({
            "model": model_label,
            "epoch": epoch,
            "n_params": n_params,
            "train_mae_loss": train_mae,
            "val_mae": val_mae,
        })

        if val_mae < best_val_mae - 1e-6:
            best_val_mae = val_mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t, cal_test_t).numpy()

    print(f"[{model_label}] params={n_params:,} | best_epoch={best_epoch} | best_val_mae={best_val_mae:.5f}")

    # Build per-row predictions and evaluate across Full / Clean / Anomalous subsets
    pred_frames = []
    for h_idx, h_col in enumerate(HORIZONS):
        pred_frames.append(pd.DataFrame({
            "timestamp": test_index,
            "date": test_index.strftime("%Y-%m-%d"),
            "horizon": h_col,
            "horizon_min": HORIZON_MINUTES[h_col],
            "model": model_label,
            "y_true": y_test[:, h_idx],
            "y_pred": test_preds[:, h_idx],
        }))
    preds_df = pd.concat(pred_frames, ignore_index=True)

    date_strs = test_index.strftime("%Y-%m-%d")
    subsets = {
        "Full_Test_6d": test_index,
        "Clean_Days_3d": test_index[date_strs.isin(CLEAN_DATES)],
        "Anomalous_Days_3d": test_index[date_strs.isin(ANOMALOUS_DATES)],
    }

    metric_rows = []
    for sub_name, ts_idx in subsets.items():
        sub = preds_df[preds_df["timestamp"].isin(ts_idx)]
        for h_col in HORIZONS:
            h_sub = sub[sub["horizon"] == h_col]
            m = compute_metrics(h_sub["y_true"].to_numpy(), h_sub["y_pred"].to_numpy())
            metric_rows.append({
                "subset": sub_name,
                "model": model_label,
                "horizon": h_col,
                "horizon_min": HORIZON_MINUTES[h_col],
                **m,
            })

    return pd.DataFrame(metric_rows), pd.DataFrame(logs), preds_df


def main(out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df_interim = pd.read_parquet(INTERIM_PATH)
    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")

    # Restrict interim data strictly to Train dates for adjacency estimation
    train_dates = set(train_df.index.normalize().unique())
    df_interim_train = df_interim[df_interim.index.normalize().isin(train_dates)]

    cal_train = train_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_val = val_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_test = test_df[CALENDAR_COLS].to_numpy(dtype=np.float32)

    y_train = train_df[HORIZONS].to_numpy(dtype=np.float32)
    y_val = val_df[HORIZONS].to_numpy(dtype=np.float32)
    y_test = test_df[HORIZONS].to_numpy(dtype=np.float32)

    all_metrics, all_logs, all_preds = [], [], []

    configs = [
        ("GCN_GRU_3Node", APPROACH_NODE_COLS, "graph_3node_adjacency.csv"),
        ("GCN_GRU_6Node", CAMERA_NODE_COLS, "graph_6node_adjacency.csv"),
    ]

    for model_label, node_pairs, adj_filename in configs:
        q_cols = [q for q, _ in node_pairs]
        corr_df, adj_norm_df = build_correlation_adjacency(df_interim_train, q_cols, corr_threshold=0.0)
        adj_norm_df.to_csv(out_dir / adj_filename)

        X_tr = build_intraday_node_tensors(df_interim, train_df.index, node_pairs, window_steps=5)
        X_va = build_intraday_node_tensors(df_interim, val_df.index, node_pairs, window_steps=5)
        X_te = build_intraday_node_tensors(df_interim, test_df.index, node_pairs, window_steps=5)

        X_tr_s, X_va_s, X_te_s, _, _ = fit_transform_node_scaler(X_tr, X_va, X_te)

        m_df, l_df, p_df = train_and_evaluate_graph_model(
            model_label=model_label,
            adj_norm=adj_norm_df.to_numpy(dtype=np.float32),
            X_train=X_tr_s, cal_train=cal_train, y_train=y_train,
            X_val=X_va_s, cal_val=cal_val, y_val=y_val,
            X_test=X_te_s, cal_test=cal_test, y_test=y_test,
            test_index=test_df.index,
        )
        all_metrics.append(m_df)
        all_logs.append(l_df)
        all_preds.append(p_df)

    per_horizon_df = pd.concat(all_metrics, ignore_index=True)
    summary_df = (
        per_horizon_df.groupby(["subset", "model"], as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
        .sort_values(["subset", "mae"])
    )
    logs_df = pd.concat(all_logs, ignore_index=True)
    preds_df = pd.concat(all_preds, ignore_index=True)

    per_horizon_df.to_csv(out_dir / "stage2_8_per_horizon_metrics.csv", index=False)
    summary_df.to_csv(out_dir / "stage2_8_metrics.csv", index=False)
    logs_df.to_csv(out_dir / "training_logs.csv", index=False)
    preds_df.to_parquet(out_dir / "stage2_8_predictions.parquet", index=False)

    print("\n=== STAGE 2.8 MEAN METRICS BY SUBSET ===")
    print(summary_df.round(5).to_string(index=False))
    print("\n=== STAGE 2.8 PER-HORIZON MAE ===")
    print(per_horizon_df.pivot_table(index=["subset", "horizon"], columns="model", values="mae").round(5).to_string())


if __name__ == "__main__":
    main()
