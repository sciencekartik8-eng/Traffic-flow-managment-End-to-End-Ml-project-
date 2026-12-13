"""
Leakage-free Multi-Horizon LSTM evaluation on the canonical Delhi forecasting splits.

Replaces the legacy prototype (which fit MinMaxScaler on the full dataset prior
to splitting and used raw camera columns from `delhi_features.parquet`).
Uses the exact canonical chronological Train (1,344) / Val (288) / Test (288)
splits, strictly Train-only StandardScaler, T=5 intraday history [t-60m..t],
calendar features at forecast origin t, L1Loss, AdamW, and Val-MAE early stopping
across seeds [42, 100, 2024] to forecast Approach1_Queue at +15m, +30m, +45m, +60m.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS, PROCESSED_DIR, compute_metrics
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES
from src.stage2_8_spatial_models import (
    APPROACH_NODE_COLS,
    CALENDAR_COLS,
    CAMERA_NODE_COLS,
    INTERIM_PATH,
    build_intraday_node_tensors,
    fit_transform_node_scaler,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "lstm"
SEEDS: List[int] = [42, 100, 2024]


class TrafficMultiHorizonLSTM(nn.Module):
    """Multi-horizon LSTM matching TemporalOnlyGRU's preprocessing and split protocol."""

    def __init__(
        self,
        num_nodes: int,
        in_features: int = 2,
        node_hidden: int = 16,
        lstm_hidden: int = 32,
        cal_dim: int = 4,
        out_horizons: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.node_proj = nn.Linear(in_features, node_hidden)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=num_nodes * node_hidden,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(lstm_hidden + cal_dim, out_horizons)

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor) -> torch.Tensor:
        b, t_len, v, f = x_seq.shape
        x_flat = x_seq.reshape(b * t_len, v, f)
        h_node = self.drop(self.act(self.node_proj(x_flat)))
        h_seq = h_node.reshape(b, t_len, v * h_node.shape[-1])
        lstm_out, _ = self.lstm(h_seq)
        h_last = self.drop(lstm_out[:, -1, :])
        return self.head(torch.cat([h_last, x_cal], dim=-1))


def train_lstm_single_seed(
    model_label: str,
    num_nodes: int,
    seed: int,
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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train TrafficMultiHorizonLSTM for one seed with Val-MAE early stopping."""
    set_seed(seed)
    model = TrafficMultiHorizonLSTM(num_nodes=num_nodes)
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
            loss = criterion(model(bx, bc), by)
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
            "seed": seed,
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

    print(f"[{model_label} | seed={seed}] params={n_params:,} | best_epoch={best_epoch} | best_val_mae={best_val_mae:.5f}")

    date_strs = test_index.strftime("%Y-%m-%d")
    subsets = {
        "Full_Test_6d": np.ones(len(test_index), dtype=bool),
        "Clean_Days_3d": date_strs.isin(CLEAN_DATES),
        "Anomalous_Days_3d": date_strs.isin(ANOMALOUS_DATES),
    }

    metric_rows: List[Dict[str, Any]] = []
    for sub_name, mask in subsets.items():
        for h_idx, h_col in enumerate(HORIZONS):
            m = compute_metrics(y_test[mask, h_idx], test_preds[mask, h_idx])
            metric_rows.append({
                "subset": sub_name,
                "model": model_label,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_mae": best_val_mae,
                "horizon": h_col,
                "horizon_min": HORIZON_MINUTES[h_col],
                **m,
            })

    pred_frames: List[pd.DataFrame] = []
    for h_idx, h_col in enumerate(HORIZONS):
        pred_frames.append(pd.DataFrame({
            "timestamp": test_index,
            "date": test_index.strftime("%Y-%m-%d"),
            "horizon": h_col,
            "horizon_min": HORIZON_MINUTES[h_col],
            "model": model_label,
            "seed": seed,
            "y_true": y_test[:, h_idx],
            "y_pred": test_preds[:, h_idx],
            "residual": y_test[:, h_idx] - test_preds[:, h_idx],
        }))
    preds_df = pd.concat(pred_frames, ignore_index=True)

    return pd.DataFrame(metric_rows), pd.DataFrame(logs), preds_df


def run_lstm_evaluation(
    out_dir: Path = OUT_DIR,
    interim_path: Path = INTERIM_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run multi-seed leakage-free LSTM evaluation for 3-node and 6-node inputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_interim = pd.read_parquet(interim_path)
    train_df = pd.read_parquet(processed_dir / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(processed_dir / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(processed_dir / "delhi_forecasting_test.parquet")

    cal_train = train_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_val = val_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_test = test_df[CALENDAR_COLS].to_numpy(dtype=np.float32)

    y_train = train_df[HORIZONS].to_numpy(dtype=np.float32)
    y_val = val_df[HORIZONS].to_numpy(dtype=np.float32)
    y_test = test_df[HORIZONS].to_numpy(dtype=np.float32)

    seed_metrics, seed_logs, seed_preds = [], [], []
    for model_label, node_pairs in [("LSTM_3Node", APPROACH_NODE_COLS), ("LSTM_6Node", CAMERA_NODE_COLS)]:
        X_tr = build_intraday_node_tensors(df_interim, train_df.index, node_pairs, window_steps=5)
        X_va = build_intraday_node_tensors(df_interim, val_df.index, node_pairs, window_steps=5)
        X_te = build_intraday_node_tensors(df_interim, test_df.index, node_pairs, window_steps=5)
        X_tr_s, X_va_s, X_te_s, _, _ = fit_transform_node_scaler(X_tr, X_va, X_te)

        for seed in SEEDS:
            m_df, l_df, p_df = train_lstm_single_seed(
                model_label=model_label,
                num_nodes=len(node_pairs),
                seed=seed,
                X_train=X_tr_s, cal_train=cal_train, y_train=y_train,
                X_val=X_va_s, cal_val=cal_val, y_val=y_val,
                X_test=X_te_s, cal_test=cal_test, y_test=y_test,
                test_index=test_df.index,
            )
            seed_metrics.append(m_df)
            seed_logs.append(l_df)
            seed_preds.append(p_df)

    metrics_df = pd.concat(seed_metrics, ignore_index=True)
    logs_df = pd.concat(seed_logs, ignore_index=True)
    preds_df = pd.concat(seed_preds, ignore_index=True)

    metrics_df.to_csv(out_dir / "lstm_seed_metrics.csv", index=False)
    logs_df.to_csv(out_dir / "lstm_training_logs.csv", index=False)
    preds_df.to_parquet(out_dir / "lstm_predictions.parquet", index=False)

    return metrics_df, logs_df, preds_df


if __name__ == "__main__":
    m_df, _, _ = run_lstm_evaluation()
    summary = (
        m_df.groupby(["subset", "model", "seed"], as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
        .groupby(["subset", "model"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"), mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
            wmape_mean=("wmape", "mean"), wmape_std=("wmape", "std"),
            smape_mean=("smape", "mean"), smape_std=("smape", "std"),
        )
    )
    print("\n=== LEAKAGE-FREE MULTI-HORIZON LSTM SUMMARY ===")
    print(summary.round(5).to_string(index=False))
