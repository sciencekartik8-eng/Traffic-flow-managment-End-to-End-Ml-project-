"""
Stage 2.9: Controlled Ablation — Temporal-Only GRU vs. GCN-GRU.

Isolates the contribution of graph convolution (A_hat @ X) in Stage 2.8 by
implementing `TemporalOnlyGRU` with identical node features, sequence length
(T=5), per-node projection + ordered node concatenation, GRU hidden size (32),
calendar concatenation, regularization, and Train/Val/Test splits across
multiple fixed random seeds ([42, 100, 2024]).

Preserves all Stage 2–2.8 artifacts unmodified.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS, PROCESSED_DIR, compute_metrics
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES, OUT_DIR as STAGE2_6_DIR
from src.stage2_8_spatial_models import (
    APPROACH_NODE_COLS,
    CALENDAR_COLS,
    CAMERA_NODE_COLS,
    INTERIM_PATH,
    OUT_DIR as STAGE2_8_DIR,
    build_intraday_node_tensors,
    fit_transform_node_scaler,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "reports" / "stage2_9_temporal_ablation"
SEEDS: List[int] = [42, 100, 2024]


class TemporalOnlyGRU(nn.Module):
    """Temporal-only GRU baseline without graph adjacency or message passing.

    Node aggregation strategy: Applies a shared per-node linear projection
    (F=2 -> node_hidden=16) independently to each node (no A_hat mixing),
    then concatenates all V node embeddings in fixed canonical order into the
    GRU feature dimension (V * 16). This matches SpatialGCNGRU's parameter
    count and temporal capacity exactly while removing spatial graph conv.
    """

    def __init__(
        self,
        num_nodes: int,
        in_features: int = 2,
        node_hidden: int = 16,
        gru_hidden: int = 32,
        cal_dim: int = 4,
        out_horizons: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.node_proj = nn.Linear(in_features, node_hidden)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=num_nodes * node_hidden,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(gru_hidden + cal_dim, out_horizons)

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor) -> torch.Tensor:
        b, t_len, v, f = x_seq.shape
        x_flat = x_seq.reshape(b * t_len, v, f)
        h_node = self.drop(self.act(self.node_proj(x_flat)))  # No A_hat multiplication
        h_seq = h_node.reshape(b, t_len, v * h_node.shape[-1])
        gru_out, _ = self.gru(h_seq)
        h_last = self.drop(gru_out[:, -1, :])
        return self.head(torch.cat([h_last, x_cal], dim=-1))


def train_single_seed(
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
    """Train TemporalOnlyGRU for one seed with Val-MAE early stopping."""
    set_seed(seed)
    model = TemporalOnlyGRU(num_nodes=num_nodes)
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


def _plot_training_curves(gru_logs: pd.DataFrame, gcn_logs: pd.DataFrame, fig_path: Path) -> None:
    """Plot Train vs. Val MAE curves for GRU-only (seed 42) and Stage 2.8 GCN-GRU."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (title, df_sub) in zip(
        axes,
        [
            ("3-Node: GRU-Only (seed 42) vs GCN-GRU", ("GRU_Only_3Node", "GCN_GRU_3Node")),
            ("6-Node: GRU-Only (seed 42) vs GCN-GRU", ("GRU_Only_6Node", "GCN_GRU_6Node")),
        ],
    ):
        g_name, c_name = df_sub
        g_df = gru_logs[(gru_logs["model"] == g_name) & (gru_logs["seed"] == 42)]
        c_df = gcn_logs[gcn_logs["model"] == c_name]

        ax.plot(g_df["epoch"], g_df["train_mae_loss"], color="#1f77b4", ls="--", alpha=0.7, label=f"{g_name} Train")
        ax.plot(g_df["epoch"], g_df["val_mae"], color="#1f77b4", lw=1.8, label=f"{g_name} Val")
        ax.plot(c_df["epoch"], c_df["train_mae_loss"], color="#d62728", ls="--", alpha=0.7, label=f"{c_name} Train")
        ax.plot(c_df["epoch"], c_df["val_mae"], color="#d62728", lw=1.8, label=f"{c_name} Val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE")
        ax.set_ylim(0.02, 0.26)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Stage 2.9: Training vs. Validation MAE Curves (GRU-Only vs. GCN-GRU)", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def main(out_dir: Path = OUT_DIR) -> None:
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    df_interim = pd.read_parquet(INTERIM_PATH)
    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")

    cal_train = train_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_val = val_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_test = test_df[CALENDAR_COLS].to_numpy(dtype=np.float32)

    y_train = train_df[HORIZONS].to_numpy(dtype=np.float32)
    y_val = val_df[HORIZONS].to_numpy(dtype=np.float32)
    y_test = test_df[HORIZONS].to_numpy(dtype=np.float32)

    seed_metrics, seed_logs, seed_preds = [], [], []
    for model_label, node_pairs in [("GRU_Only_3Node", APPROACH_NODE_COLS), ("GRU_Only_6Node", CAMERA_NODE_COLS)]:
        X_tr = build_intraday_node_tensors(df_interim, train_df.index, node_pairs, window_steps=5)
        X_va = build_intraday_node_tensors(df_interim, val_df.index, node_pairs, window_steps=5)
        X_te = build_intraday_node_tensors(df_interim, test_df.index, node_pairs, window_steps=5)
        X_tr_s, X_va_s, X_te_s, _, _ = fit_transform_node_scaler(X_tr, X_va, X_te)

        for seed in SEEDS:
            m_df, l_df, p_df = train_single_seed(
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

    gru_metrics_df = pd.concat(seed_metrics, ignore_index=True)
    gru_logs_df = pd.concat(seed_logs, ignore_index=True)
    gru_preds_df = pd.concat(seed_preds, ignore_index=True)
    gru_metrics_df.to_csv(out_dir / "stage2_9_seed_metrics.csv", index=False)
    gru_logs_df.to_csv(out_dir / "stage2_9_training_logs.csv", index=False)
    gru_preds_df.to_parquet(out_dir / "stage2_9_predictions.parquet", index=False)

    # Aggregate mean & std across seeds per (subset, model, horizon) and overall mean
    gru_per_seed_mean = gru_metrics_df.groupby(["subset", "model", "seed"], as_index=False)[["mae", "rmse", "wmape", "smape"]].mean()
    gru_summary = gru_per_seed_mean.groupby(["subset", "model"], as_index=False).agg(
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        wmape_mean=("wmape", "mean"), wmape_std=("wmape", "std"),
        smape_mean=("smape", "mean"), smape_std=("smape", "std"),
    )

    # Load preserved Stage 2.8, Stage 2.5 Exp B, and Persistence metrics
    s28_sum = pd.read_csv(STAGE2_8_DIR / "stage2_8_metrics.csv")
    s25_ab = pd.read_csv(STAGE2_6_DIR / "ablation_subset_summary.csv")
    s25_expb = s25_ab[s25_ab["experiment"] == "Exp_B_App1_App2"].rename(columns={"experiment": "model"})
    s2_sum = pd.read_csv(STAGE2_6_DIR / "stage2_subset_summary.csv")
    persist_sum = s2_sum[s2_sum["model"] == "Persistence"]

    ref_frames = []
    for df_ref in (s28_sum, s25_expb, persist_sum):
        ref_frames.append(pd.DataFrame({
            "subset": df_ref["subset"],
            "model": df_ref["model"],
            "mae_mean": df_ref["mae"], "mae_std": 0.0,
            "rmse_mean": df_ref["rmse"], "rmse_std": 0.0,
            "wmape_mean": df_ref["wmape"], "wmape_std": 0.0,
            "smape_mean": df_ref["smape"], "smape_std": 0.0,
        }))

    comp_df = pd.concat([gru_summary] + ref_frames, ignore_index=True).sort_values(["subset", "mae_mean"])
    comp_df.to_csv(out_dir / "stage2_9_comparison_summary.csv", index=False)

    # Per-horizon comparison (mean across seeds for GRU-only + Stage 2.8 + Exp B)
    gru_h = gru_metrics_df.groupby(["subset", "model", "horizon", "horizon_min"], as_index=False)[["mae", "rmse", "wmape", "smape"]].mean()
    s28_h = pd.read_csv(STAGE2_8_DIR / "stage2_8_per_horizon_metrics.csv")
    s25_h = pd.read_csv(STAGE2_6_DIR / "ablation_subset_metrics.csv")
    s25_h = s25_h[s25_h["experiment"] == "Exp_B_App1_App2"].rename(columns={"experiment": "model"})[
        ["subset", "model", "horizon", "horizon_min", "mae", "rmse", "wmape", "smape"]
    ]
    per_h_comp = pd.concat([gru_h, s28_h, s25_h], ignore_index=True)
    per_h_comp.to_csv(out_dir / "stage2_9_per_horizon_comparison.csv", index=False)

    gcn_logs = pd.read_csv(STAGE2_8_DIR / "training_logs.csv")
    _plot_training_curves(gru_logs_df, gcn_logs, out_dir / "figures" / "stage2_9_training_curves.png")

    print("\n=== STAGE 2.9 CONTROLLED ABLATION SUMMARY (Mean across 4 horizons; GRU-only over 3 seeds) ===")
    print(comp_df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
