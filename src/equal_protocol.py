"""
Equal-Protocol XGBoost vs. Deep Learning Comparison Pipeline (A2) + TimeOfDay_Profile.

Note: Strictly descriptive/confirmatory comparison; NEVER modifies `selection_lock.json`
or re-selects the A1 winner. All Test numbers are tagged
`"descriptive/confirmatory, not used for selection"`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS, build_estimator, compute_metrics
from src.model_selection import (
    BlockedCVFold,
    _predict_sarima_causal,
    _resolve_interim_path,
    _resolve_processed_dir,
    _slice_by_dates,
    generate_expanding_blocked_folds,
    load_train_val_only,
)
from src.models.train_lstm import TrafficMultiHorizonLSTM
from src.stage2_5_ablation import get_ablation_feature_sets
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES
from src.stage2_8_spatial_models import (
    CALENDAR_COLS,
    CAMERA_NODE_COLS,
    SpatialGCNGRU,
    build_correlation_adjacency,
    build_intraday_node_tensors,
    fit_transform_node_scaler,
    set_seed,
)
from src.stage2_9_temporal_ablation import TemporalOnlyGRU
from src.utils import load_config

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_PLAN_PATH = PROJECT_ROOT / "analysis_plan.json"

CAMERA_LAG_CHANNELS: List[str] = (
    [f"QueueDensity{i}" for i in range(1, 7)]
    + [f"StopDensity{i}" for i in range(1, 7)]
)
ROLLING_CONTEXT_COLS: List[str] = [
    "Approach1_Queue_roll_mean_4",
    "Approach1_Queue_roll_std_4",
    "Approach1_Queue_roll_mean_8",
    "Approach1_Queue_roll_std_8",
]
GLOBAL_CONTEXT_COLS: List[str] = ROLLING_CONTEXT_COLS + list(CALENDAR_COLS)


def get_xgb_6cam_feature_cols() -> List[str]:
    """Exact 68 camera-level engineered feature column names shared by XGBoost_6Cam and matched DL."""
    lag_cols = [f"{ch}_lag{k}" for ch in CAMERA_LAG_CHANNELS for k in range(5)]
    return lag_cols + list(GLOBAL_CONTEXT_COLS)


def build_6cam_engineered_table(
    df_interim: pd.DataFrame,
    target_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build exact 68 leakage-free features (12 cam lags 0..4 + 4 strictly-past rolling + 4 cal)."""
    req_cols = list(CAMERA_LAG_CHANNELS) + ["Approach1_Queue"]
    df_sorted = df_interim[req_cols].sort_index()
    full_grid = pd.date_range(df_sorted.index.min(), df_sorted.index.max(), freq="15min", name="datetime")
    df_grid = df_sorted.reindex(full_grid)

    feat_data: Dict[str, Any] = {}
    for ch in CAMERA_LAG_CHANNELS:
        for k in range(5):
            feat_data[f"{ch}_lag{k}"] = df_grid[ch] if k == 0 else df_grid[ch].shift(k)

    shifted_target = df_grid["Approach1_Queue"].shift(1)
    for w in (4, 8):
        r = shifted_target.rolling(window=w, min_periods=w)
        feat_data[f"Approach1_Queue_roll_mean_{w}"] = r.mean()
        feat_data[f"Approach1_Queue_roll_std_{w}"] = r.std()

    mod = df_grid.index.hour * 60 + df_grid.index.minute
    dow = df_grid.index.day_of_week
    feat_data["time_sin"] = np.sin(2 * np.pi * mod / 1440.0)
    feat_data["time_cos"] = np.cos(2 * np.pi * mod / 1440.0)
    feat_data["day_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat_data["day_cos"] = np.cos(2 * np.pi * dow / 7.0)

    out = pd.DataFrame(feat_data, index=df_grid.index).loc[target_index, get_xgb_6cam_feature_cols()]
    if out.isna().any().any():
        raise ValueError("NaNs detected in 6-camera engineered features.")
    return out


class TimeOfDayProfileModel:
    """Causal baseline predicting mean target by (15-min slot-of-day, is_weekend) from training days."""

    def __init__(self) -> None:
        self.slot_daytype_means_: Dict[str, Dict[Tuple[str, bool], float]] = {}
        self.slot_means_: Dict[str, Dict[str, float]] = {}
        self.global_means_: Dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> "TimeOfDayProfileModel":
        slots = train_df.index.strftime("%H:%M")
        is_wknd = train_df.index.day_of_week >= 5
        for h_col in HORIZONS:
            y = train_df[h_col].to_numpy(dtype=float)
            tmp = pd.DataFrame({"slot": slots, "wknd": is_wknd, "y": y})
            self.slot_daytype_means_[h_col] = {
                (str(k[0]), bool(k[1])): float(v)
                for k, v in tmp.groupby(["slot", "wknd"])["y"].mean().items()
            }
            self.slot_means_[h_col] = {
                str(k): float(v) for k, v in tmp.groupby("slot")["y"].mean().items()
            }
            self.global_means_[h_col] = float(np.mean(y))
        return self

    def predict(self, eval_index: pd.DatetimeIndex) -> np.ndarray:
        slots = eval_index.strftime("%H:%M")
        is_wknd = eval_index.day_of_week >= 5
        preds = np.zeros((len(eval_index), len(HORIZONS)), dtype=float)
        for h_idx, h_col in enumerate(HORIZONS):
            sd_map = self.slot_daytype_means_[h_col]
            s_map = self.slot_means_[h_col]
            g_mean = self.global_means_[h_col]
            preds[:, h_idx] = [
                sd_map.get((str(s), bool(w)), s_map.get(str(s), g_mean))
                for s, w in zip(slots, is_wknd)
            ]
        return preds


class MatchedMultiHorizonNet(nn.Module):
    """6-node RNN / GCN-RNN receiving the exact 68 engineered features (rolling + calendar context)."""

    engineered_feature_cols: List[str] = get_xgb_6cam_feature_cols()

    def __init__(
        self,
        arch_type: str,
        adj_norm: Optional[np.ndarray] = None,
        num_nodes: int = 6,
        in_features: int = 2,
        node_hidden: int = 16,
        rnn_hidden: int = 32,
        ctx_dim: int = 8,
        out_horizons: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.arch_type = arch_type
        self.num_nodes = num_nodes
        self.engineered_feature_cols = get_xgb_6cam_feature_cols()
        if adj_norm is not None:
            self.register_buffer("adj", torch.tensor(adj_norm, dtype=torch.float32))
        else:
            self.register_buffer("adj", torch.eye(num_nodes, dtype=torch.float32))

        self.node_lin = nn.Linear(in_features, node_hidden)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        rnn_in = num_nodes * node_hidden + ctx_dim
        if arch_type == "lstm":
            self.rnn = nn.LSTM(input_size=rnn_in, hidden_size=rnn_hidden, num_layers=1, batch_first=True)
        else:
            self.rnn = nn.GRU(input_size=rnn_in, hidden_size=rnn_hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(rnn_hidden + ctx_dim, out_horizons)

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        b, t_len, v, f = x_seq.shape
        x_flat = x_seq.reshape(b * t_len, v, f)
        if self.arch_type == "gcn_gru":
            x_flat = torch.matmul(self.adj, x_flat)
        h_node = self.drop(self.act(self.node_lin(x_flat))).reshape(b, t_len, v * self.node_lin.out_features)
        # Repeat standardized rolling+calendar context at every step AND head (matching tree context)
        ctx_seq = x_ctx.unsqueeze(1).expand(b, t_len, x_ctx.shape[-1])
        h_in = torch.cat([h_node, ctx_seq], dim=-1)
        rnn_out, _ = self.rnn(h_in)
        h_last = self.drop(rnn_out[:, -1, :])
        return self.head(torch.cat([h_last, x_ctx], dim=-1))


def fit_transform_context_scaler(
    ctx_train: np.ndarray,
    *ctx_others: np.ndarray,
) -> Tuple[np.ndarray, ...]:
    """Standardize global context columns strictly using training mean and std."""
    mean = ctx_train.mean(axis=0, keepdims=True)
    std = ctx_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    out = [(ctx_train - mean) / std]
    for arr in ctx_others:
        out.append((arr - mean) / std)
    return tuple(out)


def sample_random_search_spaces(n_trials: int = 6, sampler_seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    """Pre-register exact equal N-trial random-search configurations per model family."""
    rng = np.random.default_rng(sampler_seed)
    xgb_trials: List[Dict[str, Any]] = []
    for _ in range(n_trials):
        xgb_trials.append({
            "n_estimators": int(rng.choice([80, 120, 150, 200, 250])),
            "max_depth": int(rng.choice([3, 4, 5, 6])),
            "learning_rate": float(rng.choice([0.03, 0.05, 0.08, 0.10])),
            "subsample": float(rng.choice([0.7, 0.8, 0.9])),
            "colsample_bytree": float(rng.choice([0.7, 0.8, 1.0])),
        })

    rf_trials: List[Dict[str, Any]] = []
    for _ in range(n_trials):
        md = rng.choice([8, 10, 12, 16, None])
        rf_trials.append({
            "n_estimators": int(rng.choice([100, 150, 200, 250])),
            "max_depth": None if md is None else int(md),
            "min_samples_split": int(rng.choice([2, 4, 6, 8])),
            "max_features": float(rng.choice([0.5, 0.7, 1.0])),
        })

    dl_trials: List[Dict[str, Any]] = []
    for _ in range(n_trials):
        dl_trials.append({
            "learning_rate": float(rng.choice([0.001, 0.002, 0.003, 0.005])),
            "weight_decay": float(rng.choice([1e-4, 5e-4, 1e-3, 5e-3])),
            "dropout": float(rng.choice([0.1, 0.2, 0.3])),
            "node_hidden": int(rng.choice([8, 16, 24])),
            "rnn_hidden": int(rng.choice([16, 32, 48])),
            "batch_size": int(rng.choice([32, 64])),
            "epochs": 80,
            "patience": 15,
        })

    return {"XGBoost": xgb_trials, "RandomForest": rf_trials, "DL": dl_trials}


def _build_native_model(
    arch_type: str,
    hp: Dict[str, Any],
    adj_norm: Optional[np.ndarray] = None,
) -> nn.Module:
    nh = int(hp["node_hidden"])
    rh = int(hp["rnn_hidden"])
    do = float(hp["dropout"])
    if arch_type == "lstm":
        return TrafficMultiHorizonLSTM(num_nodes=6, node_hidden=nh, lstm_hidden=rh, dropout=do)
    if arch_type == "gru_only":
        return TemporalOnlyGRU(num_nodes=6, node_hidden=nh, gru_hidden=rh, dropout=do)
    if arch_type == "gcn_gru":
        assert adj_norm is not None
        return SpatialGCNGRU(adj_norm=adj_norm, gcn_hidden=nh, gru_hidden=rh, dropout=do)
    raise ValueError(f"Unknown arch_type: {arch_type}")


def _train_dl_fit(
    variant: str,
    arch_type: str,
    hp: Dict[str, Any],
    seed: int,
    X_tr: np.ndarray,
    ctx_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    ctx_eval: np.ndarray,
    adj_norm: Optional[np.ndarray],
    X_val: Optional[np.ndarray] = None,
    ctx_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    fixed_epochs: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """Train one native or matched 6-node DL model; returns (eval_preds, best_epoch, best_val_mae)."""
    torch.set_num_threads(1)
    set_seed(seed)
    if variant == "matched":
        model = MatchedMultiHorizonNet(
            arch_type=arch_type,
            adj_norm=adj_norm,
            node_hidden=int(hp["node_hidden"]),
            rnn_hidden=int(hp["rnn_hidden"]),
            ctx_dim=ctx_tr.shape[1],
            dropout=float(hp["dropout"]),
        )
    else:
        model = _build_native_model(arch_type, hp, adj_norm=adj_norm)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
    )
    criterion = nn.L1Loss()
    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(ctx_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.float32),
        ),
        batch_size=int(hp["batch_size"]),
        shuffle=True,
    )

    if fixed_epochs is not None:
        for _ in range(int(fixed_epochs)):
            model.train()
            for bx, bc, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(bx, bc), by)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            preds = model(
                torch.tensor(X_eval, dtype=torch.float32),
                torch.tensor(ctx_eval, dtype=torch.float32),
            ).numpy()
        return preds, int(fixed_epochs), float("nan")

    assert X_val is not None and ctx_val is not None and y_val is not None
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    ctx_val_t = torch.tensor(ctx_val, dtype=torch.float32)
    best_val_mae = float("inf")
    best_state = None
    best_epoch = 1
    wait = 0
    max_epochs = int(hp["epochs"])
    patience = int(hp["patience"])

    for epoch in range(1, max_epochs + 1):
        model.train()
        for bx, bc, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx, bc), by)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            vp = model(X_val_t, ctx_val_t).numpy()
        v_mae = float(np.mean(np.abs(y_val - vp)))
        if v_mae < best_val_mae - 1e-6:
            best_val_mae = v_mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(
            torch.tensor(X_eval, dtype=torch.float32),
            torch.tensor(ctx_eval, dtype=torch.float32),
        ).numpy()
    return preds, best_epoch, best_val_mae


def _run_dl_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Process-pool worker wrapper for DL search and seed evaluation."""
    if job["scaler_mode"] == "early_stop":
        X_tr_s, X_va_s, X_ev_s, _, _ = fit_transform_node_scaler(job["X_tr"], job["X_va"], job["X_ev"])
        if job["variant"] == "matched":
            ctx_tr_s, ctx_va_s, ctx_ev_s = fit_transform_context_scaler(job["ctx_tr"], job["ctx_va"], job["ctx_ev"])
        else:
            ctx_tr_s, ctx_va_s, ctx_ev_s = job["ctx_tr"], job["ctx_va"], job["ctx_ev"]
        preds, best_ep, best_v_mae = _train_dl_fit(
            variant=job["variant"],
            arch_type=job["arch_type"],
            hp=job["hp"],
            seed=int(job["seed"]),
            X_tr=X_tr_s,
            ctx_tr=ctx_tr_s,
            y_tr=job["y_tr"],
            X_eval=X_ev_s,
            ctx_eval=ctx_ev_s,
            adj_norm=job["adj_norm"],
            X_val=X_va_s,
            ctx_val=ctx_va_s,
            y_val=job["y_va"],
            fixed_epochs=None,
        )
    else:
        # Fixed-epoch refit strictly on full outer_train / Train+Val (zero val partition)
        X_tr_s, _, X_ev_s, _, _ = fit_transform_node_scaler(job["X_tr"], job["X_ev"], job["X_ev"])
        if job["variant"] == "matched":
            ctx_tr_s, ctx_ev_s = fit_transform_context_scaler(job["ctx_tr"], job["ctx_ev"])
        else:
            ctx_tr_s, ctx_ev_s = job["ctx_tr"], job["ctx_ev"]
        preds, best_ep, best_v_mae = _train_dl_fit(
            variant=job["variant"],
            arch_type=job["arch_type"],
            hp=job["hp"],
            seed=int(job["seed"]),
            X_tr=X_tr_s,
            ctx_tr=ctx_tr_s,
            y_tr=job["y_tr"],
            X_eval=X_ev_s,
            ctx_eval=ctx_ev_s,
            adj_norm=job["adj_norm"],
            fixed_epochs=int(job["fixed_epochs"]),
        )
    return {
        "job_key": job["job_key"],
        "fold_id": job.get("fold_id"),
        "model": job["model"],
        "trial_idx": job.get("trial_idx"),
        "seed": int(job["seed"]),
        "best_epoch": best_ep,
        "best_val_mae": best_v_mae,
        "preds": preds,
    }


def run_gcn_sanity_gate(
    plan_path: Path = DEFAULT_PLAN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Step 2 blocking gate: verify SpatialGCNGRU(I) matches TemporalOnlyGRU within seed noise on CV."""
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in plan["seeds"]]
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)
    cv_cfg = cfg["model_selection"]["cv"]
    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )

    hp = {"learning_rate": 0.003, "weight_decay": 0.001, "dropout": 0.2, "node_hidden": 16, "rnn_hidden": 32, "batch_size": 64, "epochs": 80, "patience": 15}
    eye_adj = np.eye(6, dtype=np.float32)

    jobs: List[Dict[str, Any]] = []
    fold_y: Dict[int, np.ndarray] = {}
    for f in folds:
        in_tr = _slice_by_dates(tv_df, f.inner_train_dates)
        in_va = _slice_by_dates(tv_df, f.inner_val_dates)
        f_va = _slice_by_dates(tv_df, f.val_dates)
        fold_y[f.fold_id] = f_va[HORIZONS].to_numpy(dtype=np.float32)
        X_itr = build_intraday_node_tensors(df_interim_tv, in_tr.index, CAMERA_NODE_COLS, 5)
        X_iva = build_intraday_node_tensors(df_interim_tv, in_va.index, CAMERA_NODE_COLS, 5)
        X_fva = build_intraday_node_tensors(df_interim_tv, f_va.index, CAMERA_NODE_COLS, 5)
        c_itr = in_tr[CALENDAR_COLS].to_numpy(np.float32)
        c_iva = in_va[CALENDAR_COLS].to_numpy(np.float32)
        c_fva = f_va[CALENDAR_COLS].to_numpy(np.float32)
        y_itr = in_tr[HORIZONS].to_numpy(np.float32)
        y_iva = in_va[HORIZONS].to_numpy(np.float32)

        for arch_type, m_lbl in (("gru_only", "GRU_Only_6Node_Gate"), ("gcn_gru", "GCN_GRU_6Node_IdentityGate")):
            for s in seeds:
                jobs.append({
                    "job_key": (f.fold_id, m_lbl, s),
                    "fold_id": f.fold_id,
                    "model": m_lbl,
                    "seed": s,
                    "scaler_mode": "early_stop",
                    "variant": "native",
                    "arch_type": arch_type,
                    "hp": hp,
                    "X_tr": X_itr,
                    "X_va": X_iva,
                    "X_ev": X_fva,
                    "ctx_tr": c_itr,
                    "ctx_va": c_iva,
                    "ctx_ev": c_fva,
                    "y_tr": y_itr,
                    "y_va": y_iva,
                    "adj_norm": eye_adj,
                })

    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            res_list = list(pool.map(_run_dl_worker, jobs))
    else:
        res_list = [_run_dl_worker(j) for j in jobs]

    rows = []
    for r in res_list:
        mae = float(np.mean(np.abs(fold_y[r["fold_id"]] - r["preds"])))
        rows.append({"fold_id": r["fold_id"], "model": r["model"], "seed": r["seed"], "mae": mae, "best_epoch": r["best_epoch"]})
    df_gate = pd.DataFrame(rows)

    gru_sub = df_gate[df_gate["model"] == "GRU_Only_6Node_Gate"]
    gcn_sub = df_gate[df_gate["model"] == "GCN_GRU_6Node_IdentityGate"]
    gru_seed_means = gru_sub.groupby("seed")["mae"].mean()
    gcn_seed_means = gcn_sub.groupby("seed")["mae"].mean()
    gru_mean = float(gru_seed_means.mean())
    gru_seed_sd = float(gru_seed_means.std(ddof=1))
    gcn_mean = float(gcn_seed_means.mean())
    delta_mae = abs(gcn_mean - gru_mean)
    max_per_seed_diff = float(np.max(np.abs(gcn_sub.sort_values(["fold_id", "seed"])["mae"].to_numpy() - gru_sub.sort_values(["fold_id", "seed"])["mae"].to_numpy())))

    # Check normalization, negative weights, skip path, and layer count on Train correlation adjacency
    tr_df = pd.read_parquet(_resolve_processed_dir(cfg) / cfg["data"]["train_filename"])
    tr_dates = set(tr_df.index.normalize().unique())
    c6, a6 = build_correlation_adjacency(df_interim_tv[df_interim_tv.index.normalize().isin(tr_dates)], [q for q, _ in CAMERA_NODE_COLS], 0.0)
    passed = bool(delta_mae < gru_seed_sd or max_per_seed_diff < 1e-6)

    result = {
        "passed": passed,
        "gru_cv_mae_mean": gru_mean,
        "gru_seed_sd": gru_seed_sd,
        "gcn_identity_cv_mae_mean": gcn_mean,
        "abs_delta_mae": delta_mae,
        "max_seed_fold_diff": max_per_seed_diff,
        "adj_normalization": "Symmetric D^{-1/2} A D^{-1/2} with self-loops=1.0",
        "negative_corr_raw_min": float(c6.min().min()),
        "negative_weights_clipped_to_zero": bool(float(a6.min().min()) >= 0.0),
        "adj_norm_min_max": [float(a6.min().min()), float(a6.max().max())],
        "has_residual_skip_path": False,
        "n_gcn_layers": 1,
    }
    print("\n=== STEP 2: GCN IDENTITY-ADJACENCY SANITY GATE ===")
    print(json.dumps(result, indent=2))
    if not passed:
        raise RuntimeError(f"GCN Sanity Gate FAILED: |delta MAE|={delta_mae:.6f} >= GRU seed SD={gru_seed_sd:.6f}")
    return result


def _tab_predict_single(
    est_name: str,
    hp: Dict[str, Any],
    seed: int,
    X_tr: pd.DataFrame,
    y_tr_df: pd.DataFrame,
    X_ev: pd.DataFrame,
) -> np.ndarray:
    """Fit 4 per-horizon tabular estimators with explicit seed and return (N, 4) matrix."""
    preds = np.zeros((len(X_ev), len(HORIZONS)), dtype=float)
    for h_idx, h_col in enumerate(HORIZONS):
        if est_name == "RandomForest":
            from sklearn.ensemble import RandomForestRegressor
            est = RandomForestRegressor(random_state=seed, n_jobs=-1, **hp)
        else:
            import xgboost as xgb
            est = xgb.XGBRegressor(random_state=seed, n_jobs=-1, **hp)
        est.fit(X_tr, y_tr_df[h_col])
        preds[:, h_idx] = est.predict(X_ev)
    return preds


def _eval_and_format_predictions(
    protocol: str,
    split_scope: str,
    model: str,
    model_family: str,
    seed: str,
    timestamps: pd.DatetimeIndex,
    y_true_mat: np.ndarray,
    y_pred_mat: np.ndarray,
    fold_ids: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for h_idx, h_col in enumerate(HORIZONS):
        df_h = pd.DataFrame({
            "protocol": protocol,
            "split_scope": split_scope,
            "fold_id": fold_ids if fold_ids is not None else -1,
            "timestamp": timestamps,
            "date": timestamps.strftime("%Y-%m-%d"),
            "horizon": h_col,
            "horizon_min": HORIZON_MINUTES[h_col],
            "model": model,
            "model_family": model_family,
            "seed": str(seed),
            "y_true": y_true_mat[:, h_idx].astype(float),
            "y_pred": y_pred_mat[:, h_idx].astype(float),
        })
        frames.append(df_h)
    return pd.concat(frames, ignore_index=True)


def _summarize_metrics(preds_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(protocol, split_scope, model, seed) metrics + Mean_15_60m across horizons."""
    rows: List[Dict[str, Any]] = []
    for (prot, scope, model, fam, seed), grp in preds_df.groupby(
        ["protocol", "split_scope", "model", "model_family", "seed"]
    ):
        subsets = [("All", grp)]
        if scope == "Test":
            subsets.append(("Clean_Days_3d", grp[grp["date"].isin(CLEAN_DATES)]))
            subsets.append(("Anomalous_Days_3d", grp[grp["date"].isin(ANOMALOUS_DATES)]))
        for sub_name, sub_df in subsets:
            h_metrics = []
            for h_col in HORIZONS:
                hs = sub_df[sub_df["horizon"] == h_col]
                m = compute_metrics(hs["y_true"].to_numpy(), hs["y_pred"].to_numpy())
                h_metrics.append(m)
            mean_m = {k: float(np.mean([hm[k] for hm in h_metrics])) for k in ("mae", "rmse", "wmape", "smape")}
            rows.append({
                "protocol": prot,
                "split_scope": scope,
                "test_subset": sub_name,
                "model": model,
                "model_family": fam,
                "seed": seed,
                "n_days": int(sub_df["date"].nunique()),
                "n_origins": int(sub_df["timestamp"].nunique()),
                **mean_m,
                "evaluation_role": "descriptive/confirmatory, not used for selection" if scope == "Test" else "cv_oof_descriptive",
            })
    return pd.DataFrame(rows)


def run_equal_protocols(
    plan_path: Path = DEFAULT_PLAN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_workers: int = 4,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Protocol X (equal 34-day Train+Val refit + OOF CV) and Protocol Y (equal 28-day Train-only)."""
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    res_dir = out_dir or (PROJECT_ROOT / "results" / "equal_protocol")
    res_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in plan["seeds"]]
    search_seed = int(plan["search_sampler_seed"])
    n_trials = int(plan["n_random_search_trials"])
    search_spaces = plan["search_spaces"]

    proc_dir = _resolve_processed_dir(cfg)
    data_cfg = cfg["data"]
    train_df = pd.read_parquet(proc_dir / data_cfg["train_filename"]).sort_index()
    val_df = pd.read_parquet(proc_dir / data_cfg["val_filename"]).sort_index()
    test_df = pd.read_parquet(proc_dir / data_cfg["test_filename"]).sort_index()
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()

    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)
    assert set(test_df.index.strftime("%Y-%m-%d").unique()) == test_dates
    assert set(tv_df.index.strftime("%Y-%m-%d").unique()).isdisjoint(test_dates)

    cv_cfg = cfg["model_selection"]["cv"]
    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )

    ablation_sets = get_ablation_feature_sets()
    feat_6cam_df_tv = build_6cam_engineered_table(df_interim_tv, tv_df.index)
    feat_6cam_df_test = build_6cam_engineered_table(df_interim_all, test_df.index)
    feat_6cam_cols = get_xgb_6cam_feature_cols()
    canonical_38_cols = [c for c in tv_df.columns if not c.startswith("target_h")]

    dl_models = [
        ("GRU_6Node_native", "native", "gru_only", "Recurrent NN"),
        ("GRU_6Node_matched", "matched", "gru_only", "Recurrent NN"),
        ("LSTM_6Node_native", "native", "lstm", "Recurrent NN"),
        ("LSTM_6Node_matched", "matched", "lstm", "Recurrent NN"),
        ("GCN_GRU_6Node_native", "native", "gcn_gru", "Graph RNN"),
        ("GCN_GRU_6Node_matched", "matched", "gcn_gru", "Graph RNN"),
    ]
    tabular_models = [
        ("XGBoost_Exp_A_App1", "XGBoost", "GBDT", ablation_sets["Exp_A_Approach1"], tv_df, test_df),
        ("XGBoost_Exp_B_App1_App2", "XGBoost", "GBDT", ablation_sets["Exp_B_App1_App2"], tv_df, test_df),
        ("XGBoost_6Cam", "XGBoost", "GBDT", feat_6cam_cols, feat_6cam_df_tv, feat_6cam_df_test),
        ("RandomForest", "RandomForest", "Tree Ensemble", canonical_38_cols, tv_df, test_df),
    ]

    trial_logs: List[Dict[str, Any]] = []
    all_pred_frames: List[pd.DataFrame] = []

    # =========================================================================
    # PROTOCOL X: Equal inner blocked CV (34d) + Equal Train+Val (34d) refit
    # =========================================================================
    print("\n=== RUNNING PROTOCOL X (Equal Inner Blocked CV + 34-Day Train+Val Refit) ===")
    sar_cfg = cfg["models"]["sarima"]
    q_cam_cols = [q for q, _ in CAMERA_NODE_COLS]

    # Deterministic OOF + Test baselines for Protocol X
    oof_tod_preds, oof_tod_ts, oof_tod_y, oof_tod_fids = [], [], [], []
    oof_p_preds, oof_sar_preds = [], []
    for f in folds:
        f_tr = _slice_by_dates(tv_df, f.train_dates)
        f_va = _slice_by_dates(tv_df, f.val_dates)
        y_fva = f_va[HORIZONS].to_numpy(dtype=float)
        oof_tod_ts.append(f_va.index)
        oof_tod_y.append(y_fva)
        oof_tod_fids.append(np.full(len(f_va), f.fold_id, dtype=int))
        oof_tod_preds.append(TimeOfDayProfileModel().fit(f_tr).predict(f_va.index))
        p_col = f_va["Approach1_Queue_lag0"].to_numpy(dtype=float)
        oof_p_preds.append(np.column_stack([p_col] * 4))
        oof_sar_preds.append(_predict_sarima_causal(
            df_interim_tv=df_interim_tv,
            fit_dates=f.train_dates,
            eval_dates=f.val_dates,
            eval_origins=f_va.index,
            gap_dates=f.gap_dates,
            order=tuple(sar_cfg["order"]),
            seasonal_order=tuple(sar_cfg["seasonal_order"]),
            maxiter=int(sar_cfg["maxiter"]),
        ))

    oof_idx = pd.DatetimeIndex(np.concatenate([idx.to_numpy() for idx in oof_tod_ts]))
    oof_y_mat = np.vstack(oof_tod_y)
    oof_fids_arr = np.concatenate(oof_tod_fids)
    for m_lbl, fam, oof_m in [
        ("Persistence", "Baseline", np.vstack(oof_p_preds)),
        ("TimeOfDay_Profile", "Baseline", np.vstack(oof_tod_preds)),
        ("SARIMA", "Statistical", np.vstack(oof_sar_preds)),
    ]:
        all_pred_frames.append(_eval_and_format_predictions("Protocol_X", "OOF_CV", m_lbl, fam, "deterministic", oof_idx, oof_y_mat, oof_m, oof_fids_arr))

    # Protocol X Test baselines (34d fit -> 288 Test origins)
    tv_dates_tuple = tuple(sorted(tv_df.index.strftime("%Y-%m-%d").unique()))
    te_dates_tuple = tuple(sorted(test_df.index.strftime("%Y-%m-%d").unique()))
    y_test_mat = test_df[HORIZONS].to_numpy(dtype=float)
    tod_tv = TimeOfDayProfileModel().fit(tv_df).predict(test_df.index)
    p_te = np.column_stack([test_df["Approach1_Queue_lag0"].to_numpy(dtype=float)] * 4)
    sar_te = _predict_sarima_causal(
        df_interim_all, tv_dates_tuple, te_dates_tuple, test_df.index,
        order=tuple(sar_cfg["order"]), seasonal_order=tuple(sar_cfg["seasonal_order"]), maxiter=int(sar_cfg["maxiter"]),
    )
    for m_lbl, fam, te_m in [
        ("Persistence", "Baseline", p_te),
        ("TimeOfDay_Profile", "Baseline", tod_tv),
        ("SARIMA", "Statistical", sar_te),
    ]:
        all_pred_frames.append(_eval_and_format_predictions("Protocol_X", "Test", m_lbl, fam, "deterministic", test_df.index, y_test_mat, te_m))

    # Protocol X Tabular models: equal N-trial search inside CV -> OOF 5 seeds -> 34d refit 5 seeds on Test
    for m_lbl, est_name, fam, feat_cols, tv_feat_src, te_feat_src in tabular_models:
        grid = search_spaces[est_name]
        winning_trials: List[int] = []
        trial_mean_scores: Dict[int, List[float]] = {ti: [] for ti in range(n_trials)}
        oof_by_seed: Dict[int, List[np.ndarray]] = {s: [] for s in seeds}

        for f in folds:
            in_tr = _slice_by_dates(tv_df, f.inner_train_dates)
            in_va = _slice_by_dates(tv_df, f.inner_val_dates)
            f_tr = _slice_by_dates(tv_df, f.train_dates)
            f_va = _slice_by_dates(tv_df, f.val_dates)
            X_itr = _slice_by_dates(tv_feat_src, f.inner_train_dates)[feat_cols]
            X_iva = _slice_by_dates(tv_feat_src, f.inner_val_dates)[feat_cols]
            X_ftr = _slice_by_dates(tv_feat_src, f.train_dates)[feat_cols]
            X_fva = _slice_by_dates(tv_feat_src, f.val_dates)[feat_cols]

            best_ti = 0
            best_mae = float("inf")
            for ti, hp in enumerate(grid):
                p_iva = _tab_predict_single(est_name, hp, search_seed, X_itr, in_tr, X_iva)
                mae_4h = float(np.mean(np.abs(in_va[HORIZONS].to_numpy(dtype=float) - p_iva)))
                trial_mean_scores[ti].append(mae_4h)
                trial_logs.append({"protocol": "Protocol_X", "fold_id": f.fold_id, "model": m_lbl, "trial_idx": ti, "hp_json": json.dumps(hp, sort_keys=True), "inner_val_mae": mae_4h})
                if mae_4h < best_mae:
                    best_mae = mae_4h
                    best_ti = ti
            winning_trials.append(best_ti)
            best_hp = grid[best_ti]
            for s in seeds:
                oof_by_seed[s].append(_tab_predict_single(est_name, best_hp, s, X_ftr, f_tr, X_fva))

        for s in seeds:
            all_pred_frames.append(_eval_and_format_predictions("Protocol_X", "OOF_CV", m_lbl, fam, str(s), oof_idx, oof_y_mat, np.vstack(oof_by_seed[s]), oof_fids_arr))

        # Choose global modal trial across folds (tie-break by lowest mean inner_val MAE)
        counts = Counter(winning_trials)
        final_ti = sorted(counts.items(), key=lambda kv: (-kv[1], float(np.mean(trial_mean_scores[kv[0]])), kv[0]))[0][0]
        final_hp = grid[final_ti]
        X_tv_full = tv_feat_src.loc[tv_df.index, feat_cols]
        X_te_full = te_feat_src.loc[test_df.index, feat_cols]
        for s in seeds:
            te_preds = _tab_predict_single(est_name, final_hp, s, X_tv_full, tv_df, X_te_full)
            all_pred_frames.append(_eval_and_format_predictions("Protocol_X", "Test", m_lbl, fam, str(s), test_df.index, y_test_mat, te_preds))

    # Protocol X DL: inner-CV search -> OOF 5 seeds (fixed fold best_epoch) -> 34d refit 5 seeds (median epoch)
    dl_grid = search_spaces["DL"]
    fold_dl_cache: Dict[int, Dict[str, Any]] = {}
    px_search_jobs: List[Dict[str, Any]] = []

    for f in folds:
        in_tr = _slice_by_dates(tv_df, f.inner_train_dates)
        in_va = _slice_by_dates(tv_df, f.inner_val_dates)
        f_tr = _slice_by_dates(tv_df, f.train_dates)
        f_va = _slice_by_dates(tv_df, f.val_dates)
        X_itr = build_intraday_node_tensors(df_interim_tv, in_tr.index, CAMERA_NODE_COLS, 5)
        X_iva = build_intraday_node_tensors(df_interim_tv, in_va.index, CAMERA_NODE_COLS, 5)
        X_ftr = build_intraday_node_tensors(df_interim_tv, f_tr.index, CAMERA_NODE_COLS, 5)
        X_fva = build_intraday_node_tensors(df_interim_tv, f_va.index, CAMERA_NODE_COLS, 5)

        _, adj_in_df = build_correlation_adjacency(_slice_by_dates(df_interim_tv, f.inner_train_dates), q_cam_cols, 0.0)
        _, adj_ftr_df = build_correlation_adjacency(_slice_by_dates(df_interim_tv, f.train_dates), q_cam_cols, 0.0)

        fold_dl_cache[f.fold_id] = {
            "X_itr": X_itr, "X_iva": X_iva, "X_ftr": X_ftr, "X_fva": X_fva,
            "cal_itr": in_tr[CALENDAR_COLS].to_numpy(np.float32), "cal_iva": in_va[CALENDAR_COLS].to_numpy(np.float32),
            "cal_ftr": f_tr[CALENDAR_COLS].to_numpy(np.float32), "cal_fva": f_va[CALENDAR_COLS].to_numpy(np.float32),
            "ctx_itr": feat_6cam_df_tv.loc[in_tr.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "ctx_iva": feat_6cam_df_tv.loc[in_va.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "ctx_ftr": feat_6cam_df_tv.loc[f_tr.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "ctx_fva": feat_6cam_df_tv.loc[f_va.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "y_itr": in_tr[HORIZONS].to_numpy(np.float32), "y_iva": in_va[HORIZONS].to_numpy(np.float32),
            "y_ftr": f_tr[HORIZONS].to_numpy(np.float32), "y_fva": f_va[HORIZONS].to_numpy(np.float32),
            "adj_in": adj_in_df.to_numpy(np.float32), "adj_ftr": adj_ftr_df.to_numpy(np.float32),
        }
        fc = fold_dl_cache[f.fold_id]
        for m_lbl, variant, arch_type, _ in dl_models:
            ctx_tr_use = fc["ctx_itr"] if variant == "matched" else fc["cal_itr"]
            ctx_va_use = fc["ctx_iva"] if variant == "matched" else fc["cal_iva"]
            for ti, hp in enumerate(dl_grid):
                px_search_jobs.append({
                    "job_key": (f.fold_id, m_lbl, ti), "fold_id": f.fold_id, "model": m_lbl,
                    "trial_idx": ti, "seed": search_seed, "scaler_mode": "early_stop",
                    "variant": variant, "arch_type": arch_type, "hp": hp,
                    "X_tr": fc["X_itr"], "X_va": fc["X_iva"], "X_ev": fc["X_iva"],
                    "ctx_tr": ctx_tr_use, "ctx_va": ctx_va_use, "ctx_ev": ctx_va_use,
                    "y_tr": fc["y_itr"], "y_va": fc["y_iva"], "adj_norm": fc["adj_in"],
                })

    print(f"[Protocol X] Running {len(px_search_jobs)} DL random-search jobs (workers={max_workers})...")
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            px_search_res = list(pool.map(_run_dl_worker, px_search_jobs))
    else:
        px_search_res = [_run_dl_worker(j) for j in px_search_jobs]

    px_best_by_fm: Dict[Tuple[int, str], Tuple[int, int, float]] = {}
    for res in px_search_res:
        trial_logs.append({
            "protocol": "Protocol_X", "fold_id": res["fold_id"], "model": res["model"],
            "trial_idx": res["trial_idx"], "hp_json": json.dumps(dl_grid[res["trial_idx"]], sort_keys=True),
            "inner_val_mae": res["best_val_mae"], "best_epoch": res["best_epoch"],
        })
        key = (res["fold_id"], res["model"])
        cur = px_best_by_fm.get(key)
        if cur is None or res["best_val_mae"] < cur[2]:
            px_best_by_fm[key] = (res["trial_idx"], res["best_epoch"], res["best_val_mae"])

    # Dispatch OOF 5-seed fits + 34-day fixed-epoch Test refits in one batch for max worker efficiency
    px_oof_test_jobs: List[Dict[str, Any]] = []
    X_tv_node = build_intraday_node_tensors(df_interim_tv, tv_df.index, CAMERA_NODE_COLS, 5)
    X_te_node = build_intraday_node_tensors(df_interim_all, test_df.index, CAMERA_NODE_COLS, 5)
    _, adj_tv_df = build_correlation_adjacency(df_interim_tv, q_cam_cols, 0.0)
    adj_tv_norm = adj_tv_df.to_numpy(np.float32)

    for m_lbl, variant, arch_type, _ in dl_models:
        fold_tis = [px_best_by_fm[(f.fold_id, m_lbl)][0] for f in folds]
        fold_eps = [px_best_by_fm[(f.fold_id, m_lbl)][1] for f in folds]
        counts = Counter(fold_tis)
        # Scores of each trial across folds
        m_logs = [r for r in trial_logs if r["protocol"] == "Protocol_X" and r["model"] == m_lbl]
        mean_by_ti = {ti: float(np.mean([r["inner_val_mae"] for r in m_logs if r["trial_idx"] == ti])) for ti in range(n_trials)}
        final_ti = sorted(counts.items(), key=lambda kv: (-kv[1], mean_by_ti[kv[0]], kv[0]))[0][0]
        median_epoch = int(round(float(np.median(fold_eps))))

        for f in folds:
            fc = fold_dl_cache[f.fold_id]
            ti_f, ep_f, _ = px_best_by_fm[(f.fold_id, m_lbl)]
            for s in seeds:
                px_oof_test_jobs.append({
                    "job_key": ("OOF", f.fold_id, m_lbl, s), "fold_id": f.fold_id, "model": m_lbl,
                    "seed": s, "scaler_mode": "fixed_epoch", "fixed_epochs": ep_f,
                    "variant": variant, "arch_type": arch_type, "hp": dl_grid[ti_f],
                    "X_tr": fc["X_ftr"], "X_ev": fc["X_fva"],
                    "ctx_tr": fc["ctx_ftr"] if variant == "matched" else fc["cal_ftr"],
                    "ctx_ev": fc["ctx_fva"] if variant == "matched" else fc["cal_fva"],
                    "y_tr": fc["y_ftr"], "adj_norm": fc["adj_ftr"],
                })
        for s in seeds:
            px_oof_test_jobs.append({
                "job_key": ("TEST_X", m_lbl, s), "fold_id": -1, "model": m_lbl,
                "seed": s, "scaler_mode": "fixed_epoch", "fixed_epochs": median_epoch,
                "variant": variant, "arch_type": arch_type, "hp": dl_grid[final_ti],
                "X_tr": X_tv_node, "X_ev": X_te_node,
                "ctx_tr": feat_6cam_df_tv.loc[tv_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32) if variant == "matched" else tv_df[CALENDAR_COLS].to_numpy(np.float32),
                "ctx_ev": feat_6cam_df_test.loc[test_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32) if variant == "matched" else test_df[CALENDAR_COLS].to_numpy(np.float32),
                "y_tr": tv_df[HORIZONS].to_numpy(np.float32), "adj_norm": adj_tv_norm,
            })

    print(f"[Protocol X] Running {len(px_oof_test_jobs)} DL 5-seed OOF & 34d-refit jobs...")
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            px_ot_res = list(pool.map(_run_dl_worker, px_oof_test_jobs))
    else:
        px_ot_res = [_run_dl_worker(j) for j in px_oof_test_jobs]

    px_res_map = {r["job_key"]: r["preds"] for r in px_ot_res}
    for m_lbl, _, _, fam in dl_models:
        for s in seeds:
            oof_p = np.vstack([px_res_map[("OOF", f.fold_id, m_lbl, s)] for f in folds])
            all_pred_frames.append(_eval_and_format_predictions("Protocol_X", "OOF_CV", m_lbl, fam, str(s), oof_idx, oof_y_mat, oof_p, oof_fids_arr))
            te_p = px_res_map[("TEST_X", m_lbl, s)]
            all_pred_frames.append(_eval_and_format_predictions("Protocol_X", "Test", m_lbl, fam, str(s), test_df.index, y_test_mat, te_p))

    # =========================================================================
    # PROTOCOL Y: Equal 28-day Train-only, 6-day Val tuning, Test evaluation
    # =========================================================================
    print("\n=== RUNNING PROTOCOL Y (Equal 28-Day Train-Only, 6-Day Val Tuning) ===")
    tr_dates_tuple = tuple(sorted(train_df.index.strftime("%Y-%m-%d").unique()))
    va_dates_tuple = tuple(sorted(val_df.index.strftime("%Y-%m-%d").unique()))

    tod_tr = TimeOfDayProfileModel().fit(train_df).predict(test_df.index)
    sar_y = _predict_sarima_causal(
        df_interim_all, tr_dates_tuple, te_dates_tuple, test_df.index,
        gap_dates=va_dates_tuple,
        order=tuple(sar_cfg["order"]), seasonal_order=tuple(sar_cfg["seasonal_order"]), maxiter=int(sar_cfg["maxiter"]),
    )
    for m_lbl, fam, te_m in [
        ("Persistence", "Baseline", p_te),
        ("TimeOfDay_Profile", "Baseline", tod_tr),
        ("SARIMA", "Statistical", sar_y),
    ]:
        all_pred_frames.append(_eval_and_format_predictions("Protocol_Y", "Test", m_lbl, fam, "deterministic", test_df.index, y_test_mat, te_m))

    for m_lbl, est_name, fam, feat_cols, tv_feat_src, te_feat_src in tabular_models:
        grid = search_spaces[est_name]
        X_tr = tv_feat_src.loc[train_df.index, feat_cols]
        X_va = tv_feat_src.loc[val_df.index, feat_cols]
        X_te = te_feat_src.loc[test_df.index, feat_cols]
        best_ti = 0
        best_mae = float("inf")
        for ti, hp in enumerate(grid):
            p_va = _tab_predict_single(est_name, hp, search_seed, X_tr, train_df, X_va)
            mae_va = float(np.mean(np.abs(val_df[HORIZONS].to_numpy(float) - p_va)))
            trial_logs.append({"protocol": "Protocol_Y", "fold_id": 0, "model": m_lbl, "trial_idx": ti, "hp_json": json.dumps(hp, sort_keys=True), "inner_val_mae": mae_va})
            if mae_va < best_mae:
                best_mae = mae_va
                best_ti = ti
        for s in seeds:
            te_p = _tab_predict_single(est_name, grid[best_ti], s, X_tr, train_df, X_te)
            all_pred_frames.append(_eval_and_format_predictions("Protocol_Y", "Test", m_lbl, fam, str(s), test_df.index, y_test_mat, te_p))

    X_y_tr = build_intraday_node_tensors(df_interim_tv, train_df.index, CAMERA_NODE_COLS, 5)
    X_y_va = build_intraday_node_tensors(df_interim_tv, val_df.index, CAMERA_NODE_COLS, 5)
    _, adj_y_df = build_correlation_adjacency(_slice_by_dates(df_interim_tv, tr_dates_tuple), q_cam_cols, 0.0)
    adj_y_norm = adj_y_df.to_numpy(np.float32)

    py_search_jobs: List[Dict[str, Any]] = []
    for m_lbl, variant, arch_type, _ in dl_models:
        ctx_tr = feat_6cam_df_tv.loc[train_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32) if variant == "matched" else train_df[CALENDAR_COLS].to_numpy(np.float32)
        ctx_va = feat_6cam_df_tv.loc[val_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32) if variant == "matched" else val_df[CALENDAR_COLS].to_numpy(np.float32)
        for ti, hp in enumerate(dl_grid):
            py_search_jobs.append({
                "job_key": (m_lbl, ti), "fold_id": 0, "model": m_lbl,
                "trial_idx": ti, "seed": search_seed, "scaler_mode": "early_stop",
                "variant": variant, "arch_type": arch_type, "hp": hp,
                "X_tr": X_y_tr, "X_va": X_y_va, "X_ev": X_y_va,
                "ctx_tr": ctx_tr, "ctx_va": ctx_va, "ctx_ev": ctx_va,
                "y_tr": train_df[HORIZONS].to_numpy(np.float32), "y_va": val_df[HORIZONS].to_numpy(np.float32),
                "adj_norm": adj_y_norm,
            })

    print(f"[Protocol Y] Running {len(py_search_jobs)} DL Val-tuning jobs...")
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            py_search_res = list(pool.map(_run_dl_worker, py_search_jobs))
    else:
        py_search_res = [_run_dl_worker(j) for j in py_search_jobs]

    py_best: Dict[str, Tuple[int, float]] = {}
    for res in py_search_res:
        trial_logs.append({"protocol": "Protocol_Y", "fold_id": 0, "model": res["model"], "trial_idx": res["trial_idx"], "hp_json": json.dumps(dl_grid[res["trial_idx"]], sort_keys=True), "inner_val_mae": res["best_val_mae"], "best_epoch": res["best_epoch"]})
        cur = py_best.get(res["model"])
        if cur is None or res["best_val_mae"] < cur[1]:
            py_best[res["model"]] = (res["trial_idx"], res["best_val_mae"])

    py_test_jobs: List[Dict[str, Any]] = []
    for m_lbl, variant, arch_type, _ in dl_models:
        ti = py_best[m_lbl][0]
        ctx_tr = feat_6cam_df_tv.loc[train_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32) if variant == "matched" else train_df[CALENDAR_COLS].to_numpy(np.float32)
        ctx_va = feat_6cam_df_tv.loc[val_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32) if variant == "matched" else val_df[CALENDAR_COLS].to_numpy(np.float32)
        ctx_te = feat_6cam_df_test.loc[test_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32) if variant == "matched" else test_df[CALENDAR_COLS].to_numpy(np.float32)
        for s in seeds:
            py_test_jobs.append({
                "job_key": ("TEST_Y", m_lbl, s), "fold_id": -1, "model": m_lbl,
                "seed": s, "scaler_mode": "early_stop",
                "variant": variant, "arch_type": arch_type, "hp": dl_grid[ti],
                "X_tr": X_y_tr, "X_va": X_y_va, "X_ev": X_te_node,
                "ctx_tr": ctx_tr, "ctx_va": ctx_va, "ctx_ev": ctx_te,
                "y_tr": train_df[HORIZONS].to_numpy(np.float32), "y_va": val_df[HORIZONS].to_numpy(np.float32),
                "adj_norm": adj_y_norm,
            })

    print(f"[Protocol Y] Running {len(py_test_jobs)} DL 5-seed Train-only Test fits...")
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            py_t_res = list(pool.map(_run_dl_worker, py_test_jobs))
    else:
        py_t_res = [_run_dl_worker(j) for j in py_test_jobs]

    for res in py_t_res:
        fam = next(f_lbl for m_x, _, _, f_lbl in dl_models if m_x == res["model"])
        all_pred_frames.append(_eval_and_format_predictions("Protocol_Y", "Test", res["model"], fam, str(res["seed"]), test_df.index, y_test_mat, res["preds"]))

    preds_all = pd.concat(all_pred_frames, ignore_index=True)
    # Programmatic verification: every model/seed inside each (protocol, split_scope) shares exact origin index
    for (prot, scope), grp_ps in preds_all.groupby(["protocol", "split_scope"]):
        ref_ts = None
        for (m_lbl, s_val), gm in grp_ps.groupby(["model", "seed"]):
            cur_ts = pd.DatetimeIndex(sorted(gm["timestamp"].unique()))
            if ref_ts is None:
                ref_ts = cur_ts
            else:
                assert cur_ts.equals(ref_ts), f"Origin mismatch for {(prot, scope, m_lbl, s_val)}"

    per_seed_df = _summarize_metrics(preds_all)
    summary_df = (
        per_seed_df.groupby(["protocol", "split_scope", "test_subset", "model", "model_family", "evaluation_role", "n_days", "n_origins"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mae_mean=("mae", "mean"),
            mae_seed_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            wmape_mean=("wmape", "mean"),
            smape_mean=("smape", "mean"),
        )
    )
    summary_df["mae_seed_std"] = summary_df["mae_seed_std"].fillna(0.0)

    preds_all.to_parquet(res_dir / "equal_protocol_predictions.parquet", index=False)
    per_seed_df.to_csv(res_dir / "per_model_per_seed_metrics.csv", index=False)
    summary_df.to_csv(res_dir / "equal_protocol_summary.csv", index=False)
    pd.DataFrame(trial_logs).to_csv(res_dir / "random_search_trials.csv", index=False)

    print("\n=== EQUAL PROTOCOL X SUMMARY (Test 288 Origins — Descriptive/Confirmatory Only) ===")
    px_t = summary_df[(summary_df["protocol"] == "Protocol_X") & (summary_df["split_scope"] == "Test") & (summary_df["test_subset"] == "All")].sort_values("mae_mean")
    print(px_t[["model", "n_seeds", "mae_mean", "mae_seed_std", "rmse_mean", "wmape_mean"]].round(4).to_string(index=False))
    print("\n=== EQUAL PROTOCOL Y SUMMARY (Test 288 Origins — Descriptive/Confirmatory Only) ===")
    py_t = summary_df[(summary_df["protocol"] == "Protocol_Y") & (summary_df["split_scope"] == "Test") & (summary_df["test_subset"] == "All")].sort_values("mae_mean")
    print(py_t[["model", "n_seeds", "mae_mean", "mae_seed_std", "rmse_mean", "wmape_mean"]].round(4).to_string(index=False))
    return {"predictions": preds_all, "per_seed": per_seed_df, "summary": summary_df}


def run_exploratory_learning_curve(
    plan_path: Path = DEFAULT_PLAN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_workers: int = 4,
    out_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Step 4f exploratory analysis: train XGB_B, GRU_6Node_matched, GCN_GRU_6Node_matched on 14, 21, 28, 34 days."""
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in plan["seeds"]]
    res_dir = out_dir or (PROJECT_ROOT / "results" / "equal_protocol")
    res_dir.mkdir(parents=True, exist_ok=True)

    proc_dir = _resolve_processed_dir(cfg)
    test_df = pd.read_parquet(proc_dir / cfg["data"]["test_filename"]).sort_index()
    tv_df, df_interim_tv, _ = load_train_val_only(cfg)
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()
    feat_6cam_tv = build_6cam_engineered_table(df_interim_tv, tv_df.index)
    feat_6cam_te = build_6cam_engineered_table(df_interim_all, test_df.index)
    xgb_b_cols = get_ablation_feature_sets()["Exp_B_App1_App2"]
    tv_dates = sorted(tv_df.index.strftime("%Y-%m-%d").unique())

    hp_xgb = {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8}
    hp_dl = {"learning_rate": 0.003, "weight_decay": 0.001, "dropout": 0.2, "node_hidden": 16, "rnn_hidden": 32, "batch_size": 64, "epochs": 60, "patience": 15}
    q_cam_cols = [q for q, _ in CAMERA_NODE_COLS]
    X_te_node = build_intraday_node_tensors(df_interim_all, test_df.index, CAMERA_NODE_COLS, 5)
    ctx_te = feat_6cam_te.loc[test_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    y_test_mat = test_df[HORIZONS].to_numpy(float)

    lc_rows: List[Dict[str, Any]] = []
    dl_jobs: List[Dict[str, Any]] = []
    for n_days in (14, 21, 28, 34):
        sub_dates = tuple(tv_dates[:n_days])
        sub_df = _slice_by_dates(tv_df, sub_dates)
        for s in seeds:
            p_xgb = _tab_predict_single("XGBoost", hp_xgb, s, sub_df[xgb_b_cols], sub_df, test_df[xgb_b_cols])
            lc_rows.append({"train_days": n_days, "train_rows": len(sub_df), "model": "XGBoost_Exp_B_App1_App2", "seed": s, "test_mae": float(np.mean(np.abs(y_test_mat - p_xgb))), "label": "exploratory"})

        X_tr_n = build_intraday_node_tensors(df_interim_tv, sub_df.index, CAMERA_NODE_COLS, 5)
        ctx_tr = feat_6cam_tv.loc[sub_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
        _, adj_df = build_correlation_adjacency(_slice_by_dates(df_interim_tv, sub_dates), q_cam_cols, 0.0)
        adj_n = adj_df.to_numpy(np.float32)
        for m_lbl, arch in (("GRU_6Node_matched", "gru_only"), ("GCN_GRU_6Node_matched", "gcn_gru")):
            for s in seeds:
                dl_jobs.append({
                    "job_key": (n_days, m_lbl, s), "fold_id": n_days, "model": m_lbl, "seed": s,
                    "scaler_mode": "fixed_epoch", "fixed_epochs": 40, "variant": "matched", "arch_type": arch,
                    "hp": hp_dl, "X_tr": X_tr_n, "X_ev": X_te_node, "ctx_tr": ctx_tr, "ctx_ev": ctx_te,
                    "y_tr": sub_df[HORIZONS].to_numpy(np.float32), "adj_norm": adj_n,
                })

    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            dl_res = list(pool.map(_run_dl_worker, dl_jobs))
    else:
        dl_res = [_run_dl_worker(j) for j in dl_jobs]
    for r in dl_res:
        lc_rows.append({"train_days": r["fold_id"], "train_rows": r["fold_id"] * 48, "model": r["model"], "seed": r["seed"], "test_mae": float(np.mean(np.abs(y_test_mat - r["preds"]))), "label": "exploratory"})

    lc_df = pd.DataFrame(lc_rows).groupby(["train_days", "train_rows", "model", "label"], as_index=False).agg(
        test_mae_mean=("test_mae", "mean"), test_mae_std=("test_mae", "std")
    )
    lc_df.to_csv(res_dir / "learning_curve_exploratory.csv", index=False)
    print("\n=== EXPLORATORY LEARNING CURVE (14 / 21 / 28 / 34 Days -> Test 288 Origins) ===")
    print(lc_df.round(4).to_string(index=False))
    return lc_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 2 GCN Gate, Step 3 Equal Protocols, and Learning Curve.")
    parser.add_argument("--mode", choices=["sanity_gate", "equal_run", "learning_curve"], required=True)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.mode == "sanity_gate":
        run_gcn_sanity_gate(plan_path=args.plan, config_path=args.config, max_workers=args.max_workers)
    elif args.mode == "equal_run":
        run_equal_protocols(plan_path=args.plan, config_path=args.config, max_workers=args.max_workers)
    elif args.mode == "learning_curve":
        run_exploratory_learning_curve(plan_path=args.plan, config_path=args.config, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
