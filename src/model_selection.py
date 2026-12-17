"""
Selection-clean expanding-window blocked cross-validation, model-selection locking,
and single final Test evaluation for Short-Term Urban Traffic Density Forecasting.

Addresses Problem A1:
1. Uses strictly Train + Validation (34 days, 1,632 rows) for all model,
   feature-set (Exp A/B/C), and hyperparameter selection via expanding-window
   blocked CV by whole calendar days with a purge gap >= 1 observed day.
2. Fits all scalers, correlation adjacencies, hyperparameter searches, and DL
   early-stopping checkpoints strictly inside each fold's training portion.
3. Freezes the CV-selected winner and configuration in `selection_lock.json`.
4. Guards Test evaluation so it refuses to run if `selection_lock.json` is
   missing and accepts zero configuration-override arguments.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.benchmark_baselines import (
    HORIZON_MINUTES,
    HORIZONS,
    build_estimator,
    compute_metrics,
    get_feature_and_target_cols,
    select_best_hyperparameters,
)
from src.models.train_lstm import train_lstm_single_seed
from src.stage2_5_ablation import get_ablation_feature_sets
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES
from src.stage2_8_spatial_models import (
    APPROACH_NODE_COLS,
    CALENDAR_COLS,
    CAMERA_NODE_COLS,
    build_correlation_adjacency,
    build_intraday_node_tensors,
    fit_transform_node_scaler,
    train_and_evaluate_graph_model,
)
from src.stage2_9_temporal_ablation import train_single_seed
from src.utils import load_config

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_LOCK_PATH = PROJECT_ROOT / "selection_lock.json"

MODEL_FAMILY_MAP: Dict[str, str] = {
    "Persistence": "Baseline",
    "MovingAverage_4": "Baseline",
    "Ridge": "Linear ML",
    "SARIMA": "Statistical",
    "RandomForest": "Tree Ensemble",
    "XGBoost": "Gradient Boosted Trees",
    "XGBoost_Exp_A_App1": "Gradient Boosted Trees (Ablation)",
    "XGBoost_Exp_B_App1_App2": "Gradient Boosted Trees (Ablation)",
    "XGBoost_Exp_C_All_Apps": "Gradient Boosted Trees (Ablation)",
    "LSTM_3Node": "Recurrent Neural Net",
    "LSTM_6Node": "Recurrent Neural Net",
    "GRU_Only_3Node": "Recurrent Neural Net",
    "GRU_Only_6Node": "Recurrent Neural Net",
    "GCN_GRU_3Node": "Graph Recurrent Neural Net",
    "GCN_GRU_6Node": "Graph Recurrent Neural Net",
}

DL_ARCH_SPECS: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {
    "LSTM_3Node": ("lstm", APPROACH_NODE_COLS),
    "LSTM_6Node": ("lstm", CAMERA_NODE_COLS),
    "GRU_Only_3Node": ("gru_only", APPROACH_NODE_COLS),
    "GRU_Only_6Node": ("gru_only", CAMERA_NODE_COLS),
    "GCN_GRU_3Node": ("gcn_gru", APPROACH_NODE_COLS),
    "GCN_GRU_6Node": ("gcn_gru", CAMERA_NODE_COLS),
}

ALL_14_CANONICAL_MODELS: List[str] = [
    "Persistence",
    "MovingAverage_4",
    "SARIMA",
    "Ridge",
    "RandomForest",
    "XGBoost",
    "XGBoost_Exp_A_App1",
    "XGBoost_Exp_B_App1_App2",
    "LSTM_3Node",
    "LSTM_6Node",
    "GRU_Only_3Node",
    "GRU_Only_6Node",
    "GCN_GRU_3Node",
    "GCN_GRU_6Node",
]


class SelectionLockError(RuntimeError):
    """Raised when `selection_lock.json` is missing, malformed, or violated."""


@dataclass(frozen=True)
class BlockedCVFold:
    """One expanding-window day-blocked CV fold with purge gaps and inner val."""

    fold_id: int
    train_dates: Tuple[str, ...]
    gap_dates: Tuple[str, ...]
    val_dates: Tuple[str, ...]
    inner_train_dates: Tuple[str, ...]
    inner_gap_dates: Tuple[str, ...]
    inner_val_dates: Tuple[str, ...]


def _get_git_commit_hash() -> str:
    """Return current git HEAD short/full SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _resolve_processed_dir(cfg: Dict[str, Any]) -> Path:
    data_cfg = cfg["data"]
    repro = PROJECT_ROOT / data_cfg.get("reproduced_processed_dir", data_cfg["processed_dir"])
    if (repro / data_cfg["train_filename"]).exists():
        return repro
    return PROJECT_ROOT / data_cfg["processed_dir"]


def _resolve_interim_path(cfg: Dict[str, Any]) -> Path:
    data_cfg = cfg["data"]
    repro = PROJECT_ROOT / data_cfg.get("reproduced_interim_file", "data/interim/delhi_15min_density.parquet")
    if repro.exists():
        return repro
    return PROJECT_ROOT / data_cfg["interim_dir"] / "delhi_15min_density.parquet"


def load_train_val_only(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """Load ONLY Train + Validation partitions (34 days) and canonical Test date set for guard checks.

    Notice Test features/targets are NOT returned or retained in CV selection.
    """
    proc_dir = _resolve_processed_dir(cfg)
    data_cfg = cfg["data"]
    train_df = pd.read_parquet(proc_dir / data_cfg["train_filename"])
    val_df = pd.read_parquet(proc_dir / data_cfg["val_filename"])
    test_idx = pd.read_parquet(proc_dir / data_cfg["test_filename"], columns=[]).index
    test_dates = {str(d.date()) for d in test_idx.normalize().unique()}

    tv_df = pd.concat([train_df, val_df]).sort_index()
    tv_dates = {str(d.date()) for d in tv_df.index.normalize().unique()}
    if tv_dates.intersection(test_dates):
        raise ValueError("Train+Val dates overlap with held-out Test dates.")

    interim_path = _resolve_interim_path(cfg)
    df_interim = pd.read_parquet(interim_path).sort_index()
    # Filter interim series strictly to Train+Val dates so Test telemetry is excluded
    df_interim_tv = df_interim[df_interim.index.strftime("%Y-%m-%d").isin(tv_dates)].copy()
    return tv_df, df_interim_tv, test_dates


def generate_expanding_blocked_folds(
    tv_df: pd.DataFrame,
    n_folds: int = 5,
    val_block_days: int = 4,
    gap_days: int = 1,
    inner_val_days: int = 2,
    inner_gap_days: int = 1,
    excluded_dates: Optional[set[str]] = None,
) -> List[BlockedCVFold]:
    """Build strictly chronological expanding-window day-blocked folds with purge gaps."""
    dates = tuple(str(d.date()) for d in tv_df.index.normalize().unique().sort_values())
    if excluded_dates:
        overlap = set(dates).intersection(excluded_dates)
        if overlap:
            raise ValueError(f"CV dates overlap with excluded Test dates: {sorted(overlap)}")

    n_days = len(dates)
    init_train_days = n_days - (n_folds * val_block_days) - gap_days
    if init_train_days <= inner_val_days + inner_gap_days + 2:
        raise ValueError(
            f"Insufficient Train+Val days ({n_days}) for {n_folds} folds of {val_block_days}d + gap {gap_days}d."
        )

    folds: List[BlockedCVFold] = []
    for k in range(n_folds):
        tr_end = init_train_days + k * val_block_days
        gap_end = tr_end + gap_days
        va_end = gap_end + val_block_days

        train_dates = dates[:tr_end]
        gap_dates = dates[tr_end:gap_end]
        val_dates = dates[gap_end:va_end]

        in_tr_end = len(train_dates) - inner_val_days - inner_gap_days
        inner_train_dates = train_dates[:in_tr_end]
        inner_gap_dates = train_dates[in_tr_end : in_tr_end + inner_gap_days]
        inner_val_dates = train_dates[in_tr_end + inner_gap_days :]

        assert len(gap_dates) >= 1 and train_dates[-1] < gap_dates[0] < val_dates[0]
        assert len(inner_gap_dates) >= 1 and inner_train_dates[-1] < inner_gap_dates[0] < inner_val_dates[0]

        folds.append(
            BlockedCVFold(
                fold_id=k + 1,
                train_dates=train_dates,
                gap_dates=gap_dates,
                val_dates=val_dates,
                inner_train_dates=inner_train_dates,
                inner_gap_dates=inner_gap_dates,
                inner_val_dates=inner_val_dates,
            )
        )
    return folds


def _slice_by_dates(df: pd.DataFrame, date_strs: Tuple[str, ...]) -> pd.DataFrame:
    date_set = set(date_strs)
    return df[df.index.strftime("%Y-%m-%d").isin(date_set)].sort_index()


def _predict_sarima_causal(
    df_interim_tv: pd.DataFrame,
    fit_dates: Tuple[str, ...],
    eval_dates: Tuple[str, ...],
    eval_origins: pd.DatetimeIndex,
    gap_dates: Tuple[str, ...] = (),
    order: Tuple[int, int, int] = (2, 0, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 0, 0, 60),
    maxiter: int = 30,
) -> np.ndarray:
    """Fit SARIMAX strictly on `fit_dates` and roll causally via `.extend()`."""
    s_fit = _slice_by_dates(df_interim_tv, fit_dates)["Approach1_Queue"].sort_index()
    step_dates = tuple(sorted(set(gap_dates).union(set(eval_dates))))
    s_step = _slice_by_dates(df_interim_tv, step_dates)["Approach1_Queue"].sort_index()
    assert s_fit.index.max() < s_step.index.min(), "SARIMA fit window must precede causal roll window."

    model = SARIMAX(
        s_fit.to_numpy(dtype=float),
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
        simple_differencing=True,
    )
    fitted = model.fit(disp=False, maxiter=maxiter, method="lbfgs")
    cur_res = fitted
    origin_set = set(eval_origins)
    preds_by_ts: Dict[pd.Timestamp, np.ndarray] = {}

    for ts, val in s_step.items():
        cur_res = cur_res.extend([float(val)])
        if ts in origin_set:
            preds_by_ts[ts] = np.asarray(cur_res.forecast(steps=4), dtype=float)

    return np.array([preds_by_ts[ts] for ts in eval_origins], dtype=float)


def _run_dl_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one DL fit strictly on Train+Val arrays (multiprocessing-safe on Windows)."""
    import torch

    torch.set_num_threads(1)
    model_name: str = job["model_name"]
    arch_type, node_pairs = DL_ARCH_SPECS[model_name]
    hp: Dict[str, Any] = job["hp"]
    seed: int = int(job["seed"])

    X_inner_tr = job["X_inner_tr"]
    X_inner_va = job["X_inner_va"]
    X_eval = job["X_eval"]
    # Scaler fit STRICTLY on inner_train
    X_itr_s, X_iva_s, X_ev_s, scaler_mean, scaler_std = fit_transform_node_scaler(
        X_inner_tr, X_inner_va, X_eval
    )

    common = dict(
        model_label=model_name,
        seed=seed,
        X_train=X_itr_s,
        cal_train=job["cal_inner_tr"],
        y_train=job["y_inner_tr"],
        X_val=X_iva_s,
        cal_val=job["cal_inner_va"],
        y_val=job["y_inner_va"],
        X_test=X_ev_s,
        cal_test=job["cal_eval"],
        y_test=job["y_eval"],
        test_index=job["eval_index"],
        epochs=int(hp["epochs"]),
        lr=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
        patience=int(hp["patience"]),
        batch_size=int(hp["batch_size"]),
    )

    if arch_type == "lstm":
        m_df, l_df, p_df = train_lstm_single_seed(num_nodes=len(node_pairs), **common)
    elif arch_type == "gru_only":
        m_df, l_df, p_df = train_single_seed(num_nodes=len(node_pairs), **common)
    elif arch_type == "gcn_gru":
        m_df, l_df, p_df = train_and_evaluate_graph_model(adj_norm=job["adj_norm"], **common)
    else:
        raise ValueError(f"Unknown DL arch_type: {arch_type}")

    inner_val_mae = float(l_df["val_mae"].min())

    horizon_metrics: Dict[str, Dict[str, float]] = {}
    for h_col in HORIZONS:
        sub = p_df[p_df["horizon"] == h_col]
        horizon_metrics[h_col] = compute_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())

    return {
        "fold_id": job["fold_id"],
        "model": model_name,
        "hp_idx": job["hp_idx"],
        "hp": hp,
        "seed": seed,
        "inner_val_mae": inner_val_mae,
        "horizon_metrics": horizon_metrics,
        "scaler_mean_shape": list(np.shape(scaler_mean)),
        "scaler_std_shape": list(np.shape(scaler_std)),
    }


def _select_modal_hp(hp_list: List[Dict[str, Any]], complexity_key_fn=None) -> Dict[str, Any]:
    """Select the modal hyperparameter config across CV folds with deterministic tie-breaking."""
    counts = Counter(json.dumps(h, sort_keys=True) for h in hp_list)
    best_json, _ = sorted(
        counts.items(),
        key=lambda kv: (
            -kv[1],
            complexity_key_fn(json.loads(kv[0])) if complexity_key_fn else 0,
            kv[0],
        ),
    )[0]
    return json.loads(best_json)


def _rank_summary_table(
    cv_rows: pd.DataFrame,
    complexity_map: Dict[str, int],
) -> pd.DataFrame:
    """Aggregate fold-horizon rows to model summary ordered by fixed CV selection rule."""
    # First average across the 4 horizons inside each (fold, model, seed)
    fold_seed = (
        cv_rows.groupby(["fold_id", "model", "model_family", "seed"], as_index=False)[
            ["mae", "rmse", "wmape", "smape"]
        ]
        .mean()
    )
    # Average seeds within each (fold, model) so each fold has equal weight
    fold_mean = (
        fold_seed.groupby(["fold_id", "model", "model_family"], as_index=False)[
            ["mae", "rmse", "wmape", "smape"]
        ]
        .mean()
    )
    summary = (
        fold_mean.groupby(["model", "model_family"], as_index=False)
        .agg(
            n_folds=("fold_id", "nunique"),
            cv_mae_mean=("mae", "mean"),
            cv_mae_std=("mae", "std"),
            cv_rmse_mean=("rmse", "mean"),
            cv_rmse_std=("rmse", "std"),
            cv_wmape_mean=("wmape", "mean"),
            cv_smape_mean=("smape", "mean"),
        )
    )
    summary["cv_mae_std"] = summary["cv_mae_std"].fillna(0.0)
    summary["cv_rmse_std"] = summary["cv_rmse_std"].fillna(0.0)
    summary["complexity_rank"] = summary["model"].map(lambda m: complexity_map.get(m, 99))
    summary = summary.sort_values(
        ["cv_mae_mean", "cv_mae_std", "complexity_rank", "model"]
    ).reset_index(drop=True)
    summary["cv_rank"] = np.arange(1, len(summary) + 1)
    return summary


def run_cv_selection(
    config_path: Path = DEFAULT_CONFIG_PATH,
    lock_path: Optional[Path] = None,
    max_workers: int = 4,
    results_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute Train+Val blocked CV across all candidate models & ablations and write lock file."""
    cfg = load_config(str(config_path))
    sel_cfg = cfg["model_selection"]
    cv_cfg = sel_cfg["cv"]
    grids = sel_cfg["grids"]
    comp_map = {str(k): int(v) for k, v in sel_cfg["model_complexity_rank"].items()}

    resolved_lock = lock_path or (PROJECT_ROOT / sel_cfg["lock_file"])
    out_dir = results_dir or (PROJECT_ROOT / cfg["results"]["root_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strict: only Train+Val is loaded for CV selection
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)
    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )

    canonical_38_cols, _ = get_feature_and_target_cols(tv_df)
    ablation_sets = get_ablation_feature_sets()
    sarima_cfg = cfg["models"]["sarima"]
    neural_cfg = cfg["models"]["neural"]
    window_steps = int(neural_cfg["window_steps"])
    search_seed = int(sel_cfg["dl_search_seed"])
    confirm_seeds = [int(s) for s in sel_cfg["dl_confirm_seeds"]]

    cv_metric_rows: List[Dict[str, Any]] = []
    chosen_hps_per_fold: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        m: {h: [] for h in HORIZONS}
        for m in ("Ridge", "RandomForest", "XGBoost", "XGBoost_Exp_A_App1", "XGBoost_Exp_B_App1_App2", "XGBoost_Exp_C_All_Apps")
    }

    dl_jobs: List[Dict[str, Any]] = []
    fold_node_cache: Dict[int, Dict[str, Any]] = {}

    for fold in folds:
        fold_train = _slice_by_dates(tv_df, fold.train_dates)
        fold_val = _slice_by_dates(tv_df, fold.val_dates)
        in_train = _slice_by_dates(tv_df, fold.inner_train_dates)
        in_val = _slice_by_dates(tv_df, fold.inner_val_dates)
        assert set(fold_train.index.strftime("%Y-%m-%d")).isdisjoint(test_dates)
        assert set(fold_val.index.strftime("%Y-%m-%d")).isdisjoint(test_dates)

        # 1. Deterministic baselines
        y_p = fold_val["Approach1_Queue_lag0"].to_numpy(dtype=float)
        ma_cols = [f"Approach1_Queue_lag{k}" for k in range(int(cfg["models"]["moving_average_window"]))]
        y_ma = fold_val[ma_cols].mean(axis=1).to_numpy(dtype=float)
        for h_col in HORIZONS:
            y_t = fold_val[h_col].to_numpy(dtype=float)
            for m_name, preds in (("Persistence", y_p), ("MovingAverage_4", y_ma)):
                cv_metric_rows.append({
                    "fold_id": fold.fold_id,
                    "model": m_name,
                    "model_family": MODEL_FAMILY_MAP[m_name],
                    "seed": "deterministic",
                    "horizon": h_col,
                    "horizon_min": HORIZON_MINUTES[h_col],
                    "n_samples": len(y_t),
                    **compute_metrics(y_t, preds),
                })

        # 2. Causal rolling SARIMA strictly on fold_train -> fold_val
        sar_preds = _predict_sarima_causal(
            df_interim_tv=df_interim_tv,
            fit_dates=fold.train_dates,
            eval_dates=fold.val_dates,
            eval_origins=fold_val.index,
            gap_dates=fold.gap_dates,
            order=tuple(sarima_cfg["order"]),
            seasonal_order=tuple(sarima_cfg["seasonal_order"]),
            maxiter=int(sarima_cfg["maxiter"]),
        )
        for h_idx, h_col in enumerate(HORIZONS):
            y_t = fold_val[h_col].to_numpy(dtype=float)
            cv_metric_rows.append({
                "fold_id": fold.fold_id,
                "model": "SARIMA",
                "model_family": MODEL_FAMILY_MAP["SARIMA"],
                "seed": "deterministic",
                "horizon": h_col,
                "horizon_min": HORIZON_MINUTES[h_col],
                "n_samples": len(y_t),
                **compute_metrics(y_t, sar_preds[:, h_idx]),
            })

        # 3. Tabular ML & Exp A/B/C ablations (tune on inner_train -> inner_val, refit on fold_train)
        tabular_specs: List[Tuple[str, str, List[str], List[Dict[str, Any]]]] = [
            ("Ridge", "Ridge", canonical_38_cols, list(grids["Ridge"])),
            ("RandomForest", "RandomForest", canonical_38_cols, list(grids["RandomForest"])),
            ("XGBoost", "XGBoost", canonical_38_cols, list(grids["XGBoost"])),
            ("XGBoost_Exp_A_App1", "XGBoost", ablation_sets["Exp_A_Approach1"], list(grids["XGBoost"])),
            ("XGBoost_Exp_B_App1_App2", "XGBoost", ablation_sets["Exp_B_App1_App2"], list(grids["XGBoost"])),
            ("XGBoost_Exp_C_All_Apps", "XGBoost", ablation_sets["Exp_C_All_Apps"], list(grids["XGBoost"])),
        ]
        for label, base_est_name, feat_cols, hp_grid in tabular_specs:
            for h_col in HORIZONS:
                best_hp, _ = select_best_hyperparameters(
                    base_est_name,
                    in_train[feat_cols],
                    in_train[h_col],
                    in_val[feat_cols],
                    in_val[h_col],
                    hp_grid,
                )
                chosen_hps_per_fold[label][h_col].append(best_hp)
                est = build_estimator(base_est_name, best_hp)
                est.fit(fold_train[feat_cols], fold_train[h_col])
                preds = est.predict(fold_val[feat_cols])
                y_t = fold_val[h_col].to_numpy(dtype=float)
                cv_metric_rows.append({
                    "fold_id": fold.fold_id,
                    "model": label,
                    "model_family": MODEL_FAMILY_MAP[label],
                    "seed": "42",
                    "horizon": h_col,
                    "horizon_min": HORIZON_MINUTES[h_col],
                    "n_samples": len(y_t),
                    **compute_metrics(y_t, preds),
                })

        # 4. Prepare DL CV jobs (inner_train -> inner_val early stop; eval on fold_val)
        df_int_inner = _slice_by_dates(df_interim_tv, fold.inner_train_dates)
        fold_node_cache[fold.fold_id] = {"fold": fold}
        cal_itr = in_train[CALENDAR_COLS].to_numpy(dtype=np.float32)
        cal_iva = in_val[CALENDAR_COLS].to_numpy(dtype=np.float32)
        cal_fva = fold_val[CALENDAR_COLS].to_numpy(dtype=np.float32)
        y_itr = in_train[HORIZONS].to_numpy(dtype=np.float32)
        y_iva = in_val[HORIZONS].to_numpy(dtype=np.float32)
        y_fva = fold_val[HORIZONS].to_numpy(dtype=np.float32)

        tensors_by_node: Dict[str, Any] = {}
        for node_key, node_pairs in (("3Node", APPROACH_NODE_COLS), ("6Node", CAMERA_NODE_COLS)):
            X_itr = build_intraday_node_tensors(df_interim_tv, in_train.index, node_pairs, window_steps=window_steps)
            X_iva = build_intraday_node_tensors(df_interim_tv, in_val.index, node_pairs, window_steps=window_steps)
            X_fva = build_intraday_node_tensors(df_interim_tv, fold_val.index, node_pairs, window_steps=window_steps)
            q_cols = [q for q, _ in node_pairs]
            _, adj_df = build_correlation_adjacency(df_int_inner, q_cols, corr_threshold=0.0)
            tensors_by_node[node_key] = {
                "X_inner_tr": X_itr,
                "X_inner_va": X_iva,
                "X_eval": X_fva,
                "adj_norm": adj_df.to_numpy(dtype=np.float32),
            }
        fold_node_cache[fold.fold_id]["tensors"] = tensors_by_node
        fold_node_cache[fold.fold_id]["cal_y"] = {
            "cal_inner_tr": cal_itr,
            "cal_inner_va": cal_iva,
            "cal_eval": cal_fva,
            "y_inner_tr": y_itr,
            "y_inner_va": y_iva,
            "y_eval": y_fva,
            "eval_index": fold_val.index,
        }

        for model_name in DL_ARCH_SPECS:
            node_key = "3Node" if "3Node" in model_name else "6Node"
            t_dict = tensors_by_node[node_key]
            c_dict = fold_node_cache[fold.fold_id]["cal_y"]
            for hp_idx, hp in enumerate(grids["DL_compact"]):
                dl_jobs.append({
                    "fold_id": fold.fold_id,
                    "model_name": model_name,
                    "hp_idx": hp_idx,
                    "hp": dict(hp),
                    "seed": search_seed,
                    "X_inner_tr": t_dict["X_inner_tr"],
                    "X_inner_va": t_dict["X_inner_va"],
                    "X_eval": t_dict["X_eval"],
                    "adj_norm": t_dict["adj_norm"],
                    **c_dict,
                })

    # Execute DL compact grid jobs (2 configs x 6 archs x 5 folds x seed=42 = 60 fits)
    print(f"[CV Selection] Running {len(dl_jobs)} compact DL search jobs (max_workers={max_workers})...")
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            dl_results = list(pool.map(_run_dl_job, dl_jobs))
    else:
        dl_results = [_run_dl_job(j) for j in dl_jobs]

    # For each (fold_id, model), select HP config using inner_val_mae ONLY (never fold_val or Test!)
    # Note: train_lstm_single_seed logs best_val_mae inside stdout/m_df; train_single_seed & graph also include best_val_mae or we compute inner_val selection cleanly.
    # Let's check inner_val_mae availability:
    # train_and_evaluate_graph_model doesn't include best_val_mae in m_df, so we also pick via fold-level inner-val if finite; wait -> let's score hp_idx strictly via inner_val if needed.
    # Let's make sure GCN_GRU also records inner_val_mae accurately! Let's compute inner_val_mae inside _run_dl_job fallback or pass via wrapper below.
    dl_by_fm: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for res in dl_results:
        dl_by_fm.setdefault((res["fold_id"], res["model"]), []).append(res)

    selected_dl_hp_by_fm: Dict[Tuple[int, str], Dict[str, Any]] = {}
    dl_search_rows: List[Dict[str, Any]] = []
    for (fid, m_name), cand_list in dl_by_fm.items():
        # Choose hp_idx strictly by minimum inner_val_mae (lower lr tie-broken if identical)
        chosen_res = min(cand_list, key=lambda r: (r["inner_val_mae"], r["hp_idx"]))
        selected_dl_hp_by_fm[(fid, m_name)] = chosen_res["hp"]
        for h_col, m_dict in chosen_res["horizon_metrics"].items():
            dl_search_rows.append({
                "fold_id": fid,
                "model": m_name,
                "model_family": MODEL_FAMILY_MAP[m_name],
                "seed": str(chosen_res["seed"]),
                "horizon": h_col,
                "horizon_min": HORIZON_MINUTES[h_col],
                "n_samples": len(fold_node_cache[fid]["cal_y"]["eval_index"]),
                **m_dict,
            })

    # Identify top DL architecture across the 5 folds using ONLY CV outer-val MAE on search_seed
    dl_search_df = pd.DataFrame(dl_search_rows)
    dl_arch_summary = _rank_summary_table(dl_search_df, comp_map)
    top_dl_arch = str(dl_arch_summary.iloc[0]["model"])
    print(f"[CV Selection] Top DL architecture on search_seed={search_seed}: {top_dl_arch} (CV MAE={dl_arch_summary.iloc[0]['cv_mae_mean']:.4f})")

    # Run 3-seed confirmation CV on top_dl_arch for remaining seeds
    extra_seeds = [s for s in confirm_seeds if s != search_seed]
    confirm_jobs: List[Dict[str, Any]] = []
    for fold in folds:
        node_key = "3Node" if "3Node" in top_dl_arch else "6Node"
        t_dict = fold_node_cache[fold.fold_id]["tensors"][node_key]
        c_dict = fold_node_cache[fold.fold_id]["cal_y"]
        hp = selected_dl_hp_by_fm[(fold.fold_id, top_dl_arch)]
        for s in extra_seeds:
            confirm_jobs.append({
                "fold_id": fold.fold_id,
                "model_name": top_dl_arch,
                "hp_idx": 0,
                "hp": hp,
                "seed": s,
                "X_inner_tr": t_dict["X_inner_tr"],
                "X_inner_va": t_dict["X_inner_va"],
                "X_eval": t_dict["X_eval"],
                "adj_norm": t_dict["adj_norm"],
                **c_dict,
            })

    if confirm_jobs:
        print(f"[CV Selection] Confirming top DL ({top_dl_arch}) with seeds {extra_seeds} ({len(confirm_jobs)} fits)...")
        if max_workers > 1:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                conf_results = list(pool.map(_run_dl_job, confirm_jobs))
        else:
            conf_results = [_run_dl_job(j) for j in confirm_jobs]
        for res in conf_results:
            for h_col, m_dict in res["horizon_metrics"].items():
                dl_search_rows.append({
                    "fold_id": res["fold_id"],
                    "model": res["model"],
                    "model_family": MODEL_FAMILY_MAP[res["model"]],
                    "seed": str(res["seed"]),
                    "horizon": h_col,
                    "horizon_min": HORIZON_MINUTES[h_col],
                    "n_samples": len(fold_node_cache[res["fold_id"]]["cal_y"]["eval_index"]),
                    **m_dict,
                })

    cv_all_df = pd.concat([pd.DataFrame(cv_metric_rows), pd.DataFrame(dl_search_rows)], ignore_index=True)
    cv_summary = _rank_summary_table(cv_all_df, comp_map)

    # Save CV tables
    cv_all_df.to_csv(out_dir / "cv_selection_results.csv", index=False)
    cv_summary.to_csv(out_dir / "cv_selection_summary.csv", index=False)

    # Determine overall winner and per-family winners strictly from CV summary
    overall_winner_row = cv_summary.iloc[0]
    chosen_model = str(overall_winner_row["model"])
    per_family_winners: Dict[str, Dict[str, Any]] = {}
    for fam, grp in cv_summary.groupby("model_family"):
        top_f = grp.sort_values(["cv_mae_mean", "cv_mae_std", "complexity_rank", "model"]).iloc[0]
        per_family_winners[str(fam)] = {
            "model": str(top_f["model"]),
            "cv_mae_mean": float(top_f["cv_mae_mean"]),
            "cv_mae_std": float(top_f["cv_mae_std"]),
        }

    # Ablation winner among Exp A / Exp B / Exp C
    ab_models = ["XGBoost_Exp_A_App1", "XGBoost_Exp_B_App1_App2", "XGBoost_Exp_C_All_Apps"]
    ab_sub = cv_summary[cv_summary["model"].isin(ab_models)].sort_values(
        ["cv_mae_mean", "cv_mae_std", "complexity_rank", "model"]
    )
    ablation_winner = str(ab_sub.iloc[0]["model"])

    # Determine chosen feature cols & locked hyperparameters strictly from CV
    if chosen_model == "XGBoost_Exp_A_App1":
        chosen_feat_name = "Exp_A_Approach1"
        chosen_feat_cols = ablation_sets["Exp_A_Approach1"]
    elif chosen_model == "XGBoost_Exp_B_App1_App2":
        chosen_feat_name = "Exp_B_App1_App2"
        chosen_feat_cols = ablation_sets["Exp_B_App1_App2"]
    elif chosen_model == "XGBoost_Exp_C_All_Apps":
        chosen_feat_name = "Exp_C_All_Apps"
        chosen_feat_cols = ablation_sets["Exp_C_All_Apps"]
    elif chosen_model in ("Ridge", "RandomForest", "XGBoost"):
        chosen_feat_name = "Canonical_All_38"
        chosen_feat_cols = canonical_38_cols
    else:
        chosen_feat_name = chosen_model
        chosen_feat_cols = canonical_38_cols

    # Modal per-horizon hyperparameters from CV folds
    def _hp_complexity(hp_d: Dict[str, Any]) -> Tuple[int, ...]:
        return tuple(int(v) if isinstance(v, (int, float)) and v is not None else 999 for _, v in sorted(hp_d.items()))

    locked_hps: Dict[str, Any] = {}
    if chosen_model in chosen_hps_per_fold:
        for h_col in HORIZONS:
            locked_hps[h_col] = _select_modal_hp(chosen_hps_per_fold[chosen_model][h_col], _hp_complexity)
    elif chosen_model in DL_ARCH_SPECS:
        dl_hps = [selected_dl_hp_by_fm[(f.fold_id, chosen_model)] for f in folds]
        locked_hps["global"] = _select_modal_hp(dl_hps)
    elif chosen_model == "SARIMA":
        locked_hps["global"] = dict(sarima_cfg)

    all_modal_hps: Dict[str, Any] = {}
    for m_lbl, h_dict in chosen_hps_per_fold.items():
        all_modal_hps[m_lbl] = {h_c: _select_modal_hp(h_dict[h_c], _hp_complexity) for h_c in HORIZONS}
    for dl_lbl in DL_ARCH_SPECS:
        all_modal_hps[dl_lbl] = _select_modal_hp([selected_dl_hp_by_fm[(f.fold_id, dl_lbl)] for f in folds])
    all_modal_hps["SARIMA"] = dict(sarima_cfg)

    lock_payload: Dict[str, Any] = {
        "protocol_version": "A1-v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": _get_git_commit_hash(),
        "selection_metric": sel_cfg["selection_metric"],
        "tie_breakers": list(sel_cfg["tie_breakers"]),
        "chosen_model": chosen_model,
        "chosen_model_family": str(overall_winner_row["model_family"]),
        "chosen_feature_set_name": chosen_feat_name,
        "chosen_feature_cols": chosen_feat_cols,
        "chosen_hyperparameters": locked_hps,
        "all_cv_selected_hyperparameters": all_modal_hps,
        "ablation_winner": ablation_winner,
        "per_family_winners": per_family_winners,
        "random_seeds": {
            "project_seed": int(cfg["project"]["random_seed"]),
            "dl_search_seed": search_seed,
            "dl_confirm_seeds": confirm_seeds,
            "top_dl_confirmed": top_dl_arch,
        },
        "refit_policy": sel_cfg["refit_policy"],
        "cv_config": dict(cv_cfg),
        "cv_folds": [
            {
                "fold_id": f.fold_id,
                "train_dates": list(f.train_dates),
                "gap_dates": list(f.gap_dates),
                "val_dates": list(f.val_dates),
                "inner_train_dates": list(f.inner_train_dates),
                "inner_gap_dates": list(f.inner_gap_dates),
                "inner_val_dates": list(f.inner_val_dates),
            }
            for f in folds
        ],
        "cv_scores": {
            "overall_winner": {
                "model": chosen_model,
                "cv_mae_mean": float(overall_winner_row["cv_mae_mean"]),
                "cv_mae_std": float(overall_winner_row["cv_mae_std"]),
                "cv_rmse_mean": float(overall_winner_row["cv_rmse_mean"]),
                "cv_rmse_std": float(overall_winner_row["cv_rmse_std"]),
                "cv_wmape_mean": float(overall_winner_row["cv_wmape_mean"]),
                "cv_smape_mean": float(overall_winner_row["cv_smape_mean"]),
            },
            "all_models": cv_summary.to_dict(orient="records"),
            "ablation_exp_abc": ab_sub.to_dict(orient="records"),
        },
    }

    with open(resolved_lock, "w", encoding="utf-8") as f:
        json.dump(lock_payload, f, indent=2)

    print(f"\n[CV Selection] Wrote selection lock: {resolved_lock}")
    print(cv_summary[["cv_rank", "model", "cv_mae_mean", "cv_mae_std", "cv_rmse_mean", "cv_wmape_mean"]].round(4).to_string(index=False))
    return {"cv_results": cv_all_df, "cv_summary": cv_summary, "lock": lock_payload}


def load_and_validate_lock(lock_path: Path, expected_test_dates: Optional[set[str]] = None) -> Dict[str, Any]:
    """Load `selection_lock.json` and refuse execution if missing or invalid."""
    if not lock_path.exists():
        raise SelectionLockError(
            f"Missing selection lock file at '{lock_path}'. Run `--mode select`, inspect CV results, and commit selection_lock.json before evaluating Test."
        )
    try:
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SelectionLockError(f"Failed to parse lock file '{lock_path}': {exc}") from exc

    required = {
        "chosen_model",
        "chosen_feature_cols",
        "chosen_hyperparameters",
        "random_seeds",
        "cv_scores",
        "cv_folds",
        "git_commit_hash",
        "timestamp",
    }
    missing = required.difference(lock_data.keys())
    if missing:
        raise SelectionLockError(f"Invalid lock file '{lock_path}'; missing keys: {sorted(missing)}")

    if expected_test_dates:
        for fold in lock_data["cv_folds"]:
            fold_all = set(fold["train_dates"]) | set(fold["gap_dates"]) | set(fold["val_dates"])
            leak = fold_all.intersection(expected_test_dates)
            if leak:
                raise SelectionLockError(f"Lock file CV fold {fold['fold_id']} contains Test dates: {sorted(leak)}")

    return lock_data


def _fit_and_predict_tabular_on_tv(
    est_name: str,
    feat_cols: List[str],
    hps_by_h: Dict[str, Dict[str, Any]],
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, np.ndarray]:
    preds_by_h: Dict[str, np.ndarray] = {}
    for h_col in HORIZONS:
        est = build_estimator(est_name, hps_by_h[h_col])
        est.fit(train_val_df[feat_cols], train_val_df[h_col])
        preds_by_h[h_col] = est.predict(test_df[feat_cols])
    return preds_by_h


def _eval_subset_horizon_rows(
    model_name: str,
    preds_by_h_or_df: pd.DataFrame,
    test_df: pd.DataFrame,
    evaluation_role: str,
) -> List[Dict[str, Any]]:
    date_strs = test_df.index.strftime("%Y-%m-%d")
    subsets = {
        "Full_Test_6d": test_df.index,
        "Clean_Days_3d": test_df.index[date_strs.isin(CLEAN_DATES)],
        "Anomalous_Days_3d": test_df.index[date_strs.isin(ANOMALOUS_DATES)],
    }
    preds_by_h_or_df = preds_by_h_or_df.copy()
    preds_by_h_or_df["timestamp"] = pd.to_datetime(preds_by_h_or_df["timestamp"])

    rows: List[Dict[str, Any]] = []
    for sub_name, ts_idx in subsets.items():
        sub = preds_by_h_or_df[preds_by_h_or_df["timestamp"].isin(ts_idx)]
        seed_h_rows: List[Dict[str, Any]] = []
        for (seed_val, h_col), grp in sub.groupby(["seed", "horizon"]):
            m = compute_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
            seed_h_rows.append({"seed": seed_val, "horizon": h_col, "n_samples": len(grp), **m})
        sh_df = pd.DataFrame(seed_h_rows)

        # Per-horizon (mean across seeds if multi-seed)
        h_mean = sh_df.groupby("horizon", as_index=False)[["mae", "rmse", "wmape", "smape"]].mean()
        n_seeds = int(sh_df["seed"].nunique())
        for _, r in h_mean.iterrows():
            h_col = str(r["horizon"])
            rows.append({
                "subset": sub_name,
                "model": model_name,
                "model_family": MODEL_FAMILY_MAP.get(model_name, "Other"),
                "horizon": h_col,
                "horizon_min": HORIZON_MINUTES[h_col],
                "n_seeds": n_seeds,
                "n_samples": int(len(ts_idx)),
                "mae": float(r["mae"]),
                "rmse": float(r["rmse"]),
                "wmape": float(r["wmape"]),
                "smape": float(r["smape"]),
                "evaluation_role": evaluation_role,
            })

        # Mean across 4 horizons
        mean_seed = sh_df.groupby("seed", as_index=False)[["mae", "rmse", "wmape", "smape"]].mean()
        rows.append({
            "subset": sub_name,
            "model": model_name,
            "model_family": MODEL_FAMILY_MAP.get(model_name, "Other"),
            "horizon": "Mean_15_60m",
            "horizon_min": 0,
            "n_seeds": n_seeds,
            "n_samples": int(len(ts_idx)),
            "mae": float(mean_seed["mae"].mean()),
            "rmse": float(mean_seed["rmse"].mean()),
            "wmape": float(mean_seed["wmape"].mean()),
            "smape": float(mean_seed["smape"].mean()),
            "evaluation_role": evaluation_role,
        })
    return rows


def _predict_single_model_on_test(
    model_name: str,
    lock_data: Dict[str, Any],
    cfg: Dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    df_interim_all: pd.DataFrame,
) -> pd.DataFrame:
    """Refit one model strictly on Train+Val per documented refit policy and predict on Test."""
    train_val_df = pd.concat([train_df, val_df]).sort_index()
    all_hps = lock_data["all_cv_selected_hyperparameters"]
    ablation_sets = get_ablation_feature_sets()
    canonical_38_cols, _ = get_feature_and_target_cols(train_df)

    frames: List[pd.DataFrame] = []
    if model_name == "Persistence":
        p = test_df["Approach1_Queue_lag0"].to_numpy(dtype=float)
        for h_col in HORIZONS:
            y_t = test_df[h_col].to_numpy(dtype=float)
            frames.append(pd.DataFrame({
                "timestamp": test_df.index, "horizon": h_col, "seed": "deterministic", "y_true": y_t, "y_pred": p
            }))
    elif model_name == "MovingAverage_4":
        ma_cols = [f"Approach1_Queue_lag{k}" for k in range(int(cfg["models"]["moving_average_window"]))]
        p = test_df[ma_cols].mean(axis=1).to_numpy(dtype=float)
        for h_col in HORIZONS:
            y_t = test_df[h_col].to_numpy(dtype=float)
            frames.append(pd.DataFrame({
                "timestamp": test_df.index, "horizon": h_col, "seed": "deterministic", "y_true": y_t, "y_pred": p
            }))
    elif model_name == "SARIMA":
        tv_dates = tuple(sorted(set(train_val_df.index.strftime("%Y-%m-%d"))))
        te_dates = tuple(sorted(set(test_df.index.strftime("%Y-%m-%d"))))
        sar_cfg = cfg["models"]["sarima"]
        sar_preds = _predict_sarima_causal(
            df_interim_tv=df_interim_all,
            fit_dates=tv_dates,
            eval_dates=te_dates,
            eval_origins=test_df.index,
            order=tuple(sar_cfg["order"]),
            seasonal_order=tuple(sar_cfg["seasonal_order"]),
            maxiter=int(sar_cfg["maxiter"]),
        )
        for h_idx, h_col in enumerate(HORIZONS):
            frames.append(pd.DataFrame({
                "timestamp": test_df.index, "horizon": h_col, "seed": "deterministic",
                "y_true": test_df[h_col].to_numpy(dtype=float), "y_pred": sar_preds[:, h_idx]
            }))
    elif model_name in ("Ridge", "RandomForest", "XGBoost", "XGBoost_Exp_A_App1", "XGBoost_Exp_B_App1_App2", "XGBoost_Exp_C_All_Apps"):
        est_name = "Ridge" if model_name == "Ridge" else ("RandomForest" if model_name == "RandomForest" else "XGBoost")
        feat_map = {
            "Ridge": canonical_38_cols,
            "RandomForest": canonical_38_cols,
            "XGBoost": canonical_38_cols,
            "XGBoost_Exp_A_App1": ablation_sets["Exp_A_Approach1"],
            "XGBoost_Exp_B_App1_App2": ablation_sets["Exp_B_App1_App2"],
            "XGBoost_Exp_C_All_Apps": ablation_sets["Exp_C_All_Apps"],
        }
        feat_cols = feat_map[model_name]
        hps_by_h = lock_data["chosen_hyperparameters"] if model_name == lock_data["chosen_model"] else all_hps[model_name]
        preds_by_h = _fit_and_predict_tabular_on_tv(est_name, feat_cols, hps_by_h, train_val_df, test_df)
        for h_col in HORIZONS:
            frames.append(pd.DataFrame({
                "timestamp": test_df.index, "horizon": h_col, "seed": "42",
                "y_true": test_df[h_col].to_numpy(dtype=float), "y_pred": preds_by_h[h_col]
            }))
    elif model_name in DL_ARCH_SPECS:
        # Carve final 4 Train+Val days after 1-day gap strictly for early stopping (Train only for scaler/adj)
        tv_dates = sorted(train_val_df.index.strftime("%Y-%m-%d").unique())
        es_val_dates = tuple(tv_dates[-4:])
        es_tr_dates = tuple(tv_dates[:-5])  # 1-day purge gap
        tr_sub = _slice_by_dates(train_val_df, es_tr_dates)
        va_sub = _slice_by_dates(train_val_df, es_val_dates)
        arch_type, node_pairs = DL_ARCH_SPECS[model_name]
        win = int(cfg["models"]["neural"]["window_steps"])
        hp = all_hps[model_name]
        X_tr = build_intraday_node_tensors(df_interim_all, tr_sub.index, node_pairs, window_steps=win)
        X_va = build_intraday_node_tensors(df_interim_all, va_sub.index, node_pairs, window_steps=win)
        X_te = build_intraday_node_tensors(df_interim_all, test_df.index, node_pairs, window_steps=win)
        X_trs, X_vas, X_tes, _, _ = fit_transform_node_scaler(X_tr, X_va, X_te)
        q_cols = [q for q, _ in node_pairs]
        _, adj_df = build_correlation_adjacency(_slice_by_dates(df_interim_all, es_tr_dates), q_cols, 0.0)
        adj_norm = adj_df.to_numpy(dtype=np.float32)

        seeds = lock_data["random_seeds"]["dl_confirm_seeds"] if model_name in (
            lock_data["chosen_model"], lock_data["random_seeds"].get("top_dl_confirmed")
        ) else [int(lock_data["random_seeds"]["dl_search_seed"])]

        for s in seeds:
            common = dict(
                model_label=model_name, seed=int(s),
                X_train=X_trs, cal_train=tr_sub[CALENDAR_COLS].to_numpy(np.float32), y_train=tr_sub[HORIZONS].to_numpy(np.float32),
                X_val=X_vas, cal_val=va_sub[CALENDAR_COLS].to_numpy(np.float32), y_val=va_sub[HORIZONS].to_numpy(np.float32),
                X_test=X_tes, cal_test=test_df[CALENDAR_COLS].to_numpy(np.float32), y_test=test_df[HORIZONS].to_numpy(np.float32),
                test_index=test_df.index,
                epochs=int(hp["epochs"]), lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"]),
                patience=int(hp["patience"]), batch_size=int(hp["batch_size"]),
            )
            if arch_type == "lstm":
                _, _, p_df = train_lstm_single_seed(num_nodes=len(node_pairs), **common)
            elif arch_type == "gru_only":
                _, _, p_df = train_single_seed(num_nodes=len(node_pairs), **common)
            else:
                _, _, p_df = train_and_evaluate_graph_model(adj_norm=adj_norm, **common)
                p_df["seed"] = str(s)
            p_df["seed"] = p_df["seed"].astype(str)
            frames.append(p_df[["timestamp", "horizon", "seed", "y_true", "y_pred"]])
    else:
        raise ValueError(f"Unsupported locked model: {model_name}")

    return pd.concat(frames, ignore_index=True)


def evaluate_locked_test(
    config_path: Path = DEFAULT_CONFIG_PATH,
    lock_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate the frozen `selection_lock.json` winner ONCE on Test, plus descriptive reference table.

    GUARD: Refuses to run if `selection_lock.json` is missing and accepts NO argument
    to change the chosen model, feature set, hyperparameters, or seeds.
    """
    cfg = load_config(str(config_path))
    sel_cfg = cfg["model_selection"]
    resolved_lock = lock_path or (PROJECT_ROOT / sel_cfg["lock_file"])
    res_dir = out_dir or (PROJECT_ROOT / cfg["results"]["root_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)

    proc_dir = _resolve_processed_dir(cfg)
    data_cfg = cfg["data"]
    train_df = pd.read_parquet(proc_dir / data_cfg["train_filename"])
    val_df = pd.read_parquet(proc_dir / data_cfg["val_filename"])
    test_df = pd.read_parquet(proc_dir / data_cfg["test_filename"])
    test_dates = {str(d.date()) for d in test_df.index.normalize().unique()}

    lock_data = load_and_validate_lock(resolved_lock, expected_test_dates=test_dates)
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()

    chosen_model = str(lock_data["chosen_model"])
    print(f"[Locked Test Eval] Using lock file {resolved_lock} -> chosen_model={chosen_model}")

    # 1. Single final Test evaluation of the chosen model
    chosen_preds = _predict_single_model_on_test(
        model_name=chosen_model,
        lock_data=lock_data,
        cfg=cfg,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        df_interim_all=df_interim_all,
    )
    final_rows = _eval_subset_horizon_rows(
        model_name=chosen_model,
        preds_by_h_or_df=chosen_preds,
        test_df=test_df,
        evaluation_role="locked_final_test_evaluation",
    )
    final_df = pd.DataFrame(final_rows)
    final_df["git_commit_hash"] = lock_data["git_commit_hash"]
    final_df["lock_timestamp"] = lock_data["timestamp"]
    final_df.to_csv(res_dir / "final_test_eval.csv", index=False)

    # 2. Separately evaluate all 14 canonical models (+ chosen ablation if separate) — descriptive only
    desc_models = list(ALL_14_CANONICAL_MODELS)
    if chosen_model not in desc_models:
        desc_models.append(chosen_model)
    for ab_m in ("XGBoost_Exp_A_App1", "XGBoost_Exp_B_App1_App2", "XGBoost_Exp_C_All_Apps"):
        if ab_m not in desc_models:
            desc_models.append(ab_m)

    desc_rows: List[Dict[str, Any]] = []
    for m_name in desc_models:
        if m_name == chosen_model:
            p_df = chosen_preds
        else:
            p_df = _predict_single_model_on_test(
                model_name=m_name,
                lock_data=lock_data,
                cfg=cfg,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                df_interim_all=df_interim_all,
            )
        desc_rows.extend(
            _eval_subset_horizon_rows(
                model_name=m_name,
                preds_by_h_or_df=p_df,
                test_df=test_df,
                evaluation_role="descriptive only, not used for selection",
            )
        )

    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(res_dir / "descriptive_all_models_test.csv", index=False)

    mean_full = (
        desc_df[(desc_df["subset"] == "Full_Test_6d") & (desc_df["horizon"] == "Mean_15_60m")]
        .sort_values("mae")
        .reset_index(drop=True)
    )
    print("\n=== LOCKED CHOSEN MODEL ON TEST (results/final_test_eval.csv) ===")
    print(final_df[["subset", "horizon", "mae", "rmse", "wmape", "smape"]].round(4).to_string(index=False))
    print("\n=== DESCRIPTIVE ONLY TEST RANKING (NOT USED FOR SELECTION) ===")
    print(mean_full[["model", "mae", "rmse", "wmape", "smape"]].round(4).to_string(index=False))

    return {"final_test_eval": final_df, "descriptive_test": desc_df, "lock": lock_data}


def main() -> None:
    parser = argparse.ArgumentParser(description="Selection-clean blocked CV and locked Test evaluation (A1).")
    parser.add_argument("--mode", choices=["select", "test"], required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.mode == "select":
        run_cv_selection(config_path=args.config, max_workers=args.max_workers)
    elif args.mode == "test":
        evaluate_locked_test(config_path=args.config)


if __name__ == "__main__":
    main()
