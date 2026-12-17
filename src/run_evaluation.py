"""
Unified, configurable, leakage-free end-to-end preprocessing, training, and
evaluation workflow for the Delhi urban traffic flow forecasting project.

Run from the project root using relative paths:
    python -m src.run_evaluation --config configs/config.yaml

Key guarantees:
- Never overwrites or deletes pre-existing artifacts in `checkpoints/` or `reports/`.
- Reproduces 15-minute interim data from the 40 raw daily CSVs, rebuilds the
  canonical 38-feature / 4-horizon dataset, and applies day-grouped chronological
  splitting (`28 Train / 6 Val / 6 Test`) into `data/interim/reproduced/` and
  `data/processed/reproduced/`.
- Evaluates all 14 model configurations on the identical target (`Approach1_Queue`),
  horizons (`15m, 30m, 45m, 60m`), and 288 chronological test timestamps.
- Keeps evaluation-fitted models (`artifacts/evaluation_models/<run_id>/`) and
  production model bundles (`artifacts/production/`) separate from evaluation
  outputs (`results/runs/<run_id>/`, `results/evaluation/`, `results/figures/`,
  `results/reports/`).
- Records run ID, timestamps, model/data/config paths, evaluation split, key
  metrics, and errors via `RunLogger` into `logs/` and `results/runs/<run_id>/`.
"""

import argparse
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from scripts.ingest_delhi import ingest_raw_csvs
from src.benchmark_baselines import (
    HORIZON_MINUTES,
    HORIZONS,
    compute_metrics,
    run_benchmark,
)
from src.build_forecasting_dataset import build_forecasting_dataset
from src.models.train_lstm import run_lstm_evaluation
from src.models.train_sarima import run_sarima_evaluation
from src.split_forecasting_dataset import chronological_day_split, summarize_partition
from src.stage2_5_ablation import run_ablation_and_sensitivity
from src.stage2_6_evaluation import (
    ANOMALOUS_DATES,
    CLEAN_DATES,
    main as run_stage2_6_eval,
)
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
from src.utils.run_logger import RunLogger
from src.visualize_results import generate_figures_from_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
EVAL_DIR = PROJECT_ROOT / "results" / "evaluation"

MODEL_FAMILIES: Dict[str, str] = {
    "Persistence": "Baseline",
    "MovingAverage_4": "Baseline",
    "SARIMA": "Statistical",
    "Ridge": "Linear ML",
    "RandomForest": "Tree Ensemble",
    "XGBoost": "Gradient Boosted Trees",
    "XGBoost_Exp_A_App1": "Gradient Boosted Trees (Ablation)",
    "XGBoost_Exp_B_App1_App2": "Gradient Boosted Trees (Ablation)",
    "LSTM_3Node": "Recurrent Neural Net",
    "LSTM_6Node": "Recurrent Neural Net",
    "GRU_Only_3Node": "Recurrent Neural Net",
    "GRU_Only_6Node": "Recurrent Neural Net",
    "GCN_GRU_3Node": "Graph Recurrent Neural Net",
    "GCN_GRU_6Node": "Graph Recurrent Neural Net",
}


def _evaluate_moving_average(test_df: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    """Evaluate causal moving average ([t-(window-1)*15m..t]) across all 4 horizons."""
    ma_cols = [f"Approach1_Queue_lag{k}" for k in range(window)]
    ma_pred = test_df[ma_cols].mean(axis=1).to_numpy(dtype=float)

    frames: List[pd.DataFrame] = []
    for h_col in HORIZONS:
        y_t = test_df[h_col].to_numpy(dtype=float)
        frames.append(pd.DataFrame({
            "timestamp": test_df.index,
            "date": test_df.index.strftime("%Y-%m-%d"),
            "horizon": h_col,
            "horizon_min": HORIZON_MINUTES[h_col],
            "model": f"MovingAverage_{window}",
            "seed": "deterministic",
            "y_true": y_t,
            "y_pred": ma_pred,
            "residual": y_t - ma_pred,
        }))
    return pd.concat(frames, ignore_index=True)


def _evaluate_gcn_gru_multiseed(
    df_interim: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seeds: List[int],
    out_dir: Path,
    neural_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Train and evaluate SpatialGCNGRU across seeds with Train-only adjacency and scaler."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dates = set(train_df.index.normalize().unique())
    df_interim_train = df_interim[df_interim.index.normalize().isin(train_dates)]

    cal_train = train_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_val = val_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_test = test_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    y_train = train_df[HORIZONS].to_numpy(dtype=np.float32)
    y_val = val_df[HORIZONS].to_numpy(dtype=np.float32)
    y_test = test_df[HORIZONS].to_numpy(dtype=np.float32)

    window_steps = int(neural_cfg.get("window_steps", 5))
    epochs = int(neural_cfg.get("epochs", 120))
    lr = float(neural_cfg.get("learning_rate", 3e-3))
    wd = float(neural_cfg.get("weight_decay", 1e-3))
    patience = int(neural_cfg.get("patience", 20))
    batch_size = int(neural_cfg.get("batch_size", 64))

    frames: List[pd.DataFrame] = []
    logs_all: List[pd.DataFrame] = []
    for model_label, node_pairs, adj_name in [
        ("GCN_GRU_3Node", APPROACH_NODE_COLS, "graph_3node_adjacency.csv"),
        ("GCN_GRU_6Node", CAMERA_NODE_COLS, "graph_6node_adjacency.csv"),
    ]:
        q_cols = [q for q, _ in node_pairs]
        _, adj_norm_df = build_correlation_adjacency(df_interim_train, q_cols, corr_threshold=0.0)
        adj_norm_df.to_csv(out_dir / adj_name)
        adj_norm = adj_norm_df.to_numpy(dtype=np.float32)

        X_tr = build_intraday_node_tensors(df_interim, train_df.index, node_pairs, window_steps=window_steps)
        X_va = build_intraday_node_tensors(df_interim, val_df.index, node_pairs, window_steps=window_steps)
        X_te = build_intraday_node_tensors(df_interim, test_df.index, node_pairs, window_steps=window_steps)
        X_tr_s, X_va_s, X_te_s, _, _ = fit_transform_node_scaler(X_tr, X_va, X_te)

        for seed in seeds:
            _, l_df, p_df = train_and_evaluate_graph_model(
                model_label=model_label,
                adj_norm=adj_norm,
                X_train=X_tr_s, cal_train=cal_train, y_train=y_train,
                X_val=X_va_s, cal_val=cal_val, y_val=y_val,
                X_test=X_te_s, cal_test=cal_test, y_test=y_test,
                test_index=test_df.index,
                epochs=epochs, lr=lr, weight_decay=wd, patience=patience, batch_size=batch_size,
                seed=seed,
            )
            l_df["seed"] = str(seed)
            p_df["seed"] = str(seed)
            p_df["residual"] = p_df["y_true"] - p_df["y_pred"]
            logs_all.append(l_df)
            frames.append(p_df[["timestamp", "date", "horizon", "horizon_min", "model", "seed", "y_true", "y_pred", "residual"]])

    pd.concat(logs_all, ignore_index=True).to_csv(out_dir / "gcn_gru_training_logs.csv", index=False)
    preds_df = pd.concat(frames, ignore_index=True)
    preds_df.to_parquet(out_dir / "gcn_gru_predictions.parquet", index=False)
    return preds_df


def _evaluate_gru_only_multiseed(
    df_interim: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seeds: List[int],
    out_dir: Path,
    neural_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Train and evaluate TemporalOnlyGRU across seeds with Train-only scaler."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_train = train_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_val = val_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    cal_test = test_df[CALENDAR_COLS].to_numpy(dtype=np.float32)
    y_train = train_df[HORIZONS].to_numpy(dtype=np.float32)
    y_val = val_df[HORIZONS].to_numpy(dtype=np.float32)
    y_test = test_df[HORIZONS].to_numpy(dtype=np.float32)

    window_steps = int(neural_cfg.get("window_steps", 5))
    epochs = int(neural_cfg.get("epochs", 120))
    lr = float(neural_cfg.get("learning_rate", 3e-3))
    wd = float(neural_cfg.get("weight_decay", 1e-3))
    patience = int(neural_cfg.get("patience", 20))
    batch_size = int(neural_cfg.get("batch_size", 64))

    frames: List[pd.DataFrame] = []
    logs_all: List[pd.DataFrame] = []
    for model_label, node_pairs in [("GRU_Only_3Node", APPROACH_NODE_COLS), ("GRU_Only_6Node", CAMERA_NODE_COLS)]:
        X_tr = build_intraday_node_tensors(df_interim, train_df.index, node_pairs, window_steps=window_steps)
        X_va = build_intraday_node_tensors(df_interim, val_df.index, node_pairs, window_steps=window_steps)
        X_te = build_intraday_node_tensors(df_interim, test_df.index, node_pairs, window_steps=window_steps)
        X_tr_s, X_va_s, X_te_s, _, _ = fit_transform_node_scaler(X_tr, X_va, X_te)

        for seed in seeds:
            _, l_df, p_df = train_single_seed(
                model_label=model_label,
                num_nodes=len(node_pairs),
                seed=seed,
                X_train=X_tr_s, cal_train=cal_train, y_train=y_train,
                X_val=X_va_s, cal_val=cal_val, y_val=y_val,
                X_test=X_te_s, cal_test=cal_test, y_test=y_test,
                test_index=test_df.index,
                epochs=epochs, lr=lr, weight_decay=wd, patience=patience, batch_size=batch_size,
            )
            logs_all.append(l_df)
            frames.append(p_df)

    pd.concat(logs_all, ignore_index=True).to_csv(out_dir / "gru_only_training_logs.csv", index=False)
    preds_df = pd.concat(frames, ignore_index=True)
    preds_df.to_parquet(out_dir / "gru_only_predictions.parquet", index=False)
    return preds_df


def compute_tables_from_predictions(
    preds_all: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-horizon, horizon-averaged, and per-day metrics strictly from saved predictions."""
    preds_all = preds_all.copy()
    preds_all["timestamp"] = pd.to_datetime(preds_all["timestamp"])
    preds_all["seed"] = preds_all["seed"].astype(str)

    date_strs = test_df.index.strftime("%Y-%m-%d")
    subsets: Dict[str, pd.DatetimeIndex] = {
        "Full_Test_6d": test_df.index,
        "Clean_Days_3d": test_df.index[date_strs.isin(CLEAN_DATES)],
        "Anomalous_Days_3d": test_df.index[date_strs.isin(ANOMALOUS_DATES)],
    }

    per_seed_horizon_rows: List[Dict[str, Any]] = []
    for sub_name, ts_idx in subsets.items():
        sub = preds_all[preds_all["timestamp"].isin(ts_idx)]
        for (model_name, seed_val, h_col), grp in sub.groupby(["model", "seed", "horizon"]):
            m = compute_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
            per_seed_horizon_rows.append({
                "subset": sub_name,
                "model": model_name,
                "model_family": MODEL_FAMILIES.get(model_name, "Other"),
                "seed": seed_val,
                "horizon": h_col,
                "horizon_min": HORIZON_MINUTES[h_col],
                "n_samples": len(grp),
                **m,
            })

    per_seed_h_df = pd.DataFrame(per_seed_horizon_rows)

    metrics_by_horizon = (
        per_seed_h_df.groupby(["subset", "model", "model_family", "horizon", "horizon_min", "n_samples"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mae=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            wmape=("wmape", "mean"),
            wmape_std=("wmape", "std"),
            smape=("smape", "mean"),
            smape_std=("smape", "std"),
        )
    )
    for col in ("mae_std", "rmse_std", "wmape_std", "smape_std"):
        metrics_by_horizon[col] = metrics_by_horizon[col].fillna(0.0)

    per_seed_summary = (
        per_seed_h_df.groupby(["subset", "model", "model_family", "seed"], as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
    )
    metrics_summary = (
        per_seed_summary.groupby(["subset", "model", "model_family"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mae=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            wmape=("wmape", "mean"),
            wmape_std=("wmape", "std"),
            smape=("smape", "mean"),
            smape_std=("smape", "std"),
        )
        .sort_values(["subset", "mae"])
    )
    for col in ("mae_std", "rmse_std", "wmape_std", "smape_std"):
        metrics_summary[col] = metrics_summary[col].fillna(0.0)

    per_day_seed_rows: List[Dict[str, Any]] = []
    for (date_str, model_name, seed_val, h_col), grp in preds_all.groupby(["date", "model", "seed", "horizon"]):
        m = compute_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
        per_day_seed_rows.append({
            "date": date_str,
            "day_type": "Clean" if date_str in CLEAN_DATES else "Anomalous",
            "model": model_name,
            "seed": seed_val,
            "horizon": h_col,
            "n_samples": len(grp),
            **m,
        })
    per_day_df = (
        pd.DataFrame(per_day_seed_rows)
        .groupby(["date", "day_type", "model"], as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
        .sort_values(["date", "mae"])
    )

    return metrics_by_horizon, metrics_summary, per_day_df


def build_fairness_disclosures() -> pd.DataFrame:
    """Document comparability differences across model families."""
    rows = [
        {
            "model": "Persistence",
            "training_rows": 0,
            "early_stopping_val_used": "No",
            "input_scope": "Approach1_Queue(t) only (1 feature)",
            "seeds": "Deterministic (1)",
            "fair_comparison_notes": "Naive no-skill baseline; achieves artificial 0.0017 MAE on Dec 16 due to sensor freeze.",
        },
        {
            "model": "MovingAverage_4",
            "training_rows": 0,
            "early_stopping_val_used": "No",
            "input_scope": "Approach1_Queue [t-45m..t] (4 lags)",
            "seeds": "Deterministic (1)",
            "fair_comparison_notes": "Deterministic baseline from src/models/baseline.py; SeasonalNaive_24h omitted because Dec 08 and Dec 15 lack a prior calendar day.",
        },
        {
            "model": "SARIMA",
            "training_rows": 2040,
            "early_stopping_val_used": "No (Train+Val fit)",
            "input_scope": "Univariate Approach1_Queue only (no StopDensity, App 2/3, or calendar)",
            "seeds": "Deterministic (1)",
            "fair_comparison_notes": "Fitted strictly on Train+Val interim series; s=60 concatenates nonconsecutive days across 9h overnight and up to 37d gaps; causal rolling extend() updates state at Test origins.",
        },
        {
            "model": "Ridge / RandomForest / XGBoost (Stage 2)",
            "training_rows": 1632,
            "early_stopping_val_used": "Val used for tuning, then refit on Train+Val",
            "input_scope": "38 canonical features (all 3 approaches + rolling + calendar)",
            "seeds": "Deterministic / fixed seed=42 (1)",
            "fair_comparison_notes": "Trained on 21.4% more rows (1,632 vs 1,344) than neural models due to Train+Val refit; includes Approach 3 (frozen Cam 6 on Dec 8).",
        },
        {
            "model": "XGBoost_Exp_A_App1 / XGBoost_Exp_B_App1_App2",
            "training_rows": 1632,
            "early_stopping_val_used": "Val used for tuning, then refit on Train+Val",
            "input_scope": "Exp A: 18 App1 feats; Exp B: 28 App1+App2 feats",
            "seeds": "Deterministic / fixed seed=42 (1)",
            "fair_comparison_notes": "Exp B drops Approach 3 (avoids Dec 8 Cam 6 freeze) while still refitting on 1,632 Train+Val rows.",
        },
        {
            "model": "LSTM_3Node / GRU_Only_3Node / GCN_GRU_3Node",
            "training_rows": 1344,
            "early_stopping_val_used": "Yes (Val used for early stopping; no Train+Val refit)",
            "input_scope": "T=5 lags [t-60m..t] x 3 approaches (Queue, Stop) + 4 calendar feats",
            "seeds": "3 seeds [42, 100, 2024]",
            "fair_comparison_notes": "Sees 1,344 Train rows only (excludes Nov 23-28 Val week) and omits 2h rolling stats; directly comparable to each other and 6-Node neural variants.",
        },
        {
            "model": "LSTM_6Node / GRU_Only_6Node / GCN_GRU_6Node",
            "training_rows": 1344,
            "early_stopping_val_used": "Yes (Val used for early stopping; no Train+Val refit)",
            "input_scope": "T=5 lags [t-60m..t] x 6 cameras (Queue, Stop) + 4 calendar feats",
            "seeds": "3 seeds [42, 100, 2024]",
            "fair_comparison_notes": "Uses individual camera channels (preserving front/back asymmetry) instead of approach averages; 1,344 Train rows only.",
        },
    ]
    return pd.DataFrame(rows)


def _write_evaluation_report(
    run_id: str,
    summary_df: pd.DataFrame,
    by_horizon_df: pd.DataFrame,
    disclosures_df: pd.DataFrame,
    split_info: Dict[str, Any],
    report_path: Path,
) -> None:
    """Write a self-contained Markdown report from verified run outputs."""
    full_sum = summary_df[summary_df["subset"] == "Full_Test_6d"].sort_values("mae")
    clean_sum = summary_df[summary_df["subset"] == "Clean_Days_3d"].sort_values("mae")

    def _fmt_table(df_in: pd.DataFrame) -> str:
        lines = [
            "| Model | Family | Seeds | MAE | RMSE | WMAPE (%) | sMAPE (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for _, r in df_in.iterrows():
            mae_s = f"{r['mae']:.4f}" if r["mae_std"] == 0 else f"{r['mae']:.4f} ± {r['mae_std']:.4f}"
            rmse_s = f"{r['rmse']:.4f}" if r["rmse_std"] == 0 else f"{r['rmse']:.4f} ± {r['rmse_std']:.4f}"
            wm_s = f"{r['wmape']:.2f}" if r["wmape_std"] == 0 else f"{r['wmape']:.2f} ± {r['wmape_std']:.2f}"
            sm_s = f"{r['smape']:.2f}" if r["smape_std"] == 0 else f"{r['smape']:.2f} ± {r['smape_std']:.2f}"
            lines.append(
                f"| `{r['model']}` | {r['model_family']} | {int(r['n_seeds'])} | {mae_s} | {rmse_s} | {wm_s} | {sm_s} |"
            )
        return "\n".join(lines)

    top_full = full_sum.iloc[0]
    md = f"""# Reproducible Forecasting Evaluation Report (`{run_id}`)

- **Target Variable:** `Approach1_Queue` (proportioned queue density `[0, 1]`)
- **Forecast Horizons:** `15`, `30`, `45`, and `60` minutes ahead (`target_h1`..`target_h4`)
- **Chronological Split:**
  - Train: `{split_info['train']['first_date']} .. {split_info['train']['last_date']}` (`{split_info['train']['num_days']}` days, `{split_info['train']['num_rows']}` rows)
  - Validation: `{split_info['val']['first_date']} .. {split_info['val']['last_date']}` (`{split_info['val']['num_days']}` days, `{split_info['val']['num_rows']}` rows)
  - Test Holdout: `{split_info['test']['first_date']} .. {split_info['test']['last_date']}` (`{split_info['test']['num_days']}` days, `{split_info['test']['num_rows']}` rows)
- **Best Overall Model:** `{top_full['model']}` (`MAE = {top_full['mae']:.4f}`, `RMSE = {top_full['rmse']:.4f}`, `WMAPE = {top_full['wmape']:.2f}%`, `sMAPE = {top_full['smape']:.2f}%`)

---

## 1. Full Chronological Holdout Results (288 Rows, Mean Across 4 Horizons)

{_fmt_table(full_sum)}

---

## 2. Clean Test Days Only (`2020-12-15`, `2020-12-17`, `2020-12-18`; 144 Rows)

{_fmt_table(clean_sum)}

---

## 3. Fair-Comparison Disclosures

| Model Group | Train Rows | Early-Stop Val Used | Input Scope | Notes |
|---|---|---|---|---|
"""
    for _, d in disclosures_df.iterrows():
        md += f"| `{d['model']}` | {d['training_rows']} | {d['early_stopping_val_used']} | {d['input_scope']} | {d['fair_comparison_notes']} |\n"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")


def main(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Run the full configurable, leakage-free evaluation pipeline."""
    from src.model_selection import load_and_validate_lock

    cfg = load_config(str(config_path))
    lock_rel = cfg.get("model_selection", {}).get("lock_file", "selection_lock.json")
    load_and_validate_lock(PROJECT_ROOT / lock_rel)
    data_cfg = cfg["data"]
    art_cfg = cfg["artifacts"]
    res_cfg = cfg["results"]
    samp_cfg = cfg["sampling"]
    split_cfg = cfg["splits"]
    model_cfg = cfg["models"]

    logger = RunLogger(
        config=cfg,
        config_path=config_path,
        project_root=PROJECT_ROOT,
        run_prefix="eval",
    )
    run_dir = logger.run_output_dir
    eval_models_dir = (PROJECT_ROOT / art_cfg["evaluation_models_dir"] / logger.run_id).resolve()
    eval_models_dir.mkdir(parents=True, exist_ok=True)

    eval_latest_dir = (PROJECT_ROOT / res_cfg["evaluation_dir"]).resolve()
    figs_latest_dir = (PROJECT_ROOT / res_cfg["figures_dir"]).resolve()
    reports_latest_dir = (PROJECT_ROOT / res_cfg["reports_dir"]).resolve()
    for d in (eval_latest_dir, figs_latest_dir, reports_latest_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Reproduce preprocessing from raw CSVs without overwriting legacy interim/processed files
        raw_dir = PROJECT_ROOT / data_cfg["external_dir"]
        interim_path = PROJECT_ROOT / data_cfg["reproduced_interim_file"]
        proc_dir = PROJECT_ROOT / data_cfg["reproduced_processed_dir"]
        proc_dir.mkdir(parents=True, exist_ok=True)

        logger.log_info("preprocessing", f"Ingesting 40 raw daily CSVs from {raw_dir}")
        df_interim = ingest_raw_csvs(
            data_dir=raw_dir,
            output_file=interim_path,
            resample_interval=samp_cfg["resample_interval"],
            start_time=samp_cfg["operating_window_start"],
            end_time=samp_cfg["operating_window_end"],
        )

        logger.log_info("preprocessing", "Building canonical continuous-grid forecasting dataset")
        df_canon, feat_cols, tgt_cols = build_forecasting_dataset(
            df_interim,
            freq=samp_cfg["resample_interval"],
            target_source_col=cfg["schema"]["target_col"],
            approach_cols=cfg["schema"]["approach_cols"],
            lags=samp_cfg["lags"],
            rolling_windows=samp_cfg["rolling_windows"],
            horizons=samp_cfg["horizon_steps"],
        )
        assert int(df_canon.isna().sum().sum()) == 0
        canon_path = proc_dir / data_cfg["canonical_dataset_filename"]
        df_canon.to_parquet(canon_path)

        splits = chronological_day_split(
            df_canon,
            train_ratio=float(split_cfg["train_ratio"]),
            val_ratio=float(split_cfg["val_ratio"]),
            test_ratio=float(split_cfg["test_ratio"]),
        )
        train_df, val_df, test_df = splits.train, splits.val, splits.test
        assert train_df.index.max() < val_df.index.min()
        assert val_df.index.max() < test_df.index.min()

        train_path = proc_dir / data_cfg["train_filename"]
        val_path = proc_dir / data_cfg["val_filename"]
        test_path = proc_dir / data_cfg["test_filename"]
        train_df.to_parquet(train_path)
        val_df.to_parquet(val_path)
        test_df.to_parquet(test_path)

        split_info = {
            "train": summarize_partition("train", train_df),
            "val": summarize_partition("val", val_df),
            "test": summarize_partition("test", test_df),
            "n_features": len(feat_cols),
            "n_targets": len(tgt_cols),
        }
        logger.log_data_and_split(
            data_paths={
                "external_raw_dir": raw_dir,
                "reproduced_interim": interim_path,
                "canonical_dataset": canon_path,
                "train_split": train_path,
                "val_split": val_path,
                "test_split": test_path,
                "eval_models_dir": eval_models_dir,
            },
            split_info=split_info,
        )

        # 2. Stage 2 ML baselines (models saved under artifacts/evaluation_models/<run_id>/)
        s2_dir = eval_models_dir / "stage2_baselines"
        logger.log_info("stage2", "Running Stage 2 ML baselines (Persistence, Ridge, RandomForest, XGBoost)")
        s2_out = run_benchmark(train_df, val_df, test_df, results_dir=s2_dir, save_artifacts=True)
        s2_preds = s2_out["predictions"].copy()
        s2_preds["seed"] = "deterministic"

        # 3. Deterministic Moving Average baseline
        ma_win = int(model_cfg["moving_average_window"])
        ma_preds = _evaluate_moving_average(test_df, window=ma_win)

        # 4. Stage 2.5 & 2.6 Spatial Feature Ablation (Exp A, Exp B)
        s25_dir = eval_models_dir / "stage2_5_ablation"
        s26_dir = eval_models_dir / "stage2_6_evaluation"
        logger.log_info("stage2_5_6", "Running Stage 2.5 spatial ablation and Stage 2.6 subset evaluation")
        run_ablation_and_sensitivity(results_dir=s25_dir, processed_dir=proc_dir)
        run_stage2_6_eval(out_dir=s26_dir, stage2_dir=s2_dir, stage2_5_dir=s25_dir, processed_dir=proc_dir)
        ab_preds = pd.read_parquet(s26_dir / "ablation_predictions.parquet")
        ab_preds = ab_preds[ab_preds["experiment"].isin(["Exp_A_Approach1", "Exp_B_App1_App2"])].copy()
        ab_preds["model"] = ab_preds["experiment"].replace({
            "Exp_A_Approach1": "XGBoost_Exp_A_App1",
            "Exp_B_App1_App2": "XGBoost_Exp_B_App1_App2",
        })
        ab_preds["seed"] = "deterministic"
        ab_preds["residual"] = ab_preds["y_true"] - ab_preds["y_pred"]
        ab_preds = ab_preds[["timestamp", "date", "horizon", "horizon_min", "model", "seed", "y_true", "y_pred", "residual"]]

        # 5. Causal Rolling SARIMA (Train+Val fit)
        sarima_cfg = model_cfg["sarima"]
        logger.log_info("sarima", "Running causal rolling SARIMA fitted strictly on Train+Val")
        _, sarima_preds = run_sarima_evaluation(
            out_dir=eval_models_dir / "sarima",
            interim_path=interim_path,
            processed_dir=proc_dir,
            order=tuple(sarima_cfg["order"]),
            seasonal_order=tuple(sarima_cfg["seasonal_order"]),
            maxiter=int(sarima_cfg["maxiter"]),
        )
        sarima_preds["seed"] = "deterministic"

        # 6. Multi-seed Neural Models (LSTM, GRU-Only, GCN-GRU)
        seeds = [int(s) for s in cfg["project"]["neural_seeds"]]
        neural_cfg = model_cfg["neural"]

        logger.log_info("lstm", f"Running leakage-free Multi-Horizon LSTM across seeds {seeds}")
        _, _, lstm_preds = run_lstm_evaluation(
            out_dir=eval_models_dir / "lstm",
            interim_path=interim_path,
            processed_dir=proc_dir,
        )

        logger.log_info("gcn_gru", f"Running Train-only GCN-GRU across seeds {seeds}")
        gcn_preds = _evaluate_gcn_gru_multiseed(
            df_interim, train_df, val_df, test_df,
            seeds=seeds, out_dir=eval_models_dir / "gcn_gru", neural_cfg=neural_cfg,
        )

        logger.log_info("gru_only", f"Running TemporalOnlyGRU across seeds {seeds}")
        gru_preds = _evaluate_gru_only_multiseed(
            df_interim, train_df, val_df, test_df,
            seeds=seeds, out_dir=eval_models_dir / "gru_only", neural_cfg=neural_cfg,
        )

        # 7. Combine and verify identical 288 test timestamps x 4 horizons
        cols = ["timestamp", "date", "horizon", "horizon_min", "model", "seed", "y_true", "y_pred", "residual"]
        all_preds = pd.concat(
            [s2_preds[cols], ma_preds[cols], ab_preds[cols], sarima_preds[cols], lstm_preds[cols], gru_preds[cols], gcn_preds[cols]],
            ignore_index=True,
        )
        all_preds["timestamp"] = pd.to_datetime(all_preds["timestamp"])
        all_preds["seed"] = all_preds["seed"].astype(str)
        all_preds["model_family"] = all_preds["model"].map(MODEL_FAMILIES)

        expected_ts = pd.DatetimeIndex(test_df.index).sort_values()
        for (m_name, s_val, h_col), grp in all_preds.groupby(["model", "seed", "horizon"]):
            assert len(grp) == 288, f"Expected 288 rows for {(m_name, s_val, h_col)}, got {len(grp)}"
            assert pd.DatetimeIndex(grp["timestamp"]).sort_values().equals(expected_ts)
            assert np.allclose(grp.sort_values("timestamp")["y_true"].to_numpy(), test_df.sort_index()[h_col].to_numpy(), atol=1e-6)

        metrics_by_horizon, metrics_summary, per_day_df = compute_tables_from_predictions(all_preds, test_df)
        disclosures_df = build_fairness_disclosures()

        # Log key metrics per model on Full Test and Clean Days
        for sub_name in ("Full_Test_6d", "Clean_Days_3d"):
            for _, row in metrics_summary[metrics_summary["subset"] == sub_name].iterrows():
                logger.log_model_metrics(
                    model=row["model"],
                    subset=sub_name,
                    horizon="Mean_15_60m",
                    metrics={
                        "mae": row["mae"],
                        "rmse": row["rmse"],
                        "wmape": row["wmape"],
                        "smape": row["smape"],
                    },
                    n_seeds=int(row["n_seeds"]),
                )

        # 8. Save per-run evaluation results, figures, and reports
        preds_run_path = run_dir / "predictions.parquet"
        all_preds.to_parquet(preds_run_path, index=False)
        metrics_by_horizon.to_csv(run_dir / "metrics_by_horizon.csv", index=False)
        metrics_summary.to_csv(run_dir / "metrics_summary.csv", index=False)
        per_day_df.to_csv(run_dir / "metrics_by_day.csv", index=False)
        disclosures_df.to_csv(run_dir / "fairness_disclosures.csv", index=False)

        run_figs_dir = run_dir / "figures"
        ab_sum_path = s26_dir / "ablation_subset_summary.csv"
        generate_figures_from_evaluation(run_dir, run_figs_dir, ablation_summary_path=ab_sum_path)

        run_report_path = run_dir / "reports" / "evaluation_report.md"
        _write_evaluation_report(
            run_id=logger.run_id,
            summary_df=metrics_summary,
            by_horizon_df=metrics_by_horizon,
            disclosures_df=disclosures_df,
            split_info=split_info,
            report_path=run_report_path,
        )

        # 9. Sync latest verified results into results/evaluation, results/figures, results/reports
        for fname in ("predictions.parquet", "metrics_by_horizon.csv", "metrics_summary.csv", "metrics_by_day.csv", "fairness_disclosures.csv"):
            shutil.copy2(run_dir / fname, eval_latest_dir / fname)
        for fig_file in run_figs_dir.glob("*.png"):
            shutil.copy2(fig_file, figs_latest_dir / fig_file.name)
        shutil.copy2(run_report_path, reports_latest_dir / "evaluation_report.md")
        shutil.copy2(ab_sum_path, eval_latest_dir / "ablation_subset_summary.csv")

        latest_meta = {
            "latest_run_id": logger.run_id,
            "run_dir": run_dir.relative_to(PROJECT_ROOT).as_posix(),
            "config_path": config_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
        }
        with open(eval_latest_dir / "latest_run.json", "w", encoding="utf-8") as f:
            json.dump(latest_meta, f, indent=2)

        logger.register_artifact("predictions", preds_run_path)
        logger.register_artifact("metrics_summary", run_dir / "metrics_summary.csv")
        logger.register_artifact("evaluation_report", run_report_path)
        logger.register_artifact("figures_dir", run_figs_dir)
        logger.finalize(status="completed")

        print(f"\n=== COMPLETED RUN {logger.run_id} (Full Test 288 Rows, Mean Across 4 Horizons) ===")
        full_sum = metrics_summary[metrics_summary["subset"] == "Full_Test_6d"]
        print(full_sum[["model", "model_family", "n_seeds", "mae", "mae_std", "rmse", "wmape", "smape"]].round(4).to_string(index=False))

        return {
            "run_id": logger.run_id,
            "run_dir": run_dir,
            "predictions": all_preds,
            "metrics_by_horizon": metrics_by_horizon,
            "metrics_summary": metrics_summary,
            "metrics_by_day": per_day_df,
        }

    except Exception as exc:
        logger.log_error("run_evaluation", exc)
        logger.finalize(status="failed")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run reproducible multi-model traffic forecasting evaluation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    main(config_path=args.config)
