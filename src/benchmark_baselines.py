"""
Stage 2: Multi-Horizon Baseline Model Benchmarking.

Trains and evaluates four benchmarks across horizons h1 (15m), h2 (30m),
h3 (45m), and h4 (60m) on the canonical chronological splits:
1. Persistence (`Approach1_Queue_lag0`)
2. Ridge Regression (`Pipeline([StandardScaler, Ridge])`)
3. Random Forest Regressor
4. XGBoost Regressor

Hyperparameters are selected strictly on Train -> Val (never Test), then the
selected configuration is refit on Train + Val and evaluated on the untouched
Test split.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from src.evaluate import (
    mean_absolute_error,
    root_mean_squared_error,
    symmetric_mean_absolute_percentage_error,
    weighted_mean_absolute_percentage_error,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "reports" / "stage2_baselines"

HORIZONS: List[str] = ["target_h1", "target_h2", "target_h3", "target_h4"]
HORIZON_MINUTES: Dict[str, int] = {
    "target_h1": 15,
    "target_h2": 30,
    "target_h3": 45,
    "target_h4": 60,
}


def get_feature_and_target_cols(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Extract the 38 feature columns and 4 target columns, verifying disjointness."""
    target_cols = [h for h in HORIZONS if h in df.columns]
    if target_cols != HORIZONS:
        raise KeyError(f"Expected target columns {HORIZONS}, found {target_cols}")
    feature_cols = [c for c in df.columns if not c.startswith("target_h")]
    assert not any(c.startswith("target_h") for c in feature_cols)
    return feature_cols, target_cols


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute unrounded MAE, RMSE, WMAPE (%), and sMAPE (%) with zero-safe division."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "wmape": weighted_mean_absolute_percentage_error(y_true, y_pred),
        "smape": symmetric_mean_absolute_percentage_error(y_true, y_pred),
    }


def make_ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    """Build a leakage-free Ridge pipeline with StandardScaler."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def get_candidate_configs() -> Dict[str, List[Dict[str, Any]]]:
    """Return compact hyperparameter grids for Ridge, Random Forest, and XGBoost."""
    return {
        "Ridge": [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 500.0)],
        "RandomForest": [
            {"n_estimators": 100, "max_depth": 10, "min_samples_split": 5},
            {"n_estimators": 200, "max_depth": 12, "min_samples_split": 5},
            {"n_estimators": 200, "max_depth": None, "min_samples_split": 2},
        ],
        "XGBoost": [
            {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8},
            {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8},
            {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8},
        ],
    }


def build_estimator(model_name: str, params: Dict[str, Any]):
    """Instantiate an estimator from model name and parameter dictionary."""
    if model_name == "Ridge":
        return make_ridge_pipeline(**params)
    if model_name == "RandomForest":
        return RandomForestRegressor(random_state=42, n_jobs=-1, **params)
    if model_name == "XGBoost":
        return xgb.XGBRegressor(random_state=42, n_jobs=-1, **params)
    raise ValueError(f"Unknown model name: {model_name}")


def select_best_hyperparameters(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    configs: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Tune on (X_train, y_train) -> (X_val, y_val) using validation MAE."""
    best_params: Dict[str, Any] = {}
    best_mae = float("inf")
    val_records: List[Dict[str, Any]] = []

    for cfg in configs:
        est = build_estimator(model_name, cfg)
        est.fit(X_train, y_train)
        val_preds = est.predict(X_val)
        metrics = compute_metrics(y_val.to_numpy(), val_preds)
        record = {"model": model_name, "params": str(cfg), **metrics}
        val_records.append(record)
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_params = dict(cfg)

    return best_params, val_records


def run_benchmark(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    results_dir: Path = RESULTS_DIR,
    save_artifacts: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Execute full Stage 2 tuning, refit on Train+Val, and Test evaluation."""
    feature_cols, target_cols = get_feature_and_target_cols(train_df)

    X_train, X_val, X_test = train_df[feature_cols], val_df[feature_cols], test_df[feature_cols]
    train_val_df = pd.concat([train_df, val_df]).sort_index()
    X_train_val = train_val_df[feature_cols]

    candidate_configs = get_candidate_configs()
    val_rows: List[Dict[str, Any]] = []
    selected_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    per_day_rows: List[Dict[str, Any]] = []
    pred_records: List[pd.DataFrame] = []

    if save_artifacts:
        (results_dir / "models").mkdir(parents=True, exist_ok=True)
        (results_dir / "figures").mkdir(parents=True, exist_ok=True)

    for horizon in target_cols:
        h_min = HORIZON_MINUTES[horizon]
        y_train = train_df[horizon]
        y_val = val_df[horizon]
        y_train_val = train_val_df[horizon]
        y_test = test_df[horizon]

        # 1. Persistence baseline (lag0)
        persist_val_preds = X_val["Approach1_Queue_lag0"].to_numpy()
        persist_val_m = compute_metrics(y_val.to_numpy(), persist_val_preds)
        val_rows.append({"horizon": horizon, "horizon_min": h_min, "model": "Persistence", "params": "{}", **persist_val_m})
        selected_rows.append({"horizon": horizon, "horizon_min": h_min, "model": "Persistence", "params": "{}", "val_mae": persist_val_m["mae"]})

        persist_test_preds = X_test["Approach1_Queue_lag0"].to_numpy()
        model_preds_map: Dict[str, np.ndarray] = {"Persistence": persist_test_preds}

        # 2. ML models: tune on Train->Val, refit on Train+Val, predict on Test
        for model_name, configs in candidate_configs.items():
            best_params, cfg_records = select_best_hyperparameters(
                model_name, X_train, y_train, X_val, y_val, configs
            )
            for rec in cfg_records:
                val_rows.append({"horizon": horizon, "horizon_min": h_min, **rec})

            best_val_mae = min(r["mae"] for r in cfg_records)
            selected_rows.append({
                "horizon": horizon,
                "horizon_min": h_min,
                "model": model_name,
                "params": str(best_params),
                "val_mae": best_val_mae,
            })

            final_est = build_estimator(model_name, best_params)
            final_est.fit(X_train_val, y_train_val)
            test_preds = final_est.predict(X_test)
            model_preds_map[model_name] = test_preds

            if save_artifacts:
                joblib.dump(final_est, results_dir / "models" / f"{model_name.lower()}_{horizon}.joblib")

        # Evaluate all models on identical test timestamps
        for model_name, preds in model_preds_map.items():
            assert len(preds) == len(y_test)
            m = compute_metrics(y_test.to_numpy(), preds)
            test_rows.append({"horizon": horizon, "horizon_min": h_min, "model": model_name, **m})

            df_pred = pd.DataFrame({
                "timestamp": test_df.index,
                "date": test_df.index.strftime("%Y-%m-%d"),
                "horizon": horizon,
                "horizon_min": h_min,
                "model": model_name,
                "y_true": y_test.to_numpy(),
                "y_pred": preds,
                "residual": y_test.to_numpy() - preds,
            })
            pred_records.append(df_pred)

            for date_str, grp in df_pred.groupby("date"):
                dm = compute_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
                per_day_rows.append({
                    "date": date_str,
                    "horizon": horizon,
                    "horizon_min": h_min,
                    "model": model_name,
                    "n_samples": len(grp),
                    **dm,
                })

    val_df_out = pd.DataFrame(val_rows)
    selected_df_out = pd.DataFrame(selected_rows)
    test_df_out = pd.DataFrame(test_rows)
    per_day_df_out = pd.DataFrame(per_day_rows)
    preds_df_out = pd.concat(pred_records, ignore_index=True)

    # Summary across horizons + percentage improvement over Persistence
    summary_df = (
        test_df_out.groupby("model", as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
        .sort_values("mae")
    )

    persist_by_h = test_df_out[test_df_out["model"] == "Persistence"].set_index("horizon")
    comp_rows = []
    for _, row in test_df_out.iterrows():
        if row["model"] == "Persistence":
            continue
        base = persist_by_h.loc[row["horizon"]]
        comp_rows.append({
            "horizon": row["horizon"],
            "horizon_min": row["horizon_min"],
            "model": row["model"],
            "mae_impr_pct": (base["mae"] - row["mae"]) / base["mae"] * 100.0,
            "rmse_impr_pct": (base["rmse"] - row["rmse"]) / base["rmse"] * 100.0,
            "wmape_impr_pct": (base["wmape"] - row["wmape"]) / base["wmape"] * 100.0,
            "smape_impr_pct": (base["smape"] - row["smape"]) / base["smape"] * 100.0,
        })
    comparison_df = pd.DataFrame(comp_rows)

    if save_artifacts:
        val_df_out.to_csv(results_dir / "validation_results.csv", index=False)
        selected_df_out.to_csv(results_dir / "selected_hyperparameters.csv", index=False)
        test_df_out.to_csv(results_dir / "test_metrics.csv", index=False)
        summary_df.to_csv(results_dir / "test_summary.csv", index=False)
        per_day_df_out.to_csv(results_dir / "test_metrics_by_day.csv", index=False)
        comparison_df.to_csv(results_dir / "persistence_comparison.csv", index=False)
        preds_df_out.to_parquet(results_dir / "predictions.parquet", index=False)

        _generate_plots(preds_df_out, results_dir / "figures")

    return {
        "validation": val_df_out,
        "selected": selected_df_out,
        "test_metrics": test_df_out,
        "summary": summary_df,
        "per_day": per_day_df_out,
        "comparison": comparison_df,
        "predictions": preds_df_out,
    }


def _generate_plots(preds_df: pd.DataFrame, figures_dir: Path) -> None:
    """Generate actual-vs-predicted and residual plots across all 4 horizons."""
    colors = {
        "Persistence": "#7f7f7f",
        "Ridge": "#1f77b4",
        "RandomForest": "#2ca02c",
        "XGBoost": "#d62728",
    }

    # 1. Actual vs Predicted (2x2 across horizons, first 2 test days for readability)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=False, sharey=True)
    for idx, horizon in enumerate(HORIZONS):
        ax = axes[idx // 2, idx % 2]
        sub = preds_df[preds_df["horizon"] == horizon]
        # Plot all 288 test points sequentially by index
        ref = sub[sub["model"] == "Persistence"].sort_values("timestamp")
        x_idx = np.arange(len(ref))
        ax.plot(x_idx, ref["y_true"].to_numpy(), color="black", linewidth=1.6, label="Actual")
        for model_name in ["Persistence", "Ridge", "RandomForest", "XGBoost"]:
            msub = sub[sub["model"] == model_name].sort_values("timestamp")
            ax.plot(
                x_idx,
                msub["y_pred"].to_numpy(),
                color=colors[model_name],
                linewidth=1.1,
                alpha=0.85,
                linestyle="--" if model_name == "Persistence" else "-",
                label=model_name,
            )
        ax.set_title(f"Horizon {horizon} (+{HORIZON_MINUTES[horizon]} min)")
        ax.set_xlabel("Test Sample Index (Chronological)")
        ax.set_ylabel("Approach1_Queue")
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Stage 2: Actual vs Predicted Queue Density Across Horizons (Test Set)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figures_dir / "actual_vs_predicted_horizons.png", dpi=150)
    plt.close(fig)

    # 2. Residual distribution & residuals vs predicted (2x2 across horizons)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    for idx, horizon in enumerate(HORIZONS):
        ax = axes[idx // 2, idx % 2]
        sub = preds_df[preds_df["horizon"] == horizon]
        for model_name in ["Persistence", "Ridge", "RandomForest", "XGBoost"]:
            msub = sub[sub["model"] == model_name]
            ax.scatter(
                msub["y_pred"],
                msub["residual"],
                color=colors[model_name],
                alpha=0.35,
                s=14,
                label=model_name,
            )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(f"Residuals vs Predicted: {horizon} (+{HORIZON_MINUTES[horizon]} min)")
        ax.set_xlabel("Predicted Approach1_Queue")
        ax.set_ylabel("Residual (y_true - y_pred)")
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Stage 2: Residual Diagnostics Across Horizons (Test Set)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figures_dir / "residuals_by_horizon.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Load canonical splits, run Stage 2 benchmark, and print summary tables."""
    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")

    outputs = run_benchmark(train_df, val_df, test_df, results_dir=RESULTS_DIR, save_artifacts=True)

    print("\n--- Selected Hyperparameters (by Validation MAE) ---")
    print(outputs["selected"].to_string(index=False))
    print("\n--- Test Metrics by Horizon ---")
    print(outputs["test_metrics"].to_string(index=False))
    print("\n--- Mean Test Metrics Across Horizons ---")
    print(outputs["summary"].to_string(index=False))
    print("\n--- % Improvement Over Persistence ---")
    print(outputs["comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
