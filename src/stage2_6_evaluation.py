"""
Stage 2.6: Sensor Anomaly Impact Evaluation (Full vs. Clean vs. Anomalous Test Days).

Evaluates existing Stage 2 predictions (`reports/stage2_baselines/predictions.parquet`)
and Stage 2.5 spatial ablation configurations across:
1. Full Test Set (all 6 dates, 288 rows)
2. Clean-Day Subset (2020-12-15, 2020-12-17, 2020-12-18; 144 rows)
3. Anomalous-Day Subset (2020-12-08, 2020-12-16, 2020-12-19; 144 rows)

Does not modify existing datasets, Stage 2 model artifacts, or Stage 2 benchmark results.
"""

from pathlib import Path
from typing import Any, Dict, List
import ast
import pandas as pd

from src.benchmark_baselines import (
    HORIZON_MINUTES,
    HORIZONS,
    PROCESSED_DIR,
    RESULTS_DIR as STAGE2_DIR,
    build_estimator,
    compute_metrics,
)
from src.stage2_5_ablation import (
    RESULTS_DIR as STAGE2_5_DIR,
    get_ablation_feature_sets,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "reports" / "stage2_6_evaluation"

CLEAN_DATES = ["2020-12-15", "2020-12-17", "2020-12-18"]
ANOMALOUS_DATES = ["2020-12-08", "2020-12-16", "2020-12-19"]


def build_test_subsets(test_df: pd.DataFrame) -> Dict[str, pd.DatetimeIndex]:
    """Define Full, Clean-Day, and Anomalous-Day test timestamp indices."""
    date_strs = test_df.index.strftime("%Y-%m-%d")
    subsets = {
        "Full_Test_6d": test_df.index,
        "Clean_Days_3d": test_df.index[date_strs.isin(CLEAN_DATES)],
        "Anomalous_Days_3d": test_df.index[date_strs.isin(ANOMALOUS_DATES)],
    }
    assert len(subsets["Full_Test_6d"]) == 288
    assert len(subsets["Clean_Days_3d"]) == 144
    assert len(subsets["Anomalous_Days_3d"]) == 144
    assert subsets["Clean_Days_3d"].intersection(subsets["Anomalous_Days_3d"]).empty
    return subsets


def evaluate_predictions_by_subset(
    preds_df: pd.DataFrame,
    subsets: Dict[str, pd.DatetimeIndex],
    group_col: str = "model",
) -> pd.DataFrame:
    """Compute MAE, RMSE, WMAPE, and sMAPE per (subset, horizon, model/experiment)."""
    rows: List[Dict[str, Any]] = []
    preds_df = preds_df.copy()
    preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"])

    for subset_name, ts_idx in subsets.items():
        sub = preds_df[preds_df["timestamp"].isin(ts_idx)]
        for horizon in HORIZONS:
            h_min = HORIZON_MINUTES[horizon]
            h_sub = sub[sub["horizon"] == horizon]
            for label, grp in h_sub.groupby(group_col):
                m = compute_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
                rows.append({
                    "subset": subset_name,
                    "n_rows": len(grp),
                    "horizon": horizon,
                    "horizon_min": h_min,
                    group_col: label,
                    **m,
                })
    return pd.DataFrame(rows)


def generate_ablation_predictions(
    ablation_results_dir: Path = STAGE2_5_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Reproduce exact Stage 2.5 refitted XGBoost predictions for Exp A, B, and C."""
    train_df = pd.read_parquet(processed_dir / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(processed_dir / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(processed_dir / "delhi_forecasting_test.parquet")
    train_val_df = pd.concat([train_df, val_df]).sort_index()

    ab_df = pd.read_csv(ablation_results_dir / "spatial_ablation_results.csv")
    feature_sets = get_ablation_feature_sets()

    records: List[pd.DataFrame] = []
    for exp_name, feat_cols in feature_sets.items():
        for horizon in HORIZONS:
            params_str = ab_df[
                (ab_df["experiment"] == exp_name) & (ab_df["horizon"] == horizon)
            ]["selected_params"].iloc[0]
            params = ast.literal_eval(params_str)

            est = build_estimator("XGBoost", params)
            est.fit(train_val_df[feat_cols], train_val_df[horizon])
            preds = est.predict(test_df[feat_cols])

            records.append(pd.DataFrame({
                "timestamp": test_df.index,
                "date": test_df.index.strftime("%Y-%m-%d"),
                "horizon": horizon,
                "horizon_min": HORIZON_MINUTES[horizon],
                "experiment": exp_name,
                "y_true": test_df[horizon].to_numpy(),
                "y_pred": preds,
            }))
    return pd.concat(records, ignore_index=True)


def main(
    out_dir: Path = OUT_DIR,
    stage2_dir: Path = STAGE2_DIR,
    stage2_5_dir: Path = STAGE2_5_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_parquet(processed_dir / "delhi_forecasting_test.parquet")
    subsets = build_test_subsets(test_df)

    # Save subset manifest
    manifest_rows = [
        {"timestamp": ts, "date": ts.strftime("%Y-%m-%d"), "group": "Clean" if ts in subsets["Clean_Days_3d"] else "Anomalous"}
        for ts in subsets["Full_Test_6d"]
    ]
    pd.DataFrame(manifest_rows).to_csv(out_dir / "test_subsets.csv", index=False)

    # Part B: Existing Stage 2 predictions
    stage2_preds = pd.read_parquet(stage2_dir / "predictions.parquet")
    s2_metrics = evaluate_predictions_by_subset(stage2_preds, subsets, group_col="model")
    s2_metrics.to_csv(out_dir / "stage2_subset_metrics.csv", index=False)

    s2_mean = (
        s2_metrics.groupby(["subset", "model"], as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
        .sort_values(["subset", "mae"])
    )
    s2_mean.to_csv(out_dir / "stage2_subset_summary.csv", index=False)

    # Part C: Stage 2.5 ablation predictions
    ab_preds = generate_ablation_predictions(ablation_results_dir=stage2_5_dir, processed_dir=processed_dir)
    ab_preds.to_parquet(out_dir / "ablation_predictions.parquet", index=False)
    ab_metrics = evaluate_predictions_by_subset(ab_preds, subsets, group_col="experiment")
    ab_metrics.to_csv(out_dir / "ablation_subset_metrics.csv", index=False)

    ab_mean = (
        ab_metrics.groupby(["subset", "experiment"], as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
        .sort_values(["subset", "mae"])
    )
    ab_mean.to_csv(out_dir / "ablation_subset_summary.csv", index=False)

    print("\n=== PART B: STAGE 2 MEAN METRICS BY TEST SUBSET ===")
    print(s2_mean.round(4).to_string(index=False))

    print("\n=== PART B: STAGE 2 PER-HORIZON MAE BY TEST SUBSET ===")
    print(s2_metrics.pivot_table(index=["subset", "horizon"], columns="model", values="mae").round(4).to_string())

    print("\n=== PART C: SPATIAL ABLATION MEAN METRICS BY TEST SUBSET ===")
    print(ab_mean.round(4).to_string(index=False))

    print("\n=== PART C: SPATIAL ABLATION PER-HORIZON MAE BY TEST SUBSET ===")
    print(ab_metrics.pivot_table(index=["subset", "horizon"], columns="experiment", values="mae").round(4).to_string())


if __name__ == "__main__":
    main()
