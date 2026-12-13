"""
Stage 2.5: December 16 Raw-Data Quality Investigation, Spatial Feature Ablation,
and December 16 Test Sensitivity Analysis.

Does not modify any Stage 2 benchmark artifacts or fitted models.
"""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from src.benchmark_baselines import (
    HORIZON_MINUTES,
    HORIZONS,
    PROCESSED_DIR,
    build_estimator,
    compute_metrics,
    get_candidate_configs,
    select_best_hyperparameters,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "external" / "DelhiTrafficDensityDataset"
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "delhi_15min_density.parquet"
RESULTS_DIR = PROJECT_ROOT / "reports" / "stage2_5_ablation"

QUEUE_CHANNELS = [f"QueueDensity{i}" for i in range(1, 7)]
STOP_CHANNELS = [f"StopDensity{i}" for i in range(1, 7)]


def investigate_dec16_raw(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Inspect raw 1-second CSV for 2020-12-16 across all 12 camera channels."""
    matches = list(RAW_DATA_DIR.rglob("Dec16.csv"))
    if not matches:
        raise FileNotFoundError(f"Dec16.csv not found under {RAW_DATA_DIR}")
    raw_path = matches[0]

    df_raw = pd.read_csv(raw_path)
    df_raw["datetime"] = (
        pd.to_datetime(df_raw["EpochTime"], unit="s", utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    df_raw = df_raw.set_index("datetime").drop(columns=["EpochTime"]).sort_index()

    rows: List[Dict[str, Any]] = []
    for ch in QUEUE_CHANNELS + STOP_CHANNELS:
        s = df_raw[ch]
        n_unique = int(s.nunique(dropna=False))
        final_val = float(s.iloc[-1])
        # Find exact timestamp when the channel locks onto its final constant value
        diff_mask = s != final_val
        if diff_mask.any():
            last_diff_pos = int(np.where(diff_mask.to_numpy())[0][-1])
            const_start_ts = s.index[min(last_diff_pos + 1, len(s) - 1)]
        else:
            const_start_ts = s.index[0]

        n_const_tail = int((s.loc[const_start_ts:] == final_val).sum())
        rows.append({
            "channel": ch,
            "total_rows": len(s),
            "n_unique": n_unique,
            "constant_start_time": str(const_start_ts),
            "constant_value": final_val,
            "tail_constant_rows": n_const_tail,
            "tail_constant_pct": round(n_const_tail / len(s) * 100.0, 2),
        })

    summary_df = pd.DataFrame(rows)

    # Compare with interim 15-min parquet
    interim_df = pd.read_parquet(INTERIM_PATH)
    dec16_int = interim_df[interim_df.index.strftime("%Y-%m-%d") == "2020-12-16"]

    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(results_dir / "dec16_raw_channel_summary.csv", index=False)

    # Plot 1: All 6 QueueDensity channels
    fig, ax = plt.subplots(figsize=(13, 5))
    for ch in QUEUE_CHANNELS:
        ax.plot(df_raw.index, df_raw[ch], linewidth=1.1, alpha=0.85, label=ch)
    ax.set_title("2020-12-16 Raw 1-Second Camera Channels: QueueDensity1–6")
    ax.set_xlabel("Time (Asia/Kolkata)")
    ax.set_ylabel("Queue Density")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "figures" / "dec16_raw_queue_density.png", dpi=150)
    plt.close(fig)

    # Plot 2: All 6 StopDensity channels
    fig, ax = plt.subplots(figsize=(13, 5))
    for ch in STOP_CHANNELS:
        ax.plot(df_raw.index, df_raw[ch], linewidth=1.1, alpha=0.85, label=ch)
    ax.set_title("2020-12-16 Raw 1-Second Camera Channels: StopDensity1–6")
    ax.set_xlabel("Time (Asia/Kolkata)")
    ax.set_ylabel("Stop Density")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "figures" / "dec16_raw_stop_density.png", dpi=150)
    plt.close(fig)

    print("\n=== PART A: 2020-12-16 RAW CSV CHANNEL SUMMARY ===")
    print(f"Raw file: {raw_path.name} | Rows: {len(df_raw):,} | Range: {df_raw.index.min()} to {df_raw.index.max()}")
    print(f"Interim 15-min rows on 2020-12-16: {len(dec16_int)}")
    print(summary_df.to_string(index=False))

    return summary_df


def get_ablation_feature_sets() -> Dict[str, List[str]]:
    """Define Experiment A, B, and C feature lists."""
    a1_lags = [f"Approach1_Queue_lag{k}" for k in range(5)] + [f"Approach1_Stop_lag{k}" for k in range(5)]
    a1_roll = [
        "Approach1_Queue_roll_mean_4",
        "Approach1_Queue_roll_std_4",
        "Approach1_Queue_roll_mean_8",
        "Approach1_Queue_roll_std_8",
    ]
    cal = ["time_sin", "time_cos", "day_sin", "day_cos"]
    a2_lags = [f"Approach2_Queue_lag{k}" for k in range(5)] + [f"Approach2_Stop_lag{k}" for k in range(5)]
    a3_lags = [f"Approach3_Queue_lag{k}" for k in range(5)] + [f"Approach3_Stop_lag{k}" for k in range(5)]

    exp_a = a1_lags + a1_roll + cal
    exp_b = exp_a + a2_lags
    exp_c = exp_b + a3_lags
    return {"Exp_A_Approach1": exp_a, "Exp_B_App1_App2": exp_b, "Exp_C_All_Apps": exp_c}


def run_ablation_and_sensitivity(
    results_dir: Path = RESULTS_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    """Run Spatial Feature Ablation (A, B, C) and Dec 16 Test Sensitivity Analysis."""
    train_df = pd.read_parquet(processed_dir / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(processed_dir / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(processed_dir / "delhi_forecasting_test.parquet")

    train_val_df = pd.concat([train_df, val_df]).sort_index()
    xgb_configs = get_candidate_configs()["XGBoost"]
    feature_sets = get_ablation_feature_sets()

    mask_no_dec16 = test_df.index.strftime("%Y-%m-%d") != "2020-12-16"
    test_no_dec16 = test_df.loc[mask_no_dec16]

    ablation_rows: List[Dict[str, Any]] = []
    sens_rows: List[Dict[str, Any]] = []

    # Include Persistence on full vs no-Dec16 test for sensitivity reference
    for h in HORIZONS:
        h_min = HORIZON_MINUTES[h]
        p_full = compute_metrics(test_df[h].to_numpy(), test_df["Approach1_Queue_lag0"].to_numpy())
        p_excl = compute_metrics(test_no_dec16[h].to_numpy(), test_no_dec16["Approach1_Queue_lag0"].to_numpy())
        sens_rows.append({"experiment": "Persistence", "horizon": h, "horizon_min": h_min, "test_set": "All_6_Days (288)", **p_full})
        sens_rows.append({"experiment": "Persistence", "horizon": h, "horizon_min": h_min, "test_set": "Excl_Dec16 (240)", **p_excl})

    for exp_name, feat_cols in feature_sets.items():
        X_train = train_df[feat_cols]
        X_val = val_df[feat_cols]
        X_train_val = train_val_df[feat_cols]
        X_test = test_df[feat_cols]
        X_test_excl = test_no_dec16[feat_cols]

        for h in HORIZONS:
            h_min = HORIZON_MINUTES[h]
            best_params, val_recs = select_best_hyperparameters(
                "XGBoost", X_train, train_df[h], X_val, val_df[h], xgb_configs
            )
            best_val_mae = min(r["mae"] for r in val_recs)

            est = build_estimator("XGBoost", best_params)
            est.fit(X_train_val, train_val_df[h])

            preds_full = est.predict(X_test)
            preds_excl = est.predict(X_test_excl)

            m_full = compute_metrics(test_df[h].to_numpy(), preds_full)
            m_excl = compute_metrics(test_no_dec16[h].to_numpy(), preds_excl)

            ablation_rows.append({
                "experiment": exp_name,
                "n_features": len(feat_cols),
                "horizon": h,
                "horizon_min": h_min,
                "selected_params": str(best_params),
                "val_mae": best_val_mae,
                **m_full,
            })

            sens_rows.append({"experiment": exp_name, "horizon": h, "horizon_min": h_min, "test_set": "All_6_Days (288)", **m_full})
            sens_rows.append({"experiment": exp_name, "horizon": h, "horizon_min": h_min, "test_set": "Excl_Dec16 (240)", **m_excl})

    ablation_df = pd.DataFrame(ablation_rows)
    base_a = ablation_df[ablation_df["experiment"] == "Exp_A_Approach1"].set_index("horizon")["mae"]
    ablation_df["mae_impr_vs_A_pct"] = ablation_df.apply(
        lambda r: (base_a.loc[r["horizon"]] - r["mae"]) / base_a.loc[r["horizon"]] * 100.0,
        axis=1,
    )

    sens_df = pd.DataFrame(sens_rows)

    results_dir.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(results_dir / "spatial_ablation_results.csv", index=False)
    sens_df.to_csv(results_dir / "dec16_sensitivity_results.csv", index=False)

    print("\n=== PART B: SPATIAL FEATURE ABLATION (XGBoost, Test Set) ===")
    print(
        ablation_df[
            ["experiment", "n_features", "horizon", "val_mae", "mae", "rmse", "wmape", "mae_impr_vs_A_pct"]
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n=== PART B: MEAN ACROSS HORIZONS ===")
    mean_ab = ablation_df.groupby(["experiment", "n_features"], as_index=False)[["mae", "rmse", "wmape", "mae_impr_vs_A_pct"]].mean()
    print(mean_ab.round(6).to_string(index=False))

    print("\n=== PART C: SENSITIVITY ANALYSIS (ALL 6 TEST DAYS vs EXCLUDING DEC 16) ===")
    mean_sens = sens_df.groupby(["experiment", "test_set"], as_index=False)[["mae", "rmse", "wmape"]].mean()
    print(mean_sens.round(6).to_string(index=False))


def main() -> None:
    investigate_dec16_raw(RESULTS_DIR)
    run_ablation_and_sensitivity(RESULTS_DIR)


if __name__ == "__main__":
    main()
