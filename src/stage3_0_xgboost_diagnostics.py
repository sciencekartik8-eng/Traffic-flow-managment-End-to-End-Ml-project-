"""
Stage 3.0: Diagnostic and Error Analysis of Stage 2.5 Experiment B
(XGBoost using Approach 1 + Approach 2, 28 features).

Reuses saved Test predictions from `reports/stage2_6_evaluation/ablation_predictions.parquet`
and exact selected hyperparameters from `reports/stage2_5_ablation/spatial_ablation_results.csv`.
Reconstructs Exp B models in memory (since Stage 2.5 did not serialize Exp B .joblib
files) solely to extract native feature importances and out-of-sample Val permutation
importances, verifying bit-for-bit agreement with the saved Test predictions.
"""

import ast
from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS, PROCESSED_DIR, build_estimator, compute_metrics
from src.stage2_5_ablation import RESULTS_DIR as STAGE2_5_DIR, get_ablation_feature_sets
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES, OUT_DIR as STAGE2_6_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "reports" / "stage3_0_xgboost_diagnostics"


def classify_feature_group(feat: str) -> str:
    if feat.startswith("Approach1_Queue_roll_"):
        return "Rolling statistics"
    if feat.startswith("Approach1_Queue_lag"):
        return "Historical queue density"
    if feat.startswith("Approach1_Stop_lag"):
        return "Historical stop density"
    if feat.startswith("Approach2_"):
        return "Approach 2 spatial features"
    if feat in ("time_sin", "time_cos", "day_sin", "day_cos"):
        return "Calendar features"
    return "Other"


def assign_density_band(val: float) -> str:
    if val < 0.30:
        return "Low (0.00-0.30)"
    if val < 0.60:
        return "Medium (0.30-0.60)"
    return "High (0.60-1.00)"


def main(out_dir: Path = OUT_DIR) -> None:
    plots_dir = out_dir / "diagnostic_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_val.parquet")
    train_val_df = pd.concat([train_df, val_df]).sort_index()

    feat_cols = get_ablation_feature_sets()["Exp_B_App1_App2"]
    ab_params_df = pd.read_csv(STAGE2_5_DIR / "spatial_ablation_results.csv")
    ab_preds_all = pd.read_parquet(STAGE2_6_DIR / "ablation_predictions.parquet")
    exp_b_preds = ab_preds_all[ab_preds_all["experiment"] == "Exp_B_App1_App2"].copy()
    exp_b_preds["timestamp"] = pd.to_datetime(exp_b_preds["timestamp"])
    exp_b_preds["residual"] = exp_b_preds["y_true"] - exp_b_preds["y_pred"]

    # Also load Persistence for Dec 16 comparison
    s2_preds = pd.read_parquet(PROJECT_ROOT / "reports" / "stage2_baselines" / "predictions.parquet")
    persist_preds = s2_preds[s2_preds["model"] == "Persistence"].copy()
    persist_preds["timestamp"] = pd.to_datetime(persist_preds["timestamp"])

    # 1. Feature importance (Native Gain on Train+Val model + Out-of-sample Permutation on Val)
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")
    max_recon_diff = 0.0
    fi_rows: List[Dict[str, Any]] = []

    for h in HORIZONS:
        h_min = HORIZON_MINUTES[h]
        params_str = ab_params_df[(ab_params_df["experiment"] == "Exp_B_App1_App2") & (ab_params_df["horizon"] == h)]["selected_params"].iloc[0]
        params = ast.literal_eval(params_str)

        # Train-only model for strictly out-of-sample Val permutation importance
        m_train = build_estimator("XGBoost", params)
        m_train.fit(train_df[feat_cols], train_df[h])
        perm = permutation_importance(
            m_train, val_df[feat_cols], val_df[h],
            scoring="neg_mean_absolute_error", n_repeats=20, random_state=42, n_jobs=-1,
        )

        # Train+Val model for native importance & verification against saved Test predictions
        m_full = build_estimator("XGBoost", params)
        m_full.fit(train_val_df[feat_cols], train_val_df[h])
        recon_preds = m_full.predict(test_df[feat_cols])
        saved_h = exp_b_preds[exp_b_preds["horizon"] == h].sort_values("timestamp")
        max_recon_diff = max(max_recon_diff, float(np.max(np.abs(recon_preds - saved_h["y_pred"].to_numpy()))))

        native_imp = m_full.feature_importances_
        for idx, f in enumerate(feat_cols):
            fi_rows.append({
                "horizon": h,
                "horizon_min": h_min,
                "feature": f,
                "feature_group": classify_feature_group(f),
                "native_importance": float(native_imp[idx]),
                "val_perm_importance_mean": float(perm.importances_mean[idx]),
                "val_perm_importance_std": float(perm.importances_std[idx]),
            })

    fi_df = pd.DataFrame(fi_rows)
    fi_df.to_csv(out_dir / "feature_importance.csv", index=False)

    # 2. Per-horizon residual metrics
    res_rows: List[Dict[str, Any]] = []
    for h in HORIZONS:
        sub = exp_b_preds[exp_b_preds["horizon"] == h]
        r = sub["residual"].to_numpy()
        m = compute_metrics(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
        res_rows.append({
            "horizon": h,
            "horizon_min": HORIZON_MINUTES[h],
            "n_samples": len(sub),
            "mean_residual": float(np.mean(r)),
            "median_residual": float(np.median(r)),
            "std_residual": float(np.std(r, ddof=1)),
            "mae": m["mae"],
            "rmse": m["rmse"],
            "wmape": m["wmape"],
            "smape": m["smape"],
            "pct_overprediction": float(np.mean(r < 0) * 100.0),
            "pct_underprediction": float(np.mean(r > 0) * 100.0),
        })
    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(out_dir / "per_horizon_residual_metrics.csv", index=False)

    # 3. Per-day performance (Exp B + Persistence reference)
    day_rows: List[Dict[str, Any]] = []
    for date_str, grp in exp_b_preds.groupby("date"):
        day_type = "Clean" if date_str in CLEAN_DATES else "Anomalous"
        for h in HORIZONS:
            h_grp = grp[grp["horizon"] == h]
            m = compute_metrics(h_grp["y_true"].to_numpy(), h_grp["y_pred"].to_numpy())
            p_grp = persist_preds[(persist_preds["date"] == date_str) & (persist_preds["horizon"] == h)]
            pm = compute_metrics(p_grp["y_true"].to_numpy(), p_grp["y_pred"].to_numpy())
            day_rows.append({
                "date": date_str,
                "day_type": day_type,
                "horizon": h,
                "horizon_min": HORIZON_MINUTES[h],
                "n_samples": len(h_grp),
                "exp_b_mae": m["mae"],
                "exp_b_rmse": m["rmse"],
                "persistence_mae": pm["mae"],
                "persistence_rmse": pm["rmse"],
            })
    day_df = pd.DataFrame(day_rows)
    day_df.to_csv(out_dir / "per_day_metrics.csv", index=False)

    # 4. Error by density range
    exp_b_preds["density_band"] = exp_b_preds["y_true"].apply(assign_density_band)
    band_rows: List[Dict[str, Any]] = []
    for h in HORIZONS:
        h_sub = exp_b_preds[exp_b_preds["horizon"] == h]
        for band in ["Low (0.00-0.30)", "Medium (0.30-0.60)", "High (0.60-1.00)"]:
            b_sub = h_sub[h_sub["density_band"] == band]
            mae_val = float(np.mean(np.abs(b_sub["residual"]))) if len(b_sub) > 0 else np.nan
            rmse_val = float(np.sqrt(np.mean(b_sub["residual"] ** 2))) if len(b_sub) > 0 else np.nan
            band_rows.append({
                "horizon": h,
                "horizon_min": HORIZON_MINUTES[h],
                "density_band": band,
                "n_samples": len(b_sub),
                "mae": mae_val,
                "rmse": rmse_val,
                "mean_residual": float(np.mean(b_sub["residual"])) if len(b_sub) > 0 else np.nan,
            })
    band_df = pd.DataFrame(band_rows)
    band_df.to_csv(out_dir / "density_range_errors.csv", index=False)

    # 5. Diagnostic plots
    _make_diagnostic_plots(exp_b_preds, plots_dir)

    # 6. Checks table
    band_sum_ok = all(band_df.groupby("horizon")["n_samples"].sum() == 288)
    checks_df = pd.DataFrame([
        {"check": "Saved Exp B predictions match reconstructed model", "status": "PASS" if max_recon_diff < 1e-6 else "FAIL", "evidence": f"max |diff| = {max_recon_diff:.2e}"},
        {"check": "Feature count == 28 (Approach 1 + Approach 2)", "status": "PASS" if len(feat_cols) == 28 else "FAIL", "evidence": f"len(feat_cols) = {len(feat_cols)}"},
        {"check": "Test rows per horizon == 288", "status": "PASS" if all(res_df["n_samples"] == 288) else "FAIL", "evidence": f"counts = {res_df['n_samples'].tolist()}"},
        {"check": "Density bands partition all 288 test rows per horizon", "status": "PASS" if band_sum_ok else "FAIL", "evidence": f"all sum to 288: {band_sum_ok}"},
    ])
    checks_df.to_csv(out_dir / "stage3_0_checks.csv", index=False)

    # Print key summaries
    print("=== 1. TOP 15 FEATURES BY VALIDATION PERMUTATION IMPORTANCE (Mean across horizons) ===")
    top15 = fi_df.groupby(["feature", "feature_group"], as_index=False)[["val_perm_importance_mean", "native_importance"]].mean().sort_values("val_perm_importance_mean", ascending=False).head(15)
    print(top15.round(5).to_string(index=False))

    print("\n=== 2. FEATURE GROUP IMPORTANCE BY HORIZON (Sum of Val Permutation Importance) ===")
    grp_piv = fi_df.pivot_table(index="feature_group", columns="horizon", values="val_perm_importance_mean", aggfunc="sum")
    print(grp_piv.round(5).to_string())

    print("\n=== 3. PER-HORIZON RESIDUAL METRICS ===")
    print(res_df.round(5).to_string(index=False))

    print("\n=== 4. PER-DAY MEAN METRICS (Across 4 horizons) ===")
    day_mean = day_df.groupby(["date", "day_type"], as_index=False)[["exp_b_mae", "exp_b_rmse", "persistence_mae", "persistence_rmse"]].mean()
    print(day_mean.round(5).to_string(index=False))

    print("\n=== 5. ERROR BY DENSITY BAND ===")
    print(band_df.round(5).to_string(index=False))

    print("\n=== 6. CHECKS ===")
    print(checks_df.to_string(index=False))


def _make_diagnostic_plots(preds_df: pd.DataFrame, plots_dir: Path) -> None:
    # A. Actual vs Predicted scatter (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    for idx, h in enumerate(HORIZONS):
        ax = axes[idx // 2, idx % 2]
        sub = preds_df[preds_df["horizon"] == h]
        ax.scatter(sub["y_true"], sub["y_pred"], alpha=0.45, s=16, color="#1f77b4")
        ax.plot([0.1, 0.9], [0.1, 0.9], "k--", lw=1.2)
        ax.set_title(f"{h} (+{HORIZON_MINUTES[h]}m)")
        ax.set_xlabel("Actual Approach1_Queue")
        ax.set_ylabel("Predicted")
        ax.grid(alpha=0.25)
    fig.suptitle("Stage 3.0 (Exp B XGBoost): Actual vs. Predicted", fontsize=13)
    fig.tight_layout()
    fig.savefig(plots_dir / "actual_vs_predicted_by_horizon.png", dpi=150)
    plt.close(fig)

    # B. Residual distributions (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for idx, h in enumerate(HORIZONS):
        ax = axes[idx // 2, idx % 2]
        sub = preds_df[preds_df["horizon"] == h]
        ax.hist(sub["residual"], bins=25, color="#2ca02c", alpha=0.75, edgecolor="black")
        ax.axvline(0.0, color="black", ls="--", lw=1.2)
        ax.axvline(sub["residual"].mean(), color="red", ls="-", lw=1.2, label=f"mean={sub['residual'].mean():.4f}")
        ax.set_title(f"Residuals: {h} (+{HORIZON_MINUTES[h]}m)")
        ax.set_xlabel("Residual (Actual - Predicted)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Stage 3.0 (Exp B XGBoost): Residual Distributions", fontsize=13)
    fig.tight_layout()
    fig.savefig(plots_dir / "residual_distributions.png", dpi=150)
    plt.close(fig)

    # C. Residuals vs Predicted (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for idx, h in enumerate(HORIZONS):
        ax = axes[idx // 2, idx % 2]
        sub = preds_df[preds_df["horizon"] == h]
        ax.scatter(sub["y_pred"], sub["residual"], alpha=0.45, s=16, color="#d62728")
        ax.axhline(0.0, color="black", ls="--", lw=1.2)
        ax.set_title(f"Residuals vs Predicted: {h} (+{HORIZON_MINUTES[h]}m)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (Actual - Predicted)")
        ax.grid(alpha=0.25)
    fig.suptitle("Stage 3.0 (Exp B XGBoost): Residuals vs. Predicted", fontsize=13)
    fig.tight_layout()
    fig.savefig(plots_dir / "residuals_vs_predicted.png", dpi=150)
    plt.close(fig)

    # D. Representative test days (Clean: 2020-12-18 vs Anomalous: 2020-12-16) at h1 & h4
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    for r_idx, d_str in enumerate(["2020-12-18", "2020-12-16"]):
        for c_idx, h in enumerate(["target_h1", "target_h4"]):
            ax = axes[r_idx, c_idx]
            sub = preds_df[(preds_df["date"] == d_str) & (preds_df["horizon"] == h)].sort_values("timestamp")
            t_lbl = sub["timestamp"].dt.strftime("%H:%M")
            x = np.arange(len(sub))
            ax.plot(x, sub["y_true"], color="black", lw=1.8, label="Actual")
            ax.plot(x, sub["y_pred"], color="#1f77b4", lw=1.4, label="Exp B XGBoost")
            ax.set_title(f"{d_str} ({'Clean' if d_str=='2020-12-18' else 'Frozen'}) — {h}")
            ax.set_xticks(x[::8])
            ax.set_xticklabels(t_lbl.iloc[::8], rotation=45)
            ax.grid(alpha=0.25)
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Stage 3.0: Representative Clean vs. Anomalous Test Day Trajectories", fontsize=13)
    fig.tight_layout()
    fig.savefig(plots_dir / "representative_test_days.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
