"""
Reproducible figure generator for the latest A1, A2/A4, P1-P7, and A3 results.

Reads strictly from saved CSV and Parquet artifacts under `results/` (zero hard-coded
or simulated metrics) and writes high-DPI charts into `results/figures/latest/`.
Preserves historical `results/evaluation/` and `results/runs/` artifacts untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.0,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12.5,
    "figure.dpi": 220,
})

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
LATEST_FIG_DIR = RESULTS_DIR / "figures" / "latest"

CLEAN_DATES = {"2020-12-15", "2020-12-17", "2020-12-18"}
ANOM_DATES = {"2020-12-08", "2020-12-16", "2020-12-19"}

DISPLAY = {
    "SARIMA": "SARIMA (Locked CV Winner)",
    "XGBoost_Exp_B_App1_App2": "XGBoost (Exp B: App 1+2)",
    "XGBoost_Exp_A_App1": "XGBoost (Exp A: App 1)",
    "XGBoost_Exp_C_All_Apps": "XGBoost (Exp C: All 3 Apps)",
    "XGBoost": "XGBoost (All 3 Apps)",
    "XGBoost_6Cam": "XGBoost (6Cam Matched)",
    "RandomForest": "Random Forest",
    "LSTM_6Node_matched": "LSTM (6-Node Matched)",
    "GRU_6Node_matched": "GRU (6-Node Matched)",
    "GCN_GRU_6Node_matched": "GCN-GRU (6-Node Matched)",
    "LSTM_6Node_native": "LSTM (6-Node Native)",
    "GRU_6Node_native": "GRU (6-Node Native)",
    "GCN_GRU_6Node_native": "GCN-GRU (6-Node Native)",
    "Persistence": "Persistence (lag0)",
    "TimeOfDay_Profile": "Time-of-Day Profile",
    "Ridge": "Ridge Regression",
    "MovingAverage_4": "Moving Avg (1h)",
    "LSTM_3Node": "LSTM (3-Node Native)",
    "GRU_Only_3Node": "GRU-Only (3-Node Native)",
    "GCN_GRU_3Node": "GCN-GRU (3-Node Native)",
    "LSTM_6Node": "LSTM (6-Node Native)",
    "GRU_Only_6Node": "GRU-Only (6-Node Native)",
    "GCN_GRU_6Node": "GCN-GRU (6-Node Native)",
}


def _lbl(name: str) -> str:
    return DISPLAY.get(name, name)


def _compute_wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(100.0 * np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0


def plot_latest_model_comparison(cv_df: pd.DataFrame, pxy_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 5 replacement: (a) A1 5-fold blocked CV ranking & (b) Protocol X 34d Test performance."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))

    # Panel (a): CV selection summary (34 Train+Val days)
    cv_s = cv_df.sort_values("cv_mae_mean", ascending=False).copy()
    y_cv = np.arange(len(cv_s))
    c_cv = ["#d4a017" if m == "SARIMA" else "#5b9bd5" for m in cv_s["model"]]
    axes[0].barh(y_cv, cv_s["cv_mae_mean"], color=c_cv, edgecolor="black", linewidth=0.4, alpha=0.92)
    axes[0].errorbar(cv_s["cv_mae_mean"], y_cv, xerr=cv_s["cv_mae_std"], fmt="none", ecolor="black", capsize=3, elinewidth=1.0)
    axes[0].set_yticks(y_cv)
    axes[0].set_yticklabels([_lbl(m) for m in cv_s["model"]])
    axes[0].set_xlabel("Mean 5-Fold CV MAE ± Fold SD (34 Train+Val Days)")
    axes[0].set_title("(a) A1 Selection-Clean 5-Fold Blocked CV (Locks SARIMA #1)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].set_xlim(0, float((cv_s["cv_mae_mean"] + cv_s["cv_mae_std"]).max()) * 1.24)
    for idx_i, (_, row) in enumerate(cv_s.iterrows()):
        axes[0].text(float(row["cv_mae_mean"] + row["cv_mae_std"]) + 0.0012, idx_i, f"{row['cv_mae_mean']:.4f} ± {row['cv_mae_std']:.4f}", va="center", fontsize=8.0)

    # Panel (b): Protocol X Test (68 matched features / 5 seeds)
    px_s = pxy_df.sort_values("mae_mean_X", ascending=False).copy()
    y_px = np.arange(len(px_s))
    c_px = [
        "#d4a017" if m == "SARIMA"
        else ("#2ca02c" if "_matched" in m or m == "XGBoost_6Cam"
              else ("#7f7f7f" if m in ("Persistence", "TimeOfDay_Profile") else "#1f77b4"))
        for m in px_s["model"]
    ]
    axes[1].barh(y_px, px_s["mae_mean_X"], color=c_px, edgecolor="black", linewidth=0.4, alpha=0.90)
    for idx_i, (_, row) in enumerate(px_s.iterrows()):
        if float(row["mae_seed_std_X"]) > 0:
            axes[1].errorbar(row["mae_mean_X"], idx_i, xerr=row["mae_seed_std_X"], fmt="none", ecolor="black", capsize=3, elinewidth=1.0)
        sd_txt = f" ± {row['mae_seed_std_X']:.4f}" if float(row["mae_seed_std_X"]) > 0 else ""
        axes[1].text(float(row["mae_mean_X"] + row["mae_seed_std_X"]) + 0.0012, idx_i, f"{row['mae_mean_X']:.4f}{sd_txt}", va="center", fontsize=8.0)
    axes[1].set_yticks(y_px)
    axes[1].set_yticklabels([_lbl(m) for m in px_s["model"]])
    axes[1].set_xlabel("Descriptive Test MAE ± Seed SD (288 Origins, Protocol X)")
    axes[1].set_title("(b) Equal-Protocol Test Performance (Descriptive Only, Not Selection)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].set_xlim(0, float((px_s["mae_mean_X"] + px_s["mae_seed_std_X"]).max()) * 1.24)

    fig.suptitle("Selection-Clean Blocked CV Ranking vs. Protocol X Equal-Refit Test Comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latest_multi_horizon(eq_preds: pd.DataFrame, out_path: Path) -> None:
    """Figure 6 replacement: 15-60m degradation under Protocol X Test (5-seed ensemble)."""
    t6 = eq_preds[(eq_preds["protocol"] == "Protocol_X") & (eq_preds["split_scope"] == "Test")].copy()
    ens = t6.groupby(["model", "horizon_min", "timestamp"], as_index=False)[["y_true", "y_pred"]].mean()

    models = [
        ("SARIMA", "#d4a017", "P", "--"),
        ("XGBoost_6Cam", "#1f77b4", "o", "-"),
        ("XGBoost_Exp_B_App1_App2", "#2ca02c", "s", "-"),
        ("RandomForest", "#17becf", "d", "-."),
        ("LSTM_6Node_matched", "#9467bd", "^", "-"),
        ("GCN_GRU_6Node_matched", "#e377c2", "X", "-"),
        ("GRU_6Node_matched", "#d62728", "v", "-"),
        ("Persistence", "#7f7f7f", ".", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    for m_key, col, mk, ls in models:
        sub_m = ens[ens["model"] == m_key]
        if sub_m.empty:
            continue
        rows = []
        for h in [15, 30, 45, 60]:
            sh = sub_m[sub_m["horizon_min"] == h]
            mae_v = float(np.mean(np.abs(sh["y_true"] - sh["y_pred"])))
            wmape_v = _compute_wmape(sh["y_true"].to_numpy(), sh["y_pred"].to_numpy())
            rows.append((h, mae_v, wmape_v))
        df_h = pd.DataFrame(rows, columns=["h", "mae", "wmape"])
        axes[0].plot(df_h["h"], df_h["mae"], marker=mk, color=col, linestyle=ls, linewidth=2.0, label=_lbl(m_key))
        axes[1].plot(df_h["h"], df_h["wmape"], marker=mk, color=col, linestyle=ls, linewidth=2.0, label=_lbl(m_key))

    for ax, yl, tl in [(axes[0], "Test MAE (5-Seed Ensemble, [0, 1])", "(a) Test MAE Across Forecast Horizons"), (axes[1], "Test WMAPE (%)", "(b) Test WMAPE (%) Across Forecast Horizons")]:
        ax.set_xticks([15, 30, 45, 60])
        ax.set_xticklabels(["15 min", "30 min", "45 min", "60 min"])
        ax.set_xlabel("Forecast Horizon")
        ax.set_ylabel(yl)
        ax.set_title(tl)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)
    fig.suptitle("Multi-Horizon Forecast Degradation Under Protocol X (34d Equal Refit, 288 Test Origins)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latest_clean_vs_anomalous(eq_preds: pd.DataFrame, out_path: Path) -> None:
    """Figure 7 replacement: Post-hoc Clean_Days_3d vs Anomalous_Days_3d under Protocol X."""
    t6 = eq_preds[(eq_preds["protocol"] == "Protocol_X") & (eq_preds["split_scope"] == "Test")].copy()
    ens = t6.groupby(["model", "date", "horizon_min", "timestamp"], as_index=False)[["y_true", "y_pred"]].mean()
    ens["subset"] = np.where(ens["date"].isin(CLEAN_DATES), "Clean", "Anomalous")

    models = [
        "SARIMA",
        "XGBoost_6Cam",
        "XGBoost_Exp_B_App1_App2",
        "RandomForest",
        "LSTM_6Node_matched",
        "GCN_GRU_6Node_matched",
        "GRU_6Node_matched",
        "Persistence",
    ]
    c_vals, a_vals, lbls = [], [], []
    for m in models:
        sm = ens[ens["model"] == m]
        c_sub = sm[sm["subset"] == "Clean"]
        a_sub = sm[sm["subset"] == "Anomalous"]
        c_vals.append(float(np.mean(np.abs(c_sub["y_true"] - c_sub["y_pred"]))))
        a_vals.append(float(np.mean(np.abs(a_sub["y_true"] - a_sub["y_pred"]))))
        lbls.append(_lbl(m))

    x = np.arange(len(lbls))
    w = 0.36
    fig, ax = plt.subplots(figsize=(13, 5.4))
    b1 = ax.bar(x - w / 2, c_vals, w, label="Post-hoc Clean_Days_3d (Dec 15, 17, 18; n=3 low power)", color="#2ca02c", edgecolor="black", linewidth=0.4)
    b2 = ax.bar(x + w / 2, a_vals, w, label="Post-hoc Anomalous_Days_3d (Dec 8, 16, 19; includes Dec 16 freeze)", color="#d62728", edgecolor="black", linewidth=0.4)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0008, f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=24, ha="right")
    ax.set_ylabel("Mean 5-Seed Ensemble MAE Across Horizons")
    ax.set_title("Protocol X Test Performance on Post-Hoc Clean (144 Rows, n=3 Days) vs. Anomalous (144 Rows) Subsets")
    ax.set_ylim(0, max(max(c_vals), max(a_vals)) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latest_trajectories(eq_preds: pd.DataFrame, out_path: Path) -> None:
    """Figure 8 replacement: Actual vs Locked SARIMA, LSTM_6Node_matched, XGB_Exp_B, Persistence."""
    t6 = eq_preds[(eq_preds["protocol"] == "Protocol_X") & (eq_preds["split_scope"] == "Test")].copy()
    t6["timestamp"] = pd.to_datetime(t6["timestamp"])
    ens = t6.groupby(["date", "timestamp", "horizon_min", "model"], as_index=False)[["y_true", "y_pred"]].mean()

    models_plot = [
        ("SARIMA", "#d4a017", "-"),
        ("LSTM_6Node_matched", "#9467bd", "--"),
        ("XGBoost_Exp_B_App1_App2", "#1f77b4", "-."),
        ("Persistence", "#7f7f7f", ":"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.6), sharey=True)
    for r_i, (d_s, d_lbl) in enumerate([("2020-12-18", "Clean Test Day"), ("2020-12-16", "Frozen Sensor Day")]):
        for c_i, (h_min, h_lbl) in enumerate([(15, "15-Min Horizon (h1)"), (60, "60-Min Horizon (h4)")]):
            ax = axes[r_i, c_i]
            ref = ens[(ens["date"] == d_s) & (ens["horizon_min"] == h_min) & (ens["model"] == "Persistence")].sort_values("timestamp")
            x = np.arange(len(ref))
            t_lbl = ref["timestamp"].dt.strftime("%H:%M")
            ax.plot(x, ref["y_true"], color="black", linewidth=2.2, label="Actual", zorder=5)
            for m_k, col, ls in models_plot:
                sub = ens[(ens["date"] == d_s) & (ens["horizon_min"] == h_min) & (ens["model"] == m_k)].sort_values("timestamp")
                ax.plot(x, sub["y_pred"], color=col, linestyle=ls, linewidth=1.6, alpha=0.92, label=_lbl(m_k))
            ax.set_title(f"{d_s} ({d_lbl}) — {h_lbl}")
            ax.set_xticks(x[::8])
            ax.set_xticklabels(t_lbl.iloc[::8], rotation=35)
            ax.set_ylabel("Approach1_Queue Density")
            ax.grid(alpha=0.3, linestyle="--")
            if r_i == 0 and c_i == 0:
                ax.legend(loc="lower left", fontsize=8.0, frameon=True)
    fig.suptitle("Protocol X Saved Test-Set Trajectories: Locked SARIMA, Matched LSTM, Exp B XGBoost & Persistence", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latest_neural_comparison(pxy_df: pd.DataFrame, n24_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 9 replacement: Equal-Protocol Native vs Matched DL & Protocol X vs Y rank shifts."""
    models = [
        "XGBoost_6Cam",
        "XGBoost_Exp_B_App1_App2",
        "LSTM_6Node_matched",
        "GCN_GRU_6Node_matched",
        "GRU_6Node_matched",
        "GRU_6Node_native",
        "LSTM_6Node_native",
        "GCN_GRU_6Node_native",
    ]
    sub = pxy_df.set_index("model").loc[models].reset_index()
    x = np.arange(len(sub))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))

    # Panel (a): Protocol X vs Protocol Y 5-seed mean +/- SD
    axes[0].bar(x - w / 2, sub["mae_mean_X"], w, yerr=sub["mae_seed_std_X"], capsize=3, label="Protocol X (34d Equal Refit)", color="#1f77b4", edgecolor="black", linewidth=0.4)
    axes[0].bar(x + w / 2, sub["mae_mean_Y"], w, yerr=sub["mae_seed_std_Y"], capsize=3, label="Protocol Y (28d Train-Only)", color="#ff7f0e", edgecolor="black", linewidth=0.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([_lbl(m) for m in sub["model"]], rotation=28, ha="right")
    axes[0].set_ylabel("Test MAE (Mean ± Seed SD, 5 Seeds)")
    axes[0].set_title("(a) Equal-Protocol Native vs. Matched Neural & XGBoost Models (N=6)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", frameon=True)

    # Panel (b): Seed Ensemble MAE under X, Y, and Exploratory P6 N=24
    n24_only = n24_df[n24_df["n_trials"] == 24].set_index("model")
    p6_models = ["XGBoost_6Cam", "XGBoost_Exp_B_App1_App2", "LSTM_6Node_matched", "GRU_6Node_matched"]
    sub_b = pxy_df.set_index("model").loc[p6_models]
    xb = np.arange(len(p6_models))
    wb = 0.25
    axes[1].bar(xb - wb, sub_b["mae_seed_avg_X"], wb, label="Prot. X Ensemble (N=6)", color="#1f77b4", edgecolor="black", linewidth=0.4)
    axes[1].bar(xb, [float(n24_only.loc[m, "test_6d_mae_ens"]) for m in p6_models], wb, label="Prot. X Ensemble (N=24 P6)", color="#2ca02c", edgecolor="black", linewidth=0.4)
    axes[1].bar(xb + wb, sub_b["mae_seed_avg_Y"], wb, label="Prot. Y Ensemble (N=6)", color="#ff7f0e", edgecolor="black", linewidth=0.4)
    for i, m in enumerate(p6_models):
        v24 = float(n24_only.loc[m, "test_6d_mae_ens"])
        axes[1].text(i, v24 + 0.0008, f"{v24:.4f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([_lbl(m) for m in p6_models], rotation=18, ha="right")
    axes[1].set_ylabel("5-Seed Ensemble Test MAE")
    axes[1].set_title("(b) Ensemble Comparison & Exploratory N=24 Tuning Effect (P6)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", frameon=True)

    fig.suptitle("Matched vs. Native 6-Node Neural Architectures Under Equal Protocols (3-Node Excluded)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latest_spatial_ablation(cv_df: pd.DataFrame, desc_df: pd.DataFrame, strat_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 10 replacement: Exp A/B/C across CV & CV-tuned Test + Holm difference CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))

    exps = [("XGBoost_Exp_A_App1", "Exp A (App 1)"), ("XGBoost_Exp_B_App1_App2", "Exp B (App 1+2)"), ("XGBoost_Exp_C_All_Apps", "Exp C (All 3 Apps)")]
    cv_vals = [float(cv_df[cv_df["model"] == k]["cv_mae_mean"].iloc[0]) for k, _ in exps]
    cv_stds = [float(cv_df[cv_df["model"] == k]["cv_mae_std"].iloc[0]) for k, _ in exps]
    t_full = [float(desc_df[(desc_df["model"] == k) & (desc_df["subset"] == "Full_Test_6d") & (desc_df["horizon"] == "Mean_15_60m")]["mae"].iloc[0]) for k, _ in exps]
    t_clean = [float(desc_df[(desc_df["model"] == k) & (desc_df["subset"] == "Clean_Days_3d") & (desc_df["horizon"] == "Mean_15_60m")]["mae"].iloc[0]) for k, _ in exps]

    x = np.arange(len(exps))
    w = 0.26
    axes[0].bar(x - w, cv_vals, w, yerr=cv_stds, capsize=3, label="A1 Blocked CV Mean ± Fold SD (34d)", color="#5b9bd5", edgecolor="black", linewidth=0.4)
    axes[0].bar(x, t_full, w, label="CV-Tuned Full Test 6d (Descriptive)", color="#1f77b4", edgecolor="black", linewidth=0.4)
    axes[0].bar(x + w, t_clean, w, label="CV-Tuned Clean 3d (Post-hoc Descriptive)", color="#2ca02c", edgecolor="black", linewidth=0.4)
    for i in range(len(exps)):
        axes[0].text(i, t_full[i] + 0.0008, f"{t_full[i]:.4f}", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in exps])
    axes[0].set_ylabel("Mean MAE Across Horizons")
    axes[0].set_title("(a) Approach Feature Ablation: Blocked CV vs. CV-Tuned Test")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel (b): Stratified differences from pairwise_tests_extended.csv / stratified_verdicts.csv
    pw = pd.read_csv(RESULTS_DIR / "inference_v2" / "pairwise_tests_extended.csv")
    pairs_show = [
        ("OOF_plus_Test_26d", "XGBoost_Exp_B_App1_App2", "XGBoost_Exp_A_App1", "Exp B − Exp A (Pooled 26d)"),
        ("OOF_Folds4_5_8d", "XGBoost_Exp_B_App1_App2", "XGBoost_Exp_A_App1", "Exp B − Exp A (Folds 4–5)"),
        ("Test_6d", "XGBoost_Exp_B_App1_App2", "XGBoost_Exp_A_App1", "Exp B − Exp A (Test 6d)"),
        ("OOF_plus_Test_26d", "XGBoost_Exp_B_App1_App2", "XGBoost_6Cam", "Exp B − XGB_6Cam (Pooled 26d)"),
        ("Test_6d", "XGBoost_Exp_B_App1_App2", "XGBoost_6Cam", "Exp B − XGB_6Cam (Test 6d)"),
    ]
    y_pos = np.arange(len(pairs_show))[::-1]
    axes[1].axvspan(-0.0020, 0.0020, color="#d9ead3", alpha=0.65, label="Practical Equivalence (±0.0020)")
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    lbls_b = []
    for yi, (st, m1, m2, txt) in zip(y_pos, pairs_show):
        r = pw[(pw["stratum"] == st) & (pw["model_1"] == m1) & (pw["model_2"] == m2)].iloc[0]
        diff = float(r["mae_diff_m1_minus_m2"])
        lo = float(r["day_boot_ci_low"])
        hi = float(r["day_boot_ci_high"])
        col = "#ff7f0e" if "small" in str(r["verdict_ext_40"]) else "#7f7f7f"
        axes[1].errorbar(diff, yi, xerr=[[diff - lo], [hi - diff]], fmt="o", color=col, ecolor=col, capsize=4, markersize=6, elinewidth=1.8)
        axes[1].text(hi + 0.0003, yi, f"{r['verdict_ext_40']} (p={r['holm_p_boot_ext_40']:.2f})", va="center", fontsize=8.0)
        lbls_b.append(txt)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(lbls_b)
    axes[1].set_xlabel("MAE Differential (M1 − M2, Negative Favors Exp B) with 95% Day-Block CI")
    axes[1].set_title("(b) Hypothesis Tests on Approach 2 / Camera Features (Holm m=40)")
    axes[1].set_xlim(-0.0085, 0.0088)
    axes[1].set_ylim(-0.7, 4.7)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Approach 2 & Camera-Level Feature Ablation: Inconclusive Under Day-Block Inference", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_stratified_inference_forest(pw_df: pd.DataFrame, out_path: Path) -> None:
    """New Figure 14: Forest plot across Pooled 26d, Folds 4-5 (8d), and Test 6d."""
    key_pairs = [
        ("XGBoost_Exp_B_App1_App2", "GRU_6Node_matched", "XGB_B vs GRU_matched (v1)"),
        ("XGBoost_Exp_B_App1_App2", "GCN_GRU_6Node_matched", "XGB_B vs GCN_GRU_matched (v1)"),
        ("LSTM_6Node_matched", "XGBoost_Exp_B_App1_App2", "LSTM_matched vs XGB_B (post-hoc)"),
        ("LSTM_6Node_matched", "XGBoost_6Cam", "LSTM_matched vs XGB_6Cam (post-hoc)"),
        ("XGBoost_Exp_B_App1_App2", "SARIMA", "XGB_B vs SARIMA (v1)"),
        ("XGBoost_Exp_B_App1_App2", "RandomForest", "XGB_B vs RandomForest (v1)"),
        ("GRU_6Node_matched", "GCN_GRU_6Node_matched", "GRU_matched vs GCN_GRU_matched (v1)"),
        ("GRU_6Node_native", "GCN_GRU_6Node_native", "GRU_native vs GCN_GRU_native (v1)"),
    ]
    strata = [
        ("OOF_plus_Test_26d", "Pooled OOF+Test (26d, Primary)"),
        ("OOF_Folds4_5_8d", "OOF Folds 4–5 (8d, Late Folds)"),
        ("Test_6d", "Test Only (6d, Supportive)"),
    ]
    verdict_colors = {
        "significantly better": "#2ca02c",
        "significant but small": "#1f77b4",
        "practically equivalent": "#9467bd",
        "inconclusive": "#7f7f7f",
        "significantly worse": "#d62728",
    }

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2), sharey=True)
    y_pos = np.arange(len(key_pairs))[::-1]
    for ax, (st_key, st_title) in zip(axes, strata):
        ax.axvspan(-0.0020, 0.0020, color="#d9ead3", alpha=0.55)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        for yi, (m1, m2, _) in zip(y_pos, key_pairs):
            r = pw_df[(pw_df["stratum"] == st_key) & (pw_df["model_1"] == m1) & (pw_df["model_2"] == m2)].iloc[0]
            diff = float(r["mae_diff_m1_minus_m2"])
            lo = float(r["day_boot_ci_low"])
            hi = float(r["day_boot_ci_high"])
            vrd = str(r["verdict_ext_40"])
            col = verdict_colors.get(vrd, "#333333")
            ax.errorbar(diff, yi, xerr=[[diff - lo], [hi - diff]], fmt="o", color=col, ecolor=col, capsize=3.5, markersize=5.5, elinewidth=1.6)
        ax.set_title(st_title)
        ax.set_xlabel("MAE Diff (M1 − M2, <0 Favors M1)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, _, lbl in key_pairs])
    # Legend for verdicts
    handles = [plt.Line2D([0], [0], marker="o", color=c, label=k, linestyle="-", linewidth=1.6) for k, c in verdict_colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Stratified Day-Block Bootstrap 95% CIs Across Primary & Supportive Strata (Holm m=40, delta_min=0.0020)", fontsize=13)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_p6_p7_panels(n24_df: pd.DataFrame, lc_df: pd.DataFrame, out_path: Path) -> None:
    """New Figure 15: P6 N=6 vs N=24 tuning sensitivity & P7 sliding-window learning curve."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))

    # Panel (a): P6 N=6 vs N=24 mean+/-SD
    models_p6 = ["XGBoost_Exp_B_App1_App2", "XGBoost_6Cam", "LSTM_6Node_matched", "GRU_6Node_matched"]
    x = np.arange(len(models_p6))
    w = 0.34
    n6 = n24_df[n24_df["n_trials"] == 6].set_index("model")
    n24 = n24_df[n24_df["n_trials"] == 24].set_index("model")
    m6 = [float(n6.loc[m, "test_6d_mae_seed_mean"]) for m in models_p6]
    s6 = [float(n6.loc[m, "test_6d_mae_seed_std"]) for m in models_p6]
    m24 = [float(n24.loc[m, "test_6d_mae_seed_mean"]) for m in models_p6]
    s24 = [float(n24.loc[m, "test_6d_mae_seed_std"]) for m in models_p6]
    e24 = [float(n24.loc[m, "test_6d_mae_ens"]) for m in models_p6]
    axes[0].bar(x - w / 2, m6, w, yerr=s6, capsize=3, label="N = 6 Trials (Primary Mean ± SD)", color="#1f77b4", edgecolor="black", linewidth=0.4)
    axes[0].bar(x + w / 2, m24, w, yerr=s24, capsize=3, label="N = 24 Trials (Exploratory Mean ± SD)", color="#2ca02c", edgecolor="black", linewidth=0.4)
    axes[0].scatter(x + w / 2, e24, color="gold", edgecolor="black", zorder=5, s=48, label="N = 24 5-Seed Ensemble MAE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([_lbl(m) for m in models_p6], rotation=18, ha="right")
    axes[0].set_ylabel("Test MAE (288 Origins)")
    axes[0].set_title("(a) P6 Exploratory Symmetric Tuning Sensitivity (N=6 vs. N=24)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel (b): P7 Sliding-window learning curve ending 2020-11-28
    styles = [
        ("XGBoost_Exp_B_App1_App2", "#1f77b4", "o"),
        ("LSTM_6Node_matched", "#9467bd", "^"),
        ("GCN_GRU_6Node_matched", "#e377c2", "X"),
        ("GRU_6Node_matched", "#d62728", "v"),
    ]
    for m_k, col, mk in styles:
        sm = lc_df[lc_df["model"] == m_k].sort_values("train_days")
        axes[1].errorbar(sm["train_days"], sm["test_mae_mean"], yerr=sm["test_mae_std"], marker=mk, color=col, linewidth=2.0, capsize=3.5, label=_lbl(m_k))
    axes[1].set_xticks([14, 21, 28, 34])
    axes[1].set_xticklabels(["Last 14d", "Last 21d", "Last 28d", "All 34d"])
    axes[1].set_xlabel("Sliding Training Window Anchored Backward from 2020-11-28")
    axes[1].set_ylabel("Test MAE (Mean ± Seed SD)")
    axes[1].set_title("(b) P7 Sliding-Window Learning Curve (Retires 'Trees Gain More')")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle("Exploratory Tuning-Budget Sensitivity (P6) and Sliding-Window Data Scaling (P7)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_a3_ablation_oversmoothing(a3_sum: pd.DataFrame, n24_df: pd.DataFrame, out_path: Path) -> None:
    """New Figure 16: A3 single-factor variants MAE & over-smoothing diagnostics."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8))

    # Panel (a): 26d vs Test 6d Ensemble MAE sorted by comb26_mae_ens
    df_s = a3_sum.sort_values("comb26_mae_ens", ascending=False).copy()
    y = np.arange(len(df_s))
    h = 0.36
    gru_n24_ens = float(n24_df[(n24_df["model"] == "GRU_6Node_matched") & (n24_df["n_trials"] == 24)]["test_6d_mae_ens"].iloc[0])
    axes[0].barh(y + h / 2, df_s["comb26_mae_ens"], h, label="Pooled 26d Ensemble MAE", color="#1f77b4", edgecolor="black", linewidth=0.4)
    axes[0].barh(y - h / 2, df_s["test_mae_ens"], h, label="Test 6d Ensemble MAE (Conf.: 29 Epochs)", color="#ff7f0e", edgecolor="black", linewidth=0.4)
    axes[0].axvline(gru_n24_ens, color="#2ca02c", linestyle="--", linewidth=1.3, label=f"GRU_matched at N=24 (41 ep: {gru_n24_ens:.4f})")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df_s["model"], fontsize=8.5)
    axes[0].set_xlim(0, 0.064)
    axes[0].set_xlabel("5-Seed Ensemble MAE (Fixed 29 Epochs Across All A3 Variants)")
    axes[0].set_title("(a) Part A3 Single-Factor Variants: Zero Beat GRU_ref on 26d")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel (b): Over-smoothing diagnostic across Depth 1->2->3 vs UniformFC control
    diag_order = ["A3_GRU_Only_ref", "A3_Depth1_Corr_Base", "A3_Depth2_Corr", "A3_Depth3_Corr", "A3_Adj_UniformFC"]
    ds = a3_sum.set_index("model").loc[diag_order].reset_index()
    x = np.arange(len(ds))
    ax_cos = axes[1]
    ax_var = ax_cos.twinx()

    l1 = ax_cos.plot(x, ds["mean_node_cosine_sim"], marker="o", color="#d62728", linewidth=2.2, label="Mean Node Cosine Similarity (↑ Collapse)", zorder=4)
    l2 = ax_var.bar(x, ds["across_node_var"], width=0.38, color="#aec7e8", alpha=0.65, edgecolor="black", linewidth=0.4, label="Across-Node Hidden Variance", zorder=2)
    for xi, (_, row) in enumerate(ds.iterrows()):
        y_off = float(row["mean_node_cosine_sim"]) + 0.018
        ax_cos.text(
            xi, y_off, f"Test {row['test_mae_ens']:.4f}\n26d {row['comb26_mae_ens']:.4f}",
            ha="center", va="bottom", fontsize=7.5,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2), zorder=5,
        )

    ax_cos.set_xticks(x)
    ax_cos.set_xticklabels(["GRU_ref\n(Identity)", "Depth 1\n(Base Corr)", "Depth 2\n(No Res)", "Depth 3\n(No Res)", "UniformFC\n(Pos Ctrl)"], fontsize=8.5)
    ax_cos.set_ylabel("Mean Node Cosine Similarity", color="#d62728")
    ax_var.set_ylabel("Across-Node Hidden Variance", color="#1f77b4")
    ax_cos.set_ylim(0.55, 1.13)
    ax_cos.set_title("(b) Depth 1→3 Collapse Without Test MAE Degradation (Mechanism Untested)")
    ax_cos.grid(axis="x", linestyle="--", alpha=0.3)
    lines = l1 + [l2]
    ax_cos.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle("Part A3 Single-Factor GCN Ablation and Test-Origin Over-Smoothing Diagnostics", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_latest_figures(out_dir: Path = LATEST_FIG_DIR) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_df = pd.read_csv(RESULTS_DIR / "cv_selection_summary.csv")
    desc_df = pd.read_csv(RESULTS_DIR / "descriptive_all_models_test.csv")
    pxy_df = pd.read_csv(RESULTS_DIR / "inference_v2" / "protocol_xy_side_by_side.csv")
    strat_df = pd.read_csv(RESULTS_DIR / "inference_v2" / "stratified_verdicts.csv")
    pw_df = pd.read_csv(RESULTS_DIR / "inference_v2" / "pairwise_tests_extended.csv")
    n24_df = pd.read_csv(RESULTS_DIR / "inference_v2" / "tuning_sensitivity_n24.csv")
    lc_df = pd.read_csv(RESULTS_DIR / "a3" / "sliding_window_learning_curve.csv")
    a3_sum = pd.read_csv(RESULTS_DIR / "a3" / "a3_variant_summary.csv")
    eq_preds = pd.read_parquet(RESULTS_DIR / "equal_protocol" / "equal_protocol_predictions.parquet")

    jobs = [
        ("model_comparison_mae.png", lambda p: plot_latest_model_comparison(cv_df, pxy_df, p)),
        ("multi_horizon_degradation.png", lambda p: plot_latest_multi_horizon(eq_preds, p)),
        ("clean_vs_anomalous.png", lambda p: plot_latest_clean_vs_anomalous(eq_preds, p)),
        ("actual_vs_predicted_trajectories.png", lambda p: plot_latest_trajectories(eq_preds, p)),
        ("neural_architecture_comparison.png", lambda p: plot_latest_neural_comparison(pxy_df, n24_df, p)),
        ("spatial_ablation.png", lambda p: plot_latest_spatial_ablation(cv_df, desc_df, strat_df, p)),
        ("a2_a4_stratified_inference_forest.png", lambda p: plot_stratified_inference_forest(pw_df, p)),
        ("p6_p7_tuning_and_sliding_curve.png", lambda p: plot_p6_p7_panels(n24_df, lc_df, p)),
        ("a3_gcn_ablation_oversmoothing.png", lambda p: plot_a3_ablation_oversmoothing(a3_sum, n24_df, p)),
    ]
    paths: List[Path] = []
    for fname, fn in jobs:
        out_p = out_dir / fname
        fn(out_p)
        paths.append(out_p)
        print(f"[SAVED] {out_p}")
    return paths


if __name__ == "__main__":
    generate_latest_figures()
