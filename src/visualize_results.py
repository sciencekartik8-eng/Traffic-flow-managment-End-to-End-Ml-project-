"""
Reproducible comparison figure generator strictly from saved evaluation outputs.

Reads only from `reports/evaluation/` (and `reports/stage2_6_evaluation/` for the
3-way spatial ablation breakdown) — contains zero hard-coded or simulated metrics.
Regenerates both `reports/figures/` and the model-comparison charts in
`reports/academic_summary/figures/`.
"""

from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 200,
})

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "results" / "evaluation"
STAGE2_6_DIR = PROJECT_ROOT / "reports" / "stage2_6_evaluation"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

DISPLAY_NAMES = {
    "XGBoost_Exp_B_App1_App2": "XGBoost (Exp B: App 1+2)",
    "XGBoost_Exp_A_App1": "XGBoost (Exp A: App 1)",
    "XGBoost": "XGBoost (All 3 Apps)",
    "RandomForest": "Random Forest",
    "SARIMA": "SARIMA (Causal Rolling)",
    "Persistence": "Persistence (lag0)",
    "MovingAverage_4": "Moving Avg (1h)",
    "Ridge": "Ridge Regression",
    "LSTM_3Node": "LSTM (3-Node)",
    "LSTM_6Node": "LSTM (6-Node)",
    "GRU_Only_3Node": "GRU-Only (3-Node)",
    "GRU_Only_6Node": "GRU-Only (6-Node)",
    "GCN_GRU_3Node": "GCN-GRU (3-Node)",
    "GCN_GRU_6Node": "GCN-GRU (6-Node)",
}


def _label(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def plot_stage_comparison_metrics(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot MAE, RMSE, WMAPE, and sMAPE across all evaluated models on Full Test (288)."""
    full = summary_df[summary_df["subset"] == "Full_Test_6d"].sort_values("mae").copy()
    labels = [_label(m) for m in full["model"]]
    x = np.arange(len(labels))
    width = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].bar(
        x - width / 2, full["mae"], width, yerr=full["mae_std"], capsize=3,
        label="MAE", color="#1f77b4", edgecolor="black", alpha=0.88,
    )
    axes[0].bar(
        x + width / 2, full["rmse"], width, yerr=full["rmse_std"], capsize=3,
        label="RMSE", color="#aec7e8", edgecolor="black", alpha=0.88,
    )
    axes[0].set_ylabel("Absolute Error (Density Scale [0, 1])")
    axes[0].set_title("(a) Mean Test MAE & RMSE Across Horizons (288 Rows)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=32, ha="right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(loc="upper left", frameon=True)

    axes[1].bar(
        x - width / 2, full["wmape"], width, yerr=full["wmape_std"], capsize=3,
        label="WMAPE (%)", color="#d62728", edgecolor="black", alpha=0.88,
    )
    axes[1].bar(
        x + width / 2, full["smape"], width, yerr=full["smape_std"], capsize=3,
        label="sMAPE (%)", color="#ff9896", edgecolor="black", alpha=0.88,
    )
    axes[1].set_ylabel("Error Percentage (%)")
    axes[1].set_title("(b) Zero-Safe Relative Errors: WMAPE & sMAPE (288 Rows)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=32, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(loc="upper left", frameon=True)

    fig.suptitle("Chronological Holdout Model Comparison (All Models Evaluated on Identical 288 Test Timestamps)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_multi_horizon_degradation(by_horizon_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 15m..60m horizon degradation from saved per-horizon metrics."""
    full_h = by_horizon_df[by_horizon_df["subset"] == "Full_Test_6d"].copy()
    selected_models = [
        ("XGBoost_Exp_B_App1_App2", "#1f77b4", "o", "-"),
        ("RandomForest", "#2ca02c", "s", "-"),
        ("SARIMA", "#9467bd", "P", "--"),
        ("Persistence", "#7f7f7f", "^", ":"),
        ("Ridge", "#ff7f0e", "D", "-."),
        ("GRU_Only_6Node", "#17becf", "v", "-"),
        ("LSTM_6Node", "#8c564b", "<", "-"),
        ("GCN_GRU_6Node", "#d62728", "X", "-"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for model_name, color, marker, ls in selected_models:
        sub = full_h[full_h["model"] == model_name].sort_values("horizon_min")
        if sub.empty:
            continue
        axes[0].plot(
            sub["horizon_min"], sub["mae"], marker=marker, color=color,
            linestyle=ls, linewidth=2.0, label=_label(model_name),
        )
        axes[1].plot(
            sub["horizon_min"], sub["wmape"], marker=marker, color=color,
            linestyle=ls, linewidth=2.0, label=_label(model_name),
        )

    for ax, ylabel, title in [
        (axes[0], "Test MAE (Density Units [0, 1])", "Test MAE Across Forecasting Horizons"),
        (axes[1], "Test WMAPE (%)", "Test WMAPE (%) Across Forecasting Horizons"),
    ]:
        ax.set_xticks([15, 30, 45, 60])
        ax.set_xticklabels(["15 min", "30 min", "45 min", "60 min"])
        ax.set_xlabel("Forecast Horizon")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("Multi-Horizon Forecast Degradation on Canonical Holdout (288 Test Rows)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted_trajectories(preds_df: pd.DataFrame, out_path: Path) -> None:
    """Plot real saved actual vs predicted trajectories on Clean (Dec 18) & Anomalous (Dec 16) test days."""
    preds_df = preds_df.copy()
    preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"])

    # Average neural predictions across seeds purely for trajectory visualization
    avg_preds = (
        preds_df.groupby(["date", "timestamp", "horizon", "model"], as_index=False)[["y_true", "y_pred"]]
        .mean()
    )

    models_to_plot = [
        ("XGBoost_Exp_B_App1_App2", "#1f77b4", "-"),
        ("SARIMA", "#9467bd", "-."),
        ("GRU_Only_6Node", "#2ca02c", "--"),
        ("Persistence", "#7f7f7f", ":"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), sharey=True)
    for r_idx, (d_str, d_desc) in enumerate([("2020-12-18", "Clean Test Day"), ("2020-12-16", "Frozen Sensor Day")]):
        for c_idx, (h_col, h_lbl) in enumerate([("target_h1", "15-Min Horizon (h1)"), ("target_h4", "60-Min Horizon (h4)")]):
            ax = axes[r_idx, c_idx]
            ref = avg_preds[(avg_preds["date"] == d_str) & (avg_preds["horizon"] == h_col) & (avg_preds["model"] == "Persistence")].sort_values("timestamp")
            x = np.arange(len(ref))
            t_lbl = ref["timestamp"].dt.strftime("%H:%M")

            ax.plot(x, ref["y_true"], color="black", linewidth=2.2, label="Actual", zorder=5)
            for m_name, color, ls in models_to_plot:
                sub = avg_preds[(avg_preds["date"] == d_str) & (avg_preds["horizon"] == h_col) & (avg_preds["model"] == m_name)].sort_values("timestamp")
                if sub.empty:
                    continue
                ax.plot(x, sub["y_pred"], color=color, linestyle=ls, linewidth=1.5, alpha=0.9, label=_label(m_name))

            ax.set_title(f"{d_str} ({d_desc}) — {h_lbl}")
            ax.set_xticks(x[::8])
            ax.set_xticklabels(t_lbl.iloc[::8], rotation=40)
            ax.set_ylabel("Approach1_Queue Density")
            ax.grid(alpha=0.3, linestyle="--")
            if r_idx == 0 and c_idx == 0:
                ax.legend(loc="lower left", fontsize=8, frameon=True)

    fig.suptitle("Saved Test-Set Actual vs. Predicted Trajectories (No Synthetic or Hard-Coded Curves)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_academic_model_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal bar chart of Full Test MAE across all evaluated models."""
    full = summary_df[summary_df["subset"] == "Full_Test_6d"].sort_values("mae", ascending=False).copy()
    labels = [_label(m) for m in full["model"]]
    colors = ["#1f77b4" if m == "XGBoost_Exp_B_App1_App2" else "#5b9bd5" for m in full["model"]]

    fig, ax = plt.subplots(figsize=(11, 6))
    y_pos = np.arange(len(labels))
    xerr_vals = [float(s) if s > 0 else np.nan for s in full["mae_std"]]
    bars = ax.barh(y_pos, full["mae"], color=colors, edgecolor="none")
    for yp, m_val, s_val in zip(y_pos, full["mae"], full["mae_std"]):
        if s_val > 0:
            ax.errorbar(m_val, yp, xerr=s_val, fmt="none", ecolor="black", capsize=3, elinewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean Test MAE Across 4 Horizons (Lower is Better)")
    ax.set_title("Overall Model Comparison on Full Chronological Test Set (288 Rows)")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, float((full["mae"] + full["mae_std"]).max()) * 1.24)

    for bar, (_, row) in zip(bars, full.iterrows()):
        val_txt = f"{row['mae']:.4f}" if row["mae_std"] == 0 else f"{row['mae']:.4f} ± {row['mae_std']:.4f}"
        x_pos = float(row["mae"] + row["mae_std"]) + 0.0012
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, val_txt, va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_academic_clean_day_traj(preds_df: pd.DataFrame, out_path: Path) -> None:
    """Regenerate 05_actual_vs_predicted.png from saved predictions on 2020-12-18."""
    preds_df = preds_df.copy()
    preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"])
    sub_expb = preds_df[(preds_df["date"] == "2020-12-18") & (preds_df["model"] == "XGBoost_Exp_B_App1_App2")]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (h_col, title) in zip(
        axes,
        [("target_h1", "Clean Test Day (2020-12-18): 15-Minute Horizon (target_h1)"),
         ("target_h4", "Clean Test Day (2020-12-18): 60-Minute Horizon (target_h4)")],
    ):
        h_df = sub_expb[sub_expb["horizon"] == h_col].sort_values("timestamp")
        x = np.arange(len(h_df))
        ax.plot(x, h_df["y_true"], color="black", linewidth=2.0, label="Actual")
        ax.plot(x, h_df["y_pred"], color="#1f77b4", linestyle="--", linewidth=1.7, label="Exp B XGBoost")
        ax.set_title(title)
        ax.set_xlabel("Time (IST)")
        ax.set_ylabel("Approach1_Queue Density")
        ax.set_xticks(x[::8])
        ax.set_xticklabels(h_df["timestamp"].dt.strftime("%H:%M").iloc[::8], rotation=40)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_academic_spatial_ablation(out_path: Path, ablation_summary_path: Path = STAGE2_6_DIR / "ablation_subset_summary.csv") -> None:
    """Regenerate spatial ablation figure from saved ablation_subset_summary.csv."""
    ab_sum = pd.read_csv(ablation_summary_path)
    subsets = ["Clean_Days_3d", "Full_Test_6d", "Anomalous_Days_3d"]
    exps = [("Exp_A_Approach1", "Exp A (App 1)", "#7f7f7f"),
            ("Exp_B_App1_App2", "Exp B (App 1+2)", "#1f77b4"),
            ("Exp_C_All_Apps", "Exp C (All 3 Apps)", "#d62728")]

    x = np.arange(len(subsets))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (exp_key, lbl, color) in enumerate(exps):
        vals = [float(ab_sum[(ab_sum["subset"] == s) & (ab_sum["experiment"] == exp_key)]["mae"].iloc[0]) for s in subsets]
        ax.bar(x + (i - 1) * width, vals, width, label=lbl, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(subsets)
    ax.set_xlabel("Test Evaluation Subset")
    ax.set_ylabel("Mean MAE Across Horizons")
    ax.set_title("Spatial Feature Ablation (XGBoost): Approach 1 vs App 1+2 vs All 3 Approaches")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_academic_clean_vs_anomalous(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Regenerate 09_clean_vs_anomalous.png from saved evaluation summary."""
    models = ["XGBoost_Exp_B_App1_App2", "RandomForest", "SARIMA", "Persistence", "Ridge", "GRU_Only_6Node", "LSTM_6Node", "GCN_GRU_6Node"]
    clean_vals, anom_vals, labels = [], [], []
    for m in models:
        c_sub = summary_df[(summary_df["subset"] == "Clean_Days_3d") & (summary_df["model"] == m)]
        a_sub = summary_df[(summary_df["subset"] == "Anomalous_Days_3d") & (summary_df["model"] == m)]
        if c_sub.empty or a_sub.empty:
            continue
        clean_vals.append(float(c_sub["mae"].iloc[0]))
        anom_vals.append(float(a_sub["mae"].iloc[0]))
        labels.append(_label(m))

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.bar(x - width / 2, clean_vals, width, label="Clean Days (Dec 15, 17, 18)", color="#2ca02c")
    ax.bar(x + width / 2, anom_vals, width, label="Anomalous Days (Dec 8, 16, 19)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Mean MAE Across Horizons")
    ax.set_xlabel("Model")
    ax.set_title("Model Performance on Clean (144 Rows) vs. Anomalous (144 Rows) Test Days")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_academic_neural_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Regenerate 12_gru_vs_gcn_gru.png covering XGBoost Exp B + all 3-seed neural architectures."""
    models = [
        ("XGBoost_Exp_B_App1_App2", "XGBoost\n(Exp B)", "#1f77b4"),
        ("GRU_Only_6Node", "GRU-Only\n(6-Node)", "#2ca02c"),
        ("GRU_Only_3Node", "GRU-Only\n(3-Node)", "#66c2a5"),
        ("LSTM_6Node", "LSTM\n(6-Node)", "#8c564b"),
        ("LSTM_3Node", "LSTM\n(3-Node)", "#c49c94"),
        ("GCN_GRU_6Node", "GCN-GRU\n(6-Node)", "#d62728"),
        ("GCN_GRU_3Node", "GCN-GRU\n(3-Node)", "#ff9896"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, (sub_key, sub_title) in zip(axes, [("Clean_Days_3d", "Clean Test Days (144 Rows)"), ("Full_Test_6d", "Full Test Set (288 Rows)")]):
        means, stds, lbls, cols = [], [], [], []
        for m_key, lbl, col in models:
            row = summary_df[(summary_df["subset"] == sub_key) & (summary_df["model"] == m_key)]
            if row.empty:
                continue
            means.append(float(row["mae"].iloc[0]))
            stds.append(float(row["mae_std"].iloc[0]))
            lbls.append(lbl)
            cols.append(col)
        x = np.arange(len(lbls))
        ax.bar(x, means, color=cols)
        for xi, mv, sv in zip(x, means, stds):
            if sv > 0:
                ax.errorbar(xi, mv, yerr=sv, fmt="none", ecolor="black", capsize=4, elinewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_title(sub_title)
        ax.set_ylabel("Mean MAE Across Horizons")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Controlled 3-Seed Neural Architecture Comparison (LSTM vs. GRU-Only vs. GCN-GRU vs. XGBoost)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_figures_from_evaluation(
    eval_dir: Path = EVAL_DIR,
    figures_dir: Path = FIGURES_DIR,
    ablation_summary_path: Path = STAGE2_6_DIR / "ablation_subset_summary.csv",
) -> List[Path]:
    """Load saved evaluation artifacts and regenerate all comparison figures into figures_dir."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(eval_dir / "metrics_summary.csv")
    by_horizon_df = pd.read_csv(eval_dir / "metrics_by_horizon.csv")
    preds_df = pd.read_parquet(eval_dir / "predictions.parquet")

    generated: List[Path] = []

    p1 = figures_dir / "stage_comparison_metrics.png"
    plot_stage_comparison_metrics(summary_df, p1)
    generated.append(p1)

    p2 = figures_dir / "multi_horizon_degradation.png"
    plot_multi_horizon_degradation(by_horizon_df, p2)
    generated.append(p2)

    p3 = figures_dir / "actual_vs_predicted_trajectories.png"
    plot_actual_vs_predicted_trajectories(preds_df, p3)
    generated.append(p3)

    p4 = figures_dir / "clean_day_actual_vs_predicted.png"
    plot_academic_clean_day_traj(preds_df, p4)
    generated.append(p4)

    p5 = figures_dir / "model_comparison_mae.png"
    plot_academic_model_comparison(summary_df, p5)
    generated.append(p5)

    if ablation_summary_path.exists():
        p6 = figures_dir / "spatial_ablation.png"
        plot_academic_spatial_ablation(p6, ablation_summary_path=ablation_summary_path)
        generated.append(p6)

    p7 = figures_dir / "clean_vs_anomalous.png"
    plot_academic_clean_vs_anomalous(summary_df, p7)
    generated.append(p7)

    p8 = figures_dir / "neural_architecture_comparison.png"
    plot_academic_neural_comparison(summary_df, p8)
    generated.append(p8)

    for p in generated:
        print(f"[SAVED] {p}")
    return generated


def regenerate_all_figures(
    eval_dir: Path = EVAL_DIR,
    figures_dir: Path = FIGURES_DIR,
    ablation_summary_path: Path = STAGE2_6_DIR / "ablation_subset_summary.csv",
) -> List[Path]:
    """Alias for generate_figures_from_evaluation."""
    return generate_figures_from_evaluation(
        eval_dir=eval_dir,
        figures_dir=figures_dir,
        ablation_summary_path=ablation_summary_path,
    )


if __name__ == "__main__":
    generate_figures_from_evaluation()
