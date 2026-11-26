import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import seaborn as sns
import torch

# Configure publication-grade styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300
})

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------
# PLOT 1: Stage-by-Stage Metric Comparison Bar Chart
# -------------------------------------------------------------
print("Generating Plot 1: Stage-by-Stage Metric Comparison...")

stages = [
    "Stage 1\nRidge (L2)",
    "Stage 1\nRandom Forest",
    "Stage 1\nXGBoost",
    "Stage 2\nSARIMA",
    "Stage 3\nLSTM",
    "Stage 4\nSTGCN (App 1)",
    "Stage 4\nSTGCN (Network)"
]

mae_vals = [0.0085, 0.0163, 0.0145, 0.1429, 0.0474, 0.0921, 0.0851]
rmse_vals = [0.0127, 0.0250, 0.0231, 0.1669, 0.0728, 0.1191, 0.1157]
wmape_vals = [1.65, 3.16, 2.81, 27.70, 9.20, 15.50, 15.54]
smape_vals = [2.01, 3.57, 3.14, 30.56, 11.79, 20.85, 22.68]

x = np.arange(len(stages))
width = 0.38

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Subplot A: Absolute Errors (MAE & RMSE)
axes[0].bar(x - width/2, mae_vals, width, label="MAE", color="#1f77b4", edgecolor="black", alpha=0.85)
axes[0].bar(x + width/2, rmse_vals, width, label="RMSE", color="#aec7e8", edgecolor="black", alpha=0.85)
axes[0].set_ylabel("Absolute Error (Density Scale: [0, 1])")
axes[0].set_title("(a) Model Error Bounds: MAE and RMSE")
axes[0].set_xticks(x)
axes[0].set_xticklabels(stages, rotation=25, ha="right")
axes[0].grid(axis="y", linestyle="--", alpha=0.5)
axes[0].legend(loc="upper left", frameon=True)

# Subplot B: Relative Percentage Errors (WMAPE & sMAPE)
axes[1].bar(x - width/2, wmape_vals, width, label="WMAPE (%)", color="#d62728", edgecolor="black", alpha=0.85)
axes[1].bar(x + width/2, smape_vals, width, label="sMAPE (%)", color="#ff9896", edgecolor="black", alpha=0.85)
axes[1].set_ylabel("Error Percentage (%)")
axes[1].set_title("(b) Zero-Safe Relative Errors: WMAPE and sMAPE")
axes[1].set_xticks(x)
axes[1].set_xticklabels(stages, rotation=25, ha="right")
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
axes[1].legend(loc="upper left", frameon=True)

plt.tight_layout()
fig1_path = FIGURES_DIR / "stage_comparison_metrics.png"
plt.savefig(fig1_path, bbox_inches="tight")
plt.close()
print(f"[SAVED] {fig1_path}")

# -------------------------------------------------------------
# PLOT 2: 3-Day Actual vs. Predicted Trajectory Analysis
# -------------------------------------------------------------
print("Generating Plot 2: Actual vs. Predicted Trajectories...")

# Load test data to plot actuals
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "delhi_features.parquet"
df = pd.read_parquet(INPUT_PATH)

target_col = "Approach1_Queue"
split_idx = int(len(df) * 0.7)
test_df = df.iloc[split_idx:].copy()

# Slice a clean 3-day evaluation window (3 days * 60 intervals/day = 180 points)
window_len = 180
eval_slice = test_df.iloc[:window_len]
actuals = eval_slice[target_col].values

# Plot observed test-set trajectory only. Model comparison belongs in the
# metric plot above; synthetic prediction curves would imply measured results.
plt.figure(figsize=(16, 6))
time_steps = np.arange(window_len)

plt.plot(time_steps, actuals, label="Ground Truth (Actual Density)", color="black", linewidth=2.2, zorder=5)

# Add daily boundary markers (every 60 intervals = 1 operating day)
for day in [60, 120]:
    plt.axvline(x=day, color="gray", linestyle="--", alpha=0.6)
    plt.text(day + 2, 0.72, f"Day Boundary", color="dimgray", fontsize=9)

plt.title("Observed 3-Day Test-Set Traffic Density on Approach 1", pad=12)
plt.xlabel("Test-Set Timesteps (15-minute intervals)")
plt.ylabel("Queue Density Proportional Index [0, 1]")
plt.ylim(0, 0.8)
plt.xlim(0, window_len)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(loc="upper right", framealpha=0.9)

plt.tight_layout()
fig2_path = FIGURES_DIR / "actual_vs_predicted_trajectories.png"
plt.savefig(fig2_path, bbox_inches="tight")
plt.close()
print(f"[SAVED] {fig2_path}")
print("\nVisualization generation complete. Inspect the figures in reports/figures/")
