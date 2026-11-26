"""
Full 40-day raw-data quality audit for the IIT Delhi Traffic Density Dataset.

Inspects all 40 daily 1-second CSVs across QueueDensity1-6 and StopDensity1-6,
identifies longest consecutive identical-value runs and synchronized freezes,
cross-checks propagation into `delhi_15min_density.parquet` and the canonical
train/val/test splits, and generates plots for confirmed/suspected anomalies.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "external" / "DelhiTrafficDensityDataset"
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "delhi_15min_density.parquet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDIT_DIR = PROJECT_ROOT / "reports" / "raw_data_audit"

QUEUE_CHANNELS = [f"QueueDensity{i}" for i in range(1, 7)]
STOP_CHANNELS = [f"StopDensity{i}" for i in range(1, 7)]
ALL_CHANNELS = QUEUE_CHANNELS + STOP_CHANNELS


def longest_constant_run(series: pd.Series) -> Tuple[int, pd.Timestamp, pd.Timestamp, float]:
    """Return (length, start_ts, end_ts, value) of the longest consecutive identical-value run."""
    vals = series.to_numpy()
    if len(vals) == 0:
        raise ValueError("Empty series")
    # Identify run boundaries where value changes (handles NaNs safely if any)
    change = np.empty(len(vals), dtype=bool)
    change[0] = True
    change[1:] = vals[1:] != vals[:-1]
    run_starts = np.flatnonzero(change)
    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:] - 1
    run_ends[-1] = len(vals) - 1
    run_lengths = run_ends - run_starts + 1

    best_idx = int(np.argmax(run_lengths))
    s_i = int(run_starts[best_idx])
    e_i = int(run_ends[best_idx])
    return int(run_lengths[best_idx]), series.index[s_i], series.index[e_i], float(vals[s_i])


def get_split_lookup() -> Dict[str, str]:
    """Map each observed date (YYYY-MM-DD) to its canonical split partition."""
    lookup: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        df_p = pd.read_parquet(PROCESSED_DIR / f"delhi_forecasting_{split_name}.parquet")
        for d in df_p.index.strftime("%Y-%m-%d").unique():
            lookup[d] = split_name
    return lookup


def plot_day_anomaly(df_raw: pd.DataFrame, date_str: str, fname: str, out_dir: Path) -> None:
    """Plot QueueDensity1-6 and StopDensity1-6 for an anomalous day."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ch in QUEUE_CHANNELS:
        axes[0].plot(df_raw.index, df_raw[ch], linewidth=1.0, alpha=0.85, label=ch)
    axes[0].set_title(f"{date_str} ({fname}): Raw QueueDensity1–6")
    axes[0].set_ylabel("Queue Density")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].grid(alpha=0.25)

    for ch in STOP_CHANNELS:
        axes[1].plot(df_raw.index, df_raw[ch], linewidth=1.0, alpha=0.85, label=ch)
    axes[1].set_title(f"{date_str} ({fname}): Raw StopDensity1–6")
    axes[1].set_xlabel("Time (Asia/Kolkata)")
    axes[1].set_ylabel("Stop Density")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[1].legend(ncol=3, fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / f"anomaly_{date_str}.png", dpi=150)
    plt.close(fig)


def run_full_audit(audit_dir: Path = AUDIT_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Inspect all 40 raw daily CSVs, cross-check interim/processed, and save audit reports."""
    csv_files = sorted(RAW_DATA_DIR.rglob("*.csv"))
    split_lookup = get_split_lookup()
    interim_df = pd.read_parquet(INTERIM_PATH)
    canon_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_dataset.parquet")

    (audit_dir / "figures").mkdir(parents=True, exist_ok=True)

    channel_rows: List[Dict[str, Any]] = []
    daily_rows: List[Dict[str, Any]] = []

    for fpath in csv_files:
        df_raw = pd.read_csv(fpath)
        df_raw["datetime"] = (
            pd.to_datetime(df_raw["EpochTime"], unit="s", utc=True)
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )
        df_raw = df_raw.set_index("datetime").drop(columns=["EpochTime"]).sort_index()
        date_str = str(df_raw.index[0].date())
        split_name = split_lookup.get(date_str, "unassigned")
        n_rows = len(df_raw)

        day_ch_records = []
        for ch in ALL_CHANNELS:
            run_len, r_start, r_end, r_val = longest_constant_run(df_raw[ch])
            dur_min = (r_end - r_start).total_seconds() / 60.0
            day_ch_records.append({
                "date": date_str,
                "file": fpath.name,
                "split": split_name,
                "total_rows": n_rows,
                "channel": ch,
                "n_unique": int(df_raw[ch].nunique(dropna=False)),
                "max_run_len": run_len,
                "max_run_duration_min": round(dur_min, 2),
                "max_run_pct": round(run_len / n_rows * 100.0, 2),
                "max_run_start": str(r_start),
                "max_run_end": str(r_end),
                "max_run_value": r_val,
            })

        # Count how many channels share a prolonged run (>= 300s / 5 min) starting at the same timestamp
        long_runs = [r for r in day_ch_records if r["max_run_len"] >= 300]
        start_counts: Dict[str, int] = {}
        for r in long_runs:
            start_counts[r["max_run_start"]] = start_counts.get(r["max_run_start"], 0) + 1

        max_sync_count = max(start_counts.values()) if start_counts else 0
        sync_start = max(start_counts, key=start_counts.get) if start_counts else ""
        n_ch_ge15m = sum(1 for r in day_ch_records if r["max_run_duration_min"] >= 15.0)
        max_dur = max(r["max_run_duration_min"] for r in day_ch_records)
        max_len = max(r["max_run_len"] for r in day_ch_records)

        if max_sync_count >= 6 and max_dur >= 15.0:
            day_class = "Confirmed synchronized freeze"
        elif n_ch_ge15m >= 1:
            day_class = "Suspected channel-specific freeze"
        else:
            day_class = "Normal repeated values"

        for r in day_ch_records:
            r["sync_channels_same_start"] = start_counts.get(r["max_run_start"], 0) if r["max_run_len"] >= 300 else 0
            r["classification"] = day_class
            channel_rows.append(r)

        # Cross-check interim 15-min & canonical dataset
        int_day = interim_df[interim_df.index.strftime("%Y-%m-%d") == date_str]
        int_const_15m = int((int_day["Approach1_Queue"].diff() == 0).sum())
        canon_day = canon_df[canon_df.index.strftime("%Y-%m-%d") == date_str]

        daily_rows.append({
            "date": date_str,
            "file": fpath.name,
            "split": split_name,
            "raw_rows": n_rows,
            "max_run_len": max_len,
            "max_run_duration_min": round(max_dur, 2),
            "n_channels_ge_15m_run": n_ch_ge15m,
            "max_sync_channels": max_sync_count,
            "sync_start_time": sync_start if max_sync_count >= 2 else "",
            "interim_rows": len(int_day),
            "interim_zero_diff_15m": int_const_15m,
            "canonical_rows": len(canon_day),
            "classification": day_class,
        })

        if day_class != "Normal repeated values":
            plot_day_anomaly(df_raw, date_str, fpath.name, audit_dir / "figures")

    ch_df = pd.DataFrame(channel_rows).sort_values(["date", "channel"])
    daily_df = pd.DataFrame(daily_rows).sort_values("date")

    ch_df.to_csv(audit_dir / "raw_data_quality_audit.csv", index=False)
    daily_df.to_csv(audit_dir / "raw_data_quality_daily_summary.csv", index=False)

    print(f"\n=== FULL 40-DAY RAW DATA QUALITY AUDIT ({len(daily_df)} days) ===")
    print("Classification counts:")
    print(daily_df["classification"].value_counts().to_string())
    print("\n--- Days with Confirmed or Suspected Freezes ---")
    anomalies = daily_df[daily_df["classification"] != "Normal repeated values"]
    if len(anomalies) > 0:
        print(anomalies.to_string(index=False))
    else:
        print("None.")
    print("\n--- Top 10 Longest Runs Across All 40 Days ---")
    print(daily_df.sort_values("max_run_duration_min", ascending=False).head(10).to_string(index=False))

    return ch_df, daily_df


if __name__ == "__main__":
    run_full_audit(AUDIT_DIR)
