"""
Stage 2.7: Sensor Reliability-Aware Forecasting Experiment (Isolated).

1. Historical-only backward-looking freeze detection (5-min = 300s threshold)
   on raw 1-second camera channels across all 40 daily CSVs.
2. Paired-camera fallback (healthy partner when 1 camera freezes; NaN when both
   freeze — never zero-filled).
3. Validated comparison of saved Stage 2 XGBoost models on original vs.
   reliability-corrected inputs where feature completeness holds (Clean Days
   + 2020-12-08), while refusing to force NaN-contaminated inputs on paired-
   camera failures (2020-12-16, 2020-12-19).
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd

from src.benchmark_baselines import (
    HORIZON_MINUTES,
    HORIZONS,
    PROCESSED_DIR,
    RESULTS_DIR as STAGE2_DIR,
    compute_metrics,
    get_feature_and_target_cols,
)
from src.build_forecasting_dataset import APPROACH_COLS, build_forecasting_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "external" / "DelhiTrafficDensityDataset"
OUT_DIR = PROJECT_ROOT / "reports" / "stage2_7_reliability"

FREEZE_THRESHOLD_SEC = 300  # 5 minutes at 1-second sampling

CAMERA_PAIRS = {
    "Approach1_Queue": ("QueueDensity1", "QueueDensity2"),
    "Approach1_Stop": ("StopDensity1", "StopDensity2"),
    "Approach2_Queue": ("QueueDensity3", "QueueDensity4"),
    "Approach2_Stop": ("StopDensity3", "StopDensity4"),
    "Approach3_Queue": ("QueueDensity5", "QueueDensity6"),
    "Approach3_Stop": ("StopDensity5", "StopDensity6"),
}


def backward_run_lengths(values: np.ndarray) -> np.ndarray:
    """Compute strictly backward-looking consecutive identical-value run lengths.

    At index i, run_len[i] counts how many consecutive samples ending at i
    (i.e. <= i, zero future lookahead) equal values[i].
    """
    n = len(values)
    runs = np.ones(n, dtype=np.int32)
    for i in range(1, n):
        if values[i] == values[i - 1]:
            runs[i] = runs[i - 1] + 1
    return runs


def detect_freezes_backward(
    df_raw: pd.DataFrame,
    threshold_samples: int = FREEZE_THRESHOLD_SEC,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Detect frozen samples using only past/current observations (<= t)."""
    channels = [f"QueueDensity{i}" for i in range(1, 7)] + [f"StopDensity{i}" for i in range(1, 7)]
    flags = pd.DataFrame(index=df_raw.index)
    run_max = {}
    first_flag_ts = {}

    for ch in channels:
        runs = backward_run_lengths(df_raw[ch].to_numpy())
        is_frozen = runs >= threshold_samples
        flags[ch] = is_frozen
        run_max[ch] = int(runs.max())
        if is_frozen.any():
            first_flag_ts[ch] = str(df_raw.index[np.flatnonzero(is_frozen)[0]])
        else:
            first_flag_ts[ch] = ""

    meta = pd.DataFrame({
        "channel": channels,
        "max_backward_run_sec": [run_max[c] for c in channels],
        "frozen_samples": [int(flags[c].sum()) for c in channels],
        "first_flagged_at": [first_flag_ts[c] for c in channels],
    })
    return flags, meta


def apply_paired_fallback_15min(
    df_raw: pd.DataFrame,
    flags: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """Apply paired-camera fallback at 1-second resolution, then resample to 15min.

    - Neither frozen: mean(cam_a, cam_b)
    - One frozen: healthy partner's value
    - Both frozen: NaN (marked unavailable, never zero-filled)
    """
    df_corr = pd.DataFrame(index=df_raw.index)
    counts: Dict[str, Dict[str, int]] = {}

    for app_col, (cam_a, cam_b) in CAMERA_PAIRS.items():
        fa = flags[cam_a].to_numpy()
        fb = flags[cam_b].to_numpy()
        va = df_raw[cam_a].to_numpy(dtype=float)
        vb = df_raw[cam_b].to_numpy(dtype=float)

        both_ok = (~fa) & (~fb)
        only_a_frozen = fa & (~fb)
        only_b_frozen = (~fa) & fb
        both_frozen = fa & fb

        out = np.full(len(df_raw), np.nan, dtype=float)
        out[both_ok] = 0.5 * (va[both_ok] + vb[both_ok])
        out[only_a_frozen] = vb[only_a_frozen]
        out[only_b_frozen] = va[only_b_frozen]
        # both_frozen stays NaN

        df_corr[app_col] = out
        counts[app_col] = {
            "healthy_sec": int(both_ok.sum()),
            "fallback_cam_a_sec": int(only_b_frozen.sum()),
            "fallback_cam_b_sec": int(only_a_frozen.sum()),
            "both_frozen_sec": int(both_frozen.sum()),
        }

    # Resample to 15-min mean (intervals where any/all samples are NaN:
    # require >= 50% valid samples in the 15-min bin, otherwise mark NaN)
    def _mean_if_majority_valid(s: pd.Series) -> float:
        if s.notna().sum() < 450:  # < 50% of 900 seconds
            return np.nan
        return float(s.mean())

    df_15m = df_corr.resample("15min").agg(_mean_if_majority_valid)
    df_15m = df_15m.between_time("07:00", "21:45")
    return df_15m, counts


def main(out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(RAW_DATA_DIR.rglob("*.csv"))

    val_rows: List[Dict[str, Any]] = []
    fb_rows: List[Dict[str, Any]] = []
    corrected_daily_15m: List[pd.DataFrame] = []

    for fpath in csv_files:
        df_raw = pd.read_csv(fpath)
        df_raw["datetime"] = (
            pd.to_datetime(df_raw["EpochTime"], unit="s", utc=True)
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )
        df_raw = df_raw.set_index("datetime").drop(columns=["EpochTime"]).sort_index()
        date_str = str(df_raw.index[0].date())

        flags, meta = detect_freezes_backward(df_raw, FREEZE_THRESHOLD_SEC)
        meta.insert(0, "date", date_str)
        meta.insert(1, "file", fpath.name)
        val_rows.append(meta)

        df_15m_corr, counts = apply_paired_fallback_15min(df_raw, flags)
        corrected_daily_15m.append(df_15m_corr)

        for app_col, cdict in counts.items():
            unavail_15m = int(df_15m_corr[app_col].isna().sum())
            fb_rows.append({
                "date": date_str,
                "approach": app_col,
                **cdict,
                "unavailable_15m_bins": unavail_15m,
            })

    val_summary = pd.concat(val_rows, ignore_index=True)
    fb_summary = pd.DataFrame(fb_rows)
    val_summary.to_csv(out_dir / "freeze_detection_validation.csv", index=False)
    fb_summary.to_csv(out_dir / "fallback_and_unavailable_counts.csv", index=False)

    # Validation report across all 40 days
    flagged_days = val_summary[val_summary["frozen_samples"] > 0]
    print("=== 1. FREEZE DETECTOR VALIDATION (5-min = 300s backward threshold, all 40 days) ===")
    print(f"Total days scanned: {val_summary['date'].nunique()}")
    print(f"Days with >=1 flagged channel: {flagged_days['date'].nunique()} -> {sorted(flagged_days['date'].unique())}")
    print(f"False positives on 37 clean days: {len(val_summary[(~val_summary['date'].isin(['2020-12-08','2020-12-16','2020-12-19'])) & (val_summary['frozen_samples'] > 0)])}")
    print("\nFlagged channels detail:")
    print(flagged_days[["date", "channel", "max_backward_run_sec", "frozen_samples", "first_flagged_at"]].to_string(index=False))

    print("\n=== 2. FALLBACK & UNAVAILABLE APPROACH SUMMARY (Anomalous Days) ===")
    anom_fb = fb_summary[fb_summary["date"].isin(["2020-12-08", "2020-12-16", "2020-12-19"])]
    print(anom_fb.to_string(index=False))

    # Build reliability-corrected forecasting features (preserving NaNs for unavailable approaches)
    df_corr_all_15m = pd.concat(corrected_daily_15m).sort_index()
    # Reindex onto continuous 15-min grid and construct features via canonical builder's logic
    # Wait: build_forecasting_dataset drops NaNs; for inspection we also want to see which test rows are complete vs NaN.
    test_orig = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")
    feature_cols, _ = get_feature_and_target_cols(test_orig)

    # Build corrected features without dropping NaNs yet so we can inspect compatibility per test day
    full_grid = pd.date_range(df_corr_all_15m.index.min(), df_corr_all_15m.index.max(), freq="15min", name="datetime")
    df_grid = df_corr_all_15m.reindex(full_grid)
    corr_feat_data: Dict[str, Any] = {}
    for col in APPROACH_COLS:
        for k in range(5):
            corr_feat_data[f"{col}_lag{k}"] = df_grid[col] if k == 0 else df_grid[col].shift(k)
    shifted_y = df_grid["Approach1_Queue"].shift(1)
    for w in (4, 8):
        r = shifted_y.rolling(window=w, min_periods=w)
        corr_feat_data[f"Approach1_Queue_roll_mean_{w}"] = r.mean()
        corr_feat_data[f"Approach1_Queue_roll_std_{w}"] = r.std()
    mod = df_grid.index.hour * 60 + df_grid.index.minute
    dow = df_grid.index.day_of_week
    corr_feat_data["time_sin"] = np.sin(2 * np.pi * mod / 1440.0)
    corr_feat_data["time_cos"] = np.cos(2 * np.pi * mod / 1440.0)
    corr_feat_data["day_sin"] = np.sin(2 * np.pi * dow / 7.0)
    corr_feat_data["day_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df_corr_feats = pd.DataFrame(corr_feat_data, index=df_grid.index).loc[test_orig.index, feature_cols]

    # Check NaN status per test day
    print("\n=== 3. RELIABILITY-CORRECTED FEATURE COMPLETENESS BY TEST DAY ===")
    for d, grp in df_corr_feats.groupby(df_corr_feats.index.strftime("%Y-%m-%d")):
        n_complete = int(grp.notna().all(axis=1).sum())
        print(f"  {d}: {n_complete}/{len(grp)} complete feature rows")

    # Compare original vs corrected Approach3_Queue_lag0 on 2020-12-08
    dec8_mask = test_orig.index.strftime("%Y-%m-%d") == "2020-12-08"
    diff_dec8 = (df_corr_feats.loc[dec8_mask, "Approach3_Queue_lag0"] - test_orig.loc[dec8_mask, "Approach3_Queue_lag0"]).abs()
    print(f"\n2020-12-08 |Approach3_Queue_lag0 corrected - original| mean={diff_dec8.mean():.4f}, max={diff_dec8.max():.4f}")

    # Evaluate saved Stage 2 XGBoost on valid complete-feature test rows ONLY (Clean Days + 2020-12-08 = 192 rows)
    valid_mask = df_corr_feats.notna().all(axis=1)
    X_orig_valid = test_orig.loc[valid_mask, feature_cols]
    X_corr_valid = df_corr_feats.loc[valid_mask, feature_cols]

    eval_rows: List[Dict[str, Any]] = []
    for h in HORIZONS:
        h_min = HORIZON_MINUTES[h]
        model = joblib.load(STAGE2_DIR / "models" / f"xgboost_{h}.joblib")
        y_true_all = test_orig.loc[valid_mask, h]
        preds_orig = model.predict(X_orig_valid)
        preds_corr = model.predict(X_corr_valid)

        # Report for all valid rows (4 days = 192 rows) and specifically for 2020-12-08 (48 rows)
        dec8_sub_mask = X_orig_valid.index.strftime("%Y-%m-%d") == "2020-12-08"
        for subset_label, m_idx in [("Valid_4_Days (192)", np.ones(len(y_true_all), dtype=bool)), ("Dec_08_Only (48)", dec8_sub_mask)]:
            m_a = compute_metrics(y_true_all.to_numpy()[m_idx], preds_orig[m_idx])
            m_b = compute_metrics(y_true_all.to_numpy()[m_idx], preds_corr[m_idx])
            eval_rows.append({"subset": subset_label, "horizon": h, "horizon_min": h_min, "input_type": "A_Original", **m_a})
            eval_rows.append({"subset": subset_label, "horizon": h, "horizon_min": h_min, "input_type": "B_Reliability_Fallback", **m_b})

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(out_dir / "valid_saved_model_comparison.csv", index=False)

    print("\n=== 4. SAVED STAGE 2 XGBOOST: ORIGINAL (A) vs FALLBACK (B) ON VALID ROWS ===")
    print(eval_df.round(5).to_string(index=False))
    print("\nMean across horizons:")
    print(eval_df.groupby(["subset", "input_type"], as_index=False)[["mae", "rmse", "wmape", "smape"]].mean().round(5).to_string(index=False))


if __name__ == "__main__":
    main()
