"""
Canonical multi-horizon forecasting dataset builder for the IIT Delhi traffic dataset.

Constructs `data/processed/delhi_forecasting_dataset.parquet` from
`data/interim/delhi_15min_density.parquet` using strict calendar-time alignment
on a continuous 15-minute grid so that neither lags, rolling windows, nor future
targets ever cross overnight gaps (21:45 -> 07:00) or missing calendar days.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "interim" / "delhi_15min_density.parquet"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "delhi_forecasting_dataset.parquet"

APPROACH_COLS: List[str] = [
    "Approach1_Queue",
    "Approach1_Stop",
    "Approach2_Queue",
    "Approach2_Stop",
    "Approach3_Queue",
    "Approach3_Stop",
]
TARGET_SOURCE_COL = "Approach1_Queue"
LAGS: List[int] = [0, 1, 2, 3, 4]
ROLLING_WINDOWS: List[int] = [4, 8]
HORIZONS: List[int] = [1, 2, 3, 4]


def build_forecasting_dataset(
    df_interim: pd.DataFrame,
    freq: str = "15min",
    target_source_col: str = TARGET_SOURCE_COL,
    approach_cols: Optional[List[str]] = None,
    lags: Optional[List[int]] = None,
    rolling_windows: Optional[List[int]] = None,
    horizons: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Build a leakage-free, timestamp-aligned multi-horizon forecasting dataset.

    Reindexes the input DataFrame onto a continuous, gapless 15-minute calendar
    grid before computing any shifts or rolling windows. Overnight intervals and
    missing calendar days remain NaN on the grid (no forward-fill, backward-fill,
    or zero-fill), guaranteeing that all lags, rolling windows, and targets
    correspond to exact calendar-time offsets.

    Args:
        df_interim: DataFrame indexed by tz-naive DatetimeIndex containing the
            six aggregated approach columns.
        freq: Expected uniform sampling frequency (default: '15min').
        target_source_col: Column to forecast (default: 'Approach1_Queue').
        approach_cols: List of approach-level series to lag (default: all 6).
        lags: Non-negative lag offsets in 15-min steps (default: [0, 1, 2, 3, 4]).
        rolling_windows: Strictly-past rolling window sizes (default: [4, 8]).
        horizons: Future horizon offsets in 15-min steps (default: [1, 2, 3, 4]).

    Returns:
        Tuple of (clean_df, feature_cols, target_cols).
    """
    approach_cols = approach_cols if approach_cols is not None else list(APPROACH_COLS)
    lags = lags if lags is not None else list(LAGS)
    rolling_windows = rolling_windows if rolling_windows is not None else list(ROLLING_WINDOWS)
    horizons = horizons if horizons is not None else list(HORIZONS)

    if not isinstance(df_interim.index, pd.DatetimeIndex):
        raise TypeError("Input DataFrame must have a DatetimeIndex.")
    if df_interim.index.has_duplicates:
        raise ValueError("Input DataFrame index contains duplicate timestamps.")

    missing_cols = [c for c in approach_cols if c not in df_interim.columns]
    if missing_cols:
        raise KeyError(f"Missing required approach columns: {missing_cols}")
    if target_source_col not in df_interim.columns:
        raise KeyError(f"Missing target source column: '{target_source_col}'")

    df_sorted = df_interim[approach_cols].sort_index()

    # Reindex onto a continuous 15-minute calendar grid without imputing gaps.
    # Missing slots (overnight 22:00-06:45 or absent days) stay NaN.
    full_grid = pd.date_range(
        start=df_sorted.index.min(),
        end=df_sorted.index.max(),
        freq=freq,
        name=df_sorted.index.name or "datetime",
    )
    df_grid = df_sorted.reindex(full_grid)

    feature_data = {}
    feature_cols: List[str] = []

    # 1. Exact timestamp-aligned lags (lag0 = t, lagk = t - k*15min)
    for col in approach_cols:
        for k in lags:
            feat_name = f"{col}_lag{k}"
            feature_data[feat_name] = df_grid[col] if k == 0 else df_grid[col].shift(k)
            feature_cols.append(feat_name)

    # 2. Strictly-past rolling statistics for Approach1_Queue (excluding t)
    shifted_target = df_grid[target_source_col].shift(1)
    for window in rolling_windows:
        roller = shifted_target.rolling(window=window, min_periods=window)
        mean_col = f"{target_source_col}_roll_mean_{window}"
        std_col = f"{target_source_col}_roll_std_{window}"
        feature_data[mean_col] = roller.mean()
        feature_data[std_col] = roller.std()
        feature_cols.extend([mean_col, std_col])

    # 3. Deterministic cyclical calendar features at forecast origin t
    minute_of_day = df_grid.index.hour * 60 + df_grid.index.minute
    day_of_week = df_grid.index.day_of_week

    feature_data["time_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    feature_data["time_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
    feature_data["day_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
    feature_data["day_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)
    feature_cols.extend(["time_sin", "time_cos", "day_sin", "day_cos"])

    # 4. Exact timestamp-aligned future targets (t + h*15min)
    target_cols: List[str] = []
    for h in horizons:
        tgt_name = f"target_h{h}"
        feature_data[tgt_name] = df_grid[target_source_col].shift(-h)
        target_cols.append(tgt_name)

    df_assembled = pd.DataFrame(feature_data, index=df_grid.index)

    # Retain only rows with complete required inputs and all 4 future targets
    df_clean = df_assembled.dropna().copy()
    return df_clean, feature_cols, target_cols


def main(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load interim 15-min data, build canonical forecasting dataset, and save."""
    df_interim = pd.read_parquet(input_path)
    df_clean, feature_cols, target_cols = build_forecasting_dataset(df_interim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(output_path)

    print("--- Canonical Forecasting Dataset Summary ---")
    print(f"Input rows:  {len(df_interim):,}")
    print(f"Valid rows:  {len(df_clean):,}")
    print(f"Days kept:   {df_clean.index.normalize().nunique()}")
    print(f"Features:    {len(feature_cols)}")
    print(f"Targets:     {len(target_cols)}")
    print(f"Time range:  {df_clean.index.min()} to {df_clean.index.max()}")
    print(f"Saved to:    {output_path}")
    return df_clean


if __name__ == "__main__":
    main()
