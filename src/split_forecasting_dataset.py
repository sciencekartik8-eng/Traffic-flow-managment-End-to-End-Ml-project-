"""
Canonical chronological day-based train/validation/test split for
`data/processed/delhi_forecasting_dataset.parquet`.

Splits strictly by complete calendar dates (70% / 15% / 15%) so that all
intraday observations and 15-60 minute horizon targets for a given day remain
in the same partition with zero cross-partition overlap.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "delhi_forecasting_dataset.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass
class ForecastingSplits:
    """Container for chronological day-grouped train, validation, and test DataFrames."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_day_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> ForecastingSplits:
    """Split a DatetimeIndex-indexed forecasting dataset by complete calendar dates.

    Args:
        df: Forecasting DataFrame indexed by DatetimeIndex.
        train_ratio: Fraction of earliest observed dates for training (default 0.70).
        val_ratio: Fraction of subsequent observed dates for validation (default 0.15).
        test_ratio: Fraction of latest observed dates for testing (default 0.15).

    Returns:
        ForecastingSplits containing chronologically ordered train, val, and test DataFrames.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input DataFrame must be indexed by a DatetimeIndex.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio}"
        )

    df_sorted = df.sort_index()
    unique_dates = pd.Index(df_sorted.index.normalize().unique()).sort_values()
    n_days = len(unique_dates)
    if n_days < 3:
        raise ValueError(f"Need at least 3 distinct dates to split into train/val/test, got {n_days}.")

    n_train_days = int(round(n_days * train_ratio))
    n_val_days = int(round(n_days * val_ratio))
    n_test_days = n_days - n_train_days - n_val_days

    if min(n_train_days, n_val_days, n_test_days) <= 0:
        raise ValueError(
            f"Invalid day allocation ({n_train_days}, {n_val_days}, {n_test_days}) for {n_days} days."
        )

    train_dates = set(unique_dates[:n_train_days])
    val_dates = set(unique_dates[n_train_days : n_train_days + n_val_days])
    test_dates = set(unique_dates[n_train_days + n_val_days :])

    row_dates = df_sorted.index.normalize()
    train_df = df_sorted[row_dates.isin(train_dates)].copy()
    val_df = df_sorted[row_dates.isin(val_dates)].copy()
    test_df = df_sorted[row_dates.isin(test_dates)].copy()

    return ForecastingSplits(train=train_df, val=val_df, test=test_df)


def summarize_partition(name: str, df_part: pd.DataFrame) -> Dict[str, object]:
    """Compute date, row, forecast-origin, and 4-horizon target timestamp bounds."""
    dates = df_part.index.normalize().unique().sort_values()
    min_origin = df_part.index.min()
    max_origin = df_part.index.max()
    # Horizons h1..h4 correspond to +15m, +30m, +45m, +60m from each forecast origin
    earliest_target = min_origin + pd.Timedelta(minutes=15)
    latest_target = max_origin + pd.Timedelta(minutes=60)
    return {
        "partition": name,
        "first_date": str(dates[0].date()),
        "last_date": str(dates[-1].date()),
        "num_days": len(dates),
        "num_rows": len(df_part),
        "first_origin": str(min_origin),
        "last_origin": str(max_origin),
        "earliest_target": str(earliest_target),
        "latest_target": str(latest_target),
    }


def main(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load canonical forecasting dataset, split chronologically by day, and save."""
    df = pd.read_parquet(dataset_path)
    splits = chronological_day_split(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    output_dir.mkdir(parents=True, exist_ok=True)
    splits.train.to_parquet(output_dir / "delhi_forecasting_train.parquet")
    splits.val.to_parquet(output_dir / "delhi_forecasting_val.parquet")
    splits.test.to_parquet(output_dir / "delhi_forecasting_test.parquet")

    print("--- Canonical Chronological Split Summary ---")
    for name, part in [("train", splits.train), ("val", splits.val), ("test", splits.test)]:
        info = summarize_partition(name, part)
        print(
            f"{info['partition'].upper():5s} | dates={info['first_date']}..{info['last_date']} "
            f"({info['num_days']}d, {info['num_rows']} rows) | "
            f"origins={info['first_origin']}..{info['last_origin']} | "
            f"targets={info['earliest_target']}..{info['latest_target']}"
        )

    return splits.train, splits.val, splits.test


if __name__ == "__main__":
    main()
