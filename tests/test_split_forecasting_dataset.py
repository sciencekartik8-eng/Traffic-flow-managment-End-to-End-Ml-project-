"""
Tests for the canonical chronological day-based train/val/test split
(`src/split_forecasting_dataset.py`).
"""

import pandas as pd

from src.split_forecasting_dataset import (
    DEFAULT_DATASET_PATH,
    DEFAULT_OUTPUT_DIR,
    chronological_day_split,
)


def _target_timestamps(df_part: pd.DataFrame) -> pd.DatetimeIndex:
    """Return all unique target timestamps covered by horizons h1..h4 (+15m..+60m)."""
    ts_list = [df_part.index + pd.Timedelta(minutes=15 * h) for h in range(1, 5)]
    combined = ts_list[0].union(ts_list[1]).union(ts_list[2]).union(ts_list[3])
    return combined.sort_values()


def test_split_chronological_ordering_and_disjointness():
    """Verify strict chronological order, complete-day grouping, and disjointness."""
    df = pd.read_parquet(DEFAULT_DATASET_PATH)
    splits = chronological_day_split(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    # Row counts: 40 days -> 28 train (1,344), 6 val (288), 6 test (288)
    assert len(splits.train) == 1344
    assert len(splits.val) == 288
    assert len(splits.test) == 288
    assert len(splits.train) + len(splits.val) + len(splits.test) == len(df)

    # Monotonic chronological order within and across partitions
    assert splits.train.index.is_monotonic_increasing
    assert splits.val.index.is_monotonic_increasing
    assert splits.test.index.is_monotonic_increasing
    assert splits.train.index.max() < splits.val.index.min()
    assert splits.val.index.max() < splits.test.index.min()

    # Complete-day grouping & zero date overlap
    train_dates = set(splits.train.index.normalize().unique())
    val_dates = set(splits.val.index.normalize().unique())
    test_dates = set(splits.test.index.normalize().unique())

    assert len(train_dates) == 28
    assert len(val_dates) == 6
    assert len(test_dates) == 6
    assert train_dates.isdisjoint(val_dates)
    assert val_dates.isdisjoint(test_dates)
    assert train_dates.isdisjoint(test_dates)

    # Every day has all 48 intraday intervals (no partial-day splits)
    for part in (splits.train, splits.val, splits.test):
        counts_per_day = part.groupby(part.index.normalize()).size()
        assert (counts_per_day == 48).all()


def test_no_target_timestamp_overlap_across_partitions():
    """Verify 4-horizon target timestamps never overlap subsequent partitions."""
    df = pd.read_parquet(DEFAULT_DATASET_PATH)
    splits = chronological_day_split(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    train_tgts = _target_timestamps(splits.train)
    val_tgts = _target_timestamps(splits.val)
    test_tgts = _target_timestamps(splits.test)

    assert train_tgts.max() < val_tgts.min()
    assert val_tgts.max() < test_tgts.min()
    assert train_tgts.max() < splits.val.index.min()
    assert val_tgts.max() < splits.test.index.min()


def test_saved_split_artifacts_and_columns():
    """Verify saved split parquet files preserve all columns, targets, and timestamps."""
    df_full = pd.read_parquet(DEFAULT_DATASET_PATH)
    train_disk = pd.read_parquet(DEFAULT_OUTPUT_DIR / "delhi_forecasting_train.parquet")
    val_disk = pd.read_parquet(DEFAULT_OUTPUT_DIR / "delhi_forecasting_val.parquet")
    test_disk = pd.read_parquet(DEFAULT_OUTPUT_DIR / "delhi_forecasting_test.parquet")

    for part in (train_disk, val_disk, test_disk):
        assert list(part.columns) == list(df_full.columns)
        for h in range(1, 5):
            assert f"target_h{h}" in part.columns
        assert int(part.isna().sum().sum()) == 0

    reconstructed = pd.concat([train_disk, val_disk, test_disk]).sort_index()
    pd.testing.assert_frame_equal(reconstructed, df_full.sort_index())
