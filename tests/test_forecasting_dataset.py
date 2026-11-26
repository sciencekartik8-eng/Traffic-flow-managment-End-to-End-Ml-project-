"""
Tests for the canonical multi-horizon forecasting dataset builder
(`src/build_forecasting_dataset.py`) and `delhi_forecasting_dataset.parquet`.
"""

import numpy as np
import pandas as pd

from src.build_forecasting_dataset import (
    APPROACH_COLS,
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_PATH,
    build_forecasting_dataset,
)


def _make_synthetic_interim(dates: list[str]) -> pd.DataFrame:
    """Create synthetic 07:00-21:45 15-min data for nonconsecutive dates.

    Each row's `Approach1_Queue` encodes a unique monotonic timestamp value
    (hours + minutes/100 + day_offset*100) so any cross-boundary shift is
    immediately detectable.
    """
    frames = []
    for day_idx, date_str in enumerate(dates):
        ts = pd.date_range(f"{date_str} 07:00:00", f"{date_str} 21:45:00", freq="15min")
        step_vals = np.arange(len(ts), dtype=float) + day_idx * 100.0
        df_day = pd.DataFrame(
            {
                "QueueDensity1": step_vals,
                "StopDensity1": step_vals + 0.1,
                "Approach1_Queue": step_vals,
                "Approach1_Stop": step_vals + 1.0,
                "Approach2_Queue": step_vals + 2.0,
                "Approach2_Stop": step_vals + 3.0,
                "Approach3_Queue": step_vals + 4.0,
                "Approach3_Stop": step_vals + 5.0,
            },
            index=ts,
        )
        df_day.index.name = "datetime"
        frames.append(df_day)
    return pd.concat(frames)


def test_exact_timestamp_alignment_and_no_cross_boundary_leakage():
    """Verify lags and targets match exact calendar timestamps across overnight & missing-day gaps."""
    # Day 1 -> Day 2 (consecutive overnight gap), then Day 4 (2-day missing gap)
    df_interim = _make_synthetic_interim(["2020-09-12", "2020-09-13", "2020-09-15"])
    df_out, feature_cols, target_cols = build_forecasting_dataset(df_interim)

    # 3 days * 48 valid intervals/day (09:00 to 20:45) = 144 rows
    assert len(df_out) == 144

    # 1 & 2 & 3. Earliest valid time per day is 09:00 (8 prior steps 07:00..08:45),
    # latest is 20:45 (4 future steps 21:00..21:45). No overnight or missing-day crossing.
    assert (df_out.index.hour * 60 + df_out.index.minute >= 9 * 60).all()
    assert (df_out.index.hour * 60 + df_out.index.minute <= 20 * 60 + 45).all()

    for ts in df_out.index:
        # Check exact lag timestamps (0, 15, 30, 45, 60 min earlier)
        for col in APPROACH_COLS:
            for k in range(5):
                expected_ts = ts - pd.Timedelta(minutes=15 * k)
                assert expected_ts in df_interim.index
                assert np.isclose(df_out.loc[ts, f"{col}_lag{k}"], df_interim.loc[expected_ts, col])

        # 4. Check exact target timestamps (15, 30, 45, 60 min ahead)
        for h in range(1, 5):
            expected_tgt_ts = ts + pd.Timedelta(minutes=15 * h)
            assert expected_tgt_ts in df_interim.index
            assert np.isclose(df_out.loc[ts, f"target_h{h}"], df_interim.loc[expected_tgt_ts, "Approach1_Queue"])


def test_rolling_statistics_exclude_current_and_require_complete_windows():
    """Verify rolling mean/std strictly exclude t and require full 4/8-step windows."""
    df_interim = _make_synthetic_interim(["2020-09-12"])
    df_out, _, _ = build_forecasting_dataset(df_interim)

    # First valid timestamp must be 09:00:00 (07:00..08:45 = 8 prior observations)
    assert df_out.index.min() == pd.Timestamp("2020-09-12 09:00:00")
    # 08:45:00 must NOT be present because only 7 prior observations exist
    assert pd.Timestamp("2020-09-12 08:45:00") not in df_out.index

    for ts in df_out.index:
        # Strictly past 4 steps: t-60m, t-45m, t-30m, t-15m (excludes t)
        win4 = [df_interim.loc[ts - pd.Timedelta(minutes=15 * k), "Approach1_Queue"] for k in range(1, 5)]
        assert np.isclose(df_out.loc[ts, "Approach1_Queue_roll_mean_4"], np.mean(win4))
        assert np.isclose(df_out.loc[ts, "Approach1_Queue_roll_std_4"], np.std(win4, ddof=1))

        # Strictly past 8 steps: t-120m .. t-15m (excludes t)
        win8 = [df_interim.loc[ts - pd.Timedelta(minutes=15 * k), "Approach1_Queue"] for k in range(1, 9)]
        assert np.isclose(df_out.loc[ts, "Approach1_Queue_roll_mean_8"], np.mean(win8))
        assert np.isclose(df_out.loc[ts, "Approach1_Queue_roll_std_8"], np.std(win8, ddof=1))


def test_no_future_leakage_in_features():
    """Perturbing future values (> t) must not change any feature values at t."""
    df_interim = _make_synthetic_interim(["2020-09-12"])
    df_base, feature_cols, _ = build_forecasting_dataset(df_interim)

    df_perturbed = df_interim.copy()
    cutoff = pd.Timestamp("2020-09-12 12:00:00")
    df_perturbed.loc[df_perturbed.index > cutoff, APPROACH_COLS] += 9999.0
    df_pert_out, _, _ = build_forecasting_dataset(df_perturbed)

    # All features at or before `cutoff` must be bit-for-bit identical
    mask = df_base.index <= cutoff
    pd.testing.assert_frame_equal(df_base.loc[mask, feature_cols], df_pert_out.loc[mask, feature_cols])


def test_canonical_parquet_dataset_integrity():
    """Verify the generated canonical dataset on disk against all requirements."""
    df_interim = pd.read_parquet(DEFAULT_INPUT_PATH)
    df_canon = pd.read_parquet(DEFAULT_OUTPUT_PATH)

    # 8. No nulls anywhere
    assert int(df_canon.isna().sum().sum()) == 0

    # 9. No raw camera columns included
    raw_cam_cols = [f"QueueDensity{i}" for i in range(1, 7)] + [f"StopDensity{i}" for i in range(1, 7)]
    for col in raw_cam_cols:
        assert col not in df_canon.columns

    # 10. Consistent row count, column count, and timestamp boundaries:
    # 40 days * 48 valid intervals/day (09:00 to 20:45) = 1,920 rows; 38 features + 4 targets = 42 cols
    assert df_canon.shape == (1920, 42)
    assert df_canon.index.normalize().nunique() == 40
    assert df_canon.index.min() == pd.Timestamp("2020-09-12 09:00:00")
    assert df_canon.index.max() == pd.Timestamp("2020-12-19 20:45:00")

    # Spot-check exact alignment against interim parquet across all 1,920 rows
    for h in range(1, 5):
        expected_ts = df_canon.index + pd.Timedelta(minutes=15 * h)
        assert expected_ts.isin(df_interim.index).all()
        assert np.allclose(df_canon[f"target_h{h}"].values, df_interim.loc[expected_ts, "Approach1_Queue"].values)

    for col in APPROACH_COLS:
        for k in range(5):
            expected_ts = df_canon.index - pd.Timedelta(minutes=15 * k)
            assert expected_ts.isin(df_interim.index).all()
            assert np.allclose(df_canon[f"{col}_lag{k}"].values, df_interim.loc[expected_ts, col].values)
