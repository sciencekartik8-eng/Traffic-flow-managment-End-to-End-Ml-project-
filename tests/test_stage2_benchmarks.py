"""
Tests for Stage 2 multi-horizon baseline benchmarking (`src/benchmark_baselines.py`).
"""

import joblib
import numpy as np
import pandas as pd

from src.benchmark_baselines import (
    HORIZONS,
    PROCESSED_DIR,
    RESULTS_DIR,
    compute_metrics,
    get_feature_and_target_cols,
    make_ridge_pipeline,
    run_benchmark,
    select_best_hyperparameters,
)


def test_feature_target_separation_and_mapping():
    """Verify 38 feature columns, no target leakage in X, and correct horizon mapping."""
    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")

    feature_cols, target_cols = get_feature_and_target_cols(train_df)
    assert len(feature_cols) == 38
    assert target_cols == ["target_h1", "target_h2", "target_h3", "target_h4"]
    assert all(not c.startswith("target_h") for c in feature_cols)

    # Verify target_h1..h4 align with +15m..+60m of Approach1_Queue_lag0 within each day
    for df_part in (train_df, val_df, test_df):
        for h_idx, h_col in enumerate(target_cols, start=1):
            future_ts = df_part.index + pd.Timedelta(minutes=15 * h_idx)
            in_part = future_ts.isin(df_part.index)
            assert in_part.any()
            assert np.allclose(
                df_part.loc[in_part, h_col].to_numpy(),
                df_part.loc[future_ts[in_part], "Approach1_Queue_lag0"].to_numpy(),
            )


def test_ridge_scaler_fitted_only_on_permitted_data():
    """Verify StandardScaler in Ridge pipeline never sees Val during tuning or Test during refit."""
    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_val.parquet")
    feature_cols, _ = get_feature_and_target_cols(train_df)

    # During tuning: fitted only on train_df (1,344 rows)
    pipe = make_ridge_pipeline(alpha=1.0)
    pipe.fit(train_df[feature_cols], train_df["target_h1"])
    scaler = pipe.named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(train_df)
    assert np.allclose(scaler.mean_, train_df[feature_cols].mean().to_numpy())

    # Saved final Ridge artifact: refitted on Train + Val (1,344 + 288 = 1,632 rows), never Test
    saved_ridge = joblib.load(RESULTS_DIR / "models" / "ridge_target_h1.joblib")
    saved_scaler = saved_ridge.named_steps["scaler"]
    train_val = pd.concat([train_df, val_df])
    assert saved_scaler.n_samples_seen_ == len(train_val)
    assert np.allclose(saved_scaler.mean_, train_val[feature_cols].mean().to_numpy())


def test_identical_test_timestamps_and_prediction_dimensions():
    """Verify all models evaluate on identical test timestamps with matching dimensions."""
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")
    preds_df = pd.read_parquet(RESULTS_DIR / "predictions.parquet")

    expected_ts = pd.DatetimeIndex(test_df.index).sort_values()
    models = ["Persistence", "Ridge", "RandomForest", "XGBoost"]

    for horizon in HORIZONS:
        for model_name in models:
            sub = preds_df[(preds_df["horizon"] == horizon) & (preds_df["model"] == model_name)]
            assert len(sub) == len(test_df) == 288
            actual_ts = pd.DatetimeIndex(sub["timestamp"]).sort_values()
            assert actual_ts.equals(expected_ts)


def test_metrics_and_wmape_zero_denominator():
    """Verify MAE, RMSE, WMAPE, and sMAPE calculations including zero-denominator handling."""
    y_true = np.array([0.2, 0.4, 0.6, 0.8])
    y_pred = np.array([0.3, 0.4, 0.5, 1.0])
    m = compute_metrics(y_true, y_pred)

    # |err| = [0.1, 0.0, 0.1, 0.2] -> sum=0.4, mae=0.1
    assert np.isclose(m["mae"], 0.1)
    # mse = (0.01 + 0 + 0.01 + 0.04)/4 = 0.015 -> rmse = sqrt(0.015)
    assert np.isclose(m["rmse"], np.sqrt(0.015))
    # wmape = 0.4 / 2.0 * 100 = 20.0%
    assert np.isclose(m["wmape"], 20.0)

    # Zero-denominator safety
    zeros = np.zeros(4)
    m_zero = compute_metrics(zeros, zeros)
    assert m_zero["wmape"] == 0.0
    m_nonzero_err = compute_metrics(zeros, np.array([0.1, 0.0, 0.0, 0.0]))
    assert m_nonzero_err["wmape"] == 100.0


def test_test_data_not_used_for_model_selection(tmp_path):
    """Perturbing Test targets must not change validation results or selected hyperparameters."""
    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")

    base_out = run_benchmark(train_df, val_df, test_df, results_dir=tmp_path / "base", save_artifacts=False)

    test_perturbed = test_df.copy()
    for h in HORIZONS:
        test_perturbed[h] = 999.0
    pert_out = run_benchmark(train_df, val_df, test_perturbed, results_dir=tmp_path / "pert", save_artifacts=False)

    pd.testing.assert_frame_equal(base_out["selected"], pert_out["selected"])
    pd.testing.assert_frame_equal(base_out["validation"], pert_out["validation"])
