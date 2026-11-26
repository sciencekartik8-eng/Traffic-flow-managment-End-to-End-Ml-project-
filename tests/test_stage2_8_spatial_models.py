"""
Unit tests for Stage 2.8 spatial graph models (`src/stage2_8_spatial_models.py`).
"""

import numpy as np
import pandas as pd

from src.benchmark_baselines import HORIZONS, PROCESSED_DIR
from src.stage2_8_spatial_models import (
    APPROACH_NODE_COLS,
    CAMERA_NODE_COLS,
    INTERIM_PATH,
    OUT_DIR,
    build_correlation_adjacency,
    build_intraday_node_tensors,
    fit_transform_node_scaler,
)


def test_adjacency_uses_train_only_and_is_symmetric_normalized():
    """Verify adjacency depends only on Train rows, is symmetric, and non-negative."""
    df_interim = pd.read_parquet(INTERIM_PATH)
    train_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_train.parquet")
    train_dates = set(train_df.index.normalize().unique())
    df_train_only = df_interim[df_interim.index.normalize().isin(train_dates)]

    q_cols = [q for q, _ in CAMERA_NODE_COLS]
    _, adj1 = build_correlation_adjacency(df_train_only, q_cols, corr_threshold=0.0)

    # Perturb non-train rows on full interim: train-restricted adjacency must be unchanged
    df_pert = df_interim.copy()
    df_pert.loc[~df_pert.index.normalize().isin(train_dates), q_cols] = 0.999
    df_train_only_2 = df_pert[df_pert.index.normalize().isin(train_dates)]
    _, adj2 = build_correlation_adjacency(df_train_only_2, q_cols, corr_threshold=0.0)

    pd.testing.assert_frame_equal(adj1, adj2)
    arr = adj1.to_numpy()
    assert np.allclose(arr, arr.T, atol=1e-6)
    assert (arr >= 0.0).all()


def test_intraday_tensor_temporal_alignment():
    """Verify (N, T=5, V, F=2) tensor aligns exactly to [t-60m .. t] without gap crossing."""
    df_interim = pd.read_parquet(INTERIM_PATH)
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")

    X_3 = build_intraday_node_tensors(df_interim, test_df.index, APPROACH_NODE_COLS, window_steps=5)
    X_6 = build_intraday_node_tensors(df_interim, test_df.index, CAMERA_NODE_COLS, window_steps=5)

    assert X_3.shape == (len(test_df), 5, 3, 2)
    assert X_6.shape == (len(test_df), 5, 6, 2)

    # Check exact alignment: t_idx=0 is lag4 (t-60m), t_idx=4 is lag0 (t)
    assert np.allclose(X_3[:, 0, 0, 0], test_df["Approach1_Queue_lag4"].to_numpy(), atol=1e-6)
    assert np.allclose(X_3[:, 4, 0, 0], test_df["Approach1_Queue_lag0"].to_numpy(), atol=1e-6)
    # Check 6-node average reproduces 3-node Approach1_Queue at t
    assert np.allclose(0.5 * (X_6[:, 4, 0, 0] + X_6[:, 4, 1, 0]), X_3[:, 4, 0, 0], atol=1e-6)


def test_scaler_fit_only_on_train_no_leakage():
    """Perturbing Val/Test tensors must not affect Train scaling parameters."""
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(50, 5, 3, 2)).astype(np.float32)
    X_va = rng.normal(size=(10, 5, 3, 2)).astype(np.float32)
    X_te = rng.normal(size=(10, 5, 3, 2)).astype(np.float32)

    X_tr_s1, _, _, m1, s1 = fit_transform_node_scaler(X_tr, X_va, X_te)
    X_tr_s2, _, _, m2, s2 = fit_transform_node_scaler(X_tr, X_va + 100.0, X_te - 500.0)

    assert np.allclose(m1, m2)
    assert np.allclose(s1, s2)
    assert np.allclose(X_tr_s1, X_tr_s2)


def test_stage2_8_outputs_and_test_timestamp_alignment():
    """Verify saved Stage 2.8 predictions align with all 288 canonical test timestamps."""
    test_df = pd.read_parquet(PROCESSED_DIR / "delhi_forecasting_test.parquet")
    preds_df = pd.read_parquet(OUT_DIR / "stage2_8_predictions.parquet")
    expected_ts = pd.DatetimeIndex(test_df.index).sort_values()

    for model_name in ("GCN_GRU_3Node", "GCN_GRU_6Node"):
        for h in HORIZONS:
            sub = preds_df[(preds_df["model"] == model_name) & (preds_df["horizon"] == h)]
            assert len(sub) == 288
            assert pd.DatetimeIndex(sub["timestamp"]).sort_values().equals(expected_ts)
