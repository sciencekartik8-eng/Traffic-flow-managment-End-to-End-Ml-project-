"""
Verification tests for selection-clean expanding-window blocked CV,
zero Test leakage in folds/scalers, and `selection_lock.json` guards (A1).
"""

import inspect
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.benchmark_baselines import make_ridge_pipeline
from src.model_selection import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_LOCK_PATH,
    SelectionLockError,
    _slice_by_dates,
    evaluate_locked_test,
    generate_expanding_blocked_folds,
    load_and_validate_lock,
    load_train_val_only,
)
from src.run_evaluation import main as run_eval_main
from src.stage2_8_spatial_models import fit_transform_node_scaler
from src.utils import load_config


def test_cv_folds_strictly_chronological_with_purge_gap():
    """Assert expanding folds are strictly chronological with >=1 observed day purge gap."""
    cfg = load_config(str(DEFAULT_CONFIG_PATH))
    cv_cfg = cfg["model_selection"]["cv"]
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)

    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )
    assert len(folds) == 5

    prev_train_len = 0
    prev_val_end = None
    seen_val_dates = set()

    for f in folds:
        assert len(f.train_dates) > prev_train_len
        prev_train_len = len(f.train_dates)

        assert len(f.gap_dates) >= 1
        assert f.train_dates[-1] < f.gap_dates[0] < f.val_dates[0]
        gap_calendar_days = (pd.Timestamp(f.val_dates[0]) - pd.Timestamp(f.train_dates[-1])).days
        assert gap_calendar_days >= 2

        assert len(f.inner_gap_dates) >= 1
        assert f.inner_train_dates[-1] < f.inner_gap_dates[0] < f.inner_val_dates[0]

        if prev_val_end is not None:
            assert prev_val_end < f.val_dates[0]
        prev_val_end = f.val_dates[-1]

        assert seen_val_dates.isdisjoint(f.val_dates)
        seen_val_dates.update(f.val_dates)

    # Interim Train+Val must exclude all Test timestamps
    interim_dates = set(df_interim_tv.index.strftime("%Y-%m-%d").unique())
    assert interim_dates.isdisjoint(test_dates)


def test_no_test_rows_in_any_cv_fold_or_fitted_scaler():
    """Assert Test dates never appear in any CV fold and scalers fit only inside each fold."""
    cfg = load_config(str(DEFAULT_CONFIG_PATH))
    cv_cfg = cfg["model_selection"]["cv"]
    tv_df, _, test_dates = load_train_val_only(cfg)

    tv_dates = set(tv_df.index.strftime("%Y-%m-%d").unique())
    assert tv_dates.isdisjoint(test_dates)

    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )

    feat_cols = [c for c in tv_df.columns if not c.startswith("target_h")]
    for f in folds:
        fold_all_dates = (
            set(f.train_dates)
            | set(f.gap_dates)
            | set(f.val_dates)
            | set(f.inner_train_dates)
            | set(f.inner_gap_dates)
            | set(f.inner_val_dates)
        )
        assert fold_all_dates.isdisjoint(test_dates)

        # Verify Ridge StandardScaler fits ONLY on inner_train / fold_train
        in_tr = _slice_by_dates(tv_df, f.inner_train_dates)
        fold_tr = _slice_by_dates(tv_df, f.train_dates)
        pipe = make_ridge_pipeline(alpha=1.0)
        pipe.fit(in_tr[feat_cols], in_tr["target_h1"])
        scaler = pipe.named_steps["scaler"]
        assert scaler.n_samples_seen_ == len(in_tr)
        assert np.allclose(scaler.mean_, in_tr[feat_cols].mean().to_numpy())

        pipe_refit = make_ridge_pipeline(alpha=1.0)
        pipe_refit.fit(fold_tr[feat_cols], fold_tr["target_h1"])
        assert pipe_refit.named_steps["scaler"].n_samples_seen_ == len(fold_tr)

    # Verify DL node scaler fits solely on inner_train (invariant to outer_val or extreme Test shifts)
    rng = np.random.default_rng(42)
    x_tr = rng.normal(size=(40, 5, 6, 2)).astype(np.float32)
    x_va = rng.normal(size=(16, 5, 6, 2)).astype(np.float32)
    x_te = rng.normal(size=(16, 5, 6, 2)).astype(np.float32)
    _, _, _, m1, s1 = fit_transform_node_scaler(x_tr, x_va, x_te)
    _, _, _, m2, s2 = fit_transform_node_scaler(x_tr, x_va + 100.0, x_te - 999.0)
    assert np.allclose(m1, m2)
    assert np.allclose(s1, s2)

    if DEFAULT_LOCK_PATH.exists():
        lock = load_and_validate_lock(DEFAULT_LOCK_PATH, expected_test_dates=test_dates)
        assert len(lock["cv_folds"]) == 5


def test_test_evaluator_refuses_without_lock_and_rejects_override_args(tmp_path):
    """Assert locked Test evaluator fails cleanly when lock is missing and accepts no overrides."""
    missing_lock = tmp_path / "nonexistent_selection_lock.json"
    with pytest.raises(SelectionLockError):
        evaluate_locked_test(config_path=DEFAULT_CONFIG_PATH, lock_path=missing_lock, out_dir=tmp_path)

    # Verify signature refuses any model/feature/hyperparameter/seed override arguments
    sig = inspect.signature(evaluate_locked_test)
    forbidden = {"model", "chosen_model", "feature_set", "features", "hyperparameters", "params", "seeds"}
    assert forbidden.isdisjoint(sig.parameters.keys())
    assert not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    with pytest.raises(TypeError):
        evaluate_locked_test(model="XGBoost_Exp_B_App1_App2")  # type: ignore[call-arg]

    # Verify run_evaluation.main also refuses when lock_file in config is missing
    tmp_cfg = tmp_path / "tmp_config.yaml"
    cfg_text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").replace(
        'lock_file: "selection_lock.json"',
        f'lock_file: "{(tmp_path / "missing_lock.json").as_posix()}"',
    )
    tmp_cfg.write_text(cfg_text, encoding="utf-8")
    with pytest.raises(SelectionLockError):
        run_eval_main(config_path=tmp_cfg)
