"""
Verification tests for A2 Equal-Protocol Comparison & A4 Statistical Inference (Step 5).
"""

import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pytest

from src.benchmark_baselines import HORIZONS
from src.equal_protocol import (
    GLOBAL_CONTEXT_COLS,
    MatchedMultiHorizonNet,
    TimeOfDayProfileModel,
    build_6cam_engineered_table,
    fit_transform_context_scaler,
    get_xgb_6cam_feature_cols,
)
from src.model_selection import load_train_val_only
from src.statistical_inference import (
    day_block_bootstrap,
    diebold_mariano_hln,
    holm_bonferroni,
)
from src.utils import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
PLAN_PATH = PROJECT_ROOT / "analysis_plan.json"
LOCK_PATH = PROJECT_ROOT / "selection_lock.json"


def test_matched_dl_and_xgb_6cam_share_exact_68_features():
    """Step 5(ii): Matched DL models must receive exact same 68 engineered columns as XGBoost_6Cam."""
    xgb_cols = get_xgb_6cam_feature_cols()
    assert len(xgb_cols) == 68
    for arch in ("gru_only", "lstm", "gcn_gru"):
        net = MatchedMultiHorizonNet(arch_type=arch)
        assert net.engineered_feature_cols == xgb_cols
        assert len(net.engineered_feature_cols) == 68
    assert len(GLOBAL_CONTEXT_COLS) == 8

    cfg = load_config(str(CONFIG_PATH))
    tv_df, df_interim_tv, _ = load_train_val_only(cfg)
    feat_6cam = build_6cam_engineered_table(df_interim_tv, tv_df.index[:10])
    assert list(feat_6cam.columns) == xgb_cols
    assert int(feat_6cam.isna().sum().sum()) == 0


def test_protocol_x_y_splits_and_scalers_never_touch_test():
    """Step 5(iii): Verify Protocol X=34d (1,632 rows), Protocol Y=28d (1,344 rows), no Test leakage."""
    cfg = load_config(str(CONFIG_PATH))
    repro = PROJECT_ROOT / cfg["data"]["reproduced_processed_dir"]
    tr_df = pd.read_parquet(repro / cfg["data"]["train_filename"])
    va_df = pd.read_parquet(repro / cfg["data"]["val_filename"])
    te_df = pd.read_parquet(repro / cfg["data"]["test_filename"])

    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)
    assert tr_df.index.normalize().nunique() == 28 and len(tr_df) == 1344
    assert tv_df.index.normalize().nunique() == 34 and len(tv_df) == 1632
    assert set(df_interim_tv.index.strftime("%Y-%m-%d").unique()).isdisjoint(test_dates)

    # TimeOfDay_Profile trained on Train+Val invariant to Test perturbation
    tod = TimeOfDayProfileModel().fit(tv_df)
    p1 = tod.predict(te_df.index)
    te_pert = te_df.copy()
    for h in HORIZONS:
        te_pert[h] = 99.0
    assert np.allclose(p1, tod.predict(te_pert.index))

    # Context scaler strictly ignores evaluation rows
    ctx_tr = tv_df[GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    ctx_te = te_df[GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    s1, _ = fit_transform_context_scaler(ctx_tr, ctx_te)
    s2, _ = fit_transform_context_scaler(ctx_tr, ctx_te + 500.0)
    assert np.allclose(s1, s2)


def test_day_block_bootstrap_resamples_whole_days_not_rows():
    """Step 5(iv): Bootstrap must resample whole calendar days (each day = 48 origins), not rows."""
    cfg = load_config(str(CONFIG_PATH))
    tv_df, _, _ = load_train_val_only(cfg)
    counts_per_day = tv_df.groupby(tv_df.index.strftime("%Y-%m-%d")).size()
    assert (counts_per_day == 48).all()

    # Day-level invariance to within-day row ordering & exact deterministic day-block mean support
    day_sums = np.array([1.0, 2.0, 10.0], dtype=float)
    day_counts = np.array([192.0, 192.0, 192.0], dtype=float)
    pt, lo, hi, dist = day_block_bootstrap(day_sums, day_counts, n_boot=2000, seed=42)
    assert np.isclose(pt, np.sum(day_sums) / np.sum(day_counts))
    # Every bootstrap mean must equal exact average of 3 whole-day MAEs in {1/192, 2/192, 10/192}
    allowed = {round((a + b + c) / 576.0, 10) for a in day_sums for b in day_sums for c in day_sums}
    assert all(round(float(x), 10) in allowed for x in dist)
    assert lo <= pt <= hi


def test_dm_statistic_and_hac_match_hand_calculation():
    """Step 5(v): Verify Diebold-Mariano + Newey-West HAC + HLN matches exact hand computation."""
    d = np.array([1.0, 2.0, 3.0, 2.0, 1.0, 3.0], dtype=float)
    res = diebold_mariano_hln(d, nw_maxlags=1, hln_horizon=2)
    expected_hac = 0.5
    expected_rho1 = -0.25
    expected_dm = 4.0 * np.sqrt(15.0) / 3.0
    assert np.isclose(res["hac_var"], expected_hac, atol=1e-12)
    assert np.isclose(res["lag1_autocorr"], expected_rho1, atol=1e-12)
    assert np.isclose(res["dm_stat"], expected_dm, atol=1e-12)

    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_selection_lock_byte_identical_to_a1_commit():
    """Step 5(vi): Verify selection_lock.json is byte-identical to committed A1 lock (da0b93d)."""
    assert LOCK_PATH.exists()
    committed_bytes = subprocess.check_output(
        ["git", "show", "HEAD:selection_lock.json"],
        cwd=str(PROJECT_ROOT),
    )
    # Normalize CRLF vs LF if git core.autocrlf checked out CRLF, or compare git hash-object vs da0b93d
    da0b_blob = subprocess.check_output(
        ["git", "rev-parse", "da0b93d:selection_lock.json"],
        cwd=str(PROJECT_ROOT),
        text=True,
    ).strip()
    cur_blob = subprocess.check_output(
        ["git", "hash-object", str(LOCK_PATH)],
        cwd=str(PROJECT_ROOT),
        text=True,
    ).strip()
    assert cur_blob == da0b_blob, "selection_lock.json was modified after A1 lock!"
    assert hashlib.sha256(LOCK_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == hashlib.sha256(
        committed_bytes.replace(b"\r\n", b"\n")
    ).hexdigest()


def test_outputs_and_analysis_plan_ordering_when_present():
    """Step 5(i) & 5(vii): Identical origin timestamps/zero NaNs & analysis_plan commit precedes results."""
    pred_file = PROJECT_ROOT / "results" / "equal_protocol" / "equal_protocol_predictions.parquet"
    if not pred_file.exists():
        pytest.skip("Equal protocol results not yet generated.")

    assert PLAN_PATH.exists()
    plan_commit_ts = int(
        subprocess.check_output(
            ["git", "log", "-1", "--format=%ct", "analysis_plan.json"],
            cwd=str(PROJECT_ROOT),
            text=True,
        ).strip()
    )
    for res_dir in (PROJECT_ROOT / "results" / "equal_protocol", PROJECT_ROOT / "results" / "inference"):
        if res_dir.exists():
            for p in res_dir.glob("*"):
                if p.is_file():
                    assert p.stat().st_mtime >= plan_commit_ts - 1.0, (
                        f"Results file {p.name} predates analysis_plan.json commit!"
                    )

    preds_df = pd.read_parquet(pred_file)
    assert int(preds_df.isna().sum().sum()) == 0
    for (prot, scope), grp in preds_df.groupby(["protocol", "split_scope"]):
        ref = None
        for (_, _), mg in grp.groupby(["model", "seed"]):
            cur = pd.DatetimeIndex(sorted(mg["timestamp"].unique()))
            if ref is None:
                ref = cur
            else:
                assert cur.equals(ref), f"Origin mismatch in {(prot, scope)}"
