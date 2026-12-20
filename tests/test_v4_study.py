"""
Verification tests for pre-registered v4 study (Parts T, F, C):
- Locked artifacts & plans byte-identical
- analysis_plan_v4.json committed prior to v4 outputs
- Strict non-circular Train-only detector calibration
- Raw 1-second fault injection reproducibility & exact span matching
- Dual-camera / dropout NaN (never zero-fill) invariant
- Whole-day block bootstrap resampling & zero-degradation recovery guard
- Fault-free control parity with canonical 15m/68-feature pipeline
- Identical Part T origins & zero-NaN mask across all models per target
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.equal_protocol import build_6cam_engineered_table, get_xgb_6cam_feature_cols
from src.model_selection import generate_expanding_blocked_folds, load_train_val_only
from src.part_f_fault_injection import (
    ALL_CHANNELS,
    apply_causal_channel_mitigation,
    build_f2_fractional_grid,
    build_features_preserve_nan,
    calibrate_detectors_on_train,
    inject_raw_fault,
    load_raw_days_cache,
    scope_channels,
)
from src.part_t_camera_targets import CAMERA_TARGETS, build_target_matrix
from src.statistical_inference import day_block_bootstrap
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_locked_plans_and_selection_lock_unchanged():
    res = subprocess.run(
        ["git", "diff", "--name-only", "--", "selection_lock.json", "analysis_plan.json", "analysis_plan_v2.json", "analysis_plan_v3.json", "analysis_plan_v4.json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "", f"Locked files were modified: {res.stdout}"


def test_v4_plan_committed_before_v4_outputs():
    commit_v4 = subprocess.run(
        ["git", "log", "-1", "--format=%H %ct", "--", "analysis_plan_v4.json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert commit_v4, "analysis_plan_v4.json must be committed in git."
    ts_v4 = int(commit_v4.split()[1])

    commit_v5 = subprocess.run(
        ["git", "log", "-1", "--format=%H %ct", "--", "analysis_plan_v5.json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert commit_v5, "analysis_plan_v5.json must be committed in git."
    ts_v5 = int(commit_v5.split()[1])
    assert ts_v5 >= ts_v4

    for fp in (ROOT / "results/camera_targets").glob("*"):
        if fp.is_file():
            assert int(fp.stat().st_mtime) >= ts_v4, f"{fp} predates analysis_plan_v4.json commit!"
    for folder in ["results/fault_injection", "results/inference_v4"]:
        p = ROOT / folder
        if p.exists():
            for fp in p.iterdir():
                if fp.is_file():
                    assert int(fp.stat().st_mtime) >= ts_v5, f"{fp} predates analysis_plan_v5.json commit!"


def test_non_circular_detector_calibration_asserts_disjoint_days():
    cfg = load_config(str(ROOT / "configs" / "config.yaml"))
    raw_dir = ROOT / cfg["data"]["external_dir"]
    tv_df, _, test_dates = load_train_val_only(cfg)
    folds = generate_expanding_blocked_folds(tv_df, 5, 4, 1, 2, 1, excluded_dates=test_dates)
    f1 = folds[0]
    cache = load_raw_days_cache(raw_dir, set(f1.train_dates[:2]) | set(f1.val_dates[:1]))

    # Attempting to calibrate on an evaluation day MUST raise ValueError
    with pytest.raises(ValueError, match="circularity"):
        calibrate_detectors_on_train(cache, f1.train_dates[:2] + (f1.val_dates[0],), (f1.val_dates[0],), "bad_overlap")

    cal = calibrate_detectors_on_train(cache, f1.train_dates[:2], (f1.val_dates[0],), "ok_disjoint")
    assert set(cal["calib_dates"]).isdisjoint({f1.val_dates[0]})

    # If v4 thresholds artifact exists, check stored dates are strictly disjoint from evaluation scopes
    th_path = ROOT / "results" / "fault_injection" / "detector_calibration_thresholds.csv"
    if th_path.exists():
        th_df = pd.read_csv(th_path)
        for _, r in th_df.iterrows():
            if r["calibration_scope"].startswith("Fold_"):
                fid = int(r["calibration_scope"].split("_")[1])
                fld = next(f for f in folds if f.fold_id == fid)
                assert r["last_calib_day"] < fld.val_dates[0]


def test_raw_1s_injection_reproducible_and_exact_span():
    cfg = load_config(str(ROOT / "configs" / "config.yaml"))
    raw_dir = ROOT / cfg["data"]["external_dir"]
    cache = load_raw_days_cache(raw_dir, {"2020-09-12"})
    df_day = cache["2020-09-12"]
    sigmas = {c: float(df_day[c].std(ddof=1)) for c in ALL_CHANNELS}

    # Exact duration=1h (3600s), onset=12:00:00, scope=single_cam (QueueDensity1 & StopDensity1 only)
    inj1, s1, e1 = inject_raw_fault(df_day, "noise", "1h", "12:00:00", "single_cam", sigmas, seed=42100)
    inj2, s2, e2 = inject_raw_fault(df_day, "noise", "1h", "12:00:00", "single_cam", sigmas, seed=42100)
    assert (s1, e1) == (s2, e2)
    assert (e1 - s1) == 3600
    assert df_day.index[s1].strftime("%H:%M:%S") == "12:00:00"
    pd.testing.assert_frame_equal(inj1, inj2)
    # Untouched channels & pre-onset must stay identical
    assert np.array_equal(inj1["QueueDensity2"].to_numpy(), df_day["QueueDensity2"].to_numpy())
    assert np.array_equal(inj1["QueueDensity1"].to_numpy()[:s1], df_day["QueueDensity1"].to_numpy()[:s1])

    # Check dropout exact NaNs and stuck_zero exact 0.0 over 15m (900s)
    inj_do, s_do, e_do = inject_raw_fault(df_day, "dropout", "15m", "09:30:00", "both_app1", sigmas, seed=42200)
    assert (e_do - s_do) == 900
    assert inj_do["QueueDensity1"].iloc[s_do:e_do].isna().all()
    assert inj_do["QueueDensity2"].iloc[s_do:e_do].isna().all()

    inj_sz, s_sz, e_sz = inject_raw_fault(df_day, "stuck_zero", "15m", "15:00:00", "single_cam", sigmas, seed=42300)
    assert (inj_sz["QueueDensity1"].iloc[s_sz:e_sz] == 0.0).all()

    assert len(build_f2_fractional_grid()) == 54


def test_dropout_and_dual_outage_yield_nan_never_zeros():
    cfg = load_config(str(ROOT / "configs" / "config.yaml"))
    raw_dir = ROOT / cfg["data"]["external_dir"]
    cache = load_raw_days_cache(raw_dir, {"2020-09-12"})
    df_day = cache["2020-09-12"]
    sigmas = {c: 0.1 for c in ALL_CHANNELS}

    # Both cameras of Approach 1 dropped out for 3h -> paired_fallback MUST produce NaN 15m bins (never 0.0)
    inj, s_pos, e_pos = inject_raw_fault(df_day, "dropout", "3h", "12:00:00", "both_app1", sigmas, seed=99)
    flags = pd.DataFrame(False, index=df_day.index, columns=ALL_CHANNELS)
    for ch in scope_channels("both_app1"):
        flags.iloc[s_pos:e_pos, flags.columns.get_loc(ch)] = True
    r15 = apply_causal_channel_mitigation(inj, flags, "paired_fallback")
    mid_bins = r15.between_time("12:00", "14:45")["Approach1_Queue"]
    assert mid_bins.isna().all(), "Dual-camera dropout must yield NaN 15m bins, never zero-fill."
    assert not (mid_bins == 0.0).any()


def test_day_block_bootstrap_resamples_whole_days():
    day_sums = np.array([1.0, 2.0, 3.0, 10.0])
    day_counts = np.array([10.0, 10.0, 10.0, 10.0])
    pt, lo, hi, dist = day_block_bootstrap(day_sums, day_counts, n_boot=2000, seed=42)
    assert pt == pytest.approx(0.4)
    # Every bootstrap mean MUST equal the average of 4 whole days' daily means from {0.1, 0.2, 0.3, 1.0}
    valid_set = {round((a + b + c + d) / 4.0, 8) for a in [0.1, 0.2, 0.3, 1.0] for b in [0.1, 0.2, 0.3, 1.0] for c in [0.1, 0.2, 0.3, 1.0] for d in [0.1, 0.2, 0.3, 1.0]}
    assert all(round(float(x), 8) in valid_set for x in dist[:100])
    assert lo <= pt <= hi


def test_fault_free_control_reproduces_canonical_pipeline():
    cfg = load_config(str(ROOT / "configs" / "config.yaml"))
    raw_dir = ROOT / cfg["data"]["external_dir"]
    df_interim = pd.read_parquet(ROOT / cfg["data"]["reproduced_interim_file"]).sort_index()
    tv_df, df_interim_tv, _ = load_train_val_only(cfg)

    # 1. Raw 1s 'none' (fault-free) on 2020-09-12 matches canonical 15m interim Approach1_Queue & QueueDensity1
    cache = load_raw_days_cache(raw_dir, {"2020-09-12"})
    flags_empty = pd.DataFrame(False, index=cache["2020-09-12"].index, columns=ALL_CHANNELS)
    r15_ctrl = apply_causal_channel_mitigation(cache["2020-09-12"], flags_empty, "none")
    canon_day = df_interim[df_interim.index.strftime("%Y-%m-%d") == "2020-09-12"]
    assert np.allclose(r15_ctrl["Approach1_Queue"].to_numpy(), canon_day["Approach1_Queue"].to_numpy(), atol=1e-10)
    assert np.allclose(r15_ctrl["QueueDensity1"].to_numpy(), canon_day["QueueDensity1"].to_numpy(), atol=1e-10)

    # 2. Feature builder matches build_6cam_engineered_table within tolerance
    cols = get_xgb_6cam_feature_cols()
    f_ref = build_6cam_engineered_table(df_interim_tv, tv_df.index)[cols]
    f_new = build_features_preserve_nan(df_interim_tv, tv_df.index, cols)
    assert np.allclose(f_ref.to_numpy(), f_new.to_numpy(), atol=1e-12)

    # 3. Target builder matches Approach1_Queue targets exactly
    t_mat = build_target_matrix(df_interim_tv, "Approach1_Queue", tv_df.index)
    assert np.allclose(t_mat.to_numpy(), tv_df[["target_h1", "target_h2", "target_h3", "target_h4"]].to_numpy(), atol=1e-12)


def test_part_f_recovery_guard_and_part_t_identical_origins():
    # If recovery outputs exist, check zero-degradation guard and identical Part T origin alignment
    f_cond = ROOT / "results" / "fault_injection" / "fallback_condition_metrics.csv"
    if f_cond.exists():
        df = pd.read_csv(f_cond)
        undef = df[df["recovery_undefined_no_deg"] == True]
        assert undef["recovery_fraction"].isna().all()
        assert not np.isinf(df["recovery_fraction"].dropna()).any()

    t_preds = ROOT / "results" / "camera_targets" / "camera_targets_predictions.parquet"
    if t_preds.exists():
        pt = pd.read_parquet(t_preds)
        assert not pt["y_pred"].isna().any()
        # Within every (target, split_scope), every model must cover the exact same (timestamp, horizon) set
        for (tgt, sc), g in pt.groupby(["target", "split_scope"]):
            ref_pairs = None
            for m, gm in g.groupby("model"):
                cur = set(zip(pd.to_datetime(gm["timestamp"]), gm["horizon"]))
                if ref_pairs is None:
                    ref_pairs = cur
                else:
                    assert cur == ref_pairs, f"Origin mismatch in Part T ({tgt}, {sc}, {m})"
