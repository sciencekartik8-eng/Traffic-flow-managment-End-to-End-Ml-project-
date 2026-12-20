"""
Part F: Synthetic Fault Injection, Train-Only Causal Detectors, Fallbacks, & Dec 08 Re-evaluation (F1-F7).

Implements analysis_plan_v4.json strictly:
- 6 raw 1-second fault types: freeze, dropout, stuck_zero, drift, noise, spike
- 54-cell fractional injection grid across 20 OOF CV days + 3 Clean Test days (kept strictly separate)
- Non-circular Train-only detector calibration (Fold k train_dates for Fold k val_dates;
  fixed 28 Train days for Val_6d / Clean_3d / Dec 08)
- 4 causal detectors (D1 run-length, D2 range/zero, D3 rolling-var ratio, D4 pair divergence) + OR_Combo
- 5 causal fallback strategies activated strictly post-detection:
  none, paired_fallback, last_known_good, switch_own_app, switch_tod_profile
- Zero-retuning fault evaluation, recovery fraction with day-block 10,000-rep CIs, false-alarm MAE cost,
  and Dec 08 real-fault re-evaluation under Protocol X XGBoost_6Cam and XGBoost_Exp_B_App1_App2.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS, compute_metrics
from src.equal_protocol import (
    TimeOfDayProfileModel,
    build_6cam_engineered_table,
    get_xgb_6cam_feature_cols,
    sample_random_search_spaces,
)
from src.inference_v2 import classify_verdict_v2
from src.model_selection import (
    BlockedCVFold,
    _resolve_interim_path,
    _resolve_processed_dir,
    _slice_by_dates,
    generate_expanding_blocked_folds,
    load_train_val_only,
)
from src.stage2_5_ablation import get_ablation_feature_sets
from src.stage2_6_evaluation import CLEAN_DATES
from src.stage2_7_reliability import CAMERA_PAIRS, backward_run_lengths
from src.statistical_inference import day_block_bootstrap, diebold_mariano_hln, holm_bonferroni
from src.utils import load_config

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_PLAN_V4_PATH = PROJECT_ROOT / "analysis_plan_v4.json"

FAULT_TYPES: Tuple[str, ...] = ("freeze", "dropout", "stuck_zero", "drift", "noise", "spike")
ALL_CHANNELS: List[str] = [f"QueueDensity{i}" for i in range(1, 7)] + [f"StopDensity{i}" for i in range(1, 7)]
PAIR_TUPLES: List[Tuple[str, str, str]] = [
    (app_col, ca, cb) for app_col, (ca, cb) in CAMERA_PAIRS.items()
]


def scope_channels(scope: str) -> List[str]:
    if scope == "single_cam":
        return ["QueueDensity1", "StopDensity1"]
    if scope == "both_app1":
        return ["QueueDensity1", "StopDensity1", "QueueDensity2", "StopDensity2"]
    if scope == "all_6":
        return list(ALL_CHANNELS)
    raise ValueError(f"Unknown scope: {scope}")


def build_f2_fractional_grid() -> List[Dict[str, Any]]:
    """Build exact deterministic 54-cell fractional design specified in analysis_plan_v4.json."""
    seen = set()
    cells: List[Dict[str, Any]] = []

    def add_cell(ft: str, dur: str, onset: str, sc: str, rationale: str) -> None:
        key = (ft, dur, onset, sc)
        if key not in seen:
            seen.add(key)
            cells.append({
                "condition_idx": len(cells) + 1,
                "fault_type": ft,
                "duration": dur,
                "onset": onset,
                "scope": sc,
                "rationale": rationale,
            })

    # 1. Complete 6 types x 3 scopes at 12:00 / 3h (18 cells)
    for ft in FAULT_TYPES:
        for sc in ("single_cam", "both_app1", "all_6"):
            add_cell(ft, "3h", "12:00:00", sc, "type_x_scope")

    # 2. Complete 4-duration curve for {freeze, dropout, drift} x {single_cam, both_app1} (+18)
    #    plus {15m, rest_of_day} for {stuck_zero, noise, spike} x single_cam (+6)
    for ft in ("freeze", "dropout", "drift"):
        for sc in ("single_cam", "both_app1"):
            for dur in ("15m", "1h", "3h", "rest_of_day"):
                add_cell(ft, dur, "12:00:00", sc, "duration_curve_primary")
    for ft in ("stuck_zero", "noise", "spike"):
        for dur in ("15m", "rest_of_day"):
            add_cell(ft, dur, "12:00:00", "single_cam", "duration_curve_secondary")

    # 3. Morning vs afternoon onset check across all 6 types at 1h single_cam (+12)
    for ft in FAULT_TYPES:
        for onset in ("09:30:00", "15:00:00"):
            add_cell(ft, "1h", onset, "single_cam", "onset_sensitivity")

    assert len(cells) == 54, f"Expected 54 fractional cells, got {len(cells)}"
    return cells


def load_raw_days_cache(raw_dir: Path, target_dates: Optional[set[str]] = None) -> Dict[str, pd.DataFrame]:
    """Read raw 1s CSVs once and index by naive IST DatetimeIndex."""
    cache: Dict[str, pd.DataFrame] = {}
    for fpath in sorted(raw_dir.rglob("*.csv")):
        df = pd.read_csv(fpath)
        dt = pd.to_datetime(df["EpochTime"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        dstr = dt.iloc[0].strftime("%Y-%m-%d")
        if target_dates is not None and dstr not in target_dates:
            continue
        df = df[ALL_CHANNELS].copy()
        df.index = dt
        df.index.name = "datetime"
        cache[dstr] = df.sort_index()
    return cache


def inject_raw_fault(
    df_day: pd.DataFrame,
    fault_type: str,
    duration: str,
    onset: str,
    scope: str,
    train_sigma_1s: Dict[str, float],
    seed: int,
) -> Tuple[pd.DataFrame, int, int]:
    """Inject synthetic raw 1-second fault into `df_day`; returns (faulted_df, start_pos, end_pos)."""
    out = df_day.copy()
    idx = out.index
    day_str = idx[0].strftime("%Y-%m-%d")
    t_onset = pd.Timestamp(f"{day_str} {onset}")
    dur_map = {"15m": 900, "1h": 3600, "3h": 10800}
    if duration == "rest_of_day":
        mask = idx >= t_onset
    else:
        t_end = t_onset + pd.Timedelta(seconds=dur_map[duration])
        mask = (idx >= t_onset) & (idx < t_end)
    pos = np.flatnonzero(mask)
    if len(pos) == 0:
        raise ValueError(f"Empty injection window on {day_str} onset={onset} duration={duration}")
    start_pos, end_pos = int(pos[0]), int(pos[-1]) + 1
    span = end_pos - start_pos
    rng = np.random.default_rng(int(seed))

    for ch in scope_channels(scope):
        vals = out[ch].to_numpy(dtype=float).copy()
        if fault_type == "freeze":
            hold_v = vals[start_pos - 1] if start_pos > 0 else vals[start_pos]
            vals[start_pos:end_pos] = hold_v
        elif fault_type == "dropout":
            vals[start_pos:end_pos] = np.nan
        elif fault_type == "stuck_zero":
            vals[start_pos:end_pos] = 0.0
        elif fault_type == "drift":
            ramp = np.linspace(0.0, 0.20, span, dtype=float)
            vals[start_pos:end_pos] = vals[start_pos:end_pos] + ramp
        elif fault_type == "noise":
            sd = 3.0 * float(train_sigma_1s[ch])
            vals[start_pos:end_pos] = vals[start_pos:end_pos] + rng.normal(0.0, sd, size=span)
        elif fault_type == "spike":
            n_sp = max(1, int(np.floor(0.01 * span)))
            pick = rng.choice(span, size=n_sp, replace=False)
            vals[start_pos + pick] = vals[start_pos + pick] + 0.30
        else:
            raise ValueError(f"Unknown fault_type: {fault_type}")
        out[ch] = vals
    return out, start_pos, end_pos


def _backward_run_lengths_2d(mat: np.ndarray) -> np.ndarray:
    """Vectorized 2D exact equivalent of per-column `backward_run_lengths` over shape (N, C)."""
    n, c = mat.shape
    change = np.empty((n, c), dtype=bool)
    change[0, :] = True
    change[1:, :] = (mat[1:, :] != mat[:-1, :])
    idx = np.arange(n, dtype=np.int32)[:, None]
    last_change = np.maximum.accumulate(np.where(change, idx, 0), axis=0)
    return (idx - last_change + 1).astype(np.int32)


def _consecutive_zero_runs_2d(mat: np.ndarray) -> np.ndarray:
    """Vectorized 2D exact equivalent of per-column `_consecutive_zero_runs` over shape (N, C)."""
    n, c = mat.shape
    is_zero = (mat == 0.0)
    idx1 = np.arange(1, n + 1, dtype=np.int32)[:, None]
    last_nz = np.maximum.accumulate(np.where(~is_zero, idx1, 0), axis=0)
    return (idx1 - last_nz).astype(np.int32)


def _consecutive_zero_runs(vals: np.ndarray) -> np.ndarray:
    return _consecutive_zero_runs_2d(vals[:, None])[:, 0]


def calibrate_detectors_on_train(
    raw_cache: Dict[str, pd.DataFrame],
    calib_dates: Tuple[str, ...],
    eval_dates: Tuple[str, ...],
    label: str,
) -> Dict[str, Any]:
    """Strictly non-circular calibration on `calib_dates` (disjoint from `eval_dates`)."""
    overlap = set(calib_dates).intersection(set(eval_dates))
    if overlap:
        raise ValueError(f"Calibration circularity violation ({label}): overlap={sorted(overlap)}")

    # 1. Per-channel 1s SD, max zero run, rolling 120s variance baselines (vectorized across 12 channels)
    sigma_1s: Dict[str, float] = {}
    k_zero_cal: Dict[str, int] = {}
    med_var_x: Dict[str, float] = {}
    med_var_dx: Dict[str, float] = {}

    day_vars_x: Dict[str, List[np.ndarray]] = {c: [] for c in ALL_CHANNELS}
    day_vars_dx: Dict[str, List[np.ndarray]] = {c: [] for c in ALL_CHANNELS}
    all_vals: Dict[str, List[np.ndarray]] = {c: [] for c in ALL_CHANNELS}
    max_z: Dict[str, int] = {c: 0 for c in ALL_CHANNELS}
    d1_fa_days = 0

    for d in calib_dates:
        df = raw_cache[d]
        mat = df[ALL_CHANNELS].to_numpy(dtype=float)
        runs_2d = _backward_run_lengths_2d(mat)
        d1_fa_days += int((runs_2d >= 300).any(axis=0).sum())
        zr_2d = _consecutive_zero_runs_2d(mat)
        z_max_d = zr_2d.max(axis=0)
        df_m = pd.DataFrame(mat, columns=ALL_CHANNELS)
        rv_df = df_m.rolling(120, min_periods=120).var().iloc[120:].to_numpy(float)
        dmat = np.diff(mat, axis=0, prepend=mat[:1, :])
        dv_df = pd.DataFrame(dmat, columns=ALL_CHANNELS).rolling(120, min_periods=120).var().iloc[120:].to_numpy(float)

        for j, c in enumerate(ALL_CHANNELS):
            all_vals[c].append(mat[:, j])
            max_z[c] = max(max_z[c], int(z_max_d[j]))
            day_vars_x[c].append(rv_df[:, j])
            day_vars_dx[c].append(dv_df[:, j])

    for c in ALL_CHANNELS:
        concat_v = np.concatenate(all_vals[c])
        sigma_1s[c] = float(np.std(concat_v, ddof=1))
        k_zero_cal[c] = int(np.clip(max(30, 10 * max_z[c]), 30, 300))
        med_var_x[c] = float(np.median(np.concatenate(day_vars_x[c])))
        med_var_dx[c] = max(1e-12, float(np.median(np.concatenate(day_vars_dx[c]))))

    # Calibrate D3 tau_lo and tau_hi globally across channels on calib_dates to <= 0.05 each (<= 0.10 combined)
    n_cam_days = len(calib_dates) * len(ALL_CHANNELS)
    tau_lo = 1e-6
    for cand in [5e-2, 2e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 1e-5, 1e-6]:
        fa = sum(1 for c in ALL_CHANNELS for rv in day_vars_x[c] if (rv / max(med_var_x[c], 1e-12) < cand).any())
        if fa / n_cam_days <= 0.05:
            tau_lo = float(cand)
            break

    tau_hi = 1e6
    for cand in [5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 100.0, 150.0, 250.0, 400.0, 800.0, 1500.0]:
        fa = sum(1 for c in ALL_CHANNELS for dv in day_vars_dx[c] if (dv / med_var_dx[c] > cand).any())
        if fa / n_cam_days <= 0.05:
            tau_hi = float(cand)
            break

    # Calibrate D4 pair divergence z-score threshold per pair-pool to <= 0.10 FA / pair-day
    pair_mu: Dict[str, float] = {}
    pair_sd: Dict[str, float] = {}
    pair_day_series: Dict[str, List[np.ndarray]] = {app: [] for app, _, _ in PAIR_TUPLES}
    ch_to_i = {c: i for i, c in enumerate(ALL_CHANNELS)}
    for d in calib_dates:
        mat = raw_cache[d][ALL_CHANNELS].to_numpy(dtype=float)
        ad_cols = {app: np.abs(mat[:, ch_to_i[ca]] - mat[:, ch_to_i[cb]]) for app, ca, cb in PAIR_TUPLES}
        rm_mat = pd.DataFrame(ad_cols).rolling(300, min_periods=300).mean().iloc[300:].to_numpy(float)
        for j, (app, _, _) in enumerate(PAIR_TUPLES):
            pair_day_series[app].append(rm_mat[:, j])

    for app, _, _ in PAIR_TUPLES:
        cat = np.concatenate(pair_day_series[app])
        pair_mu[app] = float(np.mean(cat))
        pair_sd[app] = max(1e-6, float(np.std(cat, ddof=1)))

    n_pair_days = len(calib_dates) * len(PAIR_TUPLES)
    tau_pair = 10.0
    for cand in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0]:
        fa = sum(
            1 for app, _, _ in PAIR_TUPLES for rm in pair_day_series[app]
            if ((rm - pair_mu[app]) / pair_sd[app] > cand).any()
        )
        if fa / n_pair_days <= 0.10:
            tau_pair = float(cand)
            break

    return {
        "label": label,
        "calib_dates": tuple(calib_dates),
        "n_calib_days": len(calib_dates),
        "sigma_1s": sigma_1s,
        "k_zero_cal": k_zero_cal,
        "med_var_x": med_var_x,
        "med_var_dx": med_var_dx,
        "tau_lo": tau_lo,
        "tau_hi": tau_hi,
        "pair_mu": pair_mu,
        "pair_sd": pair_sd,
        "tau_pair": tau_pair,
        "d1_train_fa_rate": d1_fa_days / n_cam_days,
    }


def run_detectors_on_day(
    df_day: pd.DataFrame,
    cal: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    """Run causal D1, D2, D3, D4 and OR_Combo vectorized across all 12 channels for one 1-s day."""
    mat = df_day[ALL_CHANNELS].to_numpy(dtype=float)
    n, n_ch = mat.shape
    ch_to_i = {c: i for i, c in enumerate(ALL_CHANNELS)}

    # D1: 300s backward identical run
    d1 = _backward_run_lengths_2d(mat) >= 300

    # D2: NaN, out-of-[0, 1], or sustained exact-zero run >= k_zero_cal
    k_zero_arr = np.array([cal["k_zero_cal"][c] for c in ALL_CHANNELS], dtype=np.int32)[None, :]
    bad_rng = np.isnan(mat) | (mat < 0.0) | (mat > 1.0)
    zr = _consecutive_zero_runs_2d(mat) >= k_zero_arr
    d2 = bad_rng | zr

    # D3: causal 120s rolling var ratio across all 12 channels in two DataFrame rolling calls
    med_vx = np.array([max(cal["med_var_x"][c], 1e-12) for c in ALL_CHANNELS], dtype=float)[None, :]
    med_vdx = np.array([max(cal["med_var_dx"][c], 1e-12) for c in ALL_CHANNELS], dtype=float)[None, :]
    rv_x = pd.DataFrame(mat, columns=ALL_CHANNELS).rolling(120, min_periods=120).var().to_numpy(float) / med_vx
    dmat = np.diff(mat, axis=0, prepend=mat[:1, :])
    rv_dx = pd.DataFrame(dmat, columns=ALL_CHANNELS).rolling(120, min_periods=120).var().to_numpy(float) / med_vdx
    low_flag = np.where(np.isfinite(rv_x), rv_x < cal["tau_lo"], False)
    hi_flag = np.where(np.isfinite(rv_dx), rv_dx > cal["tau_hi"], False)
    d3 = low_flag | hi_flag

    # D4: causal 300s rolling pair divergence across all 6 pairs at once
    d4 = np.zeros((n, n_ch), dtype=bool)
    ad_cols = {app: np.abs(mat[:, ch_to_i[ca]] - mat[:, ch_to_i[cb]]) for app, ca, cb in PAIR_TUPLES}
    rm_mat = pd.DataFrame(ad_cols).rolling(300, min_periods=300).mean().to_numpy(float)
    for j, (app, ca, cb) in enumerate(PAIR_TUPLES):
        z = (rm_mat[:, j] - cal["pair_mu"][app]) / cal["pair_sd"][app]
        pf = np.where(np.isfinite(z), z > cal["tau_pair"], False)
        ja, jb = ch_to_i[ca], ch_to_i[cb]
        d4[:, ja] |= pf
        d4[:, jb] |= pf

    combo = d1 | d2 | d3 | d4
    idx = df_day.index
    return {
        "D1_run_length": pd.DataFrame(d1, index=idx, columns=ALL_CHANNELS),
        "D2_range_zero": pd.DataFrame(d2, index=idx, columns=ALL_CHANNELS),
        "D3_rolling_var": pd.DataFrame(d3, index=idx, columns=ALL_CHANNELS),
        "D4_pair_divergence": pd.DataFrame(d4, index=idx, columns=ALL_CHANNELS),
        "OR_Combo": pd.DataFrame(combo, index=idx, columns=ALL_CHANNELS),
    }


def apply_causal_channel_mitigation(
    df_day: pd.DataFrame,
    flag_df: pd.DataFrame,
    strategy: str,
) -> pd.DataFrame:
    """Reconstruct 12 raw camera channels at 1-second resolution under causal `strategy`, then bin 15min (vectorized).

    Note: Prior to detector firing (`flag == False`), faulted raw data passes unchanged!
    """
    mat = df_day[ALL_CHANNELS].to_numpy(dtype=float)
    fl_mat = flag_df[ALL_CHANNELS].to_numpy(dtype=bool)
    ch_to_i = {c: i for i, c in enumerate(ALL_CHANNELS)}

    if strategy == "none":
        out_mat = mat.copy()
    elif strategy in ("paired_fallback", "switch_own_app"):
        out_mat = mat.copy()
        for _, ca, cb in PAIR_TUPLES:
            ia, ib = ch_to_i[ca], ch_to_i[cb]
            va, vb = mat[:, ia], mat[:, ib]
            fa, fb = fl_mat[:, ia], fl_mat[:, ib]
            out_mat[:, ia] = np.where(~fa, va, np.where(~fb, vb, np.nan))
            out_mat[:, ib] = np.where(~fb, vb, np.where(~fa, va, np.nan))
    elif strategy == "last_known_good":
        valid = (~fl_mat) & np.isfinite(mat)
        out_mat = pd.DataFrame(np.where(valid, mat, np.nan), columns=ALL_CHANNELS).ffill().to_numpy(dtype=float)
    elif strategy == "switch_tod_profile":
        out_mat = np.where(fl_mat, np.nan, mat)
    else:
        raise ValueError(f"Unknown fallback strategy: {strategy}")

    # Add approach-pair means obeying dual-camera NaN rule (0.5*(a+b) when both finite, else NaN)
    app_mats = []
    app_names = []
    for app, ca, cb in PAIR_TUPLES:
        ia, ib = ch_to_i[ca], ch_to_i[cb]
        va, vb = out_mat[:, ia], out_mat[:, ib]
        app_mats.append(np.where(np.isfinite(va) & np.isfinite(vb), 0.5 * (va + vb), np.nan))
        app_names.append(app)
    full_mat = np.column_stack([out_mat] + app_mats)
    df_c = pd.DataFrame(full_mat, index=df_day.index, columns=ALL_CHANNELS + app_names)

    # 15-min resampling (vectorized: strict >=450/900 valid readings policy for faulted strategies)
    if strategy == "none":
        return df_c.resample("15min").mean().between_time("07:00", "21:45")
    res = df_c.resample("15min")
    return res.mean().where(res.count() >= 450).between_time("07:00", "21:45")


def build_features_preserve_nan(
    df_15m_all: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    feature_cols: List[str],
) -> pd.DataFrame:
    """Build engineered features on continuous 15-min calendar grid WITHOUT raising on NaNs."""
    cols_needed = ALL_CHANNELS + ["Approach1_Queue", "Approach1_Stop", "Approach2_Queue", "Approach2_Stop", "Approach3_Queue", "Approach3_Stop"]
    full_grid = pd.date_range(df_15m_all.index.min(), df_15m_all.index.max(), freq="15min", name="datetime")
    df_grid = df_15m_all[cols_needed].sort_index().reindex(full_grid)
    feat_data: Dict[str, Any] = {}
    base_chs = ALL_CHANNELS + ["Approach1_Queue", "Approach1_Stop", "Approach2_Queue", "Approach2_Stop", "Approach3_Queue", "Approach3_Stop"]
    for ch in base_chs:
        for k in range(5):
            feat_data[f"{ch}_lag{k}"] = df_grid[ch] if k == 0 else df_grid[ch].shift(k)
    shifted_y = df_grid["Approach1_Queue"].shift(1)
    for w in (4, 8):
        r = shifted_y.rolling(window=w, min_periods=w)
        feat_data[f"Approach1_Queue_roll_mean_{w}"] = r.mean()
        feat_data[f"Approach1_Queue_roll_std_{w}"] = r.std()
    mod = df_grid.index.hour * 60 + df_grid.index.minute
    dow = df_grid.index.day_of_week
    feat_data["time_sin"] = np.sin(2 * np.pi * mod / 1440.0)
    feat_data["time_cos"] = np.cos(2 * np.pi * mod / 1440.0)
    feat_data["day_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat_data["day_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return pd.DataFrame(feat_data, index=full_grid).loc[target_index, feature_cols]


def _fit_one_xgb_family_worker(args: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    """Top-level worker to fit one Protocol X XGBoost family (CV selection + 5 folds + 34d refit)."""
    fam_name, feat_tv_src, cols, tv_df, folds, xgb_grid, search_seed, seeds = args
    win_tis, trial_scores = [], {ti: [] for ti in range(len(xgb_grid))}
    fold_models: Dict[int, Dict[int, List[xgb.XGBRegressor]]] = {}
    for f in folds:
        X_itr = _slice_by_dates(feat_tv_src, f.inner_train_dates)[cols]
        y_itr = _slice_by_dates(tv_df, f.inner_train_dates)
        X_iva = _slice_by_dates(feat_tv_src, f.inner_val_dates)[cols]
        y_iva = _slice_by_dates(tv_df, f.inner_val_dates)[HORIZONS].to_numpy(float)
        best_ti, best_mae = 0, float("inf")
        for ti, hp in enumerate(xgb_grid):
            preds = np.zeros_like(y_iva)
            for hi, hc in enumerate(HORIZONS):
                m = xgb.XGBRegressor(random_state=search_seed, n_jobs=1, **hp)
                m.fit(X_itr, y_itr[hc])
                preds[:, hi] = m.predict(X_iva)
            mae = float(np.mean(np.abs(y_iva - preds)))
            trial_scores[ti].append(mae)
            if mae < best_mae:
                best_mae, best_ti = mae, ti
        win_tis.append(best_ti)
        hp_f = xgb_grid[best_ti]
        X_ftr = _slice_by_dates(feat_tv_src, f.train_dates)[cols]
        y_ftr = _slice_by_dates(tv_df, f.train_dates)
        fold_models[f.fold_id] = {}
        for s in seeds:
            fold_models[f.fold_id][s] = [
                xgb.XGBRegressor(random_state=s, n_jobs=1, **hp_f).fit(X_ftr, y_ftr[hc])
                for hc in HORIZONS
            ]
    modal_ti = sorted(Counter(win_tis).items(), key=lambda kv: (-kv[1], float(np.mean(trial_scores[kv[0]])), kv[0]))[0][0]
    hp_tv = xgb_grid[modal_ti]
    X_tv = feat_tv_src.loc[tv_df.index, cols]
    tv_models = {
        s: [xgb.XGBRegressor(random_state=s, n_jobs=1, **hp_tv).fit(X_tv, tv_df[hc]) for hc in HORIZONS]
        for s in seeds
    }
    return fam_name, {"fold_models": fold_models, "tv_models": tv_models}


def _plan_sha256(plan: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode("utf-8")).hexdigest()


def _atomic_joblib_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    joblib.dump(obj, tmp, compress=0)
    os.replace(tmp, path)


def _fit_clean_models(
    cfg: Dict[str, Any],
    plan: Dict[str, Any],
    folds: List[BlockedCVFold],
    tv_df: pd.DataFrame,
    df_interim_tv: pd.DataFrame,
    df_interim_all: pd.DataFrame,
    test_df: pd.DataFrame,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fit or load Protocol X clean XGBoost_6Cam, XGBoost_Exp_A_App1, XGBoost_Exp_B_App1_App2, and TimeOfDay_Profile ONCE."""
    p_sha = _plan_sha256(plan)
    c_path = cache_path or (PROJECT_ROOT / "artifacts" / "v5_cache" / "clean_model_store.joblib")
    if c_path.exists():
        cached = joblib.load(c_path)
        if isinstance(cached, dict) and cached.get("plan_sha256") == p_sha and "model_store" in cached:
            print(f"[Part F] Loaded cached fault-free Protocol X models from {c_path}", flush=True)
            return cached["model_store"]

    seeds = [int(s) for s in plan["seeds"]]
    search_seed = int(plan["search_sampler_seed"])
    xgb_grid = sample_random_search_spaces(n_trials=int(plan["n_random_search_trials"]), sampler_seed=search_seed)["XGBoost"]
    feat_6cam_cols = get_xgb_6cam_feature_cols()
    ablation = get_ablation_feature_sets()
    exp_a_cols = ablation["Exp_A_Approach1"]
    exp_b_cols = ablation["Exp_B_App1_App2"]

    feat_tv_6cam = build_6cam_engineered_table(df_interim_tv, tv_df.index)

    model_store: Dict[str, Any] = {
        "folds": {}, "tv_34d": {},
        "feat_6cam_cols": feat_6cam_cols, "exp_a_cols": exp_a_cols, "exp_b_cols": exp_b_cols,
    }

    print("[Part F] Training fault-free Protocol X models once in parallel (6Cam, Exp_A, Exp_B, TimeOfDay)...", flush=True)
    t_fit0 = time.perf_counter()
    tasks = [
        ("6cam", feat_tv_6cam, feat_6cam_cols, tv_df, folds, xgb_grid, search_seed, seeds),
        ("exp_a", tv_df, exp_a_cols, tv_df, folds, xgb_grid, search_seed, seeds),
        ("exp_b", tv_df, exp_b_cols, tv_df, folds, xgb_grid, search_seed, seeds),
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        fam_results = dict(pool.map(_fit_one_xgb_family_worker, tasks))
    m_6cam, m_expa, m_expb = fam_results["6cam"], fam_results["exp_a"], fam_results["exp_b"]
    print(f"[Part F] Clean 3-family XGBoost fits finished in {time.perf_counter() - t_fit0:.1f}s", flush=True)

    for f in folds:
        tod_f = TimeOfDayProfileModel().fit(_slice_by_dates(tv_df, f.train_dates))
        model_store["folds"][f.fold_id] = {
            "6cam": m_6cam["fold_models"][f.fold_id],
            "exp_a": m_expa["fold_models"][f.fold_id],
            "exp_b": m_expb["fold_models"][f.fold_id],
            "tod": tod_f,
        }
    model_store["tv_34d"] = {
        "6cam": m_6cam["tv_models"],
        "exp_a": m_expa["tv_models"],
        "exp_b": m_expb["tv_models"],
        "tod": TimeOfDayProfileModel().fit(tv_df),
    }
    _atomic_joblib_dump({"plan_sha256": p_sha, "model_store": model_store}, c_path)
    print(f"[Part F] Saved clean model store -> {c_path}", flush=True)
    return model_store


def _predict_ensemble_xgb(
    models_by_seed: Dict[int, List[xgb.XGBRegressor]],
    X_df: pd.DataFrame,
) -> np.ndarray:
    """Predict 5-seed ensemble (N, 4); rows containing NaNs propagate NaN cleanly."""
    nan_mask = X_df.isna().any(axis=1).to_numpy()
    out = np.full((len(X_df), 4), np.nan, dtype=float)
    valid_pos = ~nan_mask
    if not valid_pos.any():
        return out
    Xv = X_df.loc[valid_pos]
    acc = np.zeros((int(valid_pos.sum()), 4), dtype=float)
    for s, ests in models_by_seed.items():
        for hi, est in enumerate(ests):
            acc[:, hi] += est.predict(Xv)
    out[valid_pos] = acc / float(len(models_by_seed))
    return out


def _evaluate_strategy_on_days(
    df_15m_eval_days: pd.DataFrame,
    df_interim_clean_all: pd.DataFrame,
    eval_dates: Tuple[str, ...],
    fold_lookup: Dict[str, int],
    model_store: Dict[str, Any],
    strategy: str,
    y_true_df: pd.DataFrame,
    use_34d_refit: bool = False,
) -> Tuple[pd.DataFrame, float]:
    """Assemble features from mitigated 15-min bins on `eval_dates` and predict without zero-filling."""
    # Splice mitigated evaluation days onto clean interim background
    bg = df_interim_clean_all.copy()
    mask_eval = bg.index.strftime("%Y-%m-%d").isin(set(eval_dates))
    bg_non = bg[~mask_eval]
    df_15m_spliced = pd.concat([bg_non, df_15m_eval_days[bg_non.columns]]).sort_index()

    eval_origins = y_true_df[y_true_df.index.strftime("%Y-%m-%d").isin(set(eval_dates))].index
    all_req_cols = sorted(set(model_store["feat_6cam_cols"]) | set(model_store["exp_a_cols"]))
    X_all = build_features_preserve_nan(df_15m_spliced, eval_origins, all_req_cols)

    preds = np.full((len(eval_origins), 4), np.nan, dtype=float)
    n_routed_profile = 0

    groups = [("34d", eval_origins)] if use_34d_refit else [
        (fid, eval_origins[eval_origins.strftime("%Y-%m-%d").map(fold_lookup) == fid])
        for fid in sorted(set(fold_lookup.values()))
    ]

    pos_map = {ts: i for i, ts in enumerate(eval_origins)}
    for key, grp_idx in groups:
        if len(grp_idx) == 0:
            continue
        ms = model_store["tv_34d"] if use_34d_refit else model_store["folds"][key]
        idx_arr = [pos_map[ts] for ts in grp_idx]
        tod_preds = ms["tod"].predict(grp_idx)

        if strategy in ("none", "paired_fallback", "last_known_good"):
            Xg = X_all.loc[grp_idx, model_store["feat_6cam_cols"]]
            p = _predict_ensemble_xgb(ms["6cam"], Xg)
        elif strategy == "switch_own_app":
            Xg_6 = X_all.loc[grp_idx, model_store["feat_6cam_cols"]]
            Xg_a = X_all.loc[grp_idx, model_store["exp_a_cols"]]
            p = _predict_ensemble_xgb(ms["6cam"], Xg_6)
            # Whenever Approach 2 or 3 has NaNs while Approach 1 (Exp_A) is complete, switch cleanly to Exp_A!
            need_a = np.isnan(p[:, 0]) & (~Xg_a.isna().any(axis=1).to_numpy())
            if need_a.any():
                p[need_a] = _predict_ensemble_xgb(ms["exp_a"], Xg_a.loc[need_a])
        elif strategy == "switch_tod_profile":
            Xg = X_all.loc[grp_idx, model_store["feat_6cam_cols"]]
            p = _predict_ensemble_xgb(ms["6cam"], Xg)
        else:
            raise ValueError(strategy)

        # Dual/all-camera outages yielding NaN must be routed to causal TimeOfDay_Profile (never zero-filled)
        nan_rows = np.isnan(p).any(axis=1)
        if nan_rows.any():
            n_routed_profile += int(nan_rows.sum())
            p[nan_rows] = tod_preds[nan_rows]
        preds[idx_arr] = p

    y_mat = y_true_df.loc[eval_origins, HORIZONS].to_numpy(float)
    rows = []
    for hi, hc in enumerate(HORIZONS):
        rows.append(pd.DataFrame({
            "timestamp": eval_origins,
            "date": eval_origins.strftime("%Y-%m-%d"),
            "horizon": hc,
            "horizon_min": HORIZON_MINUTES[hc],
            "y_true": y_mat[:, hi],
            "y_pred": preds[:, hi],
        }))
    return pd.concat(rows, ignore_index=True), n_routed_profile / max(1, len(eval_origins))


_WORKER_CTX: Optional[Dict[str, Any]] = None


def _init_cell_worker(ctx_path_str: str) -> None:
    global _WORKER_CTX
    _WORKER_CTX = joblib.load(ctx_path_str)


def _eval_one_cell_payload(cell: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one fractional grid cell across OOF_20d and Clean_3d using preloaded read-only `ctx`."""
    cidx = cell["condition_idx"]
    ft, dur, onset, sc = cell["fault_type"], cell["duration"], cell["onset"], cell["scope"]
    target_chs = scope_channels(sc)
    det_names = ctx["det_names"]
    strategies = ctx["strategies"]
    raw_cache = ctx["raw_cache"]
    calibs = ctx["calibs"]
    oof_fold_lookup = ctx["oof_fold_lookup"]
    df_interim_all = ctx["df_interim_all"]
    model_store = ctx["model_store"]
    y_all_df = ctx["y_all_df"]

    det_perf_rows: List[Dict[str, Any]] = []
    strat_eval_rows: List[Dict[str, Any]] = []
    strat_day_records: List[pd.DataFrame] = []

    for scope_lbl, dates_t, ctrl_p, refit_fl in [
        ("OOF_20d", ctx["oof_20_dates"], ctx["ctrl_oof_preds"], False),
        ("Clean_3d", ctx["clean_3_dates"], ctx["ctrl_c3_preds"], True),
    ]:
        injected_days: Dict[str, pd.DataFrame] = {}
        span_bounds: Dict[str, Tuple[int, int]] = {}
        flags_by_det: Dict[str, Dict[str, pd.DataFrame]] = {dn: {} for dn in det_names}

        for d_idx, d in enumerate(dates_t):
            cal = calibs["Train_28d"] if refit_fl else calibs[oof_fold_lookup[d]]
            seed = 42000 + 100 * cidx + d_idx
            df_inj, s_pos, e_pos = inject_raw_fault(raw_cache[d], ft, dur, onset, sc, cal["sigma_1s"], seed)
            injected_days[d] = df_inj
            span_bounds[d] = (s_pos, e_pos)
            det_res = run_detectors_on_day(df_inj, cal)
            for dn in det_names:
                flags_by_det[dn][d] = det_res[dn]

        for dn in det_names:
            detected_events, total_events, delays = 0, 0, []
            for d in dates_t:
                s_pos, e_pos = span_bounds[d]
                f_df = flags_by_det[dn][d]
                for ch in target_chs:
                    total_events += 1
                    sub_flag = f_df[ch].to_numpy(dtype=bool)[s_pos:e_pos]
                    if sub_flag.any():
                        detected_events += 1
                        delays.append(int(np.flatnonzero(sub_flag)[0]))
            med_del = float(np.median(delays)) if delays else float("nan")
            iqr_del = float(np.percentile(delays, 75) - np.percentile(delays, 25)) if delays else float("nan")
            det_perf_rows.append({
                "condition_idx": cidx, "eval_scope": scope_lbl,
                "fault_type": ft, "duration": dur, "onset": onset, "scope": sc,
                "detector": dn,
                "detection_rate": detected_events / max(1, total_events),
                "detected_events": detected_events, "total_events": total_events,
                "median_delay_sec": med_del, "iqr_delay_sec": iqr_del,
                "delay_equal_threshold_by_construction": bool(dn == "D1_run_length" and ft == "freeze"),
            })

        # Precompute none & shared paired_fallback mitigation 15-min frames
        mit_cache: Dict[str, pd.DataFrame] = {}
        for st in strategies:
            if st == "none":
                mit_frames = []
                for d in dates_t:
                    dfd = injected_days[d]
                    app_cols = {app: 0.5 * (dfd[ca].to_numpy(dtype=float) + dfd[cb].to_numpy(dtype=float)) for app, ca, cb in PAIR_TUPLES}
                    df_full = pd.concat([dfd, pd.DataFrame(app_cols, index=dfd.index)], axis=1)
                    mit_frames.append(df_full.resample("15min").mean().between_time("07:00", "21:45"))
                mit_15m = pd.concat(mit_frames).sort_index()
            elif st in ("paired_fallback", "switch_own_app"):
                if "paired_shared" not in mit_cache:
                    mit_cache["paired_shared"] = pd.concat([
                        apply_causal_channel_mitigation(injected_days[d], flags_by_det["OR_Combo"][d], "paired_fallback")
                        for d in dates_t
                    ]).sort_index()
                mit_15m = mit_cache["paired_shared"]
            else:
                mit_15m = pd.concat([
                    apply_causal_channel_mitigation(injected_days[d], flags_by_det["OR_Combo"][d], st)
                    for d in dates_t
                ]).sort_index()

            p_st, routed_frac = _evaluate_strategy_on_days(
                mit_15m, df_interim_all, dates_t, oof_fold_lookup, model_store, st, y_all_df, use_34d_refit=refit_fl
            )
            p_st["condition_idx"] = cidx
            p_st["eval_scope"] = scope_lbl
            p_st["fault_type"] = ft
            p_st["duration"] = dur
            p_st["onset"] = onset
            p_st["scope"] = sc
            p_st["strategy"] = st
            strat_day_records.append(p_st)

            mae_c = float(np.mean(np.abs(ctrl_p["y_true"] - ctrl_p["y_pred"])))
            mae_s = float(np.mean(np.abs(p_st["y_true"] - p_st["y_pred"])))
            row_summary = {
                "condition_idx": cidx, "eval_scope": scope_lbl,
                "fault_type": ft, "duration": dur, "onset": onset, "scope": sc,
                "strategy": st, "mae_control": mae_c, "mae_strategy": mae_s,
                "degradation_vs_control": mae_s - mae_c,
                "routed_profile_frac": routed_frac,
            }
            for h_col in HORIZONS:
                hs = p_st[p_st["horizon"] == h_col]
                hc = ctrl_p[ctrl_p["horizon"] == h_col]
                row_summary[f"mae_{HORIZON_MINUTES[h_col]}m"] = float(np.mean(np.abs(hs["y_true"] - hs["y_pred"])))
                row_summary[f"deg_{HORIZON_MINUTES[h_col]}m"] = row_summary[f"mae_{HORIZON_MINUTES[h_col]}m"] - float(np.mean(np.abs(hc["y_true"] - hc["y_pred"])))
            strat_eval_rows.append(row_summary)

    return {
        "plan_sha256": ctx["plan_sha256"],
        "condition_idx": cidx,
        "det_perf_rows": det_perf_rows,
        "strat_eval_rows": strat_eval_rows,
        "strat_day_records": strat_day_records,
    }


def _run_cell_worker_task(args: Tuple[Dict[str, Any], str]) -> Tuple[int, float, str]:
    cell, ckpt_path_str = args
    t0 = time.perf_counter()
    assert _WORKER_CTX is not None
    payload = _eval_one_cell_payload(cell, _WORKER_CTX)
    _atomic_joblib_dump(payload, Path(ckpt_path_str))
    return int(cell["condition_idx"]), time.perf_counter() - t0, f"{cell['fault_type']}/{cell['duration']}/{cell['scope']}"


def run_part_f(
    config_path: Path = DEFAULT_CONFIG_PATH,
    plan_path: Path = DEFAULT_PLAN_V4_PATH,
    out_dir: Optional[Path] = None,
    workers: int = 4,
) -> Dict[str, Any]:
    """Execute Part F (F1-F7) end-to-end with caching, vectorized detectors, and per-cell checkpoints."""
    t_run0 = time.perf_counter()
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    p_sha = _plan_sha256(plan)
    res_dir = out_dir or (PROJECT_ROOT / "results" / "fault_injection")
    res_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = PROJECT_ROOT / "artifacts" / "v5_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = res_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    proc_dir = _resolve_processed_dir(cfg)
    data_cfg = cfg["data"]
    train_df = pd.read_parquet(proc_dir / data_cfg["train_filename"]).sort_index()
    test_df = pd.read_parquet(proc_dir / data_cfg["test_filename"]).sort_index()
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)

    cv_cfg = cfg["model_selection"]["cv"]
    folds = generate_expanding_blocked_folds(
        tv_df, n_folds=int(cv_cfg["n_folds"]), val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]), inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]), excluded_dates=test_dates,
    )

    train_28_dates = tuple(sorted(train_df.index.strftime("%Y-%m-%d").unique()))
    oof_fold_lookup = {d: f.fold_id for f in folds for d in f.val_dates}
    oof_20_dates = tuple(sorted(oof_fold_lookup.keys()))
    clean_3_dates = tuple(CLEAN_DATES)
    raw_dir = PROJECT_ROOT / cfg["data"]["external_dir"]

    needed_dates = set(train_28_dates) | set(oof_20_dates) | set(clean_3_dates) | {"2020-12-08"}
    raw_cache_path = cache_dir / "raw_cache_32d.joblib"
    if raw_cache_path.exists():
        raw_cache = joblib.load(raw_cache_path)
    else:
        raw_cache = load_raw_days_cache(raw_dir, needed_dates)
        _atomic_joblib_dump(raw_cache, raw_cache_path)

    # 1. Calibrate detectors strictly on Train days only (zero overlap with evaluation days)
    calibs_path = cache_dir / "v5_calibs.joblib"
    calibs: Optional[Dict[Any, Dict[str, Any]]] = None
    if calibs_path.exists():
        c_obj = joblib.load(calibs_path)
        if isinstance(c_obj, dict) and c_obj.get("plan_sha256") == p_sha and "calibs" in c_obj:
            calibs = c_obj["calibs"]
    if calibs is None:
        calibs = {}
        for f in folds:
            calibs[f.fold_id] = calibrate_detectors_on_train(
                raw_cache, f.train_dates, f.val_dates, label=f"Fold_{f.fold_id}_train"
            )
        calibs["Train_28d"] = calibrate_detectors_on_train(
            raw_cache, train_28_dates, clean_3_dates + ("2020-12-08",), label="Train_28d"
        )
        _atomic_joblib_dump({"plan_sha256": p_sha, "calibs": calibs}, calibs_path)

    calib_rows = []
    for k, c in calibs.items():
        calib_rows.append({
            "calibration_scope": str(k),
            "n_calib_days": c["n_calib_days"],
            "first_calib_day": c["calib_dates"][0],
            "last_calib_day": c["calib_dates"][-1],
            "tau_lo_d3": c["tau_lo"],
            "tau_hi_d3": c["tau_hi"],
            "tau_pair_d4": c["tau_pair"],
            "k_zero_cam1": c["k_zero_cal"]["QueueDensity1"],
            "sigma_1s_cam1": c["sigma_1s"]["QueueDensity1"],
            "d1_train_fa_rate": c["d1_train_fa_rate"],
        })
    pd.DataFrame(calib_rows).to_csv(res_dir / "detector_calibration_thresholds.csv", index=False)

    # 2. Train fault-free models once & cache to disk (Constraint 6)
    model_store = _fit_clean_models(cfg, plan, folds, tv_df, df_interim_tv, df_interim_all, test_df, cache_path=cache_dir / "clean_model_store.joblib")

    # 3. Clean fault-free controls + Detector false-alarm & MAE cost evaluation (F6)
    control_15m_oof = pd.concat([
        df_interim_tv[df_interim_tv.index.strftime("%Y-%m-%d").isin(set(oof_20_dates))]
    ]).sort_index()
    control_15m_clean3 = df_interim_all[df_interim_all.index.strftime("%Y-%m-%d").isin(set(clean_3_dates))].sort_index()
    y_all_df = pd.concat([tv_df[HORIZONS], test_df[HORIZONS]]).sort_index()

    ctrl_oof_preds, _ = _evaluate_strategy_on_days(control_15m_oof, df_interim_all, oof_20_dates, oof_fold_lookup, model_store, "none", y_all_df, use_34d_refit=False)
    ctrl_c3_preds, _ = _evaluate_strategy_on_days(control_15m_clean3, df_interim_all, clean_3_dates, {}, model_store, "none", y_all_df, use_34d_refit=True)

    fa_rows = []
    det_names = ["D1_run_length", "D2_range_zero", "D3_rolling_var", "D4_pair_divergence", "OR_Combo"]
    strategies = plan["part_f_fault_injection"]["fallback_strategies"]

    ctrl_flags_oof: Dict[str, Dict[str, pd.DataFrame]] = {dn: {} for dn in det_names}
    ctrl_flags_c3: Dict[str, Dict[str, pd.DataFrame]] = {dn: {} for dn in det_names}
    for d in oof_20_dates:
        res_d = run_detectors_on_day(raw_cache[d], calibs[oof_fold_lookup[d]])
        for dn in det_names:
            ctrl_flags_oof[dn][d] = res_d[dn]
    for d in clean_3_dates:
        res_d = run_detectors_on_day(raw_cache[d], calibs["Train_28d"])
        for dn in det_names:
            ctrl_flags_c3[dn][d] = res_d[dn]

    for dn in det_names:
        for scope_lbl, dates_t, flags_dict in [
            ("OOF_20d", oof_20_dates, ctrl_flags_oof[dn]),
            ("Clean_3d", clean_3_dates, ctrl_flags_c3[dn]),
        ]:
            fa_cam_days = sum(int(flags_dict[d][c].any()) for d in dates_t for c in ALL_CHANNELS)
            fa_rate = fa_cam_days / (len(dates_t) * len(ALL_CHANNELS))
            fa_rows.append({
                "detector": dn, "eval_scope": scope_lbl, "n_days": len(dates_t),
                "fa_camera_days": fa_cam_days, "fa_rate_per_cam_day": fa_rate,
                "strategy_cost_mae_diff": 0.0,
            })

    fa_cost_rows = []
    fa_mit_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    for st in strategies:
        if st == "none":
            continue
        if st in ("paired_fallback", "switch_own_app") and "paired_shared" in fa_mit_cache:
            mit_oof, mit_c3 = fa_mit_cache["paired_shared"]
        else:
            mit_oof = pd.concat([apply_causal_channel_mitigation(raw_cache[d], ctrl_flags_oof["OR_Combo"][d], st) for d in oof_20_dates])
            mit_c3 = pd.concat([apply_causal_channel_mitigation(raw_cache[d], ctrl_flags_c3["OR_Combo"][d], st) for d in clean_3_dates])
            if st in ("paired_fallback", "switch_own_app"):
                fa_mit_cache["paired_shared"] = (mit_oof, mit_c3)
        p_oof, routed_oof = _evaluate_strategy_on_days(mit_oof, df_interim_all, oof_20_dates, oof_fold_lookup, model_store, st, y_all_df, False)
        p_c3, routed_c3 = _evaluate_strategy_on_days(mit_c3, df_interim_all, clean_3_dates, {}, model_store, st, y_all_df, True)
        for scope_lbl, p_st, ctrl_p, rt in [("OOF_20d", p_oof, ctrl_oof_preds, routed_oof), ("Clean_3d", p_c3, ctrl_c3_preds, routed_c3)]:
            mae_c = float(np.mean(np.abs(ctrl_p["y_true"] - ctrl_p["y_pred"])))
            mae_f = float(np.mean(np.abs(p_st["y_true"] - p_st["y_pred"])))
            fa_cost_rows.append({
                "eval_scope": scope_lbl, "strategy": st, "mae_control": mae_c,
                "mae_control_with_or_detector": mae_f, "false_alarm_mae_cost": mae_f - mae_c,
                "routed_profile_frac": rt,
            })
    pd.DataFrame(fa_rows).to_csv(res_dir / "detector_false_alarms.csv", index=False)
    pd.DataFrame(fa_cost_rows).to_csv(res_dir / "false_alarm_mae_cost.csv", index=False)

    # 4. Run 54-cell fractional synthetic fault injection with checkpoints + parallel CPU workers
    grid = build_f2_fractional_grid()
    cell_results: Dict[int, Dict[str, Any]] = {}
    pending_tasks: List[Tuple[Dict[str, Any], str]] = []
    for cell in grid:
        cidx = cell["condition_idx"]
        ckpt_path = ckpt_dir / f"cell_{cidx:02d}.joblib"
        loaded_ok = False
        if ckpt_path.exists():
            try:
                obj = joblib.load(ckpt_path)
                if isinstance(obj, dict) and obj.get("plan_sha256") == p_sha and obj.get("condition_idx") == cidx:
                    cell_results[cidx] = obj
                    loaded_ok = True
            except Exception:
                loaded_ok = False
        if not loaded_ok:
            pending_tasks.append((cell, str(ckpt_path)))

    print(
        f"[Part F] Fractional 54-cell status: {len(cell_results)} resumed from checkpoint, {len(pending_tasks)} remaining (workers={workers}).",
        flush=True,
    )
    if pending_tasks:
        ctx_payload = {
            "plan_sha256": p_sha,
            "raw_cache": raw_cache,
            "calibs": calibs,
            "model_store": model_store,
            "df_interim_all": df_interim_all,
            "y_all_df": y_all_df,
            "oof_20_dates": oof_20_dates,
            "clean_3_dates": clean_3_dates,
            "oof_fold_lookup": oof_fold_lookup,
            "ctrl_oof_preds": ctrl_oof_preds,
            "ctrl_c3_preds": ctrl_c3_preds,
            "det_names": det_names,
            "strategies": strategies,
        }
        ctx_path = cache_dir / "worker_ctx.joblib"
        _atomic_joblib_dump(ctx_payload, ctx_path)
        t_grid0 = time.perf_counter()
        n_done_run = 0
        if workers <= 1:
            _init_cell_worker(str(ctx_path))
            for task in pending_tasks:
                cidx, dt, desc = _run_cell_worker_task(task)
                cell_results[cidx] = joblib.load(task[1])
                n_done_run += 1
                el = time.perf_counter() - t_grid0
                eta = (el / n_done_run) * (len(pending_tasks) - n_done_run)
                print(f"[Part F] Cell {len(cell_results):02d}/54 (#{cidx:02d} {desc}) {dt:.2f}s | elapsed={el:.1f}s | ETA={eta:.1f}s", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_cell_worker, initargs=(str(ctx_path),)) as pool:
                futs = {pool.submit(_run_cell_worker_task, t): t for t in pending_tasks}
                for fut in as_completed(futs):
                    t = futs[fut]
                    cidx, dt, desc = fut.result()
                    cell_results[cidx] = joblib.load(t[1])
                    n_done_run += 1
                    el = time.perf_counter() - t_grid0
                    eta = (el / n_done_run) * (len(pending_tasks) - n_done_run)
                    print(f"[Part F] Cell {len(cell_results):02d}/54 (#{cidx:02d} {desc}) {dt:.2f}s | elapsed={el:.1f}s | ETA={eta:.1f}s", flush=True)

    det_perf_rows = []
    strat_eval_rows = []
    strat_day_records = []
    for cell in grid:
        res_c = cell_results[cell["condition_idx"]]
        det_perf_rows.extend(res_c["det_perf_rows"])
        strat_eval_rows.extend(res_c["strat_eval_rows"])
        strat_day_records.extend(res_c["strat_day_records"])

    det_perf_df = pd.DataFrame(det_perf_rows)
    det_perf_df.to_csv(res_dir / "detector_performance.csv", index=False)

    strat_summary_df = pd.DataFrame(strat_eval_rows)
    # Compute recovery fraction relative to 'none' cleanly, flagging zero-degradation cases
    none_map = strat_summary_df[strat_summary_df["strategy"] == "none"].set_index(["condition_idx", "eval_scope"])["mae_strategy"].to_dict()
    rec_vals, undef_flags = [], []
    for _, r in strat_summary_df.iterrows():
        mae_n = none_map[(r["condition_idx"], r["eval_scope"])]
        denom = mae_n - r["mae_control"]
        if denom <= 1e-6:
            rec_vals.append(float("nan"))
            undef_flags.append(True)
        else:
            rec_vals.append(float(np.clip((mae_n - r["mae_strategy"]) / denom, -2.0, 2.0)))
            undef_flags.append(False)
    strat_summary_df["mae_none"] = [none_map[(r["condition_idx"], r["eval_scope"])] for _, r in strat_summary_df.iterrows()]
    strat_summary_df["recovery_fraction"] = rec_vals
    strat_summary_df["recovery_undefined_no_deg"] = undef_flags
    strat_summary_df.to_csv(res_dir / "fallback_condition_metrics.csv", index=False)

    # 5. Pre-registered Holm day-block inference on OOF_20d aggregated by fault_type x scope (and overall)
    all_preds_f = pd.concat(strat_day_records, ignore_index=True)
    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])

    pre_pairs = [
        ("paired_fallback", "none"),
        ("last_known_good", "none"),
        ("switch_own_app", "none"),
        ("switch_tod_profile", "none"),
        ("paired_fallback", "last_known_good"),
        ("paired_fallback", "switch_own_app"),
    ]
    inf_rows: List[Dict[str, Any]] = []
    # Aggregate abs error per (eval_scope, fault_type_or_ALL, date, strategy)
    oof_f = all_preds_f[all_preds_f["eval_scope"] == "OOF_20d"].copy()
    oof_f["abs_err"] = np.abs(oof_f["y_true"] - oof_f["y_pred"])
    ctrl_oof_err = ctrl_oof_preds.copy()
    ctrl_oof_err["abs_err"] = np.abs(ctrl_oof_err["y_true"] - ctrl_oof_err["y_pred"])
    ctrl_day_mean = ctrl_oof_err.groupby("date")["abs_err"].agg(["sum", "count"])

    group_defs = [("ALL_FAULTS", oof_f)] + [(ft, oof_f[oof_f["fault_type"] == ft]) for ft in FAULT_TYPES]
    for grp_lbl, df_g in group_defs:
        day_agg = df_g.groupby(["strategy", "date"])["abs_err"].agg(["sum", "count"])
        raw_ps_b, raw_ps_dm, stats_buf = [], [], []
        for s1, s2 in pre_pairs:
            d1 = day_agg.loc[s1].sort_index()
            d2 = day_agg.loc[s2].sort_index()
            assert np.array_equal(d1.index.to_numpy(), d2.index.to_numpy())
            sums1, counts1 = d1["sum"].to_numpy(float), d1["count"].to_numpy(float)
            sums2, counts2 = d2["sum"].to_numpy(float), d2["count"].to_numpy(float)
            diff_sums = sums1 - sums2
            pt_d, ci_lo, ci_hi, b_dist = day_block_bootstrap(diff_sums, counts1, n_boot=n_boot, seed=boot_seed)
            n_le = int(np.sum(b_dist <= 0.0))
            n_ge = int(np.sum(b_dist >= 0.0))
            p_b = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_boot + 1.0)))
            # Day-mean difference DM
            dm_res = diebold_mariano_hln((sums1 / counts1) - (sums2 / counts2), nw_maxlags=min(4, nw_maxlags), hln_horizon=1)
            # Recovery fraction CI for s1 vs control when s2 == 'none'
            rec_pt, rec_lo, rec_hi = float("nan"), float("nan"), float("nan")
            if s2 == "none":
                csums = ctrl_day_mean.loc[d1.index, "sum"].to_numpy(float)
                ccounts = ctrl_day_mean.loc[d1.index, "count"].to_numpy(float)
                m_c = float(csums.sum() / ccounts.sum())
                m_1 = float(sums1.sum() / counts1.sum())
                m_2 = float(sums2.sum() / counts2.sum())
                if m_2 - m_c > 1e-6:
                    rec_pt = float((m_2 - m_1) / (m_2 - m_c))
                    rng = np.random.default_rng(boot_seed)
                    idx = rng.integers(0, len(sums1), size=(n_boot, len(sums1)))
                    bm1 = sums1[idx].sum(axis=1) / counts1[idx].sum(axis=1)
                    bm2 = sums2[idx].sum(axis=1) / counts2[idx].sum(axis=1)
                    # Note ctrl has 1 condition per day vs n_conds in group -> compare day means consistently
                    bmc = (csums[idx].sum(axis=1) / ccounts[idx].sum(axis=1))
                    denom_b = bm2 - bmc
                    rec_b = np.where(denom_b > 1e-6, np.clip((bm2 - bm1) / np.maximum(denom_b, 1e-9), -2.0, 2.0), np.nan)
                    rec_lo = float(np.nanpercentile(rec_b, 2.5))
                    rec_hi = float(np.nanpercentile(rec_b, 97.5))
            raw_ps_b.append(min(1.0, p_b))
            raw_ps_dm.append(float(dm_res["p_value"]) if np.isfinite(dm_res["p_value"]) else 1.0)
            stats_buf.append((s1, s2, float(sums1.sum() / counts1.sum()), float(sums2.sum() / counts2.sum()), pt_d, ci_lo, ci_hi, p_b, rec_pt, rec_lo, rec_hi))
        hb = holm_bonferroni(raw_ps_b)
        hd = holm_bonferroni(raw_ps_dm)
        for (s1, s2, m1, m2, pt_d, ci_lo, ci_hi, p_b, rpt, rlo, rhi), phb, phd in zip(stats_buf, hb, hd):
            inf_rows.append({
                "fault_group": grp_lbl, "eval_scope": "OOF_20d", "n_days": 20,
                "strategy_1": s1, "strategy_2": s2, "mae_s1": m1, "mae_s2": m2,
                "diff_mae": pt_d, "ci_low": ci_lo, "ci_high": ci_hi,
                "raw_p_boot": p_b, "holm_p_boot_m6": phb, "holm_p_dm_m6": phd,
                "verdict": classify_verdict_v2(pt_d, ci_lo, ci_hi, phb, delta_min),
                "recovery_fraction": rpt, "recovery_ci_low": rlo, "recovery_ci_high": rhi,
            })
    pd.DataFrame(inf_rows).to_csv(res_dir / "fallback_inference_oof20d.csv", index=False)

    # 6. F7 Real Dec 08 Re-evaluation (strictly Train_28d calibrated, current best Protocol X XGBoost_6Cam + Exp_B)
    dec8_raw = raw_cache["2020-12-08"]
    dec8_flags = run_detectors_on_day(dec8_raw, calibs["Train_28d"])["OR_Combo"]
    dec8_det_summary = {
        "cam6_queue_flagged_sec": int(dec8_flags["QueueDensity6"].sum()),
        "cam6_stop_flagged_sec": int(dec8_flags["StopDensity6"].sum()),
        "cam5_queue_flagged_sec": int(dec8_flags["QueueDensity5"].sum()),
    }
    valid4_dates = ("2020-12-08", "2020-12-15", "2020-12-17", "2020-12-18")
    dec8_rows = []
    # Original (uncorrected) vs paired_fallback across Clean_3d + Dec 08 (Valid_4d) for XGBoost_6Cam & XGBoost_Exp_B
    mit_v4_paired = pd.concat([
        apply_causal_channel_mitigation(raw_cache[d], run_detectors_on_day(raw_cache[d], calibs["Train_28d"])["OR_Combo"], "paired_fallback")
        for d in valid4_dates
    ]).sort_index()
    orig_v4 = df_interim_all[df_interim_all.index.strftime("%Y-%m-%d").isin(set(valid4_dates))].sort_index()

    bg_non_v4 = df_interim_all[~df_interim_all.index.strftime("%Y-%m-%d").isin(set(valid4_dates))]
    spliced_orig = pd.concat([bg_non_v4, orig_v4[bg_non_v4.columns]]).sort_index()
    spliced_pair = pd.concat([bg_non_v4, mit_v4_paired[bg_non_v4.columns]]).sort_index()

    v4_origins = test_df[test_df.index.strftime("%Y-%m-%d").isin(set(valid4_dates))].index
    dec8_origins = test_df[test_df.index.strftime("%Y-%m-%d") == "2020-12-08"].index
    y_v4 = test_df.loc[v4_origins, HORIZONS].to_numpy(float)

    for m_key, cols, m_label in [
        ("6cam", model_store["feat_6cam_cols"], "XGBoost_6Cam (Protocol X, 68 feats)"),
        ("exp_b", model_store["exp_b_cols"], "XGBoost_Exp_B_App1_App2 (Protocol X, 28 feats)"),
    ]:
        X_orig = build_features_preserve_nan(spliced_orig, v4_origins, cols)
        X_pair = build_features_preserve_nan(spliced_pair, v4_origins, cols)
        p_orig = _predict_ensemble_xgb(model_store["tv_34d"][m_key], X_orig)
        p_pair = _predict_ensemble_xgb(model_store["tv_34d"][m_key], X_pair)
        tod_v4 = model_store["tv_34d"]["tod"].predict(v4_origins)
        nan_o, nan_p = np.isnan(p_orig).any(axis=1), np.isnan(p_pair).any(axis=1)
        if nan_o.any():
            p_orig[nan_o] = tod_v4[nan_o]
        if nan_p.any():
            p_pair[nan_p] = tod_v4[nan_p]

        for sub_name, mask_sub in [
            ("Dec_08_Only (n=1 day, origin-level caveat)", v4_origins.strftime("%Y-%m-%d") == "2020-12-08"),
            ("Valid_4_Days (n=4 days)", np.ones(len(v4_origins), dtype=bool)),
        ]:
            yo = y_v4[mask_sub]
            po = p_orig[mask_sub]
            pp = p_pair[mask_sub]
            eo = np.mean(np.abs(yo - po), axis=1)
            ep = np.mean(np.abs(yo - pp), axis=1)
            diff_o = ep - eo
            rng = np.random.default_rng(boot_seed)
            idx_b = rng.integers(0, len(diff_o), size=(n_boot, len(diff_o)))
            origin_ci = np.percentile(diff_o[idx_b].mean(axis=1), [2.5, 97.5])
            dec8_rows.append({
                "model": m_label,
                "subset": sub_name,
                "mae_original": float(np.mean(eo)),
                "mae_paired_fallback": float(np.mean(ep)),
                "diff_fallback_minus_orig": float(np.mean(ep) - np.mean(eo)),
                "origin_level_ci_low_warning_n_small": float(origin_ci[0]),
                "origin_level_ci_high_warning_n_small": float(origin_ci[1]),
                "n_origins": int(mask_sub.sum()),
                "note": "n=1 fault day (Dec 08); origin-level bootstrap is non-independent across origins.",
            })
    dec8_df_out = pd.DataFrame(dec8_rows)
    dec8_df_out["dec8_or_combo_cam6_queue_sec"] = dec8_det_summary["cam6_queue_flagged_sec"]
    dec8_df_out.to_csv(res_dir / "dec08_real_fault_reevaluation.csv", index=False)

    print(f"[Part F] Completed cleanly -> {res_dir}")
    return {
        "detector_perf": det_perf_df,
        "fallback_metrics": strat_summary_df,
        "dec08": dec8_df_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part F: Synthetic Fault Injection & Dec 08 Re-evaluation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN_V4_PATH)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_part_f(config_path=args.config, plan_path=args.plan, workers=args.workers)


if __name__ == "__main__":
    main()
