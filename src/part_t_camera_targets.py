"""
Part T: Camera-Level Targets Benchmark & Inference (RQ1a-c, T1-T5).

Evaluates 7 targets individually (Cam1..Cam6_Queue fresh under Protocol X;
Approach1_Queue reused cleanly from saved equal_protocol_predictions.parquet)
across Persistence, TimeOfDay_Profile, SARIMA, XGBoost_OwnCam (18 feats),
XGBoost_6Cam (68 feats), and LSTM_6Node_matched.

Reuses `src/equal_protocol.py`, `src/model_selection.py`,
`src/statistical_inference.py`, and `src/inference_v2.py` without duplication.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS, compute_metrics
from src.equal_protocol import (
    TimeOfDayProfileModel,
    _eval_and_format_predictions,
    _run_dl_worker,
    build_6cam_engineered_table,
    get_xgb_6cam_feature_cols,
    sample_random_search_spaces,
)
from src.inference_v2 import _compute_pair_stats, classify_verdict_v2
from src.model_selection import (
    BlockedCVFold,
    _predict_sarima_causal,
    _resolve_interim_path,
    _resolve_processed_dir,
    _slice_by_dates,
    generate_expanding_blocked_folds,
    load_train_val_only,
)
from src.stage2_6_evaluation import CLEAN_DATES
from src.stage2_8_spatial_models import CALENDAR_COLS, CAMERA_NODE_COLS, build_intraday_node_tensors
from src.statistical_inference import (
    _day_arrays_from_model_df,
    _seed_averaged_predictions,
    day_block_bootstrap,
    holm_bonferroni,
)
from src.utils import load_config

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_PLAN_V4_PATH = PROJECT_ROOT / "analysis_plan_v4.json"

CAMERA_TARGETS: List[Tuple[str, int, str]] = [
    ("Cam1_Queue", 1, "QueueDensity1"),
    ("Cam2_Queue", 2, "QueueDensity2"),
    ("Cam3_Queue", 3, "QueueDensity3"),
    ("Cam4_Queue", 4, "QueueDensity4"),
    ("Cam5_Queue", 5, "QueueDensity5"),
    ("Cam6_Queue", 6, "QueueDensity6"),
]


def get_own_cam_feature_cols(cam_idx: int) -> List[str]:
    """Return 18 own-camera engineered features: Cam{k}_{Queue,Stop} lags 0..4 + target rolling + cal."""
    lag_cols = [
        f"{ch}{cam_idx}_lag{k}"
        for ch in ("QueueDensity", "StopDensity")
        for k in range(5)
    ]
    roll_cols = [
        "Approach1_Queue_roll_mean_4",
        "Approach1_Queue_roll_std_4",
        "Approach1_Queue_roll_mean_8",
        "Approach1_Queue_roll_std_8",
    ]
    return lag_cols + roll_cols + list(CALENDAR_COLS)


def build_target_matrix(
    df_interim_all: pd.DataFrame,
    raw_col: str,
    target_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build leakage-free targets (target_h1..target_h4) for `raw_col` on `target_index`."""
    full_grid = pd.date_range(df_interim_all.index.min(), df_interim_all.index.max(), freq="15min", name="datetime")
    s_grid = df_interim_all[raw_col].sort_index().reindex(full_grid)
    t_data = {
        h_col: s_grid.shift(-steps)
        for h_col, steps in zip(HORIZONS, (1, 2, 3, 4))
    }
    out = pd.DataFrame(t_data, index=full_grid).loc[target_index]
    if out.isna().any().any():
        raise ValueError(f"NaNs encountered in target matrix for {raw_col} on canonical origins.")
    return out


def _xgb_fit_predict_4h(
    hp: Dict[str, Any],
    seed: int,
    X_tr: pd.DataFrame,
    y_tr_df: pd.DataFrame,
    X_ev: pd.DataFrame,
    n_jobs: int = 1,
) -> np.ndarray:
    preds = np.zeros((len(X_ev), len(HORIZONS)), dtype=float)
    for h_idx, h_col in enumerate(HORIZONS):
        est = xgb.XGBRegressor(random_state=int(seed), n_jobs=int(n_jobs), **hp)
        est.fit(X_tr, y_tr_df[h_col])
        preds[:, h_idx] = est.predict(X_ev)
    return preds


def _run_sarima_task(task: Dict[str, Any]) -> Tuple[str, Optional[int], np.ndarray]:
    preds = _predict_sarima_causal(
        df_interim_tv=task["df_interim_src"],
        fit_dates=task["fit_dates"],
        eval_dates=task["eval_dates"],
        eval_origins=task["eval_origins"],
        gap_dates=task.get("gap_dates", ()),
        order=task["order"],
        seasonal_order=task["seasonal_order"],
        maxiter=task["maxiter"],
    )
    return task["target_name"], task.get("fold_id"), preds


def _run_xgb_target_task(task: Dict[str, Any]) -> List[pd.DataFrame]:
    """Run Protocol X XGBoost_OwnCam and XGBoost_6Cam for one camera target."""
    target_name = task["target_name"]
    cam_idx = task["cam_idx"]
    feat_tv = task["feat_tv"]
    feat_te = task["feat_te"]
    y_tv = task["y_tv"]
    y_te = task["y_te"]
    folds: List[BlockedCVFold] = task["folds"]
    xgb_grid: List[Dict[str, Any]] = task["xgb_grid"]
    seeds: List[int] = task["seeds"]
    search_seed: int = task["search_seed"]

    own_cols = get_own_cam_feature_cols(cam_idx)
    six_cols = get_xgb_6cam_feature_cols()
    oof_idx = pd.DatetimeIndex(np.concatenate([_slice_by_dates(y_tv, f.val_dates).index.to_numpy() for f in folds]))
    oof_y_mat = np.vstack([_slice_by_dates(y_tv, f.val_dates)[HORIZONS].to_numpy(float) for f in folds])
    oof_fids = np.concatenate([np.full(len(_slice_by_dates(y_tv, f.val_dates)), f.fold_id, dtype=int) for f in folds])
    y_te_mat = y_te[HORIZONS].to_numpy(float)

    frames: List[pd.DataFrame] = []
    for m_lbl, feat_cols in [("XGBoost_OwnCam", own_cols), ("XGBoost_6Cam", six_cols)]:
        winning_trials: List[int] = []
        trial_scores: Dict[int, List[float]] = {ti: [] for ti in range(len(xgb_grid))}
        oof_by_seed: Dict[int, List[np.ndarray]] = {s: [] for s in seeds}

        for f in folds:
            y_itr = _slice_by_dates(y_tv, f.inner_train_dates)
            y_iva = _slice_by_dates(y_tv, f.inner_val_dates)
            y_ftr = _slice_by_dates(y_tv, f.train_dates)
            X_itr = _slice_by_dates(feat_tv, f.inner_train_dates)[feat_cols]
            X_iva = _slice_by_dates(feat_tv, f.inner_val_dates)[feat_cols]
            X_ftr = _slice_by_dates(feat_tv, f.train_dates)[feat_cols]
            X_fva = _slice_by_dates(feat_tv, f.val_dates)[feat_cols]

            best_ti, best_mae = 0, float("inf")
            for ti, hp in enumerate(xgb_grid):
                p_iva = _xgb_fit_predict_4h(hp, search_seed, X_itr, y_itr, X_iva, n_jobs=1)
                mae_4h = float(np.mean(np.abs(y_iva[HORIZONS].to_numpy(float) - p_iva)))
                trial_scores[ti].append(mae_4h)
                if mae_4h < best_mae:
                    best_mae, best_ti = mae_4h, ti
            winning_trials.append(best_ti)
            best_hp = xgb_grid[best_ti]
            for s in seeds:
                oof_by_seed[s].append(_xgb_fit_predict_4h(best_hp, s, X_ftr, y_ftr, X_fva, n_jobs=1))

        for s in seeds:
            df_oof = _eval_and_format_predictions(
                "Protocol_X", "OOF_CV", m_lbl, "GBDT", str(s),
                oof_idx, oof_y_mat, np.vstack(oof_by_seed[s]), oof_fids,
            )
            df_oof["target"] = target_name
            frames.append(df_oof)

        counts = Counter(winning_trials)
        final_ti = sorted(counts.items(), key=lambda kv: (-kv[1], float(np.mean(trial_scores[kv[0]])), kv[0]))[0][0]
        final_hp = xgb_grid[final_ti]
        X_tv_full = feat_tv.loc[y_tv.index, feat_cols]
        X_te_full = feat_te.loc[y_te.index, feat_cols]
        for s in seeds:
            p_te = _xgb_fit_predict_4h(final_hp, s, X_tv_full, y_tv, X_te_full, n_jobs=1)
            df_te = _eval_and_format_predictions(
                "Protocol_X", "Test", m_lbl, "GBDT", str(s),
                y_te.index, y_te_mat, p_te,
            )
            df_te["target"] = target_name
            frames.append(df_te)

    return frames


def compute_descriptive_camera_diagnostics(
    cfg: Dict[str, Any],
    df_interim_tv: pd.DataFrame,
    raw_dir: Path,
    canonical_tv_idx: pd.DatetimeIndex,
    canonical_all_idx: pd.DatetimeIndex,
) -> pd.DataFrame:
    """T4 strictly descriptive diagnostics: ACF(15,30,60m), bin SNR, and Cam1 vs Cam2 ToD corr."""
    clean_tv_dates = set(canonical_tv_idx.strftime("%Y-%m-%d").unique())
    all_dates = set(canonical_all_idx.strftime("%Y-%m-%d").unique())
    full_grid = pd.date_range(df_interim_tv.index.min(), df_interim_tv.index.max(), freq="15min")

    # Within-15min 1s variance across Train+Val raw CSVs for SNR
    within_vars: Dict[str, List[float]] = {col: [] for _, _, col in CAMERA_TARGETS}
    raw_15m_rows = []
    for fpath in sorted(raw_dir.rglob("*.csv")):
        df_r = pd.read_csv(fpath)
        dt = pd.to_datetime(df_r["EpochTime"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        dstr = dt.iloc[0].strftime("%Y-%m-%d")
        df_r = df_r.set_index(dt).sort_index()
        df_r = df_r.between_time("07:00", "21:45")
        if dstr in clean_tv_dates:
            grp_var = df_r[[c for _, _, c in CAMERA_TARGETS]].resample("15min").var().between_time("09:00", "20:45")
            for _, _, c in CAMERA_TARGETS:
                within_vars[c].extend(grp_var[c].dropna().tolist())
        if dstr in all_dates:
            r15 = df_r[["QueueDensity1", "QueueDensity2"]].resample("15min").mean().between_time("09:00", "20:45")
            r15["date"] = dstr
            raw_15m_rows.append(r15)

    # Time-of-day Cam 1 vs Cam 2 correlations on 34d Train+Val canonical bins
    tv_bins = pd.concat(raw_15m_rows)
    tv_bins_clean = tv_bins[tv_bins["date"].isin(clean_tv_dates)].copy()
    tod_specs = [
        ("all_day_09_2045", "09:00", "20:45"),
        ("morning_09_12", "09:00", "11:45"),
        ("midday_12_16", "12:00", "15:45"),
        ("evening_16_2045", "16:00", "20:45"),
    ]
    tod_corrs = {}
    for lbl, t0, t1 in tod_specs:
        sub = tv_bins_clean.between_time(t0, t1)
        tod_corrs[f"cam1_cam2_r_{lbl}"] = float(sub["QueueDensity1"].corr(sub["QueueDensity2"]))
        tod_corrs[f"cam1_cam2_n_{lbl}"] = int(len(sub))

    rows: List[Dict[str, Any]] = []
    targets_plus_app = list(CAMERA_TARGETS) + [("Approach1_Queue", 0, "Approach1_Queue")]
    for t_name, cam_idx, raw_col in targets_plus_app:
        s_grid = df_interim_tv[raw_col].sort_index().reindex(full_grid)
        s_eval = s_grid.loc[canonical_tv_idx]
        acfs = {}
        for k, mins in [(1, 15), (2, 30), (4, 60)]:
            pair_df = pd.DataFrame({"y": s_grid, "y_lag": s_grid.shift(k)}).loc[canonical_tv_idx].dropna()
            acfs[mins] = float(pair_df["y"].corr(pair_df["y_lag"]))

        bin_var = float(s_eval.var(ddof=1))
        if raw_col in within_vars and len(within_vars[raw_col]) > 0:
            w_var = float(np.mean(within_vars[raw_col]))
            snr = float(bin_var / max(w_var, 1e-12))
        else:
            # Approach1_Queue 1s within-bin variance approx via binned series NA -> compute directly
            w_var = float("nan")
            snr = float("nan")

        row = {
            "target": t_name,
            "raw_col": raw_col,
            "n_tv_origins": int(len(s_eval)),
            "tv_mean": float(s_eval.mean()),
            "tv_std": float(s_eval.std(ddof=1)),
            "bin_var_15m": bin_var,
            "mean_within_bin_var_1s": w_var,
            "snr_between_over_within": snr,
            "acf_15m": acfs[15],
            "acf_30m": acfs[30],
            "acf_60m": acfs[60],
        }
        row.update(tod_corrs)
        rows.append(row)

    # Also compute exact SNR for Approach1_Queue on Train+Val 1s files
    app1_wvars = []
    for fpath in sorted(raw_dir.rglob("*.csv")):
        df_r = pd.read_csv(fpath)
        dt = pd.to_datetime(df_r["EpochTime"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        if dt.iloc[0].strftime("%Y-%m-%d") in clean_tv_dates:
            s_a1 = 0.5 * (df_r["QueueDensity1"] + df_r["QueueDensity2"])
            s_a1.index = dt
            app1_wvars.extend(s_a1.resample("15min").var().between_time("09:00", "20:45").dropna().tolist())
    rows[-1]["mean_within_bin_var_1s"] = float(np.mean(app1_wvars))
    rows[-1]["snr_between_over_within"] = float(rows[-1]["bin_var_15m"] / max(float(np.mean(app1_wvars)), 1e-12))

    return pd.DataFrame(rows)


def _compute_skill_ci_table(
    preds_all: pd.DataFrame,
    plan: Dict[str, Any],
) -> pd.DataFrame:
    """RQ1a: Per-target, per-horizon, per-stratum skill (1 - MAE_m/MAE_ref) with 10,000-rep day-block CI + Holm."""
    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])

    rows: List[Dict[str, Any]] = []
    targets = plan["part_t_camera_targets"]["targets"]
    learned = ["SARIMA", "XGBoost_OwnCam", "XGBoost_6Cam", "LSTM_6Node_matched"]
    refs = ["Persistence", "TimeOfDay_Profile"]

    for target in targets:
        df_t = preds_all[preds_all["target"] == target]
        avg_oof = _seed_averaged_predictions(df_t, "Protocol_X", "OOF_CV")
        avg_te = _seed_averaged_predictions(df_t, "Protocol_X", "Test")
        fold_map = df_t[df_t["split_scope"] == "OOF_CV"][["timestamp", "fold_id"]].drop_duplicates()
        fold_map["timestamp"] = pd.to_datetime(fold_map["timestamp"])
        oof_f45 = avg_oof.merge(fold_map, on="timestamp", how="left")
        oof_f45 = oof_f45[oof_f45["fold_id"].isin([4, 5])].drop(columns=["fold_id"]).copy()
        comb_26d = pd.concat([avg_oof, avg_te], ignore_index=True)

        strata = [
            ("OOF_plus_Test_26d", comb_26d),
            ("OOF_Folds4_5_8d", oof_f45),
            ("Test_6d", avg_te),
            ("Clean_3d", avg_te[avg_te["date"].isin(CLEAN_DATES)].copy()),
        ]
        for s_name, df_s in strata:
            # Paired p-values across 8 comparisons (4 learned x 2 refs) on 4-horizon mean MAE for Holm m=8
            raw_ps = []
            pair_cache = {}
            for m in learned:
                for ref in refs:
                    st = _compute_pair_stats(
                        df_s[df_s["model"] == m],
                        df_s[df_s["model"] == ref],
                        n_boot, boot_seed, nw_maxlags, hln_h,
                    )
                    pair_cache[(m, ref)] = st
                    raw_ps.append(st["raw_p_boot"])
            holm_ps = dict(zip([(m, r) for m in learned for r in refs], holm_bonferroni(raw_ps)))

            # Compute overall + per-horizon skill bootstrap
            for m in learned:
                df_m = df_s[df_s["model"] == m]
                for ref in refs:
                    df_r = df_s[df_s["model"] == ref]
                    p_st = pair_cache[(m, ref)]
                    p_h = float(holm_ps[(m, ref)])
                    verdict_all = classify_verdict_v2(
                        p_st["mae_diff_m1_minus_m2"], p_st["day_boot_ci_low"], p_st["day_boot_ci_high"], p_h, delta_min
                    )

                    # Per-horizon and Mean_15_60m skill CIs
                    for h_scope in list(HORIZONS) + ["Mean_15_60m"]:
                        if h_scope == "Mean_15_60m":
                            d_m, sm_m, ct_m = _day_arrays_from_model_df(df_m)
                            d_r, sm_r, ct_r = _day_arrays_from_model_df(df_r)
                        else:
                            dm_h = df_m[df_m["horizon"] == h_scope].copy()
                            dr_h = df_r[df_r["horizon"] == h_scope].copy()
                            d_m, sm_m, ct_m = _day_arrays_from_model_df(dm_h)
                            d_r, sm_r, ct_r = _day_arrays_from_model_df(dr_h)
                        assert np.array_equal(d_m, d_r) and np.array_equal(ct_m, ct_r)
                        rng = np.random.default_rng(boot_seed)
                        idx = rng.integers(0, len(d_m), size=(n_boot, len(d_m)))
                        mae_m = sm_m.sum() / ct_m.sum()
                        mae_r = sm_r.sum() / ct_r.sum()
                        skill_pt = float(1.0 - mae_m / max(mae_r, 1e-12))
                        b_m = sm_m[idx].sum(axis=1) / ct_m[idx].sum(axis=1)
                        b_r = sm_r[idx].sum(axis=1) / ct_r[idx].sum(axis=1)
                        b_skill = 1.0 - (b_m / np.maximum(b_r, 1e-12))
                        rows.append({
                            "target": target,
                            "stratum": s_name,
                            "n_days": int(len(d_m)),
                            "model": m,
                            "ref_model": ref,
                            "horizon": h_scope,
                            "mae_model": float(mae_m),
                            "mae_ref": float(mae_r),
                            "skill": skill_pt,
                            "skill_ci_low": float(np.percentile(b_skill, 2.5)),
                            "skill_ci_high": float(np.percentile(b_skill, 97.5)),
                            "diff_mae": p_st["mae_diff_m1_minus_m2"] if h_scope == "Mean_15_60m" else float(mae_m - mae_r),
                            "holm_p_within_target_m8": p_h if h_scope == "Mean_15_60m" else float("nan"),
                            "verdict_all_horizons": verdict_all if h_scope == "Mean_15_60m" else "",
                        })
    return pd.DataFrame(rows)


def _compute_rq1b_and_rq1c(
    preds_all: pd.DataFrame,
    skill_df: pd.DataFrame,
    plan: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute RQ1b (Approach1 vs Cam1/Cam2 skill) and RQ1c (XGB_6Cam vs XGB_OwnCam, Holm m=7)."""
    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])
    targets = plan["part_t_camera_targets"]["targets"]

    def get_stratum_df(t_name: str, s_name: str, model_name: str) -> pd.DataFrame:
        df_t = preds_all[preds_all["target"] == t_name]
        avg_oof = _seed_averaged_predictions(df_t, "Protocol_X", "OOF_CV")
        avg_te = _seed_averaged_predictions(df_t, "Protocol_X", "Test")
        if s_name == "OOF_plus_Test_26d":
            df_s = pd.concat([avg_oof, avg_te], ignore_index=True)
        elif s_name == "OOF_Folds4_5_8d":
            fm = df_t[df_t["split_scope"] == "OOF_CV"][["timestamp", "fold_id"]].drop_duplicates()
            fm["timestamp"] = pd.to_datetime(fm["timestamp"])
            df_s = avg_oof.merge(fm, on="timestamp", how="left")
            df_s = df_s[df_s["fold_id"].isin([4, 5])].drop(columns=["fold_id"]).copy()
        else:
            df_s = avg_te
        return df_s[df_s["model"] == model_name].sort_values(["timestamp", "horizon"]).copy()

    # RQ1b: Approach1_Queue skill vs Cam1_Queue and Cam2_Queue skill (paired day-block difference in skill)
    rq1b_rows: List[Dict[str, Any]] = []
    for s_name in ["OOF_plus_Test_26d", "OOF_Folds4_5_8d", "Test_6d"]:
        for m in ["SARIMA", "XGBoost_OwnCam", "XGBoost_6Cam", "LSTM_6Node_matched"]:
            for ref in ["Persistence", "TimeOfDay_Profile"]:
                for comp in ["Cam1_Queue", "Cam2_Queue"]:
                    a_m = get_stratum_df("Approach1_Queue", s_name, m)
                    a_r = get_stratum_df("Approach1_Queue", s_name, ref)
                    c_m = get_stratum_df(comp, s_name, m)
                    c_r = get_stratum_df(comp, s_name, ref)
                    da_m, sa_m, ca_m = _day_arrays_from_model_df(a_m)
                    da_r, sa_r, _ = _day_arrays_from_model_df(a_r)
                    dc_m, sc_m, cc_m = _day_arrays_from_model_df(c_m)
                    dc_r, sc_r, _ = _day_arrays_from_model_df(c_r)
                    assert np.array_equal(da_m, dc_m)
                    rng = np.random.default_rng(boot_seed)
                    idx = rng.integers(0, len(da_m), size=(n_boot, len(da_m)))
                    sk_a = float(1.0 - (sa_m.sum() / ca_m.sum()) / (sa_r.sum() / ca_m.sum()))
                    sk_c = float(1.0 - (sc_m.sum() / cc_m.sum()) / (sc_r.sum() / cc_m.sum()))
                    b_sk_a = 1.0 - (sa_m[idx].sum(axis=1) / sc_m[idx].shape[1]) / np.maximum(sa_r[idx].sum(axis=1) / sc_m[idx].shape[1], 1e-12)
                    b_sk_c = 1.0 - (sc_m[idx].sum(axis=1) / cc_m[idx].sum(axis=1)) / np.maximum(sc_r[idx].sum(axis=1) / cc_m[idx].sum(axis=1), 1e-12)
                    # Exact day counts denominator in b_sk_a
                    b_sk_a = 1.0 - (sa_m[idx].sum(axis=1) / ca_m[idx].sum(axis=1)) / np.maximum(sa_r[idx].sum(axis=1) / ca_m[idx].sum(axis=1), 1e-12)
                    diff_b = b_sk_a - b_sk_c
                    rq1b_rows.append({
                        "stratum": s_name,
                        "model": m,
                        "ref_model": ref,
                        "component_target": comp,
                        "skill_approach1": sk_a,
                        "skill_component": sk_c,
                        "skill_diff_app1_minus_comp": float(sk_a - sk_c),
                        "skill_diff_ci_low": float(np.percentile(diff_b, 2.5)),
                        "skill_diff_ci_high": float(np.percentile(diff_b, 97.5)),
                        "mae_approach1": float(sa_m.sum() / ca_m.sum()),
                        "mae_component": float(sc_m.sum() / cc_m.sum()),
                    })

    # RQ1c: XGBoost_6Cam vs XGBoost_OwnCam across all 7 targets (Holm m=7)
    rq1c_rows: List[Dict[str, Any]] = []
    for s_name in ["OOF_plus_Test_26d", "OOF_Folds4_5_8d", "Test_6d"]:
        stats_list = []
        for t_name in targets:
            df_6 = get_stratum_df(t_name, s_name, "XGBoost_6Cam")
            df_o = get_stratum_df(t_name, s_name, "XGBoost_OwnCam")
            st = _compute_pair_stats(df_6, df_o, n_boot, boot_seed, nw_maxlags, hln_h)
            mae_6 = float(np.mean(np.abs(df_6["y_true"].to_numpy() - df_6["y_pred"].to_numpy())))
            mae_o = float(np.mean(np.abs(df_o["y_true"].to_numpy() - df_o["y_pred"].to_numpy())))
            stats_list.append((t_name, mae_6, mae_o, st))
        holm_b = holm_bonferroni([s["raw_p_boot"] for _, _, _, s in stats_list])
        holm_d = holm_bonferroni([s["raw_p_dm"] for _, _, _, s in stats_list])
        for (t_name, mae_6, mae_o, st), pb, pdm in zip(stats_list, holm_b, holm_d):
            v = classify_verdict_v2(st["mae_diff_m1_minus_m2"], st["day_boot_ci_low"], st["day_boot_ci_high"], pb, delta_min)
            rq1c_rows.append({
                "target": t_name,
                "stratum": s_name,
                "n_days": st["n_days_effective"],
                "mae_6cam": mae_6,
                "mae_owncam": mae_o,
                "diff_6cam_minus_own": st["mae_diff_m1_minus_m2"],
                "ci_low": st["day_boot_ci_low"],
                "ci_high": st["day_boot_ci_high"],
                "raw_p_boot": st["raw_p_boot"],
                "holm_p_boot_m7": pb,
                "holm_p_dm_m7": pdm,
                "verdict": v,
            })

    rq1c_df = pd.DataFrame(rq1c_rows)
    # T5: Flag targets whose verdict differs across the 3 strata
    v_map = rq1c_df.groupby("target")["verdict"].nunique().to_dict()
    rq1c_df["verdict_changes_across_strata"] = rq1c_df["target"].map(lambda k: v_map[k] > 1)
    return pd.DataFrame(rq1b_rows), rq1c_df


def run_part_t(
    config_path: Path = DEFAULT_CONFIG_PATH,
    plan_path: Path = DEFAULT_PLAN_V4_PATH,
    out_dir: Optional[Path] = None,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Execute Part T end-to-end and write results/camera_targets/*."""
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    res_dir = out_dir or (PROJECT_ROOT / "results" / "camera_targets")
    res_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in plan["seeds"]]
    search_seed = int(plan["search_sampler_seed"])
    n_trials = int(plan["n_random_search_trials"])
    spaces = sample_random_search_spaces(n_trials=n_trials, sampler_seed=search_seed)
    xgb_grid, dl_grid = spaces["XGBoost"], spaces["DL"]

    proc_dir = _resolve_processed_dir(cfg)
    data_cfg = cfg["data"]
    train_df = pd.read_parquet(proc_dir / data_cfg["train_filename"]).sort_index()
    val_df = pd.read_parquet(proc_dir / data_cfg["val_filename"]).sort_index()
    test_df = pd.read_parquet(proc_dir / data_cfg["test_filename"]).sort_index()
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)

    cv_cfg = cfg["model_selection"]["cv"]
    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )

    # Descriptive T4 diagnostics
    raw_dir = PROJECT_ROOT / cfg["data"]["external_dir"]
    diag_df = compute_descriptive_camera_diagnostics(
        cfg, df_interim_tv, raw_dir, tv_df.index, pd.concat([tv_df, test_df]).index
    )
    diag_df.to_csv(res_dir / "descriptive_camera_diagnostics.csv", index=False)

    # Shared node tensors for LSTM_6Node_matched across all 6 camera targets
    X_tv_node = build_intraday_node_tensors(df_interim_tv, tv_df.index, CAMERA_NODE_COLS, 5)
    X_te_node = build_intraday_node_tensors(df_interim_all, test_df.index, CAMERA_NODE_COLS, 5)
    oof_idx = pd.DatetimeIndex(np.concatenate([_slice_by_dates(tv_df, f.val_dates).index.to_numpy() for f in folds]))
    oof_fids = np.concatenate([np.full(len(_slice_by_dates(tv_df, f.val_dates)), f.fold_id, dtype=int) for f in folds])
    tv_dates_t = tuple(sorted(tv_df.index.strftime("%Y-%m-%d").unique()))
    te_dates_t = tuple(sorted(test_df.index.strftime("%Y-%m-%d").unique()))

    fold_nodes: Dict[int, Dict[str, np.ndarray]] = {}
    for f in folds:
        in_tr_idx = _slice_by_dates(tv_df, f.inner_train_dates).index
        in_va_idx = _slice_by_dates(tv_df, f.inner_val_dates).index
        f_tr_idx = _slice_by_dates(tv_df, f.train_dates).index
        f_va_idx = _slice_by_dates(tv_df, f.val_dates).index
        fold_nodes[f.fold_id] = {
            "X_itr": build_intraday_node_tensors(df_interim_tv, in_tr_idx, CAMERA_NODE_COLS, 5),
            "X_iva": build_intraday_node_tensors(df_interim_tv, in_va_idx, CAMERA_NODE_COLS, 5),
            "X_ftr": build_intraday_node_tensors(df_interim_tv, f_tr_idx, CAMERA_NODE_COLS, 5),
            "X_fva": build_intraday_node_tensors(df_interim_tv, f_va_idx, CAMERA_NODE_COLS, 5),
        }

    all_frames: List[pd.DataFrame] = []

    # 1. Reuse exact Approach1_Queue Protocol_X predictions
    eq_preds = pd.read_parquet(PROJECT_ROOT / "results" / "equal_protocol" / "equal_protocol_predictions.parquet")
    app1_sub = eq_preds[
        (eq_preds["protocol"] == "Protocol_X")
        & (eq_preds["model"].isin(["Persistence", "TimeOfDay_Profile", "SARIMA", "XGBoost_Exp_A_App1", "XGBoost_6Cam", "LSTM_6Node_matched"]))
    ].copy()
    app1_sub["model"] = app1_sub["model"].replace({"XGBoost_Exp_A_App1": "XGBoost_OwnCam"})
    app1_sub["target"] = "Approach1_Queue"
    all_frames.append(app1_sub)

    # Pre-build per-camera engineered feature tables & target matrices
    cam_cache: Dict[str, Dict[str, Any]] = {}
    sarima_tasks: List[Dict[str, Any]] = []
    xgb_tasks: List[Dict[str, Any]] = []
    sar_cfg = cfg["models"]["sarima"]
    roll_cols = [
        "Approach1_Queue_roll_mean_4", "Approach1_Queue_roll_std_4",
        "Approach1_Queue_roll_mean_8", "Approach1_Queue_roll_std_8",
    ]
    ctx_cols = roll_cols + list(CALENDAR_COLS)

    for t_name, cam_idx, raw_col in CAMERA_TARGETS:
        df_int_tv_t = df_interim_tv.assign(Approach1_Queue=df_interim_tv[raw_col])
        df_int_all_t = df_interim_all.assign(Approach1_Queue=df_interim_all[raw_col])
        feat_tv = build_6cam_engineered_table(df_int_tv_t, tv_df.index)
        feat_te = build_6cam_engineered_table(df_int_all_t, test_df.index)
        y_tv = build_target_matrix(df_interim_tv, raw_col, tv_df.index)
        y_te = build_target_matrix(df_interim_all, raw_col, test_df.index)
        cam_cache[t_name] = {
            "cam_idx": cam_idx, "raw_col": raw_col, "feat_tv": feat_tv, "feat_te": feat_te, "y_tv": y_tv, "y_te": y_te
        }

        # Baselines: Persistence & TimeOfDay_Profile
        oof_p, oof_tod = [], []
        for f in folds:
            y_ftr = _slice_by_dates(y_tv, f.train_dates)
            f_va_idx = _slice_by_dates(y_tv, f.val_dates).index
            lag0 = _slice_by_dates(feat_tv, f.val_dates)[f"{raw_col}_lag0"].to_numpy(float)
            oof_p.append(np.column_stack([lag0] * 4))
            oof_tod.append(TimeOfDayProfileModel().fit(y_ftr).predict(f_va_idx))
            sarima_tasks.append({
                "target_name": t_name, "fold_id": f.fold_id,
                "df_interim_src": df_int_tv_t, "fit_dates": f.train_dates,
                "eval_dates": f.val_dates, "eval_origins": f_va_idx, "gap_dates": f.gap_dates,
                "order": tuple(sar_cfg["order"]), "seasonal_order": tuple(sar_cfg["seasonal_order"]), "maxiter": int(sar_cfg["maxiter"]),
            })
        oof_y_mat = np.vstack([_slice_by_dates(y_tv, f.val_dates)[HORIZONS].to_numpy(float) for f in folds])
        y_te_mat = y_te[HORIZONS].to_numpy(float)
        te_p = np.column_stack([feat_te[f"{raw_col}_lag0"].to_numpy(float)] * 4)
        te_tod = TimeOfDayProfileModel().fit(y_tv).predict(test_df.index)
        sarima_tasks.append({
            "target_name": t_name, "fold_id": None,
            "df_interim_src": df_int_all_t, "fit_dates": tv_dates_t,
            "eval_dates": te_dates_t, "eval_origins": test_df.index, "gap_dates": (),
            "order": tuple(sar_cfg["order"]), "seasonal_order": tuple(sar_cfg["seasonal_order"]), "maxiter": int(sar_cfg["maxiter"]),
        })

        for m_lbl, fam, oof_m, te_m in [
            ("Persistence", "Baseline", np.vstack(oof_p), te_p),
            ("TimeOfDay_Profile", "Baseline", np.vstack(oof_tod), te_tod),
        ]:
            d1 = _eval_and_format_predictions("Protocol_X", "OOF_CV", m_lbl, fam, "deterministic", oof_idx, oof_y_mat, oof_m, oof_fids)
            d2 = _eval_and_format_predictions("Protocol_X", "Test", m_lbl, fam, "deterministic", test_df.index, y_te_mat, te_m)
            d1["target"], d2["target"] = t_name, t_name
            all_frames.extend([d1, d2])

        xgb_tasks.append({
            "target_name": t_name, "cam_idx": cam_idx, "feat_tv": feat_tv, "feat_te": feat_te,
            "y_tv": y_tv, "y_te": y_te, "folds": folds, "xgb_grid": xgb_grid, "seeds": seeds, "search_seed": search_seed,
        })

    # 2. Run SARIMA across 6 targets in parallel
    print(f"[Part T] Running {len(sarima_tasks)} SARIMA tasks (workers={max_workers})...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        sar_res = list(pool.map(_run_sarima_task, sarima_tasks))
    sar_by_tf: Dict[Tuple[str, Optional[int]], np.ndarray] = {(t, f): p for t, f, p in sar_res}
    for t_name, _, _ in CAMERA_TARGETS:
        y_tv, y_te = cam_cache[t_name]["y_tv"], cam_cache[t_name]["y_te"]
        oof_sar = np.vstack([sar_by_tf[(t_name, f.fold_id)] for f in folds])
        te_sar = sar_by_tf[(t_name, None)]
        oof_y_mat = np.vstack([_slice_by_dates(y_tv, f.val_dates)[HORIZONS].to_numpy(float) for f in folds])
        d1 = _eval_and_format_predictions("Protocol_X", "OOF_CV", "SARIMA", "Statistical", "deterministic", oof_idx, oof_y_mat, oof_sar, oof_fids)
        d2 = _eval_and_format_predictions("Protocol_X", "Test", "SARIMA", "Statistical", "deterministic", test_df.index, y_te[HORIZONS].to_numpy(float), te_sar)
        d1["target"], d2["target"] = t_name, t_name
        all_frames.extend([d1, d2])

    # 3. Run XGBoost_OwnCam + XGBoost_6Cam across 6 targets in parallel
    print(f"[Part T] Running Protocol X XGBoost tasks across {len(xgb_tasks)} camera targets (workers={max_workers})...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res_frames in pool.map(_run_xgb_target_task, xgb_tasks):
            all_frames.extend(res_frames)

    # 4. Run LSTM_6Node_matched across all 6 camera targets using batched worker pool
    dl_search_jobs: List[Dict[str, Any]] = []
    for t_name, _, _ in CAMERA_TARGETS:
        feat_tv, y_tv = cam_cache[t_name]["feat_tv"], cam_cache[t_name]["y_tv"]
        for f in folds:
            fn = fold_nodes[f.fold_id]
            ctx_itr = _slice_by_dates(feat_tv, f.inner_train_dates)[ctx_cols].to_numpy(np.float32)
            ctx_iva = _slice_by_dates(feat_tv, f.inner_val_dates)[ctx_cols].to_numpy(np.float32)
            y_itr = _slice_by_dates(y_tv, f.inner_train_dates)[HORIZONS].to_numpy(np.float32)
            y_iva = _slice_by_dates(y_tv, f.inner_val_dates)[HORIZONS].to_numpy(np.float32)
            for ti, hp in enumerate(dl_grid):
                dl_search_jobs.append({
                    "job_key": (t_name, f.fold_id, ti), "fold_id": f.fold_id, "model": t_name,
                    "trial_idx": ti, "seed": search_seed, "scaler_mode": "early_stop",
                    "variant": "matched", "arch_type": "lstm", "hp": hp,
                    "X_tr": fn["X_itr"], "X_va": fn["X_iva"], "X_ev": fn["X_iva"],
                    "ctx_tr": ctx_itr, "ctx_va": ctx_iva, "ctx_ev": ctx_iva,
                    "y_tr": y_itr, "y_va": y_iva, "adj_norm": None,
                })

    print(f"[Part T] Running {len(dl_search_jobs)} LSTM random-search jobs (workers={max_workers})...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        dl_search_res = list(pool.map(_run_dl_worker, dl_search_jobs))

    best_by_tf: Dict[Tuple[str, int], Tuple[int, int, float]] = {}
    t_trial_scores: Dict[Tuple[str, int], List[float]] = {}
    for res in dl_search_res:
        t_name, fid, ti = res["job_key"]
        t_trial_scores.setdefault((t_name, ti), []).append(res["best_val_mae"])
        cur = best_by_tf.get((t_name, fid))
        if cur is None or res["best_val_mae"] < cur[2]:
            best_by_tf[(t_name, fid)] = (ti, res["best_epoch"], res["best_val_mae"])

    dl_eval_jobs: List[Dict[str, Any]] = []
    for t_name, _, _ in CAMERA_TARGETS:
        feat_tv, feat_te = cam_cache[t_name]["feat_tv"], cam_cache[t_name]["feat_te"]
        y_tv = cam_cache[t_name]["y_tv"]
        win_tis, win_eps = [], []
        for f in folds:
            ti_f, ep_f, _ = best_by_tf[(t_name, f.fold_id)]
            win_tis.append(ti_f)
            win_eps.append(ep_f)
            fn = fold_nodes[f.fold_id]
            ctx_ftr = _slice_by_dates(feat_tv, f.train_dates)[ctx_cols].to_numpy(np.float32)
            ctx_fva = _slice_by_dates(feat_tv, f.val_dates)[ctx_cols].to_numpy(np.float32)
            y_ftr = _slice_by_dates(y_tv, f.train_dates)[HORIZONS].to_numpy(np.float32)
            for s in seeds:
                dl_eval_jobs.append({
                    "job_key": (t_name, "OOF_CV", f.fold_id, s), "fold_id": f.fold_id, "model": t_name,
                    "trial_idx": ti_f, "seed": s, "scaler_mode": "fixed_epoch",
                    "variant": "matched", "arch_type": "lstm", "hp": dl_grid[ti_f],
                    "X_tr": fn["X_ftr"], "X_ev": fn["X_fva"], "ctx_tr": ctx_ftr, "ctx_ev": ctx_fva,
                    "y_tr": y_ftr, "adj_norm": None, "fixed_epochs": int(ep_f),
                })

        cnt = Counter(win_tis)
        modal_ti = sorted(cnt.items(), key=lambda kv: (-kv[1], float(np.mean(t_trial_scores[(t_name, kv[0])])), kv[0]))[0][0]
        med_ep = max(1, int(round(float(np.median(win_eps)))))
        ctx_tv = feat_tv.loc[tv_df.index, ctx_cols].to_numpy(np.float32)
        ctx_te = feat_te.loc[test_df.index, ctx_cols].to_numpy(np.float32)
        y_tv_mat = y_tv[HORIZONS].to_numpy(np.float32)
        for s in seeds:
            dl_eval_jobs.append({
                "job_key": (t_name, "Test", None, s), "fold_id": None, "model": t_name,
                "trial_idx": modal_ti, "seed": s, "scaler_mode": "fixed_epoch",
                "variant": "matched", "arch_type": "lstm", "hp": dl_grid[modal_ti],
                "X_tr": X_tv_node, "X_ev": X_te_node, "ctx_tr": ctx_tv, "ctx_ev": ctx_te,
                "y_tr": y_tv_mat, "adj_norm": None, "fixed_epochs": med_ep,
            })

    print(f"[Part T] Running {len(dl_eval_jobs)} LSTM OOF+Test jobs (workers={max_workers})...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        dl_eval_res = list(pool.map(_run_dl_worker, dl_eval_jobs))
    dl_eval_map = {r["job_key"]: r["preds"] for r in dl_eval_res}

    for t_name, _, _ in CAMERA_TARGETS:
        y_tv, y_te = cam_cache[t_name]["y_tv"], cam_cache[t_name]["y_te"]
        oof_y_mat = np.vstack([_slice_by_dates(y_tv, f.val_dates)[HORIZONS].to_numpy(float) for f in folds])
        y_te_mat = y_te[HORIZONS].to_numpy(float)
        for s in seeds:
            oof_p = np.vstack([dl_eval_map[(t_name, "OOF_CV", f.fold_id, s)] for f in folds])
            te_p = dl_eval_map[(t_name, "Test", None, s)]
            d1 = _eval_and_format_predictions("Protocol_X", "OOF_CV", "LSTM_6Node_matched", "Recurrent NN", str(s), oof_idx, oof_y_mat, oof_p, oof_fids)
            d2 = _eval_and_format_predictions("Protocol_X", "Test", "LSTM_6Node_matched", "Recurrent NN", str(s), test_df.index, y_te_mat, te_p)
            d1["target"], d2["target"] = t_name, t_name
            all_frames.extend([d1, d2])

    preds_all = pd.concat(all_frames, ignore_index=True)
    preds_all["timestamp"] = pd.to_datetime(preds_all["timestamp"])
    preds_all.to_parquet(res_dir / "camera_targets_predictions.parquet", index=False)

    # Summary table (per target, never averaged across cameras)
    sum_rows: List[Dict[str, Any]] = []
    for target in plan["part_t_camera_targets"]["targets"]:
        df_t = preds_all[preds_all["target"] == target]
        avg_oof = _seed_averaged_predictions(df_t, "Protocol_X", "OOF_CV")
        avg_te = _seed_averaged_predictions(df_t, "Protocol_X", "Test")
        fm = df_t[df_t["split_scope"] == "OOF_CV"][["timestamp", "fold_id"]].drop_duplicates()
        fm["timestamp"] = pd.to_datetime(fm["timestamp"])
        f45 = avg_oof.merge(fm, on="timestamp", how="left")
        f45 = f45[f45["fold_id"].isin([4, 5])].drop(columns=["fold_id"]).copy()
        comb = pd.concat([avg_oof, avg_te], ignore_index=True)
        for s_name, df_s in [
            ("OOF_plus_Test_26d", comb),
            ("OOF_Folds4_5_8d", f45),
            ("Test_6d", avg_te),
            ("Clean_3d", avg_te[avg_te["date"].isin(CLEAN_DATES)].copy()),
        ]:
            for model, g in df_s.groupby("model"):
                m_all = compute_metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
                row = {"target": target, "stratum": s_name, "model": model, "n_days": int(g["date"].nunique()), **m_all}
                for h_col in HORIZONS:
                    gh = g[g["horizon"] == h_col]
                    row[f"mae_{HORIZON_MINUTES[h_col]}m"] = float(np.mean(np.abs(gh["y_true"] - gh["y_pred"])))
                sum_rows.append(row)
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(res_dir / "camera_targets_summary.csv", index=False)

    # Inference tables RQ1a, RQ1b, RQ1c
    skill_df = _compute_skill_ci_table(preds_all, plan)
    skill_df.to_csv(res_dir / "camera_targets_skill_ci.csv", index=False)
    rq1b_df, rq1c_df = _compute_rq1b_and_rq1c(preds_all, skill_df, plan)
    rq1b_df.to_csv(res_dir / "rq1b_approach_vs_components.csv", index=False)
    rq1c_df.to_csv(res_dir / "rq1c_cross_camera_ablation.csv", index=False)

    print(f"[Part T] Completed cleanly -> {res_dir}")
    return {"summary": summary_df, "skill": skill_df, "rq1b": rq1b_df, "rq1c": rq1c_df}


def run_part_t_inference_only(
    plan_path: Path = DEFAULT_PLAN_V4_PATH,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute RQ1a/b/c inference tables from completed `camera_targets_predictions.parquet`."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    res_dir = out_dir or (PROJECT_ROOT / "results" / "camera_targets")
    preds_all = pd.read_parquet(res_dir / "camera_targets_predictions.parquet")
    preds_all["timestamp"] = pd.to_datetime(preds_all["timestamp"])
    summary_df = pd.read_csv(res_dir / "camera_targets_summary.csv")
    skill_df = _compute_skill_ci_table(preds_all, plan)
    skill_df.to_csv(res_dir / "camera_targets_skill_ci.csv", index=False)
    rq1b_df, rq1c_df = _compute_rq1b_and_rq1c(preds_all, skill_df, plan)
    rq1b_df.to_csv(res_dir / "rq1b_approach_vs_components.csv", index=False)
    rq1c_df.to_csv(res_dir / "rq1c_cross_camera_ablation.csv", index=False)
    print(f"[Part T Inference] Completed cleanly -> {res_dir}")
    return {"summary": summary_df, "skill": skill_df, "rq1b": rq1b_df, "rq1c": rq1c_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part T: Camera-Level Targets Benchmark.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN_V4_PATH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--inference-only", action="store_true")
    args = parser.parse_args()
    if args.inference_only:
        run_part_t_inference_only(plan_path=args.plan)
    else:
        run_part_t(config_path=args.config, plan_path=args.plan, max_workers=args.workers)


if __name__ == "__main__":
    main()
