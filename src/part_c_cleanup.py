"""
Part C: Cleanup (C1 P6 N=24 Pairwise Verdicts, C2 v2.7 Figures, C3 Report Banner, C4 Split Conformal).

Writes strictly to `results/inference_v4/`, `results/figures/v2.7/`, and prepends only
the top disclosure banner in `results/reports/evaluation_report.md` (disclosed edit).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import xgboost as xgb

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS
from src.equal_protocol import (
    _eval_and_format_predictions,
    _run_dl_worker,
    build_6cam_engineered_table,
    get_xgb_6cam_feature_cols,
)
from src.inference_v2 import _compute_pair_stats, classify_verdict_v2
from src.model_selection import (
    _resolve_interim_path,
    _resolve_processed_dir,
    _slice_by_dates,
    generate_expanding_blocked_folds,
    load_train_val_only,
)
from src.part_f_fault_injection import (
    FAULT_TYPES,
    _evaluate_strategy_on_days,
    _fit_clean_models,
    apply_causal_channel_mitigation,
    calibrate_detectors_on_train,
    inject_raw_fault,
    load_raw_days_cache,
    run_detectors_on_day,
    PAIR_TUPLES,
)
from src.stage2_5_ablation import get_ablation_feature_sets
from src.stage2_6_evaluation import CLEAN_DATES
from src.stage2_8_spatial_models import CAMERA_NODE_COLS, build_intraday_node_tensors
from src.statistical_inference import _seed_averaged_predictions, holm_bonferroni
from src.utils import load_config
from src.visualize_latest_results import generate_latest_figures

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_PLAN_V4_PATH = PROJECT_ROOT / "analysis_plan_v4.json"


# ---------------------------------------------------------------------------
# C1: P6 N=24 Post-Hoc Pairwise Verdicts (replay winning modal configs)
# ---------------------------------------------------------------------------
def run_c1_p6_inference(
    cfg: Dict[str, Any],
    plan: Dict[str, Any],
    out_dir: Path,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Replay logged N=24 winning configs from tuning_sensitivity_n24.csv & test vs XGB_Exp_B."""
    p6_sum = pd.read_csv(PROJECT_ROOT / "results" / "inference_v2" / "tuning_sensitivity_n24.csv")
    p6_trials = pd.read_csv(PROJECT_ROOT / "results" / "inference_v2" / "p6_n24_trials.csv")
    sub24 = p6_sum[p6_sum["n_trials"] == 24].set_index("model")

    seeds = [int(s) for s in plan["seeds"]]
    proc_dir = _resolve_processed_dir(cfg)
    data_cfg = cfg["data"]
    test_df = pd.read_parquet(proc_dir / data_cfg["test_filename"]).sort_index()
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)

    cv_cfg = cfg["model_selection"]["cv"]
    folds = generate_expanding_blocked_folds(
        tv_df, n_folds=int(cv_cfg["n_folds"]), val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]), inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]), excluded_dates=test_dates,
    )

    ablation = get_ablation_feature_sets()
    exp_b_cols = ablation["Exp_B_App1_App2"]
    feat_6cam_tv = build_6cam_engineered_table(df_interim_tv, tv_df.index)
    feat_6cam_te = build_6cam_engineered_table(df_interim_all, test_df.index)
    ctx_cols = [
        "Approach1_Queue_roll_mean_4", "Approach1_Queue_roll_std_4",
        "Approach1_Queue_roll_mean_8", "Approach1_Queue_roll_std_8",
        "time_sin", "time_cos", "day_sin", "day_cos",
    ]
    oof_idx = pd.DatetimeIndex(np.concatenate([_slice_by_dates(tv_df, f.val_dates).index.to_numpy() for f in folds]))
    oof_y_mat = np.vstack([_slice_by_dates(tv_df, f.val_dates)[HORIZONS].to_numpy(float) for f in folds])
    oof_fids = np.concatenate([np.full(len(_slice_by_dates(tv_df, f.val_dates)), f.fold_id, dtype=int) for f in folds])
    y_te_mat = test_df[HORIZONS].to_numpy(float)

    frames: List[pd.DataFrame] = []

    # 1. XGBoost_Exp_B_App1_App2 at N=24 winning HP
    xgb_hp = json.loads(sub24.loc["XGBoost_Exp_B_App1_App2", "winning_hp_json"])
    for s in seeds:
        oof_m = []
        for f in folds:
            X_ftr = _slice_by_dates(tv_df, f.train_dates)[exp_b_cols]
            y_ftr = _slice_by_dates(tv_df, f.train_dates)
            X_fva = _slice_by_dates(tv_df, f.val_dates)[exp_b_cols]
            preds = np.column_stack([
                xgb.XGBRegressor(random_state=s, n_jobs=1, **xgb_hp).fit(X_ftr, y_ftr[hc]).predict(X_fva)
                for hc in HORIZONS
            ])
            oof_m.append(preds)
        frames.append(_eval_and_format_predictions(
            "Protocol_X_N24", "OOF_CV", "XGBoost_Exp_B_N24", "GBDT", str(s),
            oof_idx, oof_y_mat, np.vstack(oof_m), oof_fids,
        ))
        te_p = np.column_stack([
            xgb.XGBRegressor(random_state=s, n_jobs=1, **xgb_hp).fit(tv_df[exp_b_cols], tv_df[hc]).predict(test_df[exp_b_cols])
            for hc in HORIZONS
        ])
        frames.append(_eval_and_format_predictions(
            "Protocol_X_N24", "Test", "XGBoost_Exp_B_N24", "GBDT", str(s), test_df.index, y_te_mat, te_p
        ))

    # 2. GRU_6Node_matched and LSTM_6Node_matched at N=24 winning HPs & epochs
    X_tv_node = build_intraday_node_tensors(df_interim_tv, tv_df.index, CAMERA_NODE_COLS, 5)
    X_te_node = build_intraday_node_tensors(df_interim_all, test_df.index, CAMERA_NODE_COLS, 5)
    dl_jobs = []
    for orig_m, out_m, arch in [
        ("GRU_6Node_matched", "GRU_6Node_matched_N24", "gru_only"),
        ("LSTM_6Node_matched", "LSTM_6Node_matched_N24", "lstm"),
    ]:
        hp = json.loads(sub24.loc[orig_m, "winning_hp_json"])
        win_ti = int(sub24.loc[orig_m, "winning_trial_idx"])
        eps_per_fold = p6_trials[(p6_trials["model"] == orig_m) & (p6_trials["trial_idx"] == win_ti)].set_index("fold_id")["best_epoch"].to_dict()
        # Use best trial per fold epoch from p6_n24_trials (fall back to median if missing)
        best_eps = []
        for f in folds:
            ep_f = int(round(float(eps_per_fold.get(f.fold_id, 30))))
            best_eps.append(ep_f)
            X_ftr = build_intraday_node_tensors(df_interim_tv, _slice_by_dates(tv_df, f.train_dates).index, CAMERA_NODE_COLS, 5)
            X_fva = build_intraday_node_tensors(df_interim_tv, _slice_by_dates(tv_df, f.val_dates).index, CAMERA_NODE_COLS, 5)
            c_ftr = _slice_by_dates(feat_6cam_tv, f.train_dates)[ctx_cols].to_numpy(np.float32)
            c_fva = _slice_by_dates(feat_6cam_tv, f.val_dates)[ctx_cols].to_numpy(np.float32)
            y_ftr = _slice_by_dates(tv_df, f.train_dates)[HORIZONS].to_numpy(np.float32)
            for s in seeds:
                dl_jobs.append({
                    "job_key": (out_m, "OOF_CV", f.fold_id, s), "fold_id": f.fold_id, "model": out_m,
                    "trial_idx": win_ti, "seed": s, "scaler_mode": "fixed_epoch", "variant": "matched",
                    "arch_type": arch, "hp": hp, "X_tr": X_ftr, "X_ev": X_fva, "ctx_tr": c_ftr,
                    "ctx_ev": c_fva, "y_tr": y_ftr, "adj_norm": None, "fixed_epochs": ep_f,
                })
        med_ep = max(1, int(round(float(np.median(best_eps)))))
        c_tv = feat_6cam_tv.loc[tv_df.index, ctx_cols].to_numpy(np.float32)
        c_te = feat_6cam_te.loc[test_df.index, ctx_cols].to_numpy(np.float32)
        for s in seeds:
            dl_jobs.append({
                "job_key": (out_m, "Test", None, s), "fold_id": None, "model": out_m,
                "trial_idx": win_ti, "seed": s, "scaler_mode": "fixed_epoch", "variant": "matched",
                "arch_type": arch, "hp": hp, "X_tr": X_tv_node, "X_ev": X_te_node, "ctx_tr": c_tv,
                "ctx_ev": c_te, "y_tr": tv_df[HORIZONS].to_numpy(np.float32), "adj_norm": None, "fixed_epochs": med_ep,
            })

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        dl_res = {r["job_key"]: r["preds"] for r in pool.map(_run_dl_worker, dl_jobs)}

    for out_m in ("GRU_6Node_matched_N24", "LSTM_6Node_matched_N24"):
        for s in seeds:
            oof_p = np.vstack([dl_res[(out_m, "OOF_CV", f.fold_id, s)] for f in folds])
            te_p = dl_res[(out_m, "Test", None, s)]
            frames.append(_eval_and_format_predictions("Protocol_X_N24", "OOF_CV", out_m, "Recurrent NN", str(s), oof_idx, oof_y_mat, oof_p, oof_fids))
            frames.append(_eval_and_format_predictions("Protocol_X_N24", "Test", out_m, "Recurrent NN", str(s), test_df.index, y_te_mat, te_p))

    n24_preds = pd.concat(frames, ignore_index=True)
    n24_preds["timestamp"] = pd.to_datetime(n24_preds["timestamp"])
    n24_preds.to_parquet(out_dir / "p6_n24_predictions.parquet", index=False)

    # Pairwise inference across the 3 v2 strata (Holm m=2 per stratum)
    avg_oof = _seed_averaged_predictions(n24_preds, "Protocol_X_N24", "OOF_CV")
    avg_te = _seed_averaged_predictions(n24_preds, "Protocol_X_N24", "Test")
    fm = n24_preds[n24_preds["split_scope"] == "OOF_CV"][["timestamp", "fold_id"]].drop_duplicates()
    fm["timestamp"] = pd.to_datetime(fm["timestamp"])
    oof_f45 = avg_oof.merge(fm, on="timestamp", how="left")
    oof_f45 = oof_f45[oof_f45["fold_id"].isin([4, 5])].drop(columns=["fold_id"]).copy()
    comb = pd.concat([avg_oof, avg_te], ignore_index=True)

    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])

    verdict_rows = []
    pairs = [("GRU_6Node_matched_N24", "XGBoost_Exp_B_N24"), ("LSTM_6Node_matched_N24", "XGBoost_Exp_B_N24")]
    for s_name, df_s in [("OOF_plus_Test_26d", comb), ("OOF_Folds4_5_8d", oof_f45), ("Test_6d", avg_te)]:
        buf = []
        for m1, m2 in pairs:
            df1 = df_s[df_s["model"] == m1]
            df2 = df_s[df_s["model"] == m2]
            st = _compute_pair_stats(df1, df2, n_boot, boot_seed, nw_maxlags, hln_h)
            mae1 = float(np.mean(np.abs(df1["y_true"].to_numpy() - df1["y_pred"].to_numpy())))
            mae2 = float(np.mean(np.abs(df2["y_true"].to_numpy() - df2["y_pred"].to_numpy())))
            buf.append((m1, m2, mae1, mae2, st))
        hb = holm_bonferroni([r[4]["raw_p_boot"] for r in buf])
        hd = holm_bonferroni([r[4]["raw_p_dm"] for r in buf])
        for (m1, m2, mae1, mae2, st), pb, pdm in zip(buf, hb, hd):
            verdict_rows.append({
                "role": "Post-hoc extension (replayed from logged N=24 HPs; raw N=24 preds were absent in v2)",
                "stratum": s_name, "n_days": st["n_days_effective"], "model_1": m1, "model_2": m2,
                "mae_m1": mae1, "mae_m2": mae2, "diff_mae": st["mae_diff_m1_minus_m2"],
                "ci_low": st["day_boot_ci_low"], "ci_high": st["day_boot_ci_high"],
                "raw_p_boot": st["raw_p_boot"], "holm_p_boot_m2": pb, "holm_p_dm_m2": pdm,
                "verdict": classify_verdict_v2(st["mae_diff_m1_minus_m2"], st["day_boot_ci_low"], st["day_boot_ci_high"], pb, delta_min),
            })
    out_df = pd.DataFrame(verdict_rows)
    out_df.to_csv(out_dir / "p6_n24_pairwise_verdicts.csv", index=False)
    print(f"[C1] P6 N=24 verdicts saved -> {out_dir / 'p6_n24_pairwise_verdicts.csv'}")
    return out_df


# ---------------------------------------------------------------------------
# C3: Evaluation Report Banner (single disclosed edit to results/reports/evaluation_report.md)
# ---------------------------------------------------------------------------
def prepend_evaluation_report_banner() -> None:
    rep_path = PROJECT_ROOT / "results" / "reports" / "evaluation_report.md"
    txt = rep_path.read_text(encoding="utf-8")
    banner = (
        "> **[AUDIT DISCLOSURE — READ BEFORE CITING]** The `Best Overall Model` line (`XGBoost_Exp_B_App1_App2`, `MAE = 0.0308`) and rankings below reflect the **earlier Test-selected, unequal-protocol evaluation (`eval_20261214_002821_b3e854`)**. Under the selection-clean 5-fold blocked cross-validation protocol locked prior to Test (`selection_lock.json`, `results/final_test_eval.csv`), the official headline model is **`SARIMA` (`MAE = 0.0394`, 95% day-block CI `[0.0344, 0.0455]`)**.\n\n"
    )
    if "[AUDIT DISCLOSURE" not in txt:
        rep_path.write_text(banner + txt, encoding="utf-8")
        print(f"[C3] Prepended disclosure banner to {rep_path}")


# ---------------------------------------------------------------------------
# C4: Exploratory Split-Conformal Prediction Intervals
# ---------------------------------------------------------------------------
def run_c4_split_conformal(
    cfg: Dict[str, Any],
    plan: Dict[str, Any],
    out_dir: Path,
) -> pd.DataFrame:
    """Calibrate per-horizon split-conformal intervals (alpha=0.10) on OOF_20d residuals; evaluate Test & injected faults."""
    alpha = float(plan["part_c_cleanup"]["c4_conformal_exploratory"]["alpha"])
    cam_preds = pd.read_parquet(PROJECT_ROOT / "results" / "camera_targets" / "camera_targets_predictions.parquet")
    app1 = cam_preds[cam_preds["target"] == "Approach1_Queue"].copy()

    rows: List[Dict[str, Any]] = []
    q_by_model_h: Dict[Tuple[str, str], float] = {}

    for m_name in ("XGBoost_6Cam", "SARIMA", "LSTM_6Node_matched"):
        oof_m = _seed_averaged_predictions(app1[app1["model"] == m_name], "Protocol_X", "OOF_CV")
        te_m = _seed_averaged_predictions(app1[app1["model"] == m_name], "Protocol_X", "Test")
        te_clean = te_m[te_m["date"].isin(CLEAN_DATES)]

        for h_col in HORIZONS:
            r_cal = np.abs(oof_m[oof_m["horizon"] == h_col]["y_true"].to_numpy() - oof_m[oof_m["horizon"] == h_col]["y_pred"].to_numpy())
            n_cal = len(r_cal)
            q_lvl = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
            q_hat = float(np.quantile(r_cal, q_lvl, method="higher"))
            q_by_model_h[(m_name, h_col)] = q_hat

            for eval_lbl, sub_df in [("Full_Test_6d", te_m), ("Clean_Test_3d", te_clean)]:
                sh = sub_df[sub_df["horizon"] == h_col]
                abs_e = np.abs(sh["y_true"].to_numpy() - sh["y_pred"].to_numpy())
                cov = float(np.mean(abs_e <= q_hat))
                rows.append({
                    "role": "Exploratory Split-Conformal (alpha=0.10, nominal 0.90)",
                    "model": m_name, "eval_regime": eval_lbl, "fault_condition": "clean_canonical",
                    "strategy": "n/a", "horizon": h_col, "horizon_min": HORIZON_MINUTES[h_col],
                    "n_cal_oof": n_cal, "q_hat_halfwidth": q_hat, "mean_width": 2.0 * q_hat,
                    "empirical_coverage": cov, "n_eval_origins": int(len(sh)),
                })

    # Also evaluate conformal coverage under injected 3h 12:00 single_cam faults on Clean_Test_3d (XGBoost_6Cam)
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
    clean_3_dates = tuple(CLEAN_DATES)
    raw_dir = PROJECT_ROOT / cfg["data"]["external_dir"]
    raw_cache = load_raw_days_cache(raw_dir, set(train_28_dates) | set(clean_3_dates))
    cal_tr = calibrate_detectors_on_train(raw_cache, train_28_dates, clean_3_dates, label="Train_28d_conformal")
    model_store = _fit_clean_models(cfg, plan, folds, tv_df, df_interim_tv, df_interim_all, test_df)
    y_all_df = pd.concat([tv_df[HORIZONS], test_df[HORIZONS]]).sort_index()

    for ft_idx, ft in enumerate(FAULT_TYPES):
        inj_days = {}
        or_flags = {}
        for d_i, d in enumerate(clean_3_dates):
            df_inj, _, _ = inject_raw_fault(raw_cache[d], ft, "3h", "12:00:00", "single_cam", cal_tr["sigma_1s"], seed=49000 + 100 * ft_idx + d_i)
            inj_days[d] = df_inj
            or_flags[d] = run_detectors_on_day(df_inj, cal_tr)["OR_Combo"]

        for strat in ("none", "paired_fallback"):
            if strat == "none":
                mit_frames = []
                for d in clean_3_dates:
                    dfd = inj_days[d].copy()
                    for app, ca, cb in PAIR_TUPLES:
                        dfd[app] = 0.5 * (dfd[ca] + dfd[cb])
                    mit_frames.append(dfd.resample("15min").mean().between_time("07:00", "21:45"))
                mit_15m = pd.concat(mit_frames).sort_index()
            else:
                mit_15m = pd.concat([apply_causal_channel_mitigation(inj_days[d], or_flags[d], "paired_fallback") for d in clean_3_dates]).sort_index()
            p_df, _ = _evaluate_strategy_on_days(mit_15m, df_interim_all, clean_3_dates, {}, model_store, strat, y_all_df, use_34d_refit=True)
            for h_col in HORIZONS:
                sh = p_df[p_df["horizon"] == h_col]
                q_hat = q_by_model_h[("XGBoost_6Cam", h_col)]
                cov = float(np.mean(np.abs(sh["y_true"].to_numpy() - sh["y_pred"].to_numpy()) <= q_hat))
                rows.append({
                    "role": "Exploratory Split-Conformal under 3h 12:00 single_cam fault",
                    "model": "XGBoost_6Cam", "eval_regime": "Clean_Test_3d_faulted", "fault_condition": ft,
                    "strategy": strat, "horizon": h_col, "horizon_min": HORIZON_MINUTES[h_col],
                    "n_cal_oof": 960, "q_hat_halfwidth": q_hat, "mean_width": 2.0 * q_hat,
                    "empirical_coverage": cov, "n_eval_origins": int(len(sh)),
                })

    conf_df = pd.DataFrame(rows)
    conf_df.to_csv(out_dir / "split_conformal_summary.csv", index=False)
    print(f"[C4] Conformal intervals saved -> {out_dir / 'split_conformal_summary.csv'}")
    return conf_df


# ---------------------------------------------------------------------------
# C2: v2.7 Figures -> results/figures/v2.7/
# ---------------------------------------------------------------------------
def plot_workflow_diagram_v27(out_path: Path) -> None:
    """Regenerate Figure 1 cleanly reflecting locked SARIMA (0.0394), Part T/F, and Appendix B prototype."""
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)

    def box(x, y, w, h, title, body, fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A"):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=10, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=8.4, color="#1F2937")

    box(0.3, 4.1, 2.0, 1.35, "1. Raw Telemetry & Leaks Fixed", "40d IIT Delhi 1s -> 15m grid\n1,920x42 (28/6/6 complete days)\nCam 1-2 r = 0.1403 audit", fc="#F0FDF4", ec="#15803D", tc="#14532D")
    box(2.8, 4.1, 2.2, 1.35, "2. A1 Locked Selection (34d)", "5-Fold Expanding Blocked CV\nSARIMA locked (selection_lock.json)\n0.0394 Full Test MAE [0.034,0.046]", fc="#FEF3C7", ec="#B45309", tc="#78350F")
    box(5.5, 4.1, 2.1, 1.35, "3. A2/A4 & A3 Equal Protocols", "Protocol X/Y (68 feats, 5 seeds)\nHolm m=40; LSTM vs XGB inconcl.\nA3 GCN negative result", fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")
    box(8.0, 4.1, 1.75, 1.35, "4. v4 Extensions (Pre-Reg)", "Part T: Cam1..6 targets\nPart F: 54-cell 1s faults\nTrain-only D1-D4 & C4", fc="#F5F3FF", ec="#6D28D9", tc="#4C1D95")

    box(1.1, 1.35, 3.8, 1.45, "Research Deliverables (Chapters 1-7)", "RQ1-RQ3 bounded by claims table (no overclaiming)\n48+ automated pytest invariants (leakage, parity, non-circularity)", fc="#F8FAFC", ec="#475569", tc="#0F172A")
    box(5.5, 1.35, 4.1, 1.45, "Appendix B: Engineering Prototype (Excluded from Claims)", "XGBoost_Exp_B_App1_App2 (Train+Val bundle, NOT CV winner)\nFastAPI + Streamlit + Illustrative [0,1] thresholds + Synthetic 4-node graph", fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D")

    for (x1, y1, x2, y2) in [(2.38, 4.78, 2.72, 4.78), (5.08, 4.78, 5.42, 4.78), (7.68, 4.78, 7.92, 4.78), (3.9, 4.02, 3.0, 2.88), (6.5, 4.02, 7.4, 2.88)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#334155"))

    ax.text(5.0, 5.75, "Figure 1 (v2.7): Selection-Clean Research Workflow vs. Decoupled Engineering Prototype", ha="center", va="center", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_per_camera_skill(skill_df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-camera & Approach1_Queue Mean_15_60m skill (1 - MAE_m / MAE_ref) with 95% CIs on 26d."""
    sub = skill_df[(skill_df["stratum"] == "OOF_plus_Test_26d") & (skill_df["horizon"] == "Mean_15_60m")].copy()
    targets = ["Cam1_Queue", "Cam2_Queue", "Approach1_Queue", "Cam3_Queue", "Cam4_Queue", "Cam5_Queue", "Cam6_Queue"]
    models = ["SARIMA", "XGBoost_OwnCam", "XGBoost_6Cam", "LSTM_6Node_matched"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True)
    x = np.arange(len(targets))
    w = 0.19
    colors = ["#d4a017", "#3b82f6", "#10b981", "#8b5cf6"]

    for ax, ref in zip(axes, ["Persistence", "TimeOfDay_Profile"]):
        sref = sub[sub["ref_model"] == ref]
        for mi, m in enumerate(models):
            sm = sref[sref["model"] == m].set_index("target").reindex(targets)
            vals = sm["skill"].to_numpy(float)
            lo = np.maximum(0.0, vals - sm["skill_ci_low"].to_numpy(float))
            hi = np.maximum(0.0, sm["skill_ci_high"].to_numpy(float) - vals)
            ax.bar(x + (mi - 1.5) * w, vals, width=w, label=m, color=colors[mi], alpha=0.90, edgecolor="black", linewidth=0.4)
            ax.errorbar(x + (mi - 1.5) * w, vals, yerr=[lo, hi], fmt="none", ecolor="black", capsize=2.5, elinewidth=0.9)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(targets, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Skill Score (1 - MAE_model / MAE_ref, ±95% Day-Block CI)")
        ax.set_title(f"vs. {ref} (26-Day OOF+Test)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle("Part T: Per-Camera & Approach-Average Skill Scores (Never Averaged Across Cameras)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_fault_robustness_curve(cond_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Part F fault-injection robustness curve: MAE vs fault duration per strategy on OOF_20d."""
    sub = cond_df[
        (cond_df["eval_scope"] == "OOF_20d")
        & (cond_df["onset"] == "12:00:00")
        & (cond_df["fault_type"].isin(["freeze", "dropout", "drift"]))
    ].copy()
    durs = ["15m", "1h", "3h", "rest_of_day"]
    strategies = ["none", "paired_fallback", "last_known_good", "switch_own_app", "switch_tod_profile"]
    colors = {"none": "#dc2626", "paired_fallback": "#16a34a", "last_known_good": "#2563eb", "switch_own_app": "#9333ea", "switch_tod_profile": "#ea580c"}

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), sharey=True)
    for ax, sc in zip(axes, ["single_cam", "both_app1"]):
        ssc = sub[sub["scope"] == sc]
        ctrl = float(ssc["mae_control"].mean())
        ax.axhline(ctrl, color="black", linestyle=":", linewidth=1.4, label=f"Fault-Free Control ({ctrl:.4f})")
        for st in strategies:
            ys = [float(ssc[(ssc["strategy"] == st) & (ssc["duration"] == d)]["mae_strategy"].mean()) for d in durs]
            ax.plot(np.arange(len(durs)), ys, marker="o", linewidth=2.0, color=colors[st], label=st)
        ax.set_xticks(np.arange(len(durs)))
        ax.set_xticklabels(["15 min", "1 h", "3 h", "Rest of Day"])
        ax.set_xlabel("Injected Fault Duration (Onset 12:00 IST)")
        ax.set_ylabel("Mean Forecast MAE (Approach1_Queue, 20 OOF Days)")
        ax.set_title(f"Scope: {sc} (Mean over Freeze / Dropout / Drift)")
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("Part F: Fault-Injection Robustness Curve (MAE vs. Duration by Causal Strategy)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_v4_pairwise_forest(rq1c_df: pd.DataFrame, finf_df: pd.DataFrame, p6_df: pd.DataFrame, out_path: Path) -> None:
    """Combined forest plot of key v4 pairwise MAE differences with 95% day-block CIs vs +/-0.0020."""
    entries = []
    for _, r in rq1c_df[rq1c_df["stratum"] == "OOF_plus_Test_26d"].iterrows():
        entries.append((f"[RQ1c 26d] {r['target']}: 6Cam - OwnCam", r["diff_6cam_minus_own"], r["ci_low"], r["ci_high"], r["verdict"]))
    for _, r in finf_df[finf_df["fault_group"] == "ALL_FAULTS"].iterrows():
        entries.append((f"[Fault 20d] {r['strategy_1']} - {r['strategy_2']}", r["diff_mae"], r["ci_low"], r["ci_high"], r["verdict"]))
    for _, r in p6_df[p6_df["stratum"] == "OOF_plus_Test_26d"].iterrows():
        entries.append((f"[C1 P6 26d] {r['model_1']} - {r['model_2']}", r["diff_mae"], r["ci_low"], r["ci_high"], r["verdict"]))

    fig, ax = plt.subplots(figsize=(12.5, 0.42 * len(entries) + 1.8))
    ax.axvspan(-0.0020, 0.0020, color="#dcfce7", alpha=0.6, label="Practical Equivalence Band (±0.0020)")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ys = np.arange(len(entries))[::-1]
    cmap = {
        "significantly better": "#15803d", "significantly worse": "#b91c1c",
        "significant but small": "#d97706", "practically equivalent": "#2563eb", "inconclusive": "#6b7280",
    }
    for y, (lbl, pt, lo, hi, vd) in zip(ys, entries):
        col = cmap.get(vd, "#374151")
        ax.errorbar(pt, y, xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]], fmt="o", color=col, capsize=3, elinewidth=1.4)
        ax.text(max(hi, pt) + 0.0005, y, f"{vd} ({pt:+.4f})", va="center", fontsize=8.0, color=col)
    ax.set_yticks(ys)
    ax.set_yticklabels([e[0] for e in entries], fontsize=8.5)
    ax.set_xlabel("Paired MAE Difference (Negative Favors First Model / Strategy) ± 95% Day-Block CI")
    ax.set_title("v4 Study Key Pairwise Differences & Verdicts (Holm-Controlled)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def run_part_c(config_path: Path = DEFAULT_CONFIG_PATH, plan_path: Path = DEFAULT_PLAN_V4_PATH, workers: int = 4) -> None:
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    inf4_dir = PROJECT_ROOT / "results" / "inference_v4"
    fig27_dir = PROJECT_ROOT / "results" / "figures" / "v2.7"
    inf4_dir.mkdir(parents=True, exist_ok=True)
    fig27_dir.mkdir(parents=True, exist_ok=True)

    p6_df = run_c1_p6_inference(cfg, plan, inf4_dir, max_workers=workers)
    prepend_evaluation_report_banner()
    if plan["part_c_cleanup"]["c4_conformal_exploratory"]["enabled"]:
        run_c4_split_conformal(cfg, plan, inf4_dir)

    # C2: Regenerate latest figures into results/figures/v2.7/ + add new v4 figures
    generate_latest_figures(out_dir=fig27_dir)
    plot_workflow_diagram_v27(fig27_dir / "workflow_diagram_v27.png")
    skill_df = pd.read_csv(PROJECT_ROOT / "results" / "camera_targets" / "camera_targets_skill_ci.csv")
    rq1c_df = pd.read_csv(PROJECT_ROOT / "results" / "camera_targets" / "rq1c_cross_camera_ablation.csv")
    cond_df = pd.read_csv(PROJECT_ROOT / "results" / "fault_injection" / "fallback_condition_metrics.csv")
    finf_df = pd.read_csv(PROJECT_ROOT / "results" / "fault_injection" / "fallback_inference_oof20d.csv")

    plot_per_camera_skill(skill_df, fig27_dir / "per_camera_skill_plot.png")
    plot_fault_robustness_curve(cond_df, fig27_dir / "fault_injection_robustness_curve.png")
    plot_v4_pairwise_forest(rq1c_df, finf_df, p6_df, fig27_dir / "v4_pairwise_forest_plot.png")
    print(f"[Part C] All outputs & v2.7 figures saved -> {inf4_dir} & {fig27_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part C cleanup, figures, banner, and exploratory conformal intervals.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN_V4_PATH)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_part_c(config_path=args.config, plan_path=args.plan, workers=args.workers)


if __name__ == "__main__":
    main()
