"""
Inference Patches (Part P1-P4) on Saved Equal-Protocol Predictions.

Uses saved `results/equal_protocol/equal_protocol_predictions.parquet` and
`results/equal_protocol/per_model_per_seed_metrics.csv` ONLY (zero retraining).
Writes outputs exclusively to `results/inference_v2/`.

Does NOT modify `selection_lock.json`, `analysis_plan.json`, or any v1 result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.stage2_6_evaluation import CLEAN_DATES
from src.statistical_inference import (
    _day_arrays_from_model_df,
    _origin_abs_err_series,
    _seed_averaged_predictions,
    day_block_bootstrap,
    diebold_mariano_hln,
    holm_bonferroni,
    stationary_block_bootstrap,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V2_PLAN_PATH = PROJECT_ROOT / "analysis_plan_v2.json"

KEY_PER_SEED_PAIRS: List[Tuple[str, str]] = [
    ("XGBoost_Exp_B_App1_App2", "GRU_6Node_matched"),
    ("XGBoost_Exp_B_App1_App2", "LSTM_6Node_matched"),
    ("XGBoost_Exp_B_App1_App2", "GCN_GRU_6Node_matched"),
    ("XGBoost_Exp_B_App1_App2", "XGBoost_Exp_A_App1"),
    ("XGBoost_Exp_B_App1_App2", "XGBoost_6Cam"),
    ("XGBoost_Exp_B_App1_App2", "RandomForest"),
    ("GRU_6Node_matched", "GCN_GRU_6Node_matched"),
    ("GRU_6Node_matched", "LSTM_6Node_matched"),
    ("LSTM_6Node_matched", "SARIMA"),
    ("LSTM_6Node_matched", "GCN_GRU_6Node_matched"),
]


def classify_verdict_v2(
    point_diff: float,
    ci_low: float,
    ci_high: float,
    p_holm: float,
    delta_min: float = 0.0020,
) -> str:
    """Explicit 4-way practical + statistical verdict classifier (Part P3).

    - "practically equivalent": 95% day-block CI lies fully inside [-delta_min, +delta_min]
    - "significantly better": Holm p < 0.05 AND CI lies strictly below -delta_min
    - "significantly worse": Holm p < 0.05 AND CI lies strictly above +delta_min
    - "significant but small": Holm p < 0.05 AND CI overlaps [-delta_min, +delta_min]
    - "inconclusive": otherwise
    """
    _ = point_diff  # Direction follows strictly from CI bounds outside +/-delta_min
    if ci_low >= -delta_min and ci_high <= delta_min:
        return "practically equivalent"
    if np.isfinite(p_holm) and p_holm < 0.05:
        if ci_high < -delta_min:
            return "significantly better"
        if ci_low > delta_min:
            return "significantly worse"
        return "significant but small"
    return "inconclusive"


def _compute_pair_stats(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    n_boot: int,
    boot_seed: int,
    nw_maxlags: int,
    hln_h: int,
) -> Dict[str, Any]:
    """Compute day-block bootstrap, stationary bootstrap, DM-HAC-HLN, and daily Wilcoxon."""
    dates1, sums1, counts1 = _day_arrays_from_model_df(df1)
    dates2, sums2, counts2 = _day_arrays_from_model_df(df2)
    assert np.array_equal(dates1, dates2) and np.array_equal(counts1, counts2)
    n_days = len(dates1)

    diff_sums = sums1 - sums2
    pt_diff, ci_lo, ci_hi, boot_dist = day_block_bootstrap(diff_sums, counts1, n_boot=n_boot, seed=boot_seed)
    if n_days >= 6:
        _, st_lo, st_hi = stationary_block_bootstrap(
            diff_sums, counts1, expected_block_len=2.0, n_boot=n_boot, seed=boot_seed
        )
    else:
        st_lo, st_hi = float("nan"), float("nan")

    prob_m1_better = float(np.mean(boot_dist < 0.0))
    n_le = int(np.sum(boot_dist <= 0.0))
    n_ge = int(np.sum(boot_dist >= 0.0))
    p_boot = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_boot + 1.0)))

    s1 = _origin_abs_err_series(df1)
    s2 = _origin_abs_err_series(df2)
    assert s1.index.equals(s2.index)
    origin_diff = (s1 - s2).to_numpy(dtype=float)
    dm_res = diebold_mariano_hln(origin_diff, nw_maxlags=nw_maxlags, hln_horizon=hln_h)

    day_diff = diff_sums / counts1
    if n_days >= 3 and np.any(np.abs(day_diff) > 1e-15):
        try:
            _, p_wilcox = stats.wilcoxon(day_diff, zero_method="wilcox", alternative="two-sided")
            p_wilcox = float(p_wilcox)
        except Exception:
            p_wilcox = float("nan")
    else:
        p_wilcox = float("nan")

    return {
        "n_days_effective": int(n_days),
        "n_origins": int(len(origin_diff)),
        "mae_diff_m1_minus_m2": float(pt_diff),
        "day_boot_ci_low": float(ci_lo),
        "day_boot_ci_high": float(ci_hi),
        "stationary_boot_ci_low": float(st_lo),
        "stationary_boot_ci_high": float(st_hi),
        "prob_m1_better": float(prob_m1_better),
        "raw_p_boot": float(p_boot),
        "dm_stat_hln": float(dm_res["dm_stat"]),
        "raw_p_dm": float(dm_res["p_value"]),
        "loss_diff_lag1_autocorr": float(dm_res["lag1_autocorr"]),
        "wilcoxon_p_day": float(p_wilcox),
    }


def build_strata_frames(preds_df: pd.DataFrame) -> Dict[str, Tuple[pd.DataFrame, str]]:
    """Build exact 4 Protocol X inference strata requested in P2."""
    avg_oof = _seed_averaged_predictions(preds_df, "Protocol_X", "OOF_CV")
    avg_te_x = _seed_averaged_predictions(preds_df, "Protocol_X", "Test")

    oof_ts_folds = preds_df[
        (preds_df["protocol"] == "Protocol_X") & (preds_df["split_scope"] == "OOF_CV")
    ][["timestamp", "fold_id"]].drop_duplicates()
    oof_ts_folds["timestamp"] = pd.to_datetime(oof_ts_folds["timestamp"])
    avg_oof_folded = avg_oof.merge(oof_ts_folds, on="timestamp", how="left")
    avg_oof_f45 = avg_oof_folded[avg_oof_folded["fold_id"].isin([4, 5])].drop(columns=["fold_id"]).copy()

    assert set(avg_oof["date"]).isdisjoint(set(avg_te_x["date"]))
    avg_comb = pd.concat([avg_oof, avg_te_x], ignore_index=True)
    avg_clean = avg_te_x[avg_te_x["date"].isin(CLEAN_DATES)].copy()

    return {
        "Test_6d": (
            avg_te_x,
            "All models trained on 34d; Test days seen prior to A1; Clean/Anomalous partition is post hoc",
        ),
        "OOF_Folds4_5_8d": (
            avg_oof_f45,
            "Late CV folds 4-5 only (trained on 25d and 29d); tuning used same 5-fold CV",
        ),
        "OOF_plus_Test_26d": (
            avg_comb,
            "Pooled 20d OOF (13-29d train) + 6d Test (34d train); primary combined inference sample",
        ),
        "Clean_3d": (
            avg_clean,
            "Descriptive only: very low power (n=3 clean days); Test days seen prior to A1; post-hoc partition",
        ),
    }


def run_pairwise_and_stratified_v2(
    plan: Dict[str, Any],
    preds_df: pd.DataFrame,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run P1 (extended pairs), P2 (4 strata), and P3 (explicit 4-way verdicts)."""
    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])

    v1_pairs: List[Tuple[str, str]] = [tuple(p) for p in plan["v1_pairwise_comparisons"]]
    ext_entries: List[Dict[str, Any]] = plan["v2_extended_pairwise_comparisons"]
    strata = build_strata_frames(preds_df)

    # Deduplicate hypotheses for extended Holm adjustment (avoid double-counting reversed orientation or duplicates)
    # Every entry has unique unordered key frozenset({m1, m2}); unique ordered list keeps all requested labels.
    all_rows: List[Dict[str, Any]] = []
    for strat_name, (df_strat, strat_note) in strata.items():
        stat_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for entry in ext_entries:
            m1, m2 = entry["pair"]
            df1 = df_strat[df_strat["model"] == m1]
            df2 = df_strat[df_strat["model"] == m2]
            stat_cache[(m1, m2)] = _compute_pair_stats(df1, df2, n_boot, boot_seed, nw_maxlags, hln_h)

        # 1. Original v1 Holm family (exact m = 34)
        v1_raw_boot = [stat_cache[p]["raw_p_boot"] for p in v1_pairs]
        v1_raw_dm = [stat_cache[p]["raw_p_dm"] for p in v1_pairs]
        v1_holm_boot = dict(zip(v1_pairs, holm_bonferroni(v1_raw_boot)))
        v1_holm_dm = dict(zip(v1_pairs, holm_bonferroni(v1_raw_dm)))

        # 2. Unique unordered hypotheses for v2 extended Holm family (m = 40 unique unordered pairs:
        # 34 original v1 + 5 new LSTM_matched pairs + 1 Persistence vs TimeOfDay_Profile reconciliation pair)
        unique_keys: List[frozenset] = []
        unique_rep_boot: List[float] = []
        unique_rep_dm: List[float] = []
        seen_keys = set()
        for entry in ext_entries:
            pair = tuple(entry["pair"])
            uk = frozenset(pair)
            if uk not in seen_keys:
                seen_keys.add(uk)
                unique_keys.append(uk)
                unique_rep_boot.append(stat_cache[pair]["raw_p_boot"])
                unique_rep_dm.append(stat_cache[pair]["raw_p_dm"])
        ext_holm_boot_map = dict(zip(unique_keys, holm_bonferroni(unique_rep_boot)))
        ext_holm_dm_map = dict(zip(unique_keys, holm_bonferroni(unique_rep_dm)))

        mean_rho1 = float(np.mean([stat_cache[tuple(e["pair"])]["loss_diff_lag1_autocorr"] for e in ext_entries]))

        for entry in ext_entries:
            pair = tuple(entry["pair"])
            st = stat_cache[pair]
            uk = frozenset(pair)
            hb_v1 = v1_holm_boot.get(pair, float("nan"))
            hd_v1 = v1_holm_dm.get(pair, float("nan"))
            hb_ext = ext_holm_boot_map[uk]
            hd_ext = ext_holm_dm_map[uk]

            v_v1 = (
                classify_verdict_v2(st["mae_diff_m1_minus_m2"], st["day_boot_ci_low"], st["day_boot_ci_high"], hb_v1, delta_min)
                if np.isfinite(hb_v1)
                else "N/A (post-hoc pair)"
            )
            v_ext = classify_verdict_v2(
                st["mae_diff_m1_minus_m2"], st["day_boot_ci_low"], st["day_boot_ci_high"], hb_ext, delta_min
            )
            all_rows.append({
                "stratum": strat_name,
                "model_1": pair[0],
                "model_2": pair[1],
                "origin_label": entry["origin_label"],
                "n_days_effective": st["n_days_effective"],
                "n_origins": st["n_origins"],
                "stratum_mean_lag1_autocorr": mean_rho1,
                "loss_diff_lag1_autocorr": st["loss_diff_lag1_autocorr"],
                "mae_diff_m1_minus_m2": st["mae_diff_m1_minus_m2"],
                "day_boot_ci_low": st["day_boot_ci_low"],
                "day_boot_ci_high": st["day_boot_ci_high"],
                "stationary_boot_ci_low": st["stationary_boot_ci_low"],
                "stationary_boot_ci_high": st["stationary_boot_ci_high"],
                "prob_m1_better": st["prob_m1_better"],
                "raw_p_boot": st["raw_p_boot"],
                "holm_p_boot_v1_34": hb_v1,
                "verdict_v1_34": v_v1,
                "holm_p_boot_ext_40": hb_ext,
                "verdict_ext_40": v_ext,
                "dm_stat_hln": st["dm_stat_hln"],
                "raw_p_dm": st["raw_p_dm"],
                "holm_p_dm_v1_34": hd_v1,
                "holm_p_dm_ext_40": hd_ext,
                "wilcoxon_p_day": st["wilcoxon_p_day"],
                "stratum_note": strat_note,
            })

    full_df = pd.DataFrame(all_rows)

    # Compare verdicts across strata against pooled `OOF_plus_Test_26d`
    pooled_map = (
        full_df[full_df["stratum"] == "OOF_plus_Test_26d"]
        .set_index(["model_1", "model_2"])["verdict_ext_40"]
        .to_dict()
    )
    full_df["pooled_26d_verdict"] = [
        pooled_map[(r["model_1"], r["model_2"])] for _, r in full_df.iterrows()
    ]
    full_df["verdict_agrees_with_pooled"] = full_df["verdict_ext_40"] == full_df["pooled_26d_verdict"]

    # Track pairs whose verdict changes across (Test_6d, OOF_Folds4_5_8d, OOF_plus_Test_26d, Clean_3d)
    change_map = (
        full_df.groupby(["model_1", "model_2"])["verdict_ext_40"]
        .nunique()
        .gt(1)
        .to_dict()
    )
    full_df["verdict_changes_across_strata"] = [
        bool(change_map[(r["model_1"], r["model_2"])]) for _, r in full_df.iterrows()
    ]

    full_df.to_csv(out_dir / "pairwise_tests_extended.csv", index=False)

    # Compact P2 stratified verdict wide table (one row per comparison pair)
    piv_rows: List[Dict[str, Any]] = []
    for entry in ext_entries:
        m1, m2 = entry["pair"]
        sub = full_df[(full_df["model_1"] == m1) & (full_df["model_2"] == m2)].set_index("stratum")
        r_pool = sub.loc["OOF_plus_Test_26d"]
        r_f45 = sub.loc["OOF_Folds4_5_8d"]
        r_t6 = sub.loc["Test_6d"]
        r_c3 = sub.loc["Clean_3d"]
        piv_rows.append({
            "model_1": m1,
            "model_2": m2,
            "origin_label": entry["origin_label"],
            "pooled_26d_diff": r_pool["mae_diff_m1_minus_m2"],
            "pooled_26d_ci": f"[{r_pool['day_boot_ci_low']:+.5f}, {r_pool['day_boot_ci_high']:+.5f}]",
            "pooled_26d_holm_p": r_pool["holm_p_boot_ext_40"],
            "pooled_26d_verdict": r_pool["verdict_ext_40"],
            "f45_8d_diff": r_f45["mae_diff_m1_minus_m2"],
            "f45_8d_holm_p": r_f45["holm_p_boot_ext_40"],
            "f45_8d_verdict": r_f45["verdict_ext_40"],
            "f45_agrees_pooled": r_f45["verdict_agrees_with_pooled"],
            "test_6d_diff": r_t6["mae_diff_m1_minus_m2"],
            "test_6d_holm_p": r_t6["holm_p_boot_ext_40"],
            "test_6d_verdict": r_t6["verdict_ext_40"],
            "test6_agrees_pooled": r_t6["verdict_agrees_with_pooled"],
            "clean_3d_diff": r_c3["mae_diff_m1_minus_m2"],
            "clean_3d_holm_p": r_c3["holm_p_boot_ext_40"],
            "clean_3d_verdict": r_c3["verdict_ext_40"],
            "clean3_agrees_pooled": r_c3["verdict_agrees_with_pooled"],
            "any_stratum_change": r_pool["verdict_changes_across_strata"],
        })
    strat_df = pd.DataFrame(piv_rows)
    strat_df.to_csv(out_dir / "stratified_verdicts.csv", index=False)
    return full_df, strat_df


def run_protocol_xy_and_per_seed(
    plan: Dict[str, Any],
    preds_df: pd.DataFrame,
    per_seed_df: pd.DataFrame,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build P4 side-by-side Protocol X vs Y table and per-seed sensitivity tests."""
    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])
    seeds = [str(s) for s in plan["seeds"]]

    # 1. Side-by-side Protocol X vs Y on Test 288 origins (all 13 models)
    ps_te = per_seed_df[(per_seed_df["split_scope"] == "Test") & (per_seed_df["test_subset"] == "All")].copy()
    agg_ps = (
        ps_te.groupby(["protocol", "model", "model_family"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mae_mean=("mae", "mean"),
            mae_seed_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            wmape_mean=("wmape", "mean"),
        )
    )
    agg_ps["mae_seed_std"] = agg_ps["mae_seed_std"].fillna(0.0)

    ens_rows: List[Dict[str, Any]] = []
    for prot in ("Protocol_X", "Protocol_Y"):
        avg = _seed_averaged_predictions(preds_df, prot, "Test")
        for m_name, grp in avg.groupby("model"):
            ens_rows.append({"protocol": prot, "model": m_name, "mae_seed_avg": float(grp["abs_err"].mean())})
    ens_df = pd.DataFrame(ens_rows)
    agg_full = agg_ps.merge(ens_df, on=["protocol", "model"], how="left")

    px = agg_full[agg_full["protocol"] == "Protocol_X"].sort_values("mae_mean").copy()
    py = agg_full[agg_full["protocol"] == "Protocol_Y"].sort_values("mae_mean").copy()
    px["rank_X"] = np.arange(1, len(px) + 1)
    py["rank_Y"] = np.arange(1, len(py) + 1)

    side = px[["model", "model_family", "n_seeds", "mae_mean", "mae_seed_std", "mae_seed_avg", "rmse_mean", "wmape_mean", "rank_X"]].rename(
        columns={
            "mae_mean": "mae_mean_X",
            "mae_seed_std": "mae_seed_std_X",
            "mae_seed_avg": "mae_seed_avg_X",
            "rmse_mean": "rmse_mean_X",
            "wmape_mean": "wmape_mean_X",
        }
    ).merge(
        py[["model", "mae_mean", "mae_seed_std", "mae_seed_avg", "rmse_mean", "wmape_mean", "rank_Y"]].rename(
            columns={
                "mae_mean": "mae_mean_Y",
                "mae_seed_std": "mae_seed_std_Y",
                "mae_seed_avg": "mae_seed_avg_Y",
                "rmse_mean": "rmse_mean_Y",
                "wmape_mean": "wmape_mean_Y",
            }
        ),
        on="model",
    )
    side["mae_delta_Y_minus_X"] = side["mae_mean_Y"] - side["mae_mean_X"]
    side["ensemble_bonus_X"] = side["mae_mean_X"] - side["mae_seed_avg_X"]
    side["ensemble_bonus_Y"] = side["mae_mean_Y"] - side["mae_seed_avg_Y"]
    side["rank_shift_X_minus_Y"] = side["rank_X"] - side["rank_Y"]
    side["ranking_disagrees_flag"] = side["rank_shift_X_minus_Y"].abs() >= 2
    side["disclosure"] = "Descriptive/confirmatory only; Test days seen before A1"
    side = side.sort_values("rank_X")
    side.to_csv(out_dir / "protocol_xy_side_by_side.csv", index=False)

    # 2. Per-seed (non-ensemble) sensitivity for key pairs on Test_6d, OOF_Folds4_5_8d, OOF_plus_Test_26d
    oof_raw = preds_df[(preds_df["protocol"] == "Protocol_X") & (preds_df["split_scope"] == "OOF_CV")].copy()
    oof_raw["timestamp"] = pd.to_datetime(oof_raw["timestamp"])
    oof_raw["abs_err"] = np.abs(oof_raw["y_true"] - oof_raw["y_pred"])
    te_raw = preds_df[(preds_df["protocol"] == "Protocol_X") & (preds_df["split_scope"] == "Test")].copy()
    te_raw["timestamp"] = pd.to_datetime(te_raw["timestamp"])
    te_raw["abs_err"] = np.abs(te_raw["y_true"] - te_raw["y_pred"])
    oof_f45_raw = oof_raw[oof_raw["fold_id"].isin([4, 5])].copy()
    comb_raw = pd.concat([oof_raw, te_raw], ignore_index=True)

    raw_strata = {
        "Test_6d": te_raw,
        "OOF_Folds4_5_8d": oof_f45_raw,
        "OOF_plus_Test_26d": comb_raw,
    }

    sens_rows: List[Dict[str, Any]] = []
    for strat_name, df_s in raw_strata.items():
        # Ensemble baseline first
        avg_s = (
            df_s.groupby(["model", "timestamp", "date", "horizon"], as_index=False)
            .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
        )
        avg_s["abs_err"] = np.abs(avg_s["y_true"] - avg_s["y_pred"])

        for m1, m2 in KEY_PER_SEED_PAIRS:
            st_ens = _compute_pair_stats(
                avg_s[avg_s["model"] == m1], avg_s[avg_s["model"] == m2], n_boot, boot_seed, nw_maxlags, hln_h
            )
            seed_diffs, seed_p_boots, seed_p_dms = [], [], []
            for s in seeds:
                d1 = df_s[df_s["model"] == m1]
                d1_s = d1[d1["seed"] == s] if (d1["seed"] == s).any() else d1[d1["seed"] == "deterministic"]
                d2 = df_s[df_s["model"] == m2]
                d2_s = d2[d2["seed"] == s] if (d2["seed"] == s).any() else d2[d2["seed"] == "deterministic"]
                st_s = _compute_pair_stats(d1_s, d2_s, 2000, boot_seed, nw_maxlags, hln_h)
                seed_diffs.append(st_s["mae_diff_m1_minus_m2"])
                seed_p_boots.append(st_s["raw_p_boot"])
                seed_p_dms.append(st_s["raw_p_dm"])
                sens_rows.append({
                    "stratum": strat_name,
                    "model_1": m1,
                    "model_2": m2,
                    "mode": f"single_seed_{s}",
                    "n_days_effective": st_s["n_days_effective"],
                    "mae_diff_m1_minus_m2": st_s["mae_diff_m1_minus_m2"],
                    "day_boot_ci_low": st_s["day_boot_ci_low"],
                    "day_boot_ci_high": st_s["day_boot_ci_high"],
                    "raw_p_boot": st_s["raw_p_boot"],
                    "raw_p_dm": st_s["raw_p_dm"],
                    "abs_mae_gt_delta": abs(st_s["mae_diff_m1_minus_m2"]) > delta_min,
                    "ensemble_vs_single_note": "Single stochastic draw (5-seed DL ensemble NOT averaged)",
                })
            sens_rows.append({
                "stratum": strat_name,
                "model_1": m1,
                "model_2": m2,
                "mode": "mean_over_5_single_seeds",
                "n_days_effective": st_ens["n_days_effective"],
                "mae_diff_m1_minus_m2": float(np.mean(seed_diffs)),
                "day_boot_ci_low": float(np.min(seed_diffs)),
                "day_boot_ci_high": float(np.max(seed_diffs)),
                "raw_p_boot": float(np.mean(seed_p_boots)),
                "raw_p_dm": float(np.mean(seed_p_dms)),
                "abs_mae_gt_delta": abs(float(np.mean(seed_diffs))) > delta_min,
                "ensemble_vs_single_note": "Summary across 5 individual seeds (CI columns store min/max seed diff)",
            })
            sens_rows.append({
                "stratum": strat_name,
                "model_1": m1,
                "model_2": m2,
                "mode": "5seed_ensemble",
                "n_days_effective": st_ens["n_days_effective"],
                "mae_diff_m1_minus_m2": st_ens["mae_diff_m1_minus_m2"],
                "day_boot_ci_low": st_ens["day_boot_ci_low"],
                "day_boot_ci_high": st_ens["day_boot_ci_high"],
                "raw_p_boot": st_ens["raw_p_boot"],
                "raw_p_dm": st_ens["raw_p_dm"],
                "abs_mae_gt_delta": abs(st_ens["mae_diff_m1_minus_m2"]) > delta_min,
                "ensemble_vs_single_note": "5-seed averaged DL prediction vs XGBoost",
            })

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "per_seed_sensitivity.csv", index=False)
    return side, sens_df


def run_all_inference_v2(
    plan_path: Path = DEFAULT_V2_PLAN_PATH,
    out_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Execute Part P1-P4 inference patches on saved predictions without retraining."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    eq_dir = PROJECT_ROOT / "results" / "equal_protocol"
    res_dir = out_dir or (PROJECT_ROOT / "results" / "inference_v2")
    res_dir.mkdir(parents=True, exist_ok=True)

    preds_df = pd.read_parquet(eq_dir / "equal_protocol_predictions.parquet")
    per_seed_df = pd.read_csv(eq_dir / "per_model_per_seed_metrics.csv")

    full_df, strat_df = run_pairwise_and_stratified_v2(plan, preds_df, res_dir)
    side_df, sens_df = run_protocol_xy_and_per_seed(plan, preds_df, per_seed_df, res_dir)

    print("\n=== PART P1-P4 INFERENCE PATCHES COMPLETE ===")
    print(f"Saved results/inference_v2/: pairwise_tests_extended.csv ({len(full_df)} rows), "
          f"stratified_verdicts.csv ({len(strat_df)} rows), protocol_xy_side_by_side.csv ({len(side_df)} rows), "
          f"per_seed_sensitivity.csv ({len(sens_df)} rows)")
    return {
        "pairwise_extended": full_df,
        "stratified_verdicts": strat_df,
        "protocol_xy": side_df,
        "per_seed_sensitivity": sens_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part P1-P4 Inference Patches (saved predictions only).")
    parser.add_argument("--plan", type=Path, default=DEFAULT_V2_PLAN_PATH)
    args = parser.parse_args()
    run_all_inference_v2(plan_path=args.plan)


if __name__ == "__main__":
    main()
