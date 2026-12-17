"""
Statistical Inference Suite (A4): Day-Block Bootstrap, Stationary Block Bootstrap,
Diebold-Mariano (Newey-West HAC + HLN), Daily Wilcoxon Signed-Rank,
Holm-Bonferroni Multiple-Comparison Control, and Horizon-Wise Skill CIs.

HARD CONSTRAINT: All bootstrap resampling is strictly at the DAY level, never row level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN_PATH = PROJECT_ROOT / "analysis_plan.json"


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down adjustment preserving original pair order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: (float("inf") if np.isnan(kv[1]) else kv[1]))
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        if np.isnan(p_val):
            adj[orig_idx] = float("nan")
            continue
        raw_adj = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, raw_adj)
        adj[orig_idx] = running_max
    return adj


def day_block_bootstrap(
    day_sums: np.ndarray,
    day_counts: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float, np.ndarray]:
    """Resample whole calendar days with replacement and return (point, ci_low, ci_high, boot_dist)."""
    n_days = len(day_sums)
    if n_days == 0 or np.sum(day_counts) == 0:
        raise ValueError("Empty daily arrays passed to day_block_bootstrap.")
    point_est = float(np.sum(day_sums) / np.sum(day_counts))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot_num = day_sums[idx].sum(axis=1)
    boot_den = day_counts[idx].sum(axis=1)
    boot_dist = boot_num / boot_den
    ci_low = float(np.percentile(boot_dist, 2.5))
    ci_high = float(np.percentile(boot_dist, 97.5))
    return point_est, ci_low, ci_high, boot_dist


def stationary_block_bootstrap(
    day_sums: np.ndarray,
    day_counts: np.ndarray,
    expected_block_len: float = 2.0,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Circular Politis-Romano stationary bootstrap across chronologically ordered days."""
    n_days = len(day_sums)
    point_est = float(np.sum(day_sums) / np.sum(day_counts))
    p_restart = 1.0 / max(1.0, float(expected_block_len))
    rng = np.random.default_rng(seed)

    # Vectorized index construction for n_boot chains of length n_days
    starts = rng.integers(0, n_days, size=(n_boot, n_days))
    restarts = rng.random(size=(n_boot, n_days)) < p_restart
    idx = np.empty((n_boot, n_days), dtype=int)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n_days):
        idx[:, t] = np.where(restarts[:, t], starts[:, t], (idx[:, t - 1] + 1) % n_days)

    boot_dist = day_sums[idx].sum(axis=1) / day_counts[idx].sum(axis=1)
    return point_est, float(np.percentile(boot_dist, 2.5)), float(np.percentile(boot_dist, 97.5))


def diebold_mariano_hln(
    loss_diff: np.ndarray,
    nw_maxlags: int = 8,
    hln_horizon: int = 4,
) -> Dict[str, float]:
    """Diebold-Mariano test with Newey-West Bartlett HAC variance and HLN correction.

    Args:
        loss_diff: Chronologically ordered per-origin loss differential (L1 - L2).
        nw_maxlags: Bandwidth K for Bartlett weights (1 - k / (K + 1)).
        hln_horizon: Forecast horizon h used in HLN small-sample correction.
    """
    d = np.asarray(loss_diff, dtype=float)
    T = len(d)
    if T < 3:
        return {"dm_stat": float("nan"), "p_value": float("nan"), "hac_var": float("nan"), "lag1_autocorr": float("nan")}

    d_bar = float(np.mean(d))
    u = d - d_bar
    gamma_0 = float(np.dot(u, u) / T)
    if gamma_0 <= 1e-18:
        return {"dm_stat": 0.0, "p_value": 1.0, "hac_var": 0.0, "lag1_autocorr": 0.0}

    k_max = min(int(nw_maxlags), T - 1)
    hac_var = gamma_0
    gamma_1 = 0.0
    for k in range(1, k_max + 1):
        gk = float(np.dot(u[k:], u[:-k]) / T)
        if k == 1:
            gamma_1 = gk
        weight = 1.0 - (k / (k_max + 1.0))
        hac_var += 2.0 * weight * gk

    lag1_rho = gamma_1 / gamma_0 if k_max >= 1 else float(np.dot(u[1:], u[:-1]) / T) / gamma_0
    # Guard against tiny numerical non-positivity
    hac_var = max(hac_var, 1e-18)
    var_dbar = hac_var / T
    dm_raw = d_bar / np.sqrt(var_dbar)

    h_eff = max(1, min(int(hln_horizon), T // 2))
    hln_num = T + 1.0 - 2.0 * h_eff + (h_eff * (h_eff - 1.0)) / T
    hln_factor = float(np.sqrt(max(hln_num, 1e-9) / T))
    dm_hln = float(dm_raw * hln_factor)
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=T - 1)))
    return {
        "dm_stat": dm_hln,
        "p_value": p_val,
        "hac_var": float(hac_var),
        "lag1_autocorr": float(lag1_rho),
    }


def _seed_averaged_predictions(preds_df: pd.DataFrame, protocol: str, split_scope: str) -> pd.DataFrame:
    """Average `y_pred` across seeds for each (model, timestamp, horizon), preserving day labels."""
    sub = preds_df[(preds_df["protocol"] == protocol) & (preds_df["split_scope"] == split_scope)].copy()
    sub["timestamp"] = pd.to_datetime(sub["timestamp"])
    avg = (
        sub.groupby(["model", "model_family", "timestamp", "date", "horizon", "horizon_min"], as_index=False)
        .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    )
    avg["abs_err"] = np.abs(avg["y_true"] - avg["y_pred"])
    return avg


def _day_arrays_from_model_df(df_m: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ordered (dates, daily_abs_err_sum, daily_count) per calendar day."""
    grp = (
        df_m.groupby("date", as_index=False)
        .agg(err_sum=("abs_err", "sum"), n_obs=("abs_err", "count"))
        .sort_values("date")
    )
    return grp["date"].to_numpy(), grp["err_sum"].to_numpy(dtype=float), grp["n_obs"].to_numpy(dtype=float)


def _origin_abs_err_series(df_m: pd.DataFrame) -> pd.Series:
    """Mean abs error across 4 horizons per chronologically ordered origin timestamp."""
    s = df_m.groupby("timestamp")["abs_err"].mean().sort_index()
    return s


def _skill_bootstrap(
    sums_m: np.ndarray,
    counts_m: np.ndarray,
    sums_ref: np.ndarray,
    counts_ref: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    n_days = len(sums_m)
    mae_m = float(np.sum(sums_m) / np.sum(counts_m))
    mae_r = float(np.sum(sums_ref) / np.sum(counts_ref))
    point = 1.0 - (mae_m / mae_r)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    b_m = sums_m[idx].sum(axis=1) / counts_m[idx].sum(axis=1)
    b_r = sums_ref[idx].sum(axis=1) / counts_ref[idx].sum(axis=1)
    b_skill = 1.0 - (b_m / b_r)
    return float(point), float(np.percentile(b_skill, 2.5)), float(np.percentile(b_skill, 97.5))


def _verdict(point_diff: float, ci_low: float, ci_high: float, p_holm: float, delta_min: float) -> str:
    if ci_low >= -delta_min and ci_high <= delta_min:
        return "practically equivalent"
    if p_holm < 0.05 and (ci_high < 0.0 or ci_low > 0.0):
        return "significantly better (model_1)" if point_diff < 0.0 else "significantly better (model_2)"
    return "inconclusive"


def run_statistical_inference(
    plan_path: Path = DEFAULT_PLAN_PATH,
    preds_path: Optional[Path] = None,
    per_seed_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Compute per-model CIs, paired tests with Holm control, and skill CIs on day blocks."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])
    pairs: List[Tuple[str, str]] = [tuple(p) for p in plan["pairwise_comparisons"]]

    eq_dir = PROJECT_ROOT / "results" / "equal_protocol"
    inf_dir = out_dir or (PROJECT_ROOT / "results" / "inference")
    inf_dir.mkdir(parents=True, exist_ok=True)

    preds_df = pd.read_parquet(preds_path or (eq_dir / "equal_protocol_predictions.parquet"))
    per_seed_df = pd.read_csv(per_seed_path or (eq_dir / "per_model_per_seed_metrics.csv"))

    # Build Protocol X datasets for inference:
    # 1) OOF_CV (20 days, 960 origins)
    # 2) Test_All (6 days, 288 origins)
    # 3) OOF_plus_Test (26 days, 1,248 origins — primary combined inference sample)
    # 4) Test_Clean_3d (3 days, 144 origins — low-power descriptive sensitivity check)
    avg_oof = _seed_averaged_predictions(preds_df, "Protocol_X", "OOF_CV")
    avg_te_x = _seed_averaged_predictions(preds_df, "Protocol_X", "Test")
    avg_te_y = _seed_averaged_predictions(preds_df, "Protocol_Y", "Test")

    # Verify zero overlap between OOF_CV days (20) and Test days (6)
    assert set(avg_oof["date"]).isdisjoint(set(avg_te_x["date"]))
    avg_comb = pd.concat([avg_oof, avg_te_x], ignore_index=True)

    regimes: Dict[str, Tuple[str, pd.DataFrame]] = {
        "Protocol_X_OOF_plus_Test_26d": ("Protocol_X", avg_comb),
        "Protocol_X_OOF_20d": ("Protocol_X", avg_oof),
        "Protocol_X_Test_6d": ("Protocol_X", avg_te_x),
        "Protocol_X_Clean_3d": ("Protocol_X", avg_te_x[avg_te_x["date"].isin(CLEAN_DATES)].copy()),
        "Protocol_Y_Test_6d": ("Protocol_Y", avg_te_y),
    }

    # 1. Per-model uncertainty (results/inference/model_ci.csv)
    ci_rows: List[Dict[str, Any]] = []
    for reg_name, (prot_key, df_reg) in regimes.items():
        n_days = int(df_reg["date"].nunique())
        for m_name, grp in df_reg.groupby("model"):
            _, d_sums, d_counts = _day_arrays_from_model_df(grp)
            pt, c_lo, c_hi, _ = day_block_bootstrap(d_sums, d_counts, n_boot=n_boot, seed=boot_seed)
            _, s_lo, s_hi = stationary_block_bootstrap(d_sums, d_counts, expected_block_len=2.0, n_boot=n_boot, seed=boot_seed)

            # Seed variance & Fold variance from per_seed_metrics / OOF
            scope_lookup = "Test" if "Test_6d" in reg_name or "Clean_3d" in reg_name else ("OOF_CV" if reg_name == "Protocol_X_OOF_20d" else "Test")
            sub_lbl = "Clean_Days_3d" if "Clean_3d" in reg_name else "All"
            ps_sub = per_seed_df[(per_seed_df["protocol"] == prot_key) & (per_seed_df["split_scope"] == scope_lookup) & (per_seed_df["test_subset"] == sub_lbl) & (per_seed_df["model"] == m_name)]
            seed_sd = float(ps_sub["mae"].std(ddof=1)) if len(ps_sub) > 1 else 0.0

            fold_sd = float("nan")
            if reg_name in ("Protocol_X_OOF_20d", "Protocol_X_OOF_plus_Test_26d"):
                # 5 CV fold MAEs on seed-averaged OOF
                oof_m = avg_oof[avg_oof["model"] == m_name]
                # Map timestamps back to fold_id
                ts_fold = preds_df[(preds_df["protocol"] == "Protocol_X") & (preds_df["split_scope"] == "OOF_CV") & (preds_df["model"] == m_name)][["timestamp", "fold_id"]].drop_duplicates()
                ts_fold["timestamp"] = pd.to_datetime(ts_fold["timestamp"])
                merged_f = oof_m.merge(ts_fold, on="timestamp", how="left")
                fold_sd = float(merged_f.groupby("fold_id")["abs_err"].mean().std(ddof=1))

            ci_rows.append({
                "regime": reg_name,
                "model": m_name,
                "n_days": n_days,
                "n_origins": int(grp["timestamp"].nunique()),
                "mae_seed_avg": pt,
                "seed_mae_std": seed_sd,
                "cv_fold_mae_std": fold_sd,
                "day_boot_ci_low": c_lo,
                "day_boot_ci_high": c_hi,
                "stationary_boot_ci_low": s_lo if n_days >= 6 else float("nan"),
                "stationary_boot_ci_high": s_hi if n_days >= 6 else float("nan"),
                "note": "descriptive/confirmatory, not used for selection",
            })
    model_ci_df = pd.DataFrame(ci_rows).sort_values(["regime", "mae_seed_avg"])
    model_ci_df.to_csv(inf_dir / "model_ci.csv", index=False)

    # 2. Pairwise tests with Holm-Bonferroni per regime (results/inference/pairwise_tests.csv)
    pair_rows: List[Dict[str, Any]] = []
    for reg_name, (_, df_reg) in regimes.items():
        n_days = int(df_reg["date"].nunique())
        raw_p_boot: List[float] = []
        temp_rows: List[Dict[str, Any]] = []
        for m1, m2 in pairs:
            df1 = df_reg[df_reg["model"] == m1]
            df2 = df_reg[df_reg["model"] == m2]
            dates1, sums1, counts1 = _day_arrays_from_model_df(df1)
            dates2, sums2, counts2 = _day_arrays_from_model_df(df2)
            assert np.array_equal(dates1, dates2) and np.array_equal(counts1, counts2)

            diff_sums = sums1 - sums2
            pt_diff, ci_lo, ci_hi, boot_dist = day_block_bootstrap(diff_sums, counts1, n_boot=n_boot, seed=boot_seed)
            _, st_lo, st_hi = stationary_block_bootstrap(diff_sums, counts1, expected_block_len=2.0, n_boot=n_boot, seed=boot_seed)
            prob_m1_better = float(np.mean(boot_dist < 0.0))
            n_le = int(np.sum(boot_dist <= 0.0))
            n_ge = int(np.sum(boot_dist >= 0.0))
            p_boot = float(min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_boot + 1.0)))

            # Secondary: Diebold-Mariano with Newey-West HAC + HLN on per-origin mean abs err diff
            s1 = _origin_abs_err_series(df1)
            s2 = _origin_abs_err_series(df2)
            assert s1.index.equals(s2.index)
            origin_diff = (s1 - s2).to_numpy(dtype=float)
            dm_res = diebold_mariano_hln(origin_diff, nw_maxlags=nw_maxlags, hln_horizon=hln_h)

            # Tertiary: Wilcoxon signed-rank on per-day mean differentials
            day_diff = diff_sums / counts1
            if n_days >= 3 and np.any(np.abs(day_diff) > 1e-15):
                try:
                    _, p_wilcox = stats.wilcoxon(day_diff, zero_method="wilcox", alternative="two-sided")
                    p_wilcox = float(p_wilcox)
                except Exception:
                    p_wilcox = float("nan")
            else:
                p_wilcox = float("nan")

            raw_p_boot.append(p_boot)
            temp_rows.append({
                "regime": reg_name,
                "model_1": m1,
                "model_2": m2,
                "n_days_effective": n_days,
                "n_origins": len(origin_diff),
                "mae_diff_m1_minus_m2": pt_diff,
                "day_boot_ci_low": ci_lo,
                "day_boot_ci_high": ci_hi,
                "stationary_boot_ci_low": st_lo if n_days >= 6 else float("nan"),
                "stationary_boot_ci_high": st_hi if n_days >= 6 else float("nan"),
                "prob_m1_better": prob_m1_better,
                "raw_p_boot": p_boot,
                "dm_stat_hln": dm_res["dm_stat"],
                "raw_p_dm": dm_res["p_value"],
                "loss_diff_lag1_autocorr": dm_res["lag1_autocorr"],
                "wilcoxon_p_day": p_wilcox,
            })

        holm_boot = holm_bonferroni(raw_p_boot)
        holm_dm = holm_bonferroni([r["raw_p_dm"] for r in temp_rows])
        for row, hb, hd in zip(temp_rows, holm_boot, holm_dm):
            row["holm_p_boot"] = hb
            row["holm_p_dm"] = hd
            row["verdict"] = _verdict(
                row["mae_diff_m1_minus_m2"],
                row["day_boot_ci_low"],
                row["day_boot_ci_high"],
                hb,
                delta_min,
            )
            pair_rows.append(row)

    pairwise_df = pd.DataFrame(pair_rows)
    pairwise_df.to_csv(inf_dir / "pairwise_tests.csv", index=False)

    # 3. Skill scores vs Persistence & TimeOfDay_Profile overall + per horizon (results/inference/skill_scores.csv)
    skill_rows: List[Dict[str, Any]] = []
    for reg_name in ("Protocol_X_OOF_plus_Test_26d", "Protocol_X_OOF_20d", "Protocol_X_Test_6d", "Protocol_Y_Test_6d"):
        _, df_reg = regimes[reg_name]
        n_days = int(df_reg["date"].nunique())
        eval_models = [m for m in sorted(df_reg["model"].unique()) if m not in ("Persistence", "TimeOfDay_Profile")]
        for ref_model in ("Persistence", "TimeOfDay_Profile"):
            for h_key in ["Mean_15_60m"] + HORIZONS:
                sub_reg = df_reg if h_key == "Mean_15_60m" else df_reg[df_reg["horizon"] == h_key]
                dates_r, sums_r, counts_r = _day_arrays_from_model_df(sub_reg[sub_reg["model"] == ref_model])
                for m_name in eval_models:
                    dates_m, sums_m, counts_m = _day_arrays_from_model_df(sub_reg[sub_reg["model"] == m_name])
                    assert np.array_equal(dates_m, dates_r)
                    sk, s_lo, s_hi = _skill_bootstrap(sums_m, counts_m, sums_r, counts_r, n_boot=n_boot, seed=boot_seed)
                    skill_rows.append({
                        "regime": reg_name,
                        "model": m_name,
                        "reference_model": ref_model,
                        "horizon": h_key,
                        "horizon_min": 0 if h_key == "Mean_15_60m" else HORIZON_MINUTES[h_key],
                        "n_days": n_days,
                        "skill": sk,
                        "skill_ci_low": s_lo,
                        "skill_ci_high": s_hi,
                    })
    skill_df = pd.DataFrame(skill_rows)
    skill_df.to_csv(inf_dir / "skill_scores.csv", index=False)

    print("\n=== STATISTICAL INFERENCE COMPLETE ===")
    print(f"Saved model_ci.csv ({len(model_ci_df)} rows), pairwise_tests.csv ({len(pairwise_df)} rows), skill_scores.csv ({len(skill_df)} rows)")
    return {"model_ci": model_ci_df, "pairwise_tests": pairwise_df, "skill_scores": skill_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A4 Day-Block Bootstrap & DM Statistical Inference.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN_PATH)
    args = parser.parse_args()
    run_statistical_inference(plan_path=args.plan)


if __name__ == "__main__":
    main()
