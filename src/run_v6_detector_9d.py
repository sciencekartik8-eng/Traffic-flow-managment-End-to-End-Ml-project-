"""
v6 Detector-Only Evaluation on the 9 Never-Calibrated Days (6 Validation + 3 Clean Test Days).

Uses frozen `Train_28d` detector thresholds strictly without altering thresholds, models, or v5 files.
Writes `results/fault_injection/detector_9d_never_calibrated.csv`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.part_f_fault_injection import (
    ALL_CHANNELS,
    FAULT_TYPES,
    build_f2_fractional_grid,
    calibrate_detectors_on_train,
    inject_raw_fault,
    load_raw_days_cache,
    run_detectors_on_day,
    scope_channels,
)
from src.stage2_6_evaluation import CLEAN_DATES
from src.utils import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DET_NAMES = ["D1_run_length", "D2_range_zero", "D3_rolling_var", "D4_pair_divergence", "OR_Combo"]


def _day_block_fa_ci(fa_counts_per_day: np.ndarray, n_channels: int = 12, n_boot: int = 10000, seed: int = 20261214) -> Tuple[float, float, float]:
    """Day-block bootstrap CI for per-camera-day false-alarm rate (whole days resampled)."""
    n_days = len(fa_counts_per_day)
    rate = float(np.sum(fa_counts_per_day) / (n_days * n_channels))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot_rates = fa_counts_per_day[idx].sum(axis=1) / float(n_days * n_channels)
    lo, hi = np.percentile(boot_rates, [2.5, 97.5])
    return rate, float(lo), float(hi)


def run_v6_detector_9d(
    config_path: Path = PROJECT_ROOT / "configs" / "config.yaml",
    plan_path: Path = PROJECT_ROOT / "analysis_plan_v6.json",
) -> Path:
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    v6_spec = plan["part_f_detector_9d_v6"]
    val_6_dates = tuple(v6_spec["eval_subsets"]["Val_6d"])
    clean_3_dates = tuple(v6_spec["eval_subsets"]["Clean_Test_3d"])
    assert set(val_6_dates).isdisjoint(set(clean_3_dates))
    nine_dates = val_6_dates + clean_3_dates

    # Load frozen Train_28d calibration from v5_calibs cache (or recompute deterministically from Train_28d only)
    cache_dir = PROJECT_ROOT / "artifacts" / "v5_cache"
    raw_cache_path = cache_dir / "raw_cache_32d.joblib"
    if raw_cache_path.exists():
        raw_cache = joblib.load(raw_cache_path)
    else:
        raw_cache = load_raw_days_cache(PROJECT_ROOT / cfg["data"]["external_dir"])

    cal_path = cache_dir / "v5_calibs.joblib"
    if cal_path.exists():
        cal_tr = joblib.load(cal_path)["calibs"]["Train_28d"]
    else:
        proc_dir = PROJECT_ROOT / cfg["data"]["processed_dir"]
        tr_df = pd.read_parquet(proc_dir / cfg["data"]["train_filename"])
        train_28 = tuple(sorted(tr_df.index.strftime("%Y-%m-%d").unique()))
        cal_tr = calibrate_detectors_on_train(raw_cache, train_28, nine_dates, label="Train_28d")

    assert set(cal_tr["calib_dates"]).isdisjoint(set(nine_dates)), "Circularity violation!"

    # Verify frozen thresholds exactly match detector_calibration_thresholds.csv Train_28d
    th_csv = pd.read_csv(PROJECT_ROOT / "results" / "fault_injection" / "detector_calibration_thresholds.csv").set_index("calibration_scope")
    r_tr = th_csv.loc["Train_28d"]
    assert abs(cal_tr["tau_lo"] - float(r_tr["tau_lo_d3"])) < 1e-12
    assert abs(cal_tr["tau_hi"] - float(r_tr["tau_hi_d3"])) < 1e-12
    assert abs(cal_tr["tau_pair"] - float(r_tr["tau_pair_d4"])) < 1e-12

    n_boot = int(v6_spec["bootstrap_replicates"])
    boot_seed = int(v6_spec["bootstrap_seed"])
    budget = float(v6_spec["false_alarm_budget_per_cam_day"])

    # 1. Fault-free false alarms across the 9 never-calibrated days + day-by-camera breakdown
    fa_by_day_det: Dict[str, Dict[str, int]] = {dn: {} for dn in DET_NAMES}
    fa_cam_spread_rows: List[Dict[str, Any]] = []
    for d in nine_dates:
        res_d = run_detectors_on_day(raw_cache[d], cal_tr)
        for dn in DET_NAMES:
            flags_d = res_d[dn]
            fa_chs = [ch for ch in ALL_CHANNELS if bool(flags_d[ch].any())]
            fa_by_day_det[dn][d] = len(fa_chs)
            if d in clean_3_dates and dn in ("D3_rolling_var", "OR_Combo"):
                for ch in fa_chs:
                    n_sec = int(flags_d[ch].sum())
                    first_ts = flags_d.index[np.flatnonzero(flags_d[ch].to_numpy())[0]].strftime("%H:%M:%S")
                    fa_cam_spread_rows.append({
                        "row_type": "clean_test_fa_spread",
                        "eval_subset": "Clean_Test_3d",
                        "date": d,
                        "detector": dn,
                        "channel": ch,
                        "flagged_seconds": n_sec,
                        "first_flag_ist": first_ts,
                    })

    subsets = [
        ("Never_Calibrated_9d", nine_dates),
        ("Val_6d", val_6_dates),
        ("Clean_Test_3d", clean_3_dates),
    ]
    fa_rows: List[Dict[str, Any]] = []
    for sub_lbl, d_tup in subsets:
        for dn in DET_NAMES:
            arr = np.array([fa_by_day_det[dn][d] for d in d_tup], dtype=float)
            rate, lo, hi = _day_block_fa_ci(arr, n_channels=12, n_boot=n_boot, seed=boot_seed)
            fa_rows.append({
                "row_type": "false_alarm_summary",
                "eval_subset": sub_lbl,
                "n_days": len(d_tup),
                "detector": dn,
                "fa_camera_days": int(arr.sum()),
                "total_camera_days": int(len(d_tup) * 12),
                "fa_rate_per_cam_day": rate,
                "fa_ci_low": lo,
                "fa_ci_high": hi,
                "exceeds_10pct_budget": bool(rate > budget + 1e-12),
                "per_day_fa_counts": json.dumps({d: int(fa_by_day_det[dn][d]) for d in d_tup}),
            })

    # 2. Run 54-cell synthetic injection on Val_6d & Clean_Test_3d (Train_28d frozen thresholds)
    # Match Clean_3d seeds (42000 + 100*cidx + d_idx for Clean_Test_3d) and Val_6d seeds (42000 + 100*cidx + d_idx)
    grid = build_f2_fractional_grid()
    events_store: List[Dict[str, Any]] = []

    for cell in grid:
        cidx = cell["condition_idx"]
        ft, dur, onset, sc = cell["fault_type"], cell["duration"], cell["onset"], cell["scope"]
        target_chs = scope_channels(sc)

        for d_grp, d_tup in [("Val_6d", val_6_dates), ("Clean_Test_3d", clean_3_dates)]:
            for d_idx, d in enumerate(d_tup):
                seed = 42000 + 100 * cidx + d_idx
                df_inj, s_pos, e_pos = inject_raw_fault(raw_cache[d], ft, dur, onset, sc, cal_tr["sigma_1s"], seed)
                det_res = run_detectors_on_day(df_inj, cal_tr)
                for dn in DET_NAMES:
                    fdf = det_res[dn]
                    for ch in target_chs:
                        sub_flag = fdf[ch].to_numpy(dtype=bool)[s_pos:e_pos]
                        hit = bool(sub_flag.any())
                        delay = int(np.flatnonzero(sub_flag)[0]) if hit else np.nan
                        events_store.append({
                            "condition_idx": cidx,
                            "eval_subset_day_group": d_grp,
                            "date": d,
                            "fault_type": ft,
                            "detector": dn,
                            "detected": int(hit),
                            "delay_sec": delay,
                        })

    ev_df = pd.DataFrame(events_store)
    det_summary_rows: List[Dict[str, Any]] = []
    for sub_lbl, allowed_grps, n_days in [
        ("Never_Calibrated_9d", {"Val_6d", "Clean_Test_3d"}, 9),
        ("Val_6d", {"Val_6d"}, 6),
        ("Clean_Test_3d", {"Clean_Test_3d"}, 3),
    ]:
        sub_ev = ev_df[ev_df["eval_subset_day_group"].isin(allowed_grps)]
        for ft in FAULT_TYPES:
            for dn in DET_NAMES:
                g = sub_ev[(sub_ev["fault_type"] == ft) & (sub_ev["detector"] == dn)]
                n_tot = len(g)
                n_det = int(g["detected"].sum())
                # Also compute per-cell average rate matching detector_performance.csv aggregation
                cell_rates = g.groupby("condition_idx")["detected"].mean()
                delays = g.loc[g["detected"] == 1, "delay_sec"].dropna().to_numpy(float)
                # Compute median/IQR of per-cell medians to match detector_performance.csv OR raw pooled event delays
                cell_meds = g[g["detected"] == 1].groupby("condition_idx")["delay_sec"].median().dropna()
                med_del = float(np.median(delays)) if len(delays) else float("nan")
                iqr_del = float(np.percentile(delays, 75) - np.percentile(delays, 25)) if len(delays) else float("nan")
                by_con = bool((dn == "D1_run_length" and ft == "freeze") or (dn == "D2_range_zero" and ft == "stuck_zero"))
                det_summary_rows.append({
                    "row_type": "detection_summary",
                    "eval_subset": sub_lbl,
                    "n_days": n_days,
                    "fault_type": ft,
                    "detector": dn,
                    "detection_rate_event_weighted": n_det / max(1, n_tot),
                    "detection_rate_cell_mean": float(cell_rates.mean()) if len(cell_rates) else float("nan"),
                    "detected_events": n_det,
                    "total_events": n_tot,
                    "median_delay_sec": med_del,
                    "iqr_delay_sec": iqr_del,
                    "cell_median_of_medians_sec": float(cell_meds.median()) if len(cell_meds) else float("nan"),
                    "delay_by_construction": by_con,
                })

    out_df = pd.concat(
        [pd.DataFrame(det_summary_rows), pd.DataFrame(fa_rows), pd.DataFrame(fa_cam_spread_rows)],
        ignore_index=True,
    )
    out_path = PROJECT_ROOT / v6_spec["output_file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[v6] Saved 9-day never-calibrated detector audit -> {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "config.yaml")
    parser.add_argument("--plan", type=Path, default=PROJECT_ROOT / "analysis_plan_v6.json")
    args = parser.parse_args()
    run_v6_detector_9d(config_path=args.config, plan_path=args.plan)


if __name__ == "__main__":
    main()
