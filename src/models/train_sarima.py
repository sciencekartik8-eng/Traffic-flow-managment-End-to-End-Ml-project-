"""
Leakage-free SARIMA evaluation on the canonical Delhi chronological holdout.

Replaces the legacy prototype (which ran a single 702-step open-loop forecast on
a 70/30 row split of `delhi_features.parquet`).

Protocol:
1. Fits SARIMAX(order=(2,0,1), seasonal_order=(1,0,0,60)) strictly on the
   Train + Validation interim series (`2020-09-12` .. `2020-11-28`, 2,040 rows)
   with zero test data used during parameter estimation.
2. Walks chronologically through the 6 Test days (`2020-12-08` .. `2020-12-19`,
   360 interim intervals). At each step t, updates only the Kalman filter state
   with observed `Approach1_Queue(t)` via `.extend()` (parameters remain frozen)
   and, for every canonical test forecast origin (`09:00`..`20:45`, 288 rows),
   forecasts steps 1..4 (+15m, +30m, +45m, +60m).

Fairness caveats (must be disclosed in reporting):
- Univariate only (`Approach1_Queue`; ignores StopDensity, Approach 2/3, and
  cyclical calendar features).
- Concatenates 60-interval operating days (`07:00`..`21:45`), treating `21:45`
  as adjacent to `07:00` of the next observed day across overnight and multi-day
  calendar gaps (including the 9-day gap between Val end `Nov 28` and Test start
  `Dec 08`), and feeds frozen sensor readings on `2020-12-16` into state updates.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.benchmark_baselines import HORIZON_MINUTES, HORIZONS, PROCESSED_DIR, compute_metrics
from src.stage2_6_evaluation import ANOMALOUS_DATES, CLEAN_DATES

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_PATH = PROJECT_ROOT / "data" / "interim" / "delhi_15min_density.parquet"
OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "sarima"


def run_sarima_evaluation(
    out_dir: Path = OUT_DIR,
    interim_path: Path = INTERIM_PATH,
    processed_dir: Path = PROCESSED_DIR,
    order: Tuple[int, int, int] = (2, 0, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 0, 0, 60),
    maxiter: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit SARIMAX strictly on Train+Val and evaluate causal 1-4 step forecasts on Test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_interim = pd.read_parquet(interim_path)
    train_df = pd.read_parquet(processed_dir / "delhi_forecasting_train.parquet")
    val_df = pd.read_parquet(processed_dir / "delhi_forecasting_val.parquet")
    test_df = pd.read_parquet(processed_dir / "delhi_forecasting_test.parquet")

    tv_dates = set(train_df.index.normalize()).union(set(val_df.index.normalize()))
    te_dates = set(test_df.index.normalize())

    s_tv = df_interim[df_interim.index.normalize().isin(tv_dates)]["Approach1_Queue"].sort_index()
    s_te = df_interim[df_interim.index.normalize().isin(te_dates)]["Approach1_Queue"].sort_index()

    assert s_tv.index.max() < s_te.index.min(), "Train+Val must strictly precede Test."

    model = SARIMAX(
        s_tv.to_numpy(dtype=float),
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
        simple_differencing=True,
    )
    fitted = model.fit(disp=False, maxiter=maxiter, method="lbfgs")

    # Causal rolling state update across Test observations (frozen Train+Val parameters)
    cur_res = fitted
    preds_by_ts: Dict[pd.Timestamp, np.ndarray] = {}
    test_origins = set(test_df.index)

    for ts, val in s_te.items():
        cur_res = cur_res.extend([float(val)])
        if ts in test_origins:
            preds_by_ts[ts] = np.asarray(cur_res.forecast(steps=4), dtype=float)

    pred_matrix = np.array([preds_by_ts[ts] for ts in test_df.index], dtype=float)
    assert pred_matrix.shape == (len(test_df), 4)

    pred_frames: List[pd.DataFrame] = []
    for h_idx, h_col in enumerate(HORIZONS):
        y_t = test_df[h_col].to_numpy(dtype=float)
        y_p = pred_matrix[:, h_idx]
        pred_frames.append(pd.DataFrame({
            "timestamp": test_df.index,
            "date": test_df.index.strftime("%Y-%m-%d"),
            "horizon": h_col,
            "horizon_min": HORIZON_MINUTES[h_col],
            "model": "SARIMA",
            "y_true": y_t,
            "y_pred": y_p,
            "residual": y_t - y_p,
        }))
    preds_df = pd.concat(pred_frames, ignore_index=True)

    date_strs = test_df.index.strftime("%Y-%m-%d")
    subsets = {
        "Full_Test_6d": test_df.index,
        "Clean_Days_3d": test_df.index[date_strs.isin(CLEAN_DATES)],
        "Anomalous_Days_3d": test_df.index[date_strs.isin(ANOMALOUS_DATES)],
    }

    metric_rows: List[Dict[str, object]] = []
    for sub_name, ts_idx in subsets.items():
        sub = preds_df[preds_df["timestamp"].isin(ts_idx)]
        for h_col in HORIZONS:
            h_sub = sub[sub["horizon"] == h_col]
            m = compute_metrics(h_sub["y_true"].to_numpy(), h_sub["y_pred"].to_numpy())
            metric_rows.append({
                "subset": sub_name,
                "model": "SARIMA",
                "horizon": h_col,
                "horizon_min": HORIZON_MINUTES[h_col],
                "n_samples": len(h_sub),
                **m,
            })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(out_dir / "sarima_metrics.csv", index=False)
    preds_df.to_parquet(out_dir / "sarima_predictions.parquet", index=False)
    return metrics_df, preds_df


if __name__ == "__main__":
    m_df, _ = run_sarima_evaluation()
    summary = (
        m_df.groupby(["subset", "model"], as_index=False)[["mae", "rmse", "wmape", "smape"]]
        .mean()
    )
    print("\n=== LEAKAGE-FREE CAUSAL ROLLING SARIMA SUMMARY ===")
    print(summary.round(5).to_string(index=False))
