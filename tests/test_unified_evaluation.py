"""
Verification tests for the restructured, reproducible evaluation workflow
(`src/run_evaluation.py`), configurable `RunLogger` (`src/utils/run_logger.py`),
`src/visualize_results.py`, and separated production artifacts (`src/export_pipeline.py`).
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.models.train_lstm import TrafficMultiHorizonLSTM
from src.run_evaluation import EVAL_DIR, compute_tables_from_predictions
from src.stage2_8_spatial_models import fit_transform_node_scaler
from src.utils import load_config
from src.utils.run_logger import RunLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPRO_PROC_DIR = PROJECT_ROOT / "data" / "processed" / "reproduced"


def _get_test_df() -> pd.DataFrame:
    repro = REPRO_PROC_DIR / "delhi_forecasting_test.parquet"
    if repro.exists():
        return pd.read_parquet(repro)
    return pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "delhi_forecasting_test.parquet")


def test_unified_predictions_align_with_canonical_test_split():
    """Every evaluated model/seed/horizon must align to all 288 canonical Test timestamps."""
    test_df = _get_test_df()
    preds_df = pd.read_parquet(EVAL_DIR / "predictions.parquet")
    assert int(preds_df.isna().sum().sum()) == 0

    expected_ts = pd.DatetimeIndex(test_df.index).sort_values()
    for (model_name, seed_val, h_col), grp in preds_df.groupby(["model", "seed", "horizon"]):
        assert len(grp) == 288, f"Expected 288 rows for {(model_name, seed_val, h_col)}"
        grp_sorted = grp.sort_values("timestamp")
        assert pd.DatetimeIndex(grp_sorted["timestamp"]).equals(expected_ts)
        assert np.allclose(
            grp_sorted["y_true"].to_numpy(),
            test_df.sort_index()[h_col].to_numpy(),
            atol=1e-6,
        )


def test_saved_metrics_match_recomputation_from_predictions():
    """Metrics tables must match exact recomputation from saved timestamped predictions."""
    test_df = _get_test_df()
    preds_df = pd.read_parquet(EVAL_DIR / "predictions.parquet")
    saved_by_h = pd.read_csv(EVAL_DIR / "metrics_by_horizon.csv")
    saved_sum = pd.read_csv(EVAL_DIR / "metrics_summary.csv")

    re_by_h, re_sum, _ = compute_tables_from_predictions(preds_df, test_df)

    sort_h = ["subset", "model", "horizon"]
    pd.testing.assert_frame_equal(
        saved_by_h.sort_values(sort_h).reset_index(drop=True),
        re_by_h.sort_values(sort_h).reset_index(drop=True),
        atol=1e-6,
    )
    sort_s = ["subset", "model"]
    pd.testing.assert_frame_equal(
        saved_sum.sort_values(sort_s).reset_index(drop=True),
        re_sum.sort_values(sort_s).reset_index(drop=True),
        atol=1e-6,
    )


def test_run_outputs_and_logs_are_self_contained_and_separate_from_prod():
    """Verify run_dir saves config, summary, logs, figures, and is separate from artifacts/production."""
    latest_meta = json.loads((EVAL_DIR / "latest_run.json").read_text(encoding="utf-8"))
    run_id = latest_meta["latest_run_id"]
    run_dir = PROJECT_ROOT / latest_meta["run_dir"]

    assert (run_dir / "run_config.yaml").exists()
    assert (run_dir / "run_summary.json").exists()
    assert (run_dir / "predictions.parquet").exists()
    assert (run_dir / "metrics_summary.csv").exists()
    assert (run_dir / "reports" / "evaluation_report.md").exists()
    assert (run_dir / "logs" / f"{run_id}.log").exists()
    assert (run_dir / "logs" / f"{run_id}_events.jsonl").exists()
    assert (PROJECT_ROOT / "logs" / f"{run_id}.log").exists()
    assert (PROJECT_ROOT / "results" / "figures" / "stage_comparison_metrics.png").exists()

    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == run_id
    assert summary["status"] == "completed"
    assert summary["num_errors"] == 0
    assert len(summary["metrics_logged"]) > 0

    # Production artifacts directory must remain separate from evaluation outputs
    prod_dir = PROJECT_ROOT / "artifacts" / "production"
    assert not (prod_dir / "predictions.parquet").exists()
    assert not (prod_dir / "metrics_summary.csv").exists()


def test_configurable_run_logger_records_metrics_and_errors(tmp_path):
    """RunLogger must record run_id, paths, split, metrics, and errors cleanly."""
    cfg = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))
    cfg["logging"]["dir"] = str(tmp_path / "logs")
    cfg["logging"]["console_enabled"] = False
    run_dir = tmp_path / "run_out"

    logger = RunLogger(
        config=cfg,
        config_path=PROJECT_ROOT / "configs" / "config.yaml",
        project_root=PROJECT_ROOT,
        run_id="test_run_001",
        run_output_dir=run_dir,
    )
    logger.log_data_and_split(
        data_paths={"train": tmp_path / "train.parquet"},
        split_info={"train_rows": 100, "test_rows": 20},
    )
    logger.log_model_metrics(
        model="DummyModel",
        subset="Full_Test_6d",
        horizon="Mean_15_60m",
        metrics={"mae": 0.03, "rmse": 0.04, "wmape": 5.0, "smape": 5.5},
    )
    try:
        raise ValueError("Simulated test error")
    except ValueError as err:
        logger.log_error("unit_test", err, model="DummyModel")

    summary_path = logger.finalize(status="failed")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["run_id"] == "test_run_001"
    assert summary["status"] == "failed"
    assert summary["num_errors"] == 1
    assert summary["errors"][0]["error_type"] == "ValueError"
    assert len(summary["metrics_logged"]) == 1
    assert (run_dir / "run_config.yaml").exists()
    assert (run_dir / "logs" / "test_run_001.log").exists()
    assert (run_dir / "logs" / "test_run_001_events.jsonl").exists()


def test_lstm_scaler_and_architecture_no_test_leakage():
    """LSTM scaler must fit on Train only; model forward shape must match 4 horizons."""
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(32, 5, 3, 2)).astype(np.float32)
    X_va = rng.normal(size=(16, 5, 3, 2)).astype(np.float32)
    X_te = rng.normal(size=(16, 5, 3, 2)).astype(np.float32)

    X_tr_1, _, _, m1, s1 = fit_transform_node_scaler(X_tr, X_va, X_te)
    X_tr_2, _, _, m2, s2 = fit_transform_node_scaler(X_tr, X_va + 50.0, X_te - 99.0)
    assert np.allclose(m1, m2)
    assert np.allclose(s1, s2)
    assert np.allclose(X_tr_1, X_tr_2)

    import torch
    net = TrafficMultiHorizonLSTM(num_nodes=3)
    out = net(torch.zeros((4, 5, 3, 2)), torch.zeros((4, 4)))
    assert out.shape == (4, 4)


def test_exported_production_bundle_has_no_raw_camera_leakage():
    """Production bundle in artifacts/production must use canonical Exp B features."""
    bundle_path = PROJECT_ROOT / "artifacts" / "production" / "traffic_service_bundle.joblib"
    bundle = joblib.load(bundle_path)
    feat_cols = bundle["feature_cols"]
    assert len(feat_cols) == 28
    assert not any(c.startswith("QueueDensity") or c.startswith("StopDensity") for c in feat_cols)
    assert not any(c.startswith("target_h") for c in feat_cols)


def test_visualize_results_contains_no_hardcoded_metrics():
    """Ensure src/visualize_results.py reads from saved outputs without hardcoded arrays."""
    vis_text = (PROJECT_ROOT / "src" / "visualize_results.py").read_text(encoding="utf-8")
    assert "mae_vals" not in vis_text
    assert "stgcn_wmape" not in vis_text
    assert "delhi_features.parquet" not in vis_text
    assert "metrics_summary.csv" in vis_text
