"""
Export the validated, leakage-free production model bundle for TrafficIntelligenceService.

Trains strictly on canonical Train + Validation splits (`1,632` rows, 28
Approach 1 + Approach 2 historical features) and saves production artifacts into
`artifacts/production/` (explicitly separated from evaluation outputs in
`results/` and without overwriting preserved legacy files in `checkpoints/`).
"""

import argparse
import json
from pathlib import Path
import joblib
import pandas as pd

from src.benchmark_baselines import HORIZONS, build_estimator
from src.stage2_5_ablation import get_ablation_feature_sets
from src.utils import load_config
from src.utils.run_logger import RunLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def export_production_bundle(config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Train production XGBoost (Exp B) on Train+Val and save to artifacts/production/."""
    cfg = load_config(str(config_path))
    data_cfg = cfg["data"]
    art_cfg = cfg["artifacts"]
    prod_cfg = cfg["models"]["production_service"]

    proc_dir = PROJECT_ROOT / data_cfg.get("reproduced_processed_dir", data_cfg["processed_dir"])
    if not (proc_dir / data_cfg["train_filename"]).exists():
        proc_dir = PROJECT_ROOT / data_cfg["processed_dir"]

    prod_dir = PROJECT_ROOT / art_cfg["production_dir"]
    prod_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = prod_dir / art_cfg["production_bundle_filename"]
    manifest_path = prod_dir / "production_manifest.json"

    logger = RunLogger(
        config=cfg,
        config_path=config_path,
        project_root=PROJECT_ROOT,
        run_prefix="prod_export",
    )

    try:
        train_path = proc_dir / data_cfg["train_filename"]
        val_path = proc_dir / data_cfg["val_filename"]
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        train_val_df = pd.concat([train_df, val_df]).sort_index()

        logger.log_data_and_split(
            data_paths={"train": train_path, "val": val_path, "production_dir": prod_dir},
            split_info={
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "train_val_rows": len(train_val_df),
                "date_range": f"{train_val_df.index.min()} .. {train_val_df.index.max()}",
                "test_used_in_training": False,
            },
        )

        feature_cols = get_ablation_feature_sets()["Exp_B_App1_App2"]
        X_train_val = train_val_df[feature_cols]

        best_params = {
            "n_estimators": int(prod_cfg["n_estimators"]),
            "max_depth": int(prod_cfg["max_depth"]),
            "learning_rate": float(prod_cfg["learning_rate"]),
            "subsample": float(prod_cfg["subsample"]),
        }

        logger.log_info(
            "export",
            f"Training production {prod_cfg['model_name']} ({len(feature_cols)} features) on {len(train_val_df)} Train+Val rows.",
        )

        models = {}
        for h_idx, col in enumerate(HORIZONS, start=1):
            est = build_estimator("XGBoost", best_params)
            est.fit(X_train_val, train_val_df[col])
            models[f"h{h_idx}"] = est

        bundle = {
            "models": models,
            "feature_cols": feature_cols,
            "horizons": [15, 30, 45, 60],
            "target_col": cfg["schema"]["target_col"],
            "model_name": prod_cfg["model_name"],
            "run_id": logger.run_id,
            "congestion_thresholds": dict(prod_cfg["congestion_thresholds"]),
        }
        joblib.dump(bundle, bundle_path)
        logger.register_artifact("production_bundle", bundle_path)

        manifest = {
            "run_id": logger.run_id,
            "model_name": prod_cfg["model_name"],
            "hyperparameters": best_params,
            "n_features": len(feature_cols),
            "feature_cols": feature_cols,
            "training_rows": len(train_val_df),
            "training_date_range": f"{train_val_df.index.min()} .. {train_val_df.index.max()}",
            "test_excluded": True,
            "bundle_path": bundle_path.relative_to(PROJECT_ROOT).as_posix(),
            "config_path": config_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.register_artifact("production_manifest", manifest_path)
        logger.finalize(status="completed")
        print(f"[SUCCESS] Production bundle saved to: {bundle_path}")
        return bundle_path
    except Exception as exc:
        logger.log_error("export", exc, model=prod_cfg.get("model_name"))
        logger.finalize(status="failed")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Export leakage-free production model bundle.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    export_production_bundle(config_path=args.config)


if __name__ == "__main__":
    main()
