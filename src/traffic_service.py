"""
Shared Production Inference & Downstream Route Decision-Support Service.

Provides single-source-of-truth logic used by both the Streamlit dashboard (`app.py`)
and the FastAPI backend (`src/api/app.py`):
- Loads the pre-trained production XGBoost (`Exp_B_App1_App2`) bundle from `artifacts/production/`
  (never trains models on startup and stays strictly separate from evaluation results).
- Multi-step queue density forecasting (+15, +30, +45, +60 minutes).
- Highway Capacity Manual Level of Service (LOS) congestion classification (LOS A to F).
- Simulated 4-node directed corridor route optimization using Dijkstra's algorithm.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
import joblib
import networkx as nx
import pandas as pd

from src.utils import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "artifacts" / "production" / "traffic_service_bundle.joblib"
TARGET_UNIT = "proportional queue density [0, 1]"
VALID_HORIZONS_MINUTES = (15, 30, 45, 60)

DEFAULT_NETWORK_CFG: Dict[str, Any] = {
    "simulated_disclaimer": (
        "Prototype 4-node directed corridor graph with synthetic speed-density coupling; "
        "not validated against real city-wide travel-time data."
    ),
    "bypass_speed_factor": 0.90,
    "approach1_congestion_slope": 0.75,
    "min_effective_speed_kmh": 10.0,
    "nodes": {
        "A": "North Residential Gateway",
        "B": "Outer Arterial Junction",
        "C": "Central Intersection (Approach 1 Corridor)",
        "D": "Commercial Hub (CBD)",
    },
    "edges": [
        {
            "from": "A",
            "to": "C",
            "name": "Direct Arterial via Approach 1",
            "length_km": 4.2,
            "base_speed_kmh": 50.0,
            "congestion_coupled": True,
        },
        {
            "from": "C",
            "to": "D",
            "name": "Approach 1 Exit to Commercial Hub",
            "length_km": 2.1,
            "base_speed_kmh": 45.0,
            "congestion_coupled": True,
        },
        {
            "from": "A",
            "to": "B",
            "name": "Ring Bypass Sector 1",
            "length_km": 5.5,
            "base_speed_kmh": 65.0,
            "congestion_coupled": False,
        },
        {
            "from": "B",
            "to": "D",
            "name": "Ring Bypass Sector 2 to Hub",
            "length_km": 4.0,
            "base_speed_kmh": 60.0,
            "congestion_coupled": False,
        },
    ],
}

ANOMALOUS_DATE_NOTES: Dict[str, str] = {
    "2020-12-08": (
        "Raw audit anomaly: Camera 6 (Approach 3) frozen all day. "
        "Production Exp B model excludes Approach 3 features, so inference inputs remain unaffected."
    ),
    "2020-12-16": (
        "Raw audit anomaly: All 12 camera channels froze at 09:09:20 IST (85.6% of day). "
        "Live Approach 1 & 2 inputs reflect a frozen sensor plateau rather than real traffic dynamics."
    ),
    "2020-12-19": (
        "Raw audit anomaly: Approach 2 (Cameras 3 & 4) froze at 10:19:29 IST (77.8% of day). "
        "Exp B includes Approach 2 features, so afternoon predictions use frozen Approach 2 telemetry."
    ),
}


class ArtifactUnavailableError(FileNotFoundError):
    """Raised when the required pre-trained production artifact is missing or invalid."""


class DatasetUnavailableError(FileNotFoundError):
    """Raised when the configured observation dataset is missing or unreadable."""


class InvalidTimestampError(ValueError):
    """Raised when a supplied observation timestamp cannot be parsed."""


class TimestampNotFoundError(KeyError):
    """Raised when a valid observation timestamp is absent from the observation store."""


class FeatureValidationError(ValueError):
    """Raised when custom feature payloads are missing required fields or invalid values."""


class RouteValidationError(ValueError):
    """Raised when origin, destination, horizon, or network path selection is invalid."""


@dataclass
class ForecastResult:
    horizon_minutes: int
    predicted_density: float
    congestion_level: str
    status_color: str
    target_timestamp: Optional[str] = None


def to_project_relative(path: Path) -> str:
    """Convert a Path to a project-relative POSIX string where possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def load_service_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML configuration safely relative to project root."""
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found at {cfg_path}")
    return load_config(str(cfg_path))


def resolve_production_bundle_path(cfg: Mapping[str, Any]) -> Path:
    """Resolve the production model bundle path strictly under artifacts/production/."""
    art_cfg = cfg.get("artifacts", {})
    prod_dir = Path(art_cfg.get("production_dir", "artifacts/production"))
    if not prod_dir.is_absolute():
        prod_dir = PROJECT_ROOT / prod_dir
    bundle_name = art_cfg.get("production_bundle_filename", "traffic_service_bundle.joblib")
    return prod_dir / bundle_name


def resolve_production_manifest_path(bundle_path: Path) -> Path:
    """Resolve the production manifest JSON adjacent to the bundle."""
    return Path(bundle_path).resolve().parent / "production_manifest.json"


def resolve_observation_dataset_path(cfg: Mapping[str, Any]) -> Path:
    """Resolve canonical test-split observation parquet path (read-only)."""
    data_cfg = cfg.get("data", {})
    test_name = data_cfg.get("test_filename", "delhi_forecasting_test.parquet")
    repro_dir = Path(data_cfg.get("reproduced_processed_dir", "data/processed/reproduced"))
    if not repro_dir.is_absolute():
        repro_dir = PROJECT_ROOT / repro_dir
    candidate = repro_dir / test_name
    if candidate.exists():
        return candidate

    fallback_enabled = cfg.get("service", {}).get("test_data_fallback_enabled", True)
    if fallback_enabled:
        proc_dir = Path(data_cfg.get("processed_dir", "data/processed"))
        if not proc_dir.is_absolute():
            proc_dir = PROJECT_ROOT / proc_dir
        fallback = proc_dir / test_name
        if fallback.exists():
            return fallback
    return candidate


def resolve_evaluation_outputs(cfg: Mapping[str, Any]) -> Dict[str, Path]:
    """Resolve read-only offline evaluation outputs for display separately from inference."""
    res_cfg = cfg.get("results", {})
    eval_dir = Path(res_cfg.get("evaluation_dir", "results/evaluation"))
    if not eval_dir.is_absolute():
        eval_dir = PROJECT_ROOT / eval_dir
    fallback_dir = PROJECT_ROOT / "reports" / "evaluation"

    summary_path = eval_dir / "metrics_summary.csv"
    if not summary_path.exists() and (fallback_dir / "metrics_summary.csv").exists():
        summary_path = fallback_dir / "metrics_summary.csv"

    disclosures_path = eval_dir / "fairness_disclosures.csv"
    if not disclosures_path.exists() and (fallback_dir / "fairness_disclosures.csv").exists():
        disclosures_path = fallback_dir / "fairness_disclosures.csv"

    return {
        "evaluation_dir": eval_dir,
        "metrics_summary": summary_path,
        "fairness_disclosures": disclosures_path,
        "latest_run": eval_dir / "latest_run.json",
    }


def load_observation_dataset(
    config_path: Path = DEFAULT_CONFIG_PATH,
    data_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Path]:
    """Load canonical holdout observations for timestamp-based inference lookup."""
    if data_path is None:
        cfg = load_service_config(config_path)
        target_path = resolve_observation_dataset_path(cfg)
    else:
        target_path = Path(data_path)
        if not target_path.is_absolute():
            target_path = PROJECT_ROOT / target_path

    if not target_path.exists():
        raise DatasetUnavailableError(
            f"Observation dataset not found at '{to_project_relative(target_path)}'. "
            "Run `python -m src.run_evaluation --config configs/config.yaml` first."
        )

    try:
        df = pd.read_parquet(target_path)
    except Exception as exc:
        raise DatasetUnavailableError(
            f"Unable to read observation dataset at '{to_project_relative(target_path)}': {exc}"
        ) from exc

    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        raise DatasetUnavailableError(
            f"Observation dataset at '{to_project_relative(target_path)}' must have a non-empty DatetimeIndex."
        )
    return df.sort_index(), target_path


def parse_observation_timestamp(raw_ts: Any, timezone: str = "Asia/Kolkata") -> pd.Timestamp:
    """Parse an ISO timestamp string or pandas Timestamp into naive local IST time."""
    if raw_ts is None or (isinstance(raw_ts, str) and not raw_ts.strip()):
        raise InvalidTimestampError(
            "Observation timestamp cannot be empty. Expected ISO format such as '2020-12-18 17:00:00'."
        )
    try:
        ts = pd.Timestamp(raw_ts)
    except Exception as exc:
        raise InvalidTimestampError(
            f"Invalid observation timestamp '{raw_ts}'. Expected ISO format such as '2020-12-18 17:00:00'."
        ) from exc

    if pd.isna(ts):
        raise InvalidTimestampError(
            f"Invalid observation timestamp '{raw_ts}'. Expected ISO format such as '2020-12-18 17:00:00'."
        )

    if ts.tzinfo is not None:
        ts = ts.tz_convert(timezone).tz_localize(None)
    return ts


class TrafficIntelligenceService:
    """Shared production inference, congestion classification, and simulated routing service."""

    def __init__(
        self,
        bundle_path: Optional[Path] = None,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = PROJECT_ROOT / self.config_path

        self.config: Dict[str, Any] = {}
        if self.config_path.exists():
            self.config = load_config(str(self.config_path))

        if bundle_path is not None:
            resolved_bundle = Path(bundle_path)
            if not resolved_bundle.is_absolute():
                resolved_bundle = PROJECT_ROOT / resolved_bundle
        elif self.config:
            resolved_bundle = resolve_production_bundle_path(self.config)
        else:
            resolved_bundle = DEFAULT_CHECKPOINT_PATH

        self.bundle_path = resolved_bundle
        if not self.bundle_path.exists():
            raise ArtifactUnavailableError(
                f"Production model bundle not found at '{to_project_relative(self.bundle_path)}'. "
                "Run `python -m src.export_pipeline --config configs/config.yaml` first "
                "(models are never trained automatically at app/API startup)."
            )

        try:
            loaded = joblib.load(self.bundle_path)
        except Exception as exc:
            raise ArtifactUnavailableError(
                f"Failed to load production model bundle at '{to_project_relative(self.bundle_path)}': {exc}"
            ) from exc

        required_keys = {"models", "feature_cols", "congestion_thresholds"}
        if not isinstance(loaded, Mapping) or not required_keys.issubset(loaded.keys()):
            missing = sorted(required_keys - set(loaded.keys())) if isinstance(loaded, Mapping) else sorted(required_keys)
            raise ArtifactUnavailableError(
                f"Production model bundle at '{to_project_relative(self.bundle_path)}' is missing keys: {missing}."
            )

        self.bundle: Dict[str, Any] = dict(loaded)
        self.models: Dict[str, Any] = dict(self.bundle["models"])
        self.feature_cols: List[str] = list(self.bundle["feature_cols"])
        self.thresholds: Dict[str, float] = {k: float(v) for k, v in self.bundle["congestion_thresholds"].items()}
        self.horizons_minutes: List[int] = [int(h) for h in self.bundle.get("horizons", list(VALID_HORIZONS_MINUTES))]
        self.target_col: str = str(self.bundle.get("target_col", "Approach1_Queue"))
        self.model_name: str = str(self.bundle.get("model_name", "XGBoost_Exp_B_App1_App2"))
        self.bundle_run_id: Optional[str] = self.bundle.get("run_id")

        self.manifest_path = resolve_production_manifest_path(self.bundle_path)
        self.manifest: Optional[Dict[str, Any]] = None
        if self.manifest_path.exists():
            try:
                self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                self.manifest = None

        service_cfg = self.config.get("service", {})
        self.timezone: str = str(service_cfg.get("timezone", "Asia/Kolkata"))
        self.network_cfg: Dict[str, Any] = self._merge_network_cfg(service_cfg.get("network"))
        self.road_network = self._initialize_road_network()

    @classmethod
    def from_config(
        cls,
        config_path: Path = DEFAULT_CONFIG_PATH,
        bundle_path: Optional[Path] = None,
    ) -> "TrafficIntelligenceService":
        """Create service instance strictly from existing artifacts configured in YAML."""
        return cls(bundle_path=bundle_path, config_path=config_path)

    @staticmethod
    def _merge_network_cfg(raw_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        merged = {
            "simulated_disclaimer": DEFAULT_NETWORK_CFG["simulated_disclaimer"],
            "bypass_speed_factor": float(DEFAULT_NETWORK_CFG["bypass_speed_factor"]),
            "approach1_congestion_slope": float(DEFAULT_NETWORK_CFG["approach1_congestion_slope"]),
            "min_effective_speed_kmh": float(DEFAULT_NETWORK_CFG["min_effective_speed_kmh"]),
            "nodes": dict(DEFAULT_NETWORK_CFG["nodes"]),
            "edges": [dict(edge) for edge in DEFAULT_NETWORK_CFG["edges"]],
        }
        if raw_cfg:
            for key in (
                "simulated_disclaimer",
                "bypass_speed_factor",
                "approach1_congestion_slope",
                "min_effective_speed_kmh",
            ):
                if key in raw_cfg:
                    merged[key] = raw_cfg[key]
            if "nodes" in raw_cfg:
                merged["nodes"] = dict(raw_cfg["nodes"])
            if "edges" in raw_cfg:
                merged["edges"] = [dict(edge) for edge in raw_cfg["edges"]]
        return merged

    def estimate_congestion(self, density: float) -> Tuple[str, str]:
        """Translate continuous queue density [0, 1] to Highway Capacity Manual Level of Service (LOS)."""
        if density < self.thresholds["free_flow"]:
            return "Free Flow (LOS A-B)", "green"
        if density < self.thresholds["moderate"]:
            return "Moderate Traffic (LOS C-D)", "yellow"
        if density < self.thresholds["congested"]:
            return "Heavy Congestion (LOS E)", "orange"
        return "Severe Gridlock (LOS F)", "red"

    def get_date_quality_status(self, ts: pd.Timestamp) -> Dict[str, Any]:
        """Annotate whether the timestamp falls on a clean or raw-sensor-freeze holdout date."""
        date_str = pd.Timestamp(ts).strftime("%Y-%m-%d")
        splits_cfg = self.config.get("splits", {})
        clean_dates = set(splits_cfg.get("clean_test_dates", ["2020-12-15", "2020-12-17", "2020-12-18"]))
        anomalous_dates = set(splits_cfg.get("anomalous_test_dates", ["2020-12-08", "2020-12-16", "2020-12-19"]))

        if date_str in anomalous_dates or date_str in ANOMALOUS_DATE_NOTES:
            return {
                "date": date_str,
                "status": "anomalous",
                "label": "Sensor Freeze Day",
                "note": ANOMALOUS_DATE_NOTES.get(
                    date_str,
                    "Sensor anomaly documented in raw telemetry quality audit.",
                ),
            }
        if date_str in clean_dates:
            return {
                "date": date_str,
                "status": "clean",
                "label": "Clean Telemetry Day",
                "note": "All 12 raw camera channels passed the 300-second backward freeze check.",
            }
        return {
            "date": date_str,
            "status": "custom",
            "label": "Custom / External Observation",
            "note": "Observation supplied outside the canonical 6-day holdout date tags.",
        }

    def get_model_metadata(self) -> Dict[str, Any]:
        """Return safe production model and artifact provenance metadata."""
        manifest = self.manifest or {}
        return {
            "model_name": self.model_name,
            "run_id": manifest.get("run_id", self.bundle_run_id),
            "target_col": self.target_col,
            "units": TARGET_UNIT,
            "horizons_minutes": list(self.horizons_minutes),
            "n_features": len(self.feature_cols),
            "feature_cols": list(self.feature_cols),
            "congestion_thresholds": dict(self.thresholds),
            "training_rows": manifest.get("training_rows"),
            "training_date_range": manifest.get("training_date_range"),
            "test_excluded": manifest.get("test_excluded"),
            "hyperparameters": manifest.get("hyperparameters"),
            "bundle_path": to_project_relative(self.bundle_path),
            "manifest_path": to_project_relative(self.manifest_path) if self.manifest_path.exists() else None,
            "auto_training_on_startup": False,
        }

    def get_dataset_summary(self, dataset_df: pd.DataFrame, data_path: Optional[Path] = None) -> Dict[str, Any]:
        """Summarize observation dataset bounds and date-quality classifications."""
        dates = sorted({ts.strftime("%Y-%m-%d") for ts in dataset_df.index})
        date_statuses = [self.get_date_quality_status(pd.Timestamp(d)) for d in dates]
        return {
            "path": to_project_relative(data_path) if data_path else None,
            "total_observations": int(len(dataset_df)),
            "start_timestamp": dataset_df.index.min().strftime("%Y-%m-%d %H:%M:%S"),
            "end_timestamp": dataset_df.index.max().strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": self.timezone,
            "available_dates": date_statuses,
        }

    def validate_feature_payload(self, features: Mapping[str, Any]) -> pd.DataFrame:
        """Validate custom feature map against required model schema and physical ranges."""
        if not isinstance(features, Mapping):
            raise FeatureValidationError("Features payload must be a JSON object mapping feature names to numbers.")

        missing = [col for col in self.feature_cols if col not in features]
        if missing:
            raise FeatureValidationError(
                f"Missing {len(missing)} required feature(s): {missing[:10]}"
                + ("..." if len(missing) > 10 else "")
            )

        cleaned: Dict[str, float] = {}
        for col in self.feature_cols:
            raw_val = features[col]
            if isinstance(raw_val, bool):
                raise FeatureValidationError(f"Feature '{col}' must be numeric, got boolean.")
            try:
                num = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise FeatureValidationError(f"Feature '{col}' must be numeric, got {raw_val!r}.") from exc
            if not math.isfinite(num):
                raise FeatureValidationError(f"Feature '{col}' must be finite, got {raw_val!r}.")

            if "roll_std" in col:
                if num < 0.0 or num > 1.0:
                    raise FeatureValidationError(
                        f"Feature '{col}' must lie in [0.0, 1.0], got {num}."
                    )
            elif col in {"time_sin", "time_cos", "day_sin", "day_cos"}:
                if num < -1.0001 or num > 1.0001:
                    raise FeatureValidationError(
                        f"Cyclical feature '{col}' must lie in [-1.0, 1.0], got {num}."
                    )
            elif num < -1e-6 or num > 1.0 + 1e-6:
                raise FeatureValidationError(
                    f"Normalized density feature '{col}' must lie in [0.0, 1.0], got {num}."
                )
            else:
                num = max(0.0, min(1.0, num))

            cleaned[col] = num

        return pd.DataFrame([cleaned], columns=self.feature_cols)

    def predict_horizons(
        self,
        current_features: pd.DataFrame,
        observation_timestamp: Optional[pd.Timestamp] = None,
    ) -> List[ForecastResult]:
        """Generate multi-step predictions (+15 to +60 min) and classify congestion levels."""
        missing = [col for col in self.feature_cols if col not in current_features.columns]
        if missing:
            raise FeatureValidationError(f"Input DataFrame is missing required feature columns: {missing}")

        x_input = current_features[self.feature_cols]
        results: List[ForecastResult] = []
        for h_idx, (_, model) in enumerate(self.models.items(), start=1):
            horizon_min = self.horizons_minutes[h_idx - 1] if h_idx - 1 < len(self.horizons_minutes) else h_idx * 15
            pred_density = float(model.predict(x_input)[0])
            pred_density = max(0.0, min(1.0, pred_density))
            level, color = self.estimate_congestion(pred_density)
            target_ts = None
            if observation_timestamp is not None:
                target_ts = (pd.Timestamp(observation_timestamp) + pd.Timedelta(minutes=horizon_min)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            results.append(
                ForecastResult(
                    horizon_minutes=horizon_min,
                    predicted_density=round(pred_density, 4),
                    congestion_level=level,
                    status_color=color,
                    target_timestamp=target_ts,
                )
            )
        return results

    def forecast_for_timestamp(
        self,
        timestamp: Any,
        dataset_df: pd.DataFrame,
        history_steps: int = 12,
    ) -> Dict[str, Any]:
        """Run multi-horizon inference for an observation timestamp present in dataset_df."""
        ts = parse_observation_timestamp(timestamp, timezone=self.timezone)
        if ts not in dataset_df.index:
            raise TimestampNotFoundError(
                f"Observation timestamp '{ts.strftime('%Y-%m-%d %H:%M:%S')}' was not found in "
                f"available range {dataset_df.index.min().strftime('%Y-%m-%d %H:%M:%S')} .. "
                f"{dataset_df.index.max().strftime('%Y-%m-%d %H:%M:%S')} ({len(dataset_df)} intervals)."
            )

        row_df = dataset_df.loc[[ts]]
        forecasts = self.predict_horizons(row_df, observation_timestamp=ts)
        current_density = round(float(row_df["Approach1_Queue_lag0"].iloc[0]), 4)
        current_level, current_color = self.estimate_congestion(current_density)

        hist_slice = dataset_df.loc[:ts, "Approach1_Queue_lag0"].iloc[-max(1, int(history_steps)):]
        recent_history = [
            {"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "observed_density": round(float(val), 4)}
            for idx, val in hist_slice.items()
        ]

        return {
            "observation_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": self.timezone,
            "target_col": self.target_col,
            "units": TARGET_UNIT,
            "observed_current_density": current_density,
            "current_congestion_level": current_level,
            "current_status_color": current_color,
            "date_quality": self.get_date_quality_status(ts),
            "forecasts": [asdict(item) for item in forecasts],
            "recent_history": recent_history,
            "model_info": self.get_model_metadata(),
        }

    def forecast_from_features(
        self,
        features: Mapping[str, Any],
        observation_timestamp: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run multi-horizon inference directly from a validated custom feature payload."""
        x_df = self.validate_feature_payload(features)
        parsed_ts: Optional[pd.Timestamp] = None
        if observation_timestamp is not None:
            parsed_ts = parse_observation_timestamp(observation_timestamp, timezone=self.timezone)

        forecasts = self.predict_horizons(x_df, observation_timestamp=parsed_ts)
        current_density = round(float(x_df["Approach1_Queue_lag0"].iloc[0]), 4)
        current_level, current_color = self.estimate_congestion(current_density)

        return {
            "observation_timestamp": parsed_ts.strftime("%Y-%m-%d %H:%M:%S") if parsed_ts is not None else None,
            "timezone": self.timezone,
            "target_col": self.target_col,
            "units": TARGET_UNIT,
            "observed_current_density": current_density,
            "current_congestion_level": current_level,
            "current_status_color": current_color,
            "date_quality": (
                self.get_date_quality_status(parsed_ts)
                if parsed_ts is not None
                else {
                    "date": None,
                    "status": "custom",
                    "label": "Custom Feature Payload",
                    "note": "Prediction generated from user-supplied feature vector.",
                }
            ),
            "forecasts": [asdict(item) for item in forecasts],
            "recent_history": [],
            "model_info": self.get_model_metadata(),
        }

    def _initialize_road_network(self) -> nx.DiGraph:
        """Construct the simulated 4-node directed corridor graph from configuration."""
        G = nx.DiGraph()
        for node_id, label in self.network_cfg["nodes"].items():
            G.add_node(node_id, label=label)
        for edge in self.network_cfg["edges"]:
            G.add_edge(
                edge["from"],
                edge["to"],
                name=str(edge["name"]),
                length_km=float(edge["length_km"]),
                base_speed_kmh=float(edge["base_speed_kmh"]),
                congestion_coupled=bool(edge.get("congestion_coupled", "Approach 1" in str(edge["name"]))),
            )
        return G

    def get_network_metadata(self) -> Dict[str, Any]:
        """Return node labels, static edge attributes, and simulated routing disclaimer."""
        return {
            "nodes": dict(self.network_cfg["nodes"]),
            "edges": [dict(edge) for edge in self.network_cfg["edges"]],
            "routing_assumptions": {
                "is_simulated_prototype": True,
                "validated_against_real_travel_times": False,
                "disclaimer": self.network_cfg["simulated_disclaimer"],
                "approach1_speed_formula": (
                    f"max({float(self.network_cfg['min_effective_speed_kmh']):.1f}, "
                    f"base_speed_kmh * (1 - {float(self.network_cfg['approach1_congestion_slope']):.2f} * predicted_density))"
                ),
                "bypass_speed_factor": float(self.network_cfg["bypass_speed_factor"]),
            },
        }

    def optimize_route(
        self,
        origin: str,
        destination: str,
        predicted_density: float,
        horizon_minutes: int = 15,
    ) -> Dict[str, Any]:
        """Calculate dynamic travel times and optimal path on the simulated corridor network."""
        origin_clean = str(origin).strip().upper()
        dest_clean = str(destination).strip().upper()
        valid_nodes = sorted(self.road_network.nodes())

        if origin_clean not in self.road_network:
            raise RouteValidationError(f"Unknown origin node '{origin}'. Valid nodes: {valid_nodes}.")
        if dest_clean not in self.road_network:
            raise RouteValidationError(f"Unknown destination node '{destination}'. Valid nodes: {valid_nodes}.")
        if origin_clean == dest_clean:
            raise RouteValidationError(
                f"Origin and destination must differ (both were '{origin_clean}')."
            )
        if isinstance(predicted_density, bool):
            raise RouteValidationError("predicted_density must be numeric.")
        density = float(predicted_density)
        if not math.isfinite(density) or density < 0.0 or density > 1.0:
            raise RouteValidationError(
                f"predicted_density must lie in [0.0, 1.0], got {predicted_density!r}."
            )
        if horizon_minutes not in VALID_HORIZONS_MINUTES:
            raise RouteValidationError(
                f"horizon_minutes must be one of {list(VALID_HORIZONS_MINUTES)}, got {horizon_minutes}."
            )

        if not nx.has_path(self.road_network, origin_clean, dest_clean):
            reachable = [
                f"{u}->{v}"
                for u in valid_nodes
                for v in valid_nodes
                if u != v and nx.has_path(self.road_network, u, v)
            ]
            raise RouteValidationError(
                f"No directed path from '{origin_clean}' to '{dest_clean}' in the simulated corridor graph. "
                f"Valid directed OD pairs: {reachable}."
            )

        slope = float(self.network_cfg["approach1_congestion_slope"])
        min_speed = float(self.network_cfg["min_effective_speed_kmh"])
        bypass_factor = float(self.network_cfg["bypass_speed_factor"])

        G = self.road_network.copy()
        edge_details: List[Dict[str, Any]] = []
        for u, v, data in G.edges(data=True):
            length_km = float(data["length_km"])
            base_speed = float(data["base_speed_kmh"])
            coupled = bool(data.get("congestion_coupled", "Approach 1" in data["name"]))
            if coupled:
                effective_speed = max(min_speed, base_speed * (1.0 - slope * density))
            else:
                effective_speed = base_speed * bypass_factor

            travel_time_min = (length_km / effective_speed) * 60.0
            data["cost"] = travel_time_min
            data["effective_speed_kmh"] = effective_speed

        best_path = nx.shortest_path(G, source=origin_clean, target=dest_clean, weight="cost")
        best_cost = nx.shortest_path_length(G, source=origin_clean, target=dest_clean, weight="cost")
        best_edges = {(best_path[i], best_path[i + 1]) for i in range(len(best_path) - 1)}

        for u, v, data in G.edges(data=True):
            edge_details.append(
                {
                    "from": u,
                    "to": v,
                    "name": data["name"],
                    "length_km": round(float(data["length_km"]), 2),
                    "base_speed_kmh": round(float(data["base_speed_kmh"]), 1),
                    "effective_speed_kmh": round(float(data["effective_speed_kmh"]), 2),
                    "travel_time_min": round(float(data["cost"]), 2),
                    "congestion_coupled": bool(data.get("congestion_coupled", False)),
                    "on_recommended_path": (u, v) in best_edges,
                }
            )

        all_paths = list(nx.all_simple_paths(G, source=origin_clean, target=dest_clean))
        alt_summary = []
        for path in all_paths:
            if path == best_path:
                continue
            cost = sum(G[path[i]][path[i + 1]]["cost"] for i in range(len(path) - 1))
            alt_summary.append(
                {
                    "path": " -> ".join(path),
                    "nodes": list(path),
                    "travel_time_min": round(cost, 2),
                    "delta_vs_recommended_min": round(cost - best_cost, 2),
                }
            )
        alt_summary.sort(key=lambda item: item["travel_time_min"])

        net_meta = self.get_network_metadata()
        return {
            "origin": origin_clean,
            "origin_label": self.network_cfg["nodes"].get(origin_clean, origin_clean),
            "destination": dest_clean,
            "destination_label": self.network_cfg["nodes"].get(dest_clean, dest_clean),
            "horizon_minutes": int(horizon_minutes),
            "recommended_path": " -> ".join(best_path),
            "recommended_nodes": list(best_path),
            "estimated_travel_time_min": round(float(best_cost), 2),
            "alternatives": alt_summary,
            "edge_details": edge_details,
            "approach1_density_used": round(density, 4),
            "approach1_congestion_level": self.estimate_congestion(density)[0],
            "routing_assumptions": net_meta["routing_assumptions"],
        }

    def recommend_route(
        self,
        *,
        origin: str = "A",
        destination: str = "D",
        horizon_minutes: int = 15,
        observation_timestamp: Optional[Any] = None,
        features: Optional[Mapping[str, Any]] = None,
        predicted_density: Optional[float] = None,
        dataset_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Unified forecast + congestion + Dijkstra route recommendation used by API & UI."""
        if horizon_minutes not in VALID_HORIZONS_MINUTES:
            raise RouteValidationError(
                f"horizon_minutes must be one of {list(VALID_HORIZONS_MINUTES)}, got {horizon_minutes}."
            )

        forecast_payload: Optional[Dict[str, Any]] = None
        if features is not None:
            forecast_payload = self.forecast_from_features(
                features=features,
                observation_timestamp=observation_timestamp,
            )
        elif observation_timestamp is not None:
            if dataset_df is None:
                raise DatasetUnavailableError("Observation dataset is required for timestamp-based route lookup.")
            forecast_payload = self.forecast_for_timestamp(
                timestamp=observation_timestamp,
                dataset_df=dataset_df,
            )
        elif predicted_density is None:
            raise FeatureValidationError(
                "Provide one of: 'observation_timestamp', 'features', or 'predicted_density'."
            )

        if predicted_density is not None:
            selected_density = float(predicted_density)
        else:
            assert forecast_payload is not None
            matched = [
                f for f in forecast_payload["forecasts"] if int(f["horizon_minutes"]) == int(horizon_minutes)
            ]
            if not matched:
                raise RouteValidationError(f"Forecast horizon {horizon_minutes} min was not produced by model.")
            selected_density = float(matched[0]["predicted_density"])

        route = self.optimize_route(
            origin=origin,
            destination=destination,
            predicted_density=selected_density,
            horizon_minutes=horizon_minutes,
        )
        return {
            "forecast": forecast_payload,
            "route": route,
        }
