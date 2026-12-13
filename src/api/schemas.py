"""Pydantic v2 request and response schemas for the Delhi Traffic Intelligence API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[Dict[str, Any]] = None
    request_id: Optional[str] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    ready: bool
    model_loaded: bool
    dataset_loaded: bool
    auto_training_on_startup: bool = False
    bundle_path: str
    dataset_path: str
    errors: Dict[str, str] = Field(default_factory=dict)
    timestamp_utc: str


class ForecastItem(BaseModel):
    horizon_minutes: int
    predicted_density: float
    congestion_level: str
    status_color: str
    target_timestamp: Optional[str] = None


class DateQualityInfo(BaseModel):
    date: Optional[str] = None
    status: Literal["clean", "anomalous", "custom"]
    label: str
    note: str


class HistoryPoint(BaseModel):
    timestamp: str
    observed_density: float


class ModelMetadata(BaseModel):
    model_name: str
    run_id: Optional[str] = None
    target_col: str
    units: str
    horizons_minutes: List[int]
    n_features: int
    feature_cols: List[str]
    congestion_thresholds: Dict[str, float]
    training_rows: Optional[int] = None
    training_date_range: Optional[str] = None
    test_excluded: Optional[bool] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    bundle_path: str
    manifest_path: Optional[str] = None
    auto_training_on_startup: bool = False


class StatusResponse(BaseModel):
    status: Literal["ok"]
    service_title: str
    api_version: str
    model: ModelMetadata
    dataset: Optional[Dict[str, Any]] = None
    network: Dict[str, Any]
    evaluation_separation_note: str


class TimestampsResponse(BaseModel):
    total_observations: int
    filtered_date: Optional[str] = None
    timezone: str
    start_timestamp: Optional[str] = None
    end_timestamp: Optional[str] = None
    available_dates: List[DateQualityInfo]
    timestamps: List[str]


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation_timestamp: Optional[str] = Field(
        default=None,
        description="Canonical holdout observation timestamp in IST, e.g. '2020-12-18 17:00:00'.",
        examples=["2020-12-18 17:00:00"],
    )
    features: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional custom mapping of all 28 Exp_B_App1_App2 input features.",
    )
    history_steps: int = Field(
        default=12,
        ge=1,
        le=48,
        description="Number of recent historical steps to include when using observation_timestamp.",
    )

    @model_validator(mode="after")
    def _validate_mode(self) -> "ForecastRequest":
        if self.observation_timestamp is None and self.features is None:
            raise ValueError("Provide either 'observation_timestamp' or 'features'.")
        return self


class ForecastResponse(BaseModel):
    request_id: str
    observation_timestamp: Optional[str] = None
    timezone: str
    target_col: str
    units: str
    observed_current_density: float
    current_congestion_level: str
    current_status_color: str
    date_quality: DateQualityInfo
    forecasts: List[ForecastItem]
    recent_history: List[HistoryPoint] = Field(default_factory=list)
    model_info: ModelMetadata


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin: str = Field(default="A", min_length=1, max_length=8, examples=["A"])
    destination: str = Field(default="D", min_length=1, max_length=8, examples=["D"])
    horizon_minutes: Literal[15, 30, 45, 60] = Field(
        default=15,
        description="Forecast horizon used to parameterize Approach 1 corridor congestion.",
    )
    observation_timestamp: Optional[str] = Field(
        default=None,
        description="Canonical holdout timestamp in IST to forecast before routing.",
        examples=["2020-12-18 17:00:00"],
    )
    features: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional custom 28-feature vector to forecast before routing.",
    )
    predicted_density: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional explicit Approach 1 queue density in [0, 1] overriding model inference.",
    )

    @model_validator(mode="after")
    def _validate_driver(self) -> "RouteRequest":
        if (
            self.observation_timestamp is None
            and self.features is None
            and self.predicted_density is None
        ):
            raise ValueError(
                "Provide one of 'observation_timestamp', 'features', or 'predicted_density'."
            )
        return self


class RouteAlternative(BaseModel):
    path: str
    nodes: List[str]
    travel_time_min: float
    delta_vs_recommended_min: float


class EdgeDetail(BaseModel):
    from_node: str = Field(alias="from")
    to_node: str = Field(alias="to")
    name: str
    length_km: float
    base_speed_kmh: float
    effective_speed_kmh: float
    travel_time_min: float
    congestion_coupled: bool
    on_recommended_path: bool

    model_config = ConfigDict(populate_by_name=True)


class RouteResult(BaseModel):
    origin: str
    origin_label: str
    destination: str
    destination_label: str
    horizon_minutes: int
    recommended_path: str
    recommended_nodes: List[str]
    estimated_travel_time_min: float
    alternatives: List[RouteAlternative]
    edge_details: List[EdgeDetail]
    approach1_density_used: float
    approach1_congestion_level: str
    routing_assumptions: Dict[str, Any]


class RouteResponse(BaseModel):
    request_id: str
    forecast: Optional[ForecastResponse] = None
    route: RouteResult
