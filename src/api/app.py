"""FastAPI backend exposing production traffic forecasts and simulated route optimization."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Dict, Optional
import uuid

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd

from src.api.schemas import (
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    RouteRequest,
    RouteResponse,
    StatusResponse,
    TimestampsResponse,
)
from src.traffic_service import (
    ArtifactUnavailableError,
    DEFAULT_CONFIG_PATH,
    DatasetUnavailableError,
    FeatureValidationError,
    InvalidTimestampError,
    PROJECT_ROOT,
    RouteValidationError,
    TimestampNotFoundError,
    TrafficIntelligenceService,
    load_observation_dataset,
    load_service_config,
    resolve_observation_dataset_path,
    resolve_production_bundle_path,
    to_project_relative,
)
from src.utils.service_logger import ServiceLogger


class ApiRuntimeContainer:
    """Holds read-only pre-loaded production model bundle and observation dataset."""

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        bundle_path: Optional[Path] = None,
        data_path: Optional[Path] = None,
        log_dir_override: Optional[Path] = None,
    ) -> None:
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = PROJECT_ROOT / self.config_path
        self.config: Dict[str, Any] = load_service_config(self.config_path)

        self.bundle_path = (
            Path(bundle_path)
            if bundle_path is not None
            else resolve_production_bundle_path(self.config)
        )
        self.data_path = (
            Path(data_path)
            if data_path is not None
            else resolve_observation_dataset_path(self.config)
        )
        self.service_logger = ServiceLogger(
            config=self.config,
            project_root=PROJECT_ROOT,
            log_dir_override=log_dir_override,
        )

        self.service: Optional[TrafficIntelligenceService] = None
        self.dataset_df: Optional[pd.DataFrame] = None
        self.errors: Dict[str, str] = {}
        self._initialized = False

    def ensure_initialized(self) -> None:
        """Load production bundle and test dataset once without training any models."""
        if self._initialized:
            return

        self.errors.clear()
        try:
            self.service = TrafficIntelligenceService.from_config(
                config_path=self.config_path,
                bundle_path=self.bundle_path,
            )
            self.service_logger.log_event(
                "artifact_loaded",
                "Loaded pre-trained production bundle (no startup training).",
                bundle_path=to_project_relative(self.service.bundle_path),
                model_name=self.service.model_name,
                run_id=self.service.get_model_metadata().get("run_id"),
            )
        except Exception as exc:
            self.service = None
            self.errors["model"] = str(exc)
            self.service_logger.log_event(
                "artifact_error",
                "Production bundle unavailable at startup.",
                level="ERROR",
                error_type=type(exc).__name__,
                bundle_path=to_project_relative(self.bundle_path),
            )

        try:
            df, resolved_data = load_observation_dataset(
                config_path=self.config_path,
                data_path=self.data_path,
            )
            self.dataset_df = df
            self.data_path = resolved_data
            self.service_logger.log_event(
                "dataset_loaded",
                "Loaded canonical holdout observation dataset.",
                dataset_path=to_project_relative(resolved_data),
                rows=len(df),
            )
        except Exception as exc:
            self.dataset_df = None
            self.errors["dataset"] = str(exc)
            self.service_logger.log_event(
                "dataset_error",
                "Observation dataset unavailable at startup.",
                level="WARNING",
                error_type=type(exc).__name__,
                dataset_path=to_project_relative(self.data_path),
            )

        self._initialized = True

    def require_service(self) -> TrafficIntelligenceService:
        self.ensure_initialized()
        if self.service is None:
            raise ArtifactUnavailableError(
                self.errors.get(
                    "model",
                    f"Production model bundle unavailable at '{to_project_relative(self.bundle_path)}'.",
                )
            )
        return self.service

    def require_dataset(self) -> pd.DataFrame:
        self.ensure_initialized()
        if self.dataset_df is None:
            raise DatasetUnavailableError(
                self.errors.get(
                    "dataset",
                    f"Observation dataset unavailable at '{to_project_relative(self.data_path)}'.",
                )
            )
        return self.dataset_df

    def close(self) -> None:
        self.service_logger.close()


def _error_payload(
    *,
    code: str,
    message: str,
    request_id: Optional[str],
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
            "request_id": request_id,
        }
    }


def create_app(
    config_path: Path = DEFAULT_CONFIG_PATH,
    bundle_path: Optional[Path] = None,
    data_path: Optional[Path] = None,
    log_dir_override: Optional[Path] = None,
) -> FastAPI:
    """Application factory creating the FastAPI service backed by TrafficIntelligenceService."""
    container = ApiRuntimeContainer(
        config_path=config_path,
        bundle_path=bundle_path,
        data_path=data_path,
        log_dir_override=log_dir_override,
    )
    api_cfg = container.config.get("api", {})

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        container.ensure_initialized()
        try:
            yield
        finally:
            container.close()

    api_app = FastAPI(
        title=str(api_cfg.get("title", "Delhi Urban Traffic Intelligence API")),
        version=str(api_cfg.get("version", "1.0.0")),
        description=(
            "Production inference API for 15/30/45/60-minute Approach 1 queue density forecasting, "
            "LOS congestion estimation, and simulated 4-node corridor route optimization. "
            "Loads pre-trained artifacts from `artifacts/production/` without training on startup."
        ),
        lifespan=lifespan,
    )
    api_app.state.container = container

    cors_origins = list(api_cfg.get("cors_origins", ["http://localhost:8501", "http://127.0.0.1:8501"]))
    api_app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @api_app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        req_id = uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            container.service_logger.log_failure(
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status_code=500,
                error_code="INTERNAL_SERVER_ERROR",
                error_type=type(exc).__name__,
                message="Unhandled exception while processing request.",
            )
            container.service_logger.log_request(
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status_code=500,
                duration_ms=duration_ms,
            )
            raise

        duration_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = req_id
        container.service_logger.log_request(
            request_id=req_id,
            method=request.method,
            path=request.url.path,
            status_code=status_code,
            duration_ms=duration_ms,
        )
        return response

    def _log_and_reply(
        request: Request,
        *,
        status_code: int,
        code: str,
        exc: Exception,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        final_message = message or str(exc)
        container.service_logger.log_failure(
            request_id=req_id or "unknown",
            method=request.method,
            path=request.url.path,
            status_code=status_code,
            error_code=code,
            error_type=type(exc).__name__,
            message=final_message,
        )
        return JSONResponse(
            status_code=status_code,
            content=_error_payload(
                code=code,
                message=final_message,
                request_id=req_id,
                details=details,
            ),
        )

    @api_app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        clean_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg"),
                "type": err.get("type"),
            }
            for err in exc.errors()
        ]
        return _log_and_reply(
            request,
            status_code=422,
            code="VALIDATION_ERROR",
            exc=exc,
            message="Request payload or query parameters failed schema validation.",
            details={"validation_errors": clean_errors},
        )

    @api_app.exception_handler(ArtifactUnavailableError)
    async def artifact_error_handler(request: Request, exc: ArtifactUnavailableError):
        return _log_and_reply(
            request,
            status_code=503,
            code="PRODUCTION_ARTIFACT_UNAVAILABLE",
            exc=exc,
            details={"bundle_path": to_project_relative(container.bundle_path)},
        )

    @api_app.exception_handler(DatasetUnavailableError)
    async def dataset_error_handler(request: Request, exc: DatasetUnavailableError):
        return _log_and_reply(
            request,
            status_code=503,
            code="OBSERVATION_DATASET_UNAVAILABLE",
            exc=exc,
            details={"dataset_path": to_project_relative(container.data_path)},
        )

    @api_app.exception_handler(InvalidTimestampError)
    async def invalid_timestamp_handler(request: Request, exc: InvalidTimestampError):
        return _log_and_reply(
            request,
            status_code=422,
            code="INVALID_TIMESTAMP",
            exc=exc,
        )

    @api_app.exception_handler(TimestampNotFoundError)
    async def missing_timestamp_handler(request: Request, exc: TimestampNotFoundError):
        return _log_and_reply(
            request,
            status_code=404,
            code="TIMESTAMP_NOT_FOUND",
            exc=exc,
        )

    @api_app.exception_handler(FeatureValidationError)
    async def feature_validation_handler(request: Request, exc: FeatureValidationError):
        return _log_and_reply(
            request,
            status_code=422,
            code="INVALID_FEATURES",
            exc=exc,
        )

    @api_app.exception_handler(RouteValidationError)
    async def route_validation_handler(request: Request, exc: RouteValidationError):
        return _log_and_reply(
            request,
            status_code=422,
            code="INVALID_ROUTE_REQUEST",
            exc=exc,
        )

    @api_app.get("/", tags=["System"])
    async def root():
        return {
            "service": api_app.title,
            "version": api_app.version,
            "docs_url": "/docs",
            "endpoints": {
                "health": "GET /health",
                "status": "GET /status",
                "timestamps": "GET /timestamps",
                "forecast": "POST /forecast",
                "route": "POST /route",
            },
        }

    @api_app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health():
        container.ensure_initialized()
        model_ok = container.service is not None
        data_ok = container.dataset_df is not None
        return HealthResponse(
            status="healthy" if model_ok else "degraded",
            ready=model_ok and data_ok,
            model_loaded=model_ok,
            dataset_loaded=data_ok,
            auto_training_on_startup=False,
            bundle_path=to_project_relative(container.bundle_path),
            dataset_path=to_project_relative(container.data_path),
            errors=dict(container.errors),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

    @api_app.get("/status", response_model=StatusResponse, tags=["System"])
    async def status():
        svc = container.require_service()
        container.ensure_initialized()
        dataset_summary = (
            svc.get_dataset_summary(container.dataset_df, container.data_path)
            if container.dataset_df is not None
            else None
        )
        return StatusResponse(
            status="ok",
            service_title=api_app.title,
            api_version=api_app.version,
            model=svc.get_model_metadata(),
            dataset=dataset_summary,
            network=svc.get_network_metadata(),
            evaluation_separation_note=(
                "Live inference loads only artifacts/production/traffic_service_bundle.joblib "
                "(trained on Train+Val). Offline holdout benchmarks remain separate under results/."
            ),
        )

    @api_app.get("/timestamps", response_model=TimestampsResponse, tags=["Observations"])
    async def list_timestamps(
        date: Optional[str] = Query(
            default=None,
            description="Optional YYYY-MM-DD date filter (e.g. '2020-12-18').",
            examples=["2020-12-18"],
        )
    ):
        svc = container.require_service()
        df = container.require_dataset()

        if date is not None:
            try:
                parsed_date = pd.to_datetime(date, format="%Y-%m-%d", exact=True)
            except Exception as exc:
                raise InvalidTimestampError(
                    f"Invalid date filter '{date}'. Expected format YYYY-MM-DD (e.g. '2020-12-18')."
                ) from exc
            date_str = parsed_date.strftime("%Y-%m-%d")
            sub = df[df.index.strftime("%Y-%m-%d") == date_str]
            if sub.empty:
                avail = sorted({ts.strftime("%Y-%m-%d") for ts in df.index})
                raise TimestampNotFoundError(
                    f"No observation intervals found for date '{date_str}'. Available dates: {avail}."
                )
        else:
            date_str = None
            sub = df

        summary = svc.get_dataset_summary(sub, container.data_path)
        return TimestampsResponse(
            total_observations=int(len(sub)),
            filtered_date=date_str,
            timezone=summary["timezone"],
            start_timestamp=summary["start_timestamp"],
            end_timestamp=summary["end_timestamp"],
            available_dates=summary["available_dates"],
            timestamps=[ts.strftime("%Y-%m-%d %H:%M:%S") for ts in sub.index],
        )

    @api_app.post("/forecast", response_model=ForecastResponse, tags=["Inference"])
    async def forecast(request: Request, payload: ForecastRequest):
        svc = container.require_service()
        req_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])

        if payload.features is not None:
            result = svc.forecast_from_features(
                features=payload.features,
                observation_timestamp=payload.observation_timestamp,
            )
        else:
            df = container.require_dataset()
            result = svc.forecast_for_timestamp(
                timestamp=payload.observation_timestamp,
                dataset_df=df,
                history_steps=payload.history_steps,
            )

        return ForecastResponse(request_id=req_id, **result)

    @api_app.post("/route", response_model=RouteResponse, tags=["Routing"])
    async def route(request: Request, payload: RouteRequest):
        svc = container.require_service()
        req_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])

        df = None
        if payload.observation_timestamp is not None and payload.features is None and payload.predicted_density is None:
            df = container.require_dataset()

        result = svc.recommend_route(
            origin=payload.origin,
            destination=payload.destination,
            horizon_minutes=payload.horizon_minutes,
            observation_timestamp=payload.observation_timestamp,
            features=payload.features,
            predicted_density=payload.predicted_density,
            dataset_df=df,
        )
        forecast_resp = (
            ForecastResponse(request_id=req_id, **result["forecast"])
            if result["forecast"] is not None
            else None
        )
        return RouteResponse(
            request_id=req_id,
            forecast=forecast_resp,
            route=result["route"],
        )

    return api_app


app = create_app()
