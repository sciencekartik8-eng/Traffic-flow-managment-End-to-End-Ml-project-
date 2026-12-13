"""Tests for the shared TrafficIntelligenceService, FastAPI backend, validation, and logging."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.api.app import create_app
from src.traffic_service import (
    ArtifactUnavailableError,
    DEFAULT_CONFIG_PATH,
    DatasetUnavailableError,
    TrafficIntelligenceService,
    load_observation_dataset,
)
from src.utils.service_logger import ServiceLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_shared_service_loads_production_bundle_without_training(tmp_path):
    """Service must load artifacts/production/ bundle and fail clearly if missing (never auto-train)."""
    service = TrafficIntelligenceService.from_config(DEFAULT_CONFIG_PATH)
    meta = service.get_model_metadata()
    assert meta["model_name"] == "XGBoost_Exp_B_App1_App2"
    assert meta["n_features"] == 28
    assert meta["auto_training_on_startup"] is False
    assert meta["bundle_path"].startswith("artifacts/production/")

    missing_bundle = tmp_path / "does_not_exist.joblib"
    with pytest.raises(ArtifactUnavailableError):
        TrafficIntelligenceService(bundle_path=missing_bundle, config_path=DEFAULT_CONFIG_PATH)

    missing_data = tmp_path / "missing_test.parquet"
    with pytest.raises(DatasetUnavailableError):
        load_observation_dataset(config_path=DEFAULT_CONFIG_PATH, data_path=missing_data)


def test_api_health_status_timestamps_and_consistency(tmp_path):
    """API /forecast and /route must match TrafficIntelligenceService outputs identically."""
    test_logs = tmp_path / "api_logs"
    api_app = create_app(config_path=DEFAULT_CONFIG_PATH, log_dir_override=test_logs)

    with TestClient(api_app) as client:
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["status"] == "healthy"
        assert h_data["ready"] is True
        assert h_data["model_loaded"] is True
        assert h_data["dataset_loaded"] is True
        assert h_data["auto_training_on_startup"] is False

        s_resp = client.get("/status")
        assert s_resp.status_code == 200
        s_data = s_resp.json()
        assert s_data["model"]["n_features"] == 28
        assert s_data["model"]["test_excluded"] is True
        assert s_data["network"]["routing_assumptions"]["is_simulated_prototype"] is True
        assert s_data["network"]["routing_assumptions"]["validated_against_real_travel_times"] is False

        ts_resp = client.get("/timestamps", params={"date": "2020-12-18"})
        assert ts_resp.status_code == 200
        ts_data = ts_resp.json()
        assert ts_data["total_observations"] == 48
        assert ts_data["filtered_date"] == "2020-12-18"
        assert ts_data["timestamps"][0] == "2020-12-18 09:00:00"

        obs_ts = "2020-12-18 17:00:00"
        f_resp = client.post("/forecast", json={"observation_timestamp": obs_ts})
        assert f_resp.status_code == 200
        f_data = f_resp.json()
        assert len(f_data["forecasts"]) == 4
        assert [x["horizon_minutes"] for x in f_data["forecasts"]] == [15, 30, 45, 60]
        assert f_data["date_quality"]["status"] == "clean"
        assert "X-Request-ID" in f_resp.headers

        # Verify timezone-aware ISO timestamp maps cleanly to same IST row
        f_tz_resp = client.post("/forecast", json={"observation_timestamp": "2020-12-18T17:00:00+05:30"})
        assert f_tz_resp.status_code == 200
        assert f_tz_resp.json()["forecasts"] == f_data["forecasts"]

        # Verify bit-for-bit parity with direct shared service call (dashboard path)
        direct_svc = TrafficIntelligenceService.from_config(DEFAULT_CONFIG_PATH)
        df, _ = load_observation_dataset(DEFAULT_CONFIG_PATH)
        direct_fc = direct_svc.forecast_for_timestamp(obs_ts, df)
        assert f_data["forecasts"] == direct_fc["forecasts"]
        assert f_data["observed_current_density"] == direct_fc["observed_current_density"]

        # Verify route optimization for +60m horizon uses 60m predicted density
        r_resp = client.post(
            "/route",
            json={
                "origin": "A",
                "destination": "D",
                "horizon_minutes": 60,
                "observation_timestamp": obs_ts,
            },
        )
        assert r_resp.status_code == 200
        r_data = r_resp.json()
        direct_route = direct_svc.recommend_route(
            origin="A",
            destination="D",
            horizon_minutes=60,
            observation_timestamp=obs_ts,
            dataset_df=df,
        )
        assert r_data["route"]["recommended_path"] == direct_route["route"]["recommended_path"]
        assert r_data["route"]["estimated_travel_time_min"] == direct_route["route"]["estimated_travel_time_min"]
        assert r_data["route"]["approach1_density_used"] == f_data["forecasts"][3]["predicted_density"]
        assert len(r_data["route"]["edge_details"]) == 4
        assert r_data["route"]["routing_assumptions"]["validated_against_real_travel_times"] is False

        # Verify custom 28-feature vector inference matches timestamp inference
        feature_map = {col: float(df.loc[obs_ts, col]) for col in direct_svc.feature_cols}
        custom_resp = client.post("/forecast", json={"features": feature_map})
        assert custom_resp.status_code == 200
        assert [x["predicted_density"] for x in custom_resp.json()["forecasts"]] == [
            x["predicted_density"] for x in f_data["forecasts"]
        ]


def test_api_validation_and_error_responses(tmp_path):
    """API must validate timestamps, features, routes, and return structured JSON errors."""
    api_app = create_app(config_path=DEFAULT_CONFIG_PATH, log_dir_override=tmp_path / "logs")

    with TestClient(api_app) as client:
        # Missing required payload fields
        r1 = client.post("/forecast", json={})
        assert r1.status_code == 422
        assert r1.json()["error"]["code"] == "VALIDATION_ERROR"

        # Invalid timestamp format
        r2 = client.post("/forecast", json={"observation_timestamp": "not-a-timestamp"})
        assert r2.status_code == 422
        assert r2.json()["error"]["code"] == "INVALID_TIMESTAMP"

        # Valid timestamp not in holdout dataset
        r3 = client.post("/forecast", json={"observation_timestamp": "2020-12-31 12:00:00"})
        assert r3.status_code == 404
        assert r3.json()["error"]["code"] == "TIMESTAMP_NOT_FOUND"

        # Incomplete custom features
        r4 = client.post("/forecast", json={"features": {"Approach1_Queue_lag0": 0.4}})
        assert r4.status_code == 422
        assert r4.json()["error"]["code"] == "INVALID_FEATURES"

        # Out-of-bounds feature value (> 1.0 density)
        df, _ = load_observation_dataset(DEFAULT_CONFIG_PATH)
        svc = TrafficIntelligenceService.from_config(DEFAULT_CONFIG_PATH)
        bad_features = {col: float(df.iloc[0][col]) for col in svc.feature_cols}
        bad_features["Approach1_Queue_lag0"] = 1.75
        r5 = client.post("/forecast", json={"features": bad_features})
        assert r5.status_code == 422
        assert r5.json()["error"]["code"] == "INVALID_FEATURES"

        # Invalid date query parameter & absent date
        assert client.get("/timestamps", params={"date": "18-12-2020"}).status_code == 422
        assert client.get("/timestamps", params={"date": "2020-12-31"}).status_code == 404

        # Invalid route origin / unreachable directed path / origin == destination
        r6 = client.post("/route", json={"origin": "Z", "destination": "D", "predicted_density": 0.5})
        assert r6.status_code == 422
        assert r6.json()["error"]["code"] == "INVALID_ROUTE_REQUEST"

        r7 = client.post("/route", json={"origin": "D", "destination": "A", "predicted_density": 0.5})
        assert r7.status_code == 422
        assert r7.json()["error"]["code"] == "INVALID_ROUTE_REQUEST"

        r8 = client.post("/route", json={"origin": "A", "destination": "A", "predicted_density": 0.5})
        assert r8.status_code == 422
        assert r8.json()["error"]["code"] == "INVALID_ROUTE_REQUEST"


def test_api_graceful_handling_when_artifacts_missing(tmp_path):
    """Missing production bundle or dataset must return 503 cleanly rather than crash or auto-train."""
    missing_bundle = tmp_path / "missing_bundle.joblib"
    missing_data = tmp_path / "missing_test.parquet"
    api_app = create_app(
        config_path=DEFAULT_CONFIG_PATH,
        bundle_path=missing_bundle,
        data_path=missing_data,
        log_dir_override=tmp_path / "logs",
    )

    with TestClient(api_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["ready"] is False
        assert h.json()["model_loaded"] is False
        assert h.json()["dataset_loaded"] is False

        st_resp = client.get("/status")
        assert st_resp.status_code == 503
        assert st_resp.json()["error"]["code"] == "PRODUCTION_ARTIFACT_UNAVAILABLE"

        fc_resp = client.post("/forecast", json={"observation_timestamp": "2020-12-18 17:00:00"})
        assert fc_resp.status_code == 503
        assert fc_resp.json()["error"]["code"] == "PRODUCTION_ARTIFACT_UNAVAILABLE"

        assert not missing_bundle.exists()


def test_service_request_logging_excludes_sensitive_fields(tmp_path):
    """Requests & failures must log to configured files without retaining sensitive keys."""
    log_dir = tmp_path / "svc_logs"
    api_app = create_app(config_path=DEFAULT_CONFIG_PATH, log_dir_override=log_dir)

    with TestClient(api_app) as client:
        client.get("/health")
        client.post("/forecast", json={"observation_timestamp": "bad-ts"})

    log_text = (log_dir / "api_service.log").read_text(encoding="utf-8")
    assert "GET /health" in log_text
    assert "POST /forecast" in log_text
    assert "INVALID_TIMESTAMP" in log_text

    jsonl_lines = (log_dir / "api_requests.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in jsonl_lines]
    assert any(r["event"] == "http_request" and r["path"] == "/health" for r in records)
    assert any(r["event"] == "http_failure" and r["error_code"] == "INVALID_TIMESTAMP" for r in records)

    # Direct check that ServiceLogger strips sensitive fields
    s_logger = ServiceLogger({"logging": {"console_enabled": False}}, PROJECT_ROOT, log_dir_override=log_dir)
    s_logger.log_request(
        request_id="req123",
        method="POST",
        path="/forecast",
        status_code=200,
        duration_ms=5.1,
        details={"authorization": "Bearer secret-token", "client_ip": "1.2.3.4", "horizon_minutes": 15},
    )
    s_logger.close()
    raw_jsonl = (log_dir / "api_requests.jsonl").read_text(encoding="utf-8")
    assert "secret-token" not in raw_jsonl
    assert "1.2.3.4" not in raw_jsonl
