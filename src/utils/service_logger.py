"""Configurable non-sensitive logging for the inference service and FastAPI backend."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional

SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api_key",
        "token",
        "password",
        "secret",
        "client_ip",
        "remote_addr",
    }
)


def _sanitize_details(details: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Filter out sensitive keys and large raw feature vectors from operational logs."""
    if not details:
        return {}
    clean: dict[str, Any] = {}
    for key, value in details.items():
        if str(key).lower() in SENSITIVE_KEYS:
            continue
        clean[key] = value
    return clean


class ServiceLogger:
    """Writes structured request, startup, and error logs using project config."""

    def __init__(
        self,
        config: Mapping[str, Any],
        project_root: Path,
        logger_name: str = "traffic_flow.service",
        log_dir_override: Optional[Path] = None,
    ) -> None:
        self.config = dict(config)
        self.project_root = Path(project_root).resolve()

        log_cfg = self.config.get("logging", {})
        api_cfg = self.config.get("api", {})

        if log_dir_override is not None:
            self.log_dir = Path(log_dir_override).resolve()
        else:
            raw_dir = Path(log_cfg.get("dir", "logs"))
            self.log_dir = raw_dir if raw_dir.is_absolute() else self.project_root / raw_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.file_enabled = bool(log_cfg.get("file_enabled", True))
        self.console_enabled = bool(log_cfg.get("console_enabled", True))
        self.jsonl_enabled = bool(log_cfg.get("jsonl_enabled", True))

        self.log_path = self.log_dir / str(api_cfg.get("log_filename", "api_service.log"))
        self.jsonl_path = self.log_dir / str(api_cfg.get("jsonl_filename", "api_requests.jsonl"))

        # Include id(self) or isolate handlers cleanly per ServiceLogger instance
        unique_name = f"{logger_name}.{id(self)}"
        self.logger = logging.getLogger(unique_name)
        self.logger.setLevel(getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO))
        self.logger.propagate = False
        self.logger.handlers.clear()

        fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", "%Y-%m-%d %H:%M:%S")
        if self.file_enabled:
            fh = logging.FileHandler(self.log_path, encoding="utf-8")
            fh.setFormatter(fmt)
            self.logger.addHandler(fh)
        if self.console_enabled:
            ch = logging.StreamHandler()
            ch.setFormatter(fmt)
            self.logger.addHandler(ch)

    def _write_jsonl(self, event: str, payload: Mapping[str, Any]) -> None:
        if not self.jsonl_enabled:
            return
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **_sanitize_details(payload),
        }
        with self.jsonl_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, default=str, sort_keys=True) + "\n")

    def log_event(self, event: str, message: str, level: str = "INFO", **details: Any) -> None:
        """Log a lifecycle, artifact-load, or operational message."""
        clean = _sanitize_details(details)
        log_fn = getattr(self.logger, level.lower(), self.logger.info)
        suffix = " | ".join(f"{k}={v}" for k, v in clean.items())
        log_fn("%s%s", message, f" | {suffix}" if suffix else "")
        self._write_jsonl(event, {"message": message, **clean})

    def log_request(
        self,
        *,
        request_id: str,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float,
        details: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Log a completed HTTP request with non-sensitive metadata."""
        clean = _sanitize_details(details)
        level = "warning" if status_code >= 400 else "info"
        getattr(self.logger, level)(
            "HTTP %s %s | status=%d | duration_ms=%.2f | request_id=%s",
            method,
            path,
            status_code,
            duration_ms,
            request_id,
        )
        self._write_jsonl(
            "http_request",
            {
                "request_id": request_id,
                "method": method,
                "path": path,
                "status_code": int(status_code),
                "duration_ms": round(float(duration_ms), 3),
                **clean,
            },
        )

    def log_failure(
        self,
        *,
        request_id: str,
        method: str,
        path: str,
        status_code: int,
        error_code: str,
        error_type: str,
        message: str,
    ) -> None:
        """Log a handled or unhandled request failure safely."""
        self.logger.warning(
            "FAIL %s %s | status=%d | code=%s | type=%s | msg=%s | request_id=%s",
            method,
            path,
            status_code,
            error_code,
            error_type,
            message,
            request_id,
        )
        self._write_jsonl(
            "http_failure",
            {
                "request_id": request_id,
                "method": method,
                "path": path,
                "status_code": int(status_code),
                "error_code": error_code,
                "error_type": error_type,
                "message": message,
            },
        )

    def close(self) -> None:
        """Flush and detach logging handlers (helpful in tests and clean shutdown)."""
        for handler in list(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)
