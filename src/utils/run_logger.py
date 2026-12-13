"""Configurable logging and provenance records for reproducible project runs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import shutil
from typing import Any, Mapping
import uuid

import yaml


class RunLogger:
    """Record console/file logs, structured events, metrics, artifacts, and config."""

    def __init__(
        self,
        config: Mapping[str, Any],
        config_path: Path,
        project_root: Path,
        run_prefix: str = "run",
        run_id: str | None = None,
        run_output_dir: Path | None = None,
    ) -> None:
        self.config = dict(config)
        self.config_path = Path(config_path).resolve()
        self.project_root = Path(project_root).resolve()
        now = datetime.now().astimezone()
        self.run_id = run_id or f"{run_prefix}_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        log_cfg = self.config.get("logging", {})
        log_dir = Path(log_cfg.get("dir", "logs"))
        self.log_dir = log_dir if log_dir.is_absolute() else self.project_root / log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        results_cfg = self.config.get("results", {})
        default_run_root = Path(results_cfg.get("runs_dir", "results/runs"))
        if not default_run_root.is_absolute():
            default_run_root = self.project_root / default_run_root
        self.run_output_dir = Path(run_output_dir).resolve() if run_output_dir else default_run_root / self.run_id
        self.run_output_dir.mkdir(parents=True, exist_ok=False)
        self.run_logs_dir = self.run_output_dir / "logs"
        self.run_logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{self.run_id}.log"
        self.events_path = self.run_logs_dir / f"{self.run_id}_events.jsonl"

        self.summary: dict[str, Any] = {
            "run_id": self.run_id,
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "started_at_local": now.isoformat(),
            "config_path": self._path_record(self.config_path),
            "project_root": str(self.project_root),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "data_paths": {},
            "split_info": {},
            "metrics_logged": [],
            "artifacts": {},
            "errors": [],
            "num_errors": 0,
        }

        self.logger = logging.getLogger(f"traffic_flow.{self.run_id}")
        self.logger.setLevel(getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO))
        self.logger.propagate = False
        self.logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", "%Y-%m-%d %H:%M:%S")
        if log_cfg.get("file_enabled", True):
            handler = logging.FileHandler(self.log_path, encoding="utf-8")
            handler.setFormatter(fmt)
            self.logger.addHandler(handler)
        if log_cfg.get("console_enabled", True):
            handler = logging.StreamHandler()
            handler.setFormatter(fmt)
            self.logger.addHandler(handler)

        config_copy = self.run_output_dir / "run_config.yaml"
        config_copy.write_text(yaml.safe_dump(self.config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        self._event("run_started", {"run_dir": str(self.run_output_dir), "config_path": str(self.config_path)})
        self.log_info("run", f"Run started | run_id={self.run_id} | config={self.config_path} | run_dir={self.run_output_dir}")

    def _path_record(self, path: Path) -> str:
        try:
            return path.relative_to(self.project_root).as_posix()
        except ValueError:
            return str(path)

    def _event(self, event: str, details: Mapping[str, Any]) -> None:
        if not self.config.get("logging", {}).get("jsonl_enabled", True):
            return
        row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id, "event": event, **dict(details)}
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, default=str, sort_keys=True) + "\n")

    def log_info(self, stage: str, message: str) -> None:
        self.logger.info("[%s] %s", stage, message)
        self._event("info", {"stage": stage, "message": message})

    def log_data_and_split(self, data_paths: Mapping[str, Any], split_info: Mapping[str, Any]) -> None:
        paths = {name: self._path_record(Path(path).resolve()) for name, path in data_paths.items()}
        self.summary["data_paths"].update(paths)
        self.summary["split_info"] = dict(split_info)
        self.log_info("data", f"Paths={json.dumps(paths, sort_keys=True)}")
        self.log_info("split", f"Evaluation split={json.dumps(dict(split_info), default=str, sort_keys=True)}")

    def log_model_metrics(
        self,
        model: str,
        subset: str,
        horizon: str,
        metrics: Mapping[str, Any],
        n_seeds: int | None = None,
    ) -> None:
        row = {"model": model, "subset": subset, "horizon": horizon, **dict(metrics)}
        if n_seeds is not None:
            row["n_seeds"] = int(n_seeds)
        self.summary["metrics_logged"].append(row)
        formatted = " | ".join(f"{key.upper()}={float(val):.4f}" for key, val in metrics.items())
        self.log_info("metric", f"model={model} | subset={subset} | horizon={horizon} | {formatted}")
        self._event("metric", row)

    def register_artifact(self, name: str, path: Path) -> None:
        artifact = Path(path).resolve()
        self.summary["artifacts"][name] = self._path_record(artifact)
        self._event("artifact_registered", {"name": name, "path": str(artifact)})

    def log_error(self, stage: str, error: BaseException, **context: Any) -> None:
        row = {"stage": stage, "error_type": type(error).__name__, "message": str(error), **context}
        self.summary["errors"].append(row)
        self.summary["num_errors"] = len(self.summary["errors"])
        self.logger.exception("[%s] %s: %s", stage, type(error).__name__, error)
        self._event("error", row)

    def finalize(self, status: str = "completed") -> Path:
        self.summary.update({
            "status": status,
            "ended_at_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round((datetime.now(timezone.utc) - datetime.fromisoformat(self.summary["started_at_utc"])).total_seconds(), 3),
            "num_errors": len(self.summary["errors"]),
        })
        self._event("run_finished", {"status": status, "duration_seconds": self.summary["duration_seconds"], "num_errors": self.summary["num_errors"]})
        self.log_info("run", f"Run finished | run_id={self.run_id} | status={status} | duration={self.summary['duration_seconds']}s | errors={self.summary['num_errors']}")
        summary_path = self.run_output_dir / "run_summary.json"
        summary_path.write_text(json.dumps(self.summary, indent=2, default=str), encoding="utf-8")
        main_log = self.log_dir / self.config.get("logging", {}).get("main_log_filename", "pipeline.log")
        if self.log_path.exists():
            with self.log_path.open("r", encoding="utf-8") as src, main_log.open("a", encoding="utf-8") as dst:
                dst.write(src.read())
            if self.config.get("logging", {}).get("save_copy_in_run_dir", True):
                shutil.copy2(self.log_path, self.run_logs_dir / self.log_path.name)
        for handler in list(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)
        return summary_path
