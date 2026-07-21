"""基于 JSON 文件和真实子进程的最小仿真任务服务。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from typing import Any, BinaryIO, Callable
import uuid

from .driving_scenario import DrivingScenarioConfig, DrivingScenarioError


TERMINAL_STATUSES = {"succeeded", "failed", "cancelled"}


class ServiceRequestError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


ProcessLauncher = Callable[[list[str], Path, BinaryIO], Any]


def _default_launcher(command: list[str], cwd: Path, stream: BinaryIO) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        command,
        cwd=cwd,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        stdout=stream,
        stderr=subprocess.STDOUT,
    )


class RunService:
    """创建、查询和协作式取消真实 run_scenario 子进程。"""

    def __init__(
        self,
        project_root: Path,
        logger: logging.Logger,
        launcher: ProcessLauncher = _default_launcher,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.service_root = self.project_root / "results" / "service"
        self.runs_root = self.project_root / "results" / "runs"
        self.state_path = self.service_root / "jobs.json"
        self.cancel_root = self.service_root / "cancel"
        self.log_root = self.service_root / "logs"
        self.logger = logger
        self.launcher = launcher
        self._lock = threading.RLock()
        self._processes: dict[str, Any] = {}
        self._jobs = self._load_jobs()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def _load_jobs(self) -> dict[str, dict[str, Any]]:
        if not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            jobs = data["jobs"]
            if not isinstance(jobs, dict):
                raise TypeError("jobs 不是对象")
            return jobs
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ServiceRequestError(500, f"读取服务任务状态失败: {exc}") from exc

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".json.tmp")
        try:
            temporary.write_text(
                json.dumps({"jobs": self._jobs}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.state_path)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise ServiceRequestError(500, f"保存服务任务状态失败: {exc}") from exc

    def _resolve_config(self, value: object) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ServiceRequestError(400, "config_path 必须是非空字符串。")
        path = (self.project_root / value).resolve()
        if not path.is_relative_to(self.project_root):
            raise ServiceRequestError(400, "config_path 不允许指向项目目录之外。")
        try:
            DrivingScenarioConfig.from_json(path)
        except DrivingScenarioError as exc:
            raise ServiceRequestError(400, f"场景配置无效: {exc}") from exc
        return path

    def submit(self, payload: object) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ServiceRequestError(400, "请求体必须是 JSON 对象。")
        unknown = sorted(set(payload) - {"config_path"})
        if unknown:
            raise ServiceRequestError(400, f"请求包含未知字段: {', '.join(unknown)}。")
        config_path = self._resolve_config(payload.get("config_path"))
        run_id = f"api_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_{uuid.uuid4().hex[:8]}"
        cancel_file = self.cancel_root / f"{run_id}.cancel"
        log_path = self.log_root / f"{run_id}.log"
        command = [
            sys.executable,
            str(self.project_root / "src" / "run_scenario.py"),
            "--config", str(config_path),
            "--run-id", run_id,
            "--cancel-file", str(cancel_file),
        ]
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.cancel_root.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("wb")
        try:
            process = self.launcher(command, self.project_root, stream)
        except Exception as exc:
            stream.close()
            raise ServiceRequestError(500, f"启动仿真子进程失败: {exc}") from exc
        with self._lock:
            job = {
                "run_id": run_id,
                "status": "running",
                "config_path": str(config_path.relative_to(self.project_root)),
                "created_at_utc": self._now(),
                "updated_at_utc": self._now(),
                "cancel_requested": False,
                "process_id": getattr(process, "pid", None),
                "return_code": None,
                "failure_reason": None,
                "run_directory": str(self.runs_root / run_id),
                "log_path": str(log_path),
            }
            self._jobs[run_id] = job
            self._processes[run_id] = process
            self._save()
        self.logger.info("服务任务已提交: run_id=%s, config=%s", run_id, config_path)
        threading.Thread(
            target=self._monitor,
            args=(run_id, process, stream, cancel_file),
            daemon=True,
            name=f"monitor-{run_id}",
        ).start()
        return dict(job)

    def _monitor(self, run_id: str, process: Any, stream: BinaryIO, cancel_file: Path) -> None:
        try:
            return_code = int(process.wait())
        except Exception as exc:
            return_code = -1
            monitor_error = str(exc)
        else:
            monitor_error = None
        finally:
            stream.close()
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return
            metadata_path = self.runs_root / run_id / "metadata.json"
            metadata: dict[str, Any] = {}
            if metadata_path.exists():
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    metadata = {}
            if return_code == 0:
                status = "succeeded"
            elif job["cancel_requested"] and return_code == 130:
                status = "cancelled"
            else:
                status = "failed"
            job.update({
                "status": status,
                "updated_at_utc": self._now(),
                "return_code": return_code,
                "failure_reason": monitor_error or metadata.get("error_message"),
                "actor_cleanup_verified": metadata.get("actor_cleanup_verified"),
                "simulation_settings_restored": metadata.get("simulation_settings_restored"),
            })
            self._processes.pop(run_id, None)
            self._save()
        try:
            cancel_file.unlink(missing_ok=True)
        except OSError:
            self.logger.warning("取消标记清理失败: %s", cancel_file)
        self.logger.info(
            "服务任务结束: run_id=%s, status=%s, return_code=%d, actor_cleanup=%s, settings_restored=%s",
            run_id, status, return_code,
            job.get("actor_cleanup_verified"), job.get("simulation_settings_restored"),
        )

    def get_job(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                raise ServiceRequestError(404, f"run_id 不存在: {run_id}")
            return dict(job)

    def cancel(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                raise ServiceRequestError(404, f"run_id 不存在: {run_id}")
            if job["status"] in TERMINAL_STATUSES:
                raise ServiceRequestError(409, f"任务已经结束，不能取消: {job['status']}")
            cancel_file = self.cancel_root / f"{run_id}.cancel"
            try:
                cancel_file.parent.mkdir(parents=True, exist_ok=True)
                cancel_file.write_text(self._now() + "\n", encoding="utf-8")
            except OSError as exc:
                raise ServiceRequestError(500, f"写入取消标记失败: {exc}") from exc
            job["cancel_requested"] = True
            job["status"] = "cancelling"
            job["updated_at_utc"] = self._now()
            self._save()
            result = dict(job)
        self.logger.warning("已请求协作式取消: run_id=%s", run_id)
        return result

    def metrics(self, run_id: str) -> dict[str, Any]:
        self.get_job(run_id)
        path = self.runs_root / run_id / "metrics.json"
        if not path.exists():
            raise ServiceRequestError(404, f"任务尚无 metrics.json: {run_id}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ServiceRequestError(500, f"读取 metrics.json 失败: {exc}") from exc
        if not isinstance(data, dict):
            raise ServiceRequestError(500, "metrics.json 根节点不是对象。")
        return data

    def health(self, host: str = "127.0.0.1", port: int = 2000) -> dict[str, Any]:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                server_available = True
                server_error = None
        except OSError as exc:
            server_available = False
            server_error = str(exc)
        with self._lock:
            running = sum(job["status"] in {"running", "cancelling"} for job in self._jobs.values())
            return {
                "service": "ok",
                "carla_server_available": server_available,
                "carla_server_error": server_error,
                "worker_running_tasks": running,
                "known_tasks": len(self._jobs),
            }
