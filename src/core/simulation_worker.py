"""顺序执行 CARLA 场景任务的单 Worker。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Callable

from .worker_state import TaskRecord, TaskStatus, WorkerStateStore


@dataclass
class ExecutionResult:
    return_code: int
    run_id: str | None
    metrics: dict[str, object]
    failure_reason: str | None = None


HealthCheck = Callable[[], tuple[bool, str | None]]
TaskRunner = Callable[[TaskRecord], ExecutionResult]


class SimulationWorker:
    """单线程顺序 Worker，保证一个任务失败不影响后续任务。"""

    def __init__(
        self,
        tasks: list[TaskRecord],
        state_store: WorkerStateStore,
        health_check: HealthCheck,
        task_runner: TaskRunner,
        logger: logging.Logger,
    ) -> None:
        self.tasks = tasks
        self.state_store = state_store
        self.health_check = health_check
        self.task_runner = task_runner
        self.logger = logger

    def run(self) -> None:
        self.state_store.save(self.tasks)
        for task in self.tasks:
            if task.status is TaskStatus.SUCCEEDED:
                self.logger.info("跳过已成功任务: %s", task.task_id)
                continue
            if task.status is TaskStatus.FAILED and task.can_retry:
                task.schedule_retry()
            if task.status is TaskStatus.FAILED:
                self.logger.warning("跳过已耗尽重试任务: %s", task.task_id)
                continue

            while task.status in {TaskStatus.PENDING, TaskStatus.RETRY}:
                task.start()
                self.state_store.save(self.tasks)
                self.logger.info(
                    "开始任务: task_id=%s, attempt=%d",
                    task.task_id,
                    task.attempts,
                )
                health_started = time.perf_counter()
                healthy, reason = self.health_check()
                health_duration_ms = (
                    time.perf_counter() - health_started
                ) * 1000.0
                if not healthy:
                    task.fail(
                        "health_check",
                        reason or "Server 不可用",
                        {"connection_duration_ms": health_duration_ms},
                    )
                else:
                    try:
                        result = self.task_runner(task)
                    except subprocess.TimeoutExpired:
                        task.fail(
                            "timeout",
                            f"任务超过 {task.timeout_seconds:.1f} 秒。",
                            {},
                        )
                    except Exception as exc:
                        task.fail("worker", str(exc), {})
                    else:
                        result.metrics.setdefault(
                            "connection_duration_ms",
                            health_duration_ms,
                        )
                        if result.return_code == 0:
                            task.succeed(result.run_id, result.metrics)
                        else:
                            task.fail(
                                "execution",
                                result.failure_reason
                                or f"子进程退出码 {result.return_code}",
                                result.metrics,
                            )
                self.state_store.save(self.tasks)

                if task.status is TaskStatus.SUCCEEDED:
                    self.logger.info(
                        "任务成功: task_id=%s, run_id=%s",
                        task.task_id,
                        task.run_id,
                    )
                    break
                self.logger.error(
                    "任务失败: task_id=%s, stage=%s, reason=%s",
                    task.task_id,
                    task.failure_stage,
                    task.failure_reason,
                )
                if task.can_retry:
                    task.schedule_retry()
                    self.state_store.save(self.tasks)
                    continue
                break


def create_port_health_check(
    host: str,
    port: int,
    timeout_seconds: float,
) -> HealthCheck:
    def check() -> tuple[bool, str | None]:
        try:
            with socket.create_connection(
                (host, port),
                timeout=timeout_seconds,
            ):
                return True, None
        except OSError as exc:
            return False, str(exc)

    return check


def create_subprocess_runner(
    project_root: Path,
    runs_root: Path,
    logger: logging.Logger,
    scenario_script: str = "run_basic_scenario.py",
) -> TaskRunner:
    project_root = Path(project_root)
    runs_root = Path(runs_root)

    def run_task(task: TaskRecord) -> ExecutionResult:
        before = (
            {path.name for path in runs_root.iterdir() if path.is_dir()}
            if runs_root.exists()
            else set()
        )
        command = [
            sys.executable,
            str(project_root / "src" / scenario_script),
            "--config",
            str(project_root / task.config_path),
        ]
        started_wall = time.perf_counter()
        started_cpu = time.process_time()
        memory_before = _current_process_memory_mb()
        gpu_before = _gpu_memory_mb()
        completed = subprocess.run(
            command,
            cwd=project_root,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=task.timeout_seconds,
            check=False,
        )
        wall_time = time.perf_counter() - started_wall
        cpu_time = time.process_time() - started_cpu
        memory_after = _current_process_memory_mb()
        gpu_after = _gpu_memory_mb()
        if completed.stdout:
            logger.info("任务 %s stdout:\n%s", task.task_id, completed.stdout)
        if completed.stderr:
            logger.info("任务 %s stderr:\n%s", task.task_id, completed.stderr)

        after_paths = (
            [path for path in runs_root.iterdir() if path.is_dir()]
            if runs_root.exists()
            else []
        )
        new_paths = [path for path in after_paths if path.name not in before]
        newest = max(new_paths, key=lambda path: path.stat().st_mtime, default=None)
        run_id = newest.name if newest else None
        simulation_time = None
        metadata: dict[str, object] = {}
        metadata_path: Path | None = None
        if newest is not None:
            metadata_path = newest / "metadata.json"
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                simulation_time = metadata.get("simulation_duration_seconds")

        metrics: dict[str, object] = {
            "wall_time_s": wall_time,
            "simulation_wall_time_s": wall_time,
            "worker_cpu_time_s": cpu_time,
            "simulation_time_s": simulation_time,
            "simulation_to_wall_ratio": (
                simulation_time / wall_time
                if isinstance(simulation_time, (int, float)) and wall_time > 0
                else None
            ),
            "peak_memory_mb": max(memory_before, memory_after),
            "gpu_memory_mb": max(
                value
                for value in (gpu_before, gpu_after)
                if value is not None
            )
            if gpu_before is not None or gpu_after is not None
            else None,
            "map_load_duration_ms": None,
            "spawn_duration_ms": None,
            "result_write_duration_ms": None,
        }
        for field in (
            "connection_duration_ms",
            "map_load_duration_ms",
            "spawn_duration_ms",
            "simulation_wall_time_s",
            "result_write_duration_ms",
        ):
            if metadata.get(field) is not None:
                metrics[field] = metadata[field]
        reason = None
        if completed.returncode != 0:
            reason = (
                completed.stderr.strip()
                or completed.stdout.strip()
                or f"退出码 {completed.returncode}"
            )[-2000:]
        return ExecutionResult(completed.returncode, run_id, metrics, reason)

    return run_task


def _current_process_memory_mb() -> float:
    """读取当前 Worker 进程工作集，失败时返回0。"""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            get_process = ctypes.windll.kernel32.GetCurrentProcess
            get_process.restype = wintypes.HANDLE
            get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
            get_memory.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(Counters),
                wintypes.DWORD,
            ]
            get_memory.restype = wintypes.BOOL
            succeeded = get_memory(
                get_process(),
                ctypes.byref(counters),
                counters.cb,
            )
            if not succeeded:
                raise ctypes.WinError()
            return counters.WorkingSetSize / (1024 * 1024)
        except Exception:
            return 0.0
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return 0.0


def _gpu_memory_mb() -> float | None:
    """通过 nvidia-smi 读取当前 GPU 总显存占用。"""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode != 0:
            return None
        values = [
            float(line.strip())
            for line in completed.stdout.splitlines()
            if line.strip()
        ]
        return max(values) if values else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
