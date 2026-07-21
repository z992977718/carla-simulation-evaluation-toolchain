"""单 CARLA Worker 的任务状态与原子持久化。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    RETRY = "retry"


class WorkerStateError(RuntimeError):
    """表示非法状态转换或状态文件错误。"""


@dataclass
class TaskRecord:
    task_id: str
    config_path: str
    timeout_seconds: float
    max_retries: int = 0
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0
    run_id: str | None = None
    failure_stage: str | None = None
    failure_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def start(self) -> None:
        if self.status not in {TaskStatus.PENDING, TaskStatus.RETRY}:
            raise WorkerStateError(
                f"任务 {self.task_id} 不能从 {self.status.value} 转为 running。"
            )
        self.status = TaskStatus.RUNNING
        self.attempts += 1
        self.failure_stage = None
        self.failure_reason = None

    def succeed(self, run_id: str | None, metrics: dict[str, Any]) -> None:
        if self.status is not TaskStatus.RUNNING:
            raise WorkerStateError("只有 running 任务可以成功。")
        self.status = TaskStatus.SUCCEEDED
        self.run_id = run_id
        self.metrics = metrics

    def fail(
        self,
        stage: str,
        reason: str,
        metrics: dict[str, Any],
    ) -> None:
        if self.status is not TaskStatus.RUNNING:
            raise WorkerStateError("只有 running 任务可以失败。")
        self.status = TaskStatus.FAILED
        self.failure_stage = stage
        self.failure_reason = reason
        self.metrics = metrics

    @property
    def can_retry(self) -> bool:
        return (
            self.status is TaskStatus.FAILED
            and self.attempts <= self.max_retries
        )

    def schedule_retry(self) -> None:
        if not self.can_retry:
            raise WorkerStateError(f"任务 {self.task_id} 不允许继续重试。")
        self.status = TaskStatus.RETRY

    def recover_interrupted(self) -> None:
        if self.status is not TaskStatus.RUNNING:
            return
        self.status = (
            TaskStatus.RETRY
            if self.attempts <= self.max_retries
            else TaskStatus.FAILED
        )
        self.failure_stage = "interrupted"
        self.failure_reason = "Worker 上次运行中断。"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskRecord:
        copied = dict(data)
        copied["status"] = TaskStatus(copied["status"])
        return cls(**copied)


class WorkerStateStore:
    """以 JSON 原子保存任务状态。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def save(self, tasks: list[TaskRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        text = json.dumps(
            {"tasks": [task.to_dict() for task in tasks]},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n"
        try:
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(self.path)
        except OSError as exc:
            raise WorkerStateError(f"保存 Worker 状态失败: {exc}") from exc

    def load(self) -> list[TaskRecord]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            tasks = [TaskRecord.from_dict(item) for item in data["tasks"]]
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise WorkerStateError(f"读取 Worker 状态失败: {exc}") from exc
        for task in tasks:
            task.recover_interrupted()
        return tasks
