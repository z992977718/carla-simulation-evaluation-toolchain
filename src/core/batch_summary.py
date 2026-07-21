"""将 Worker 任务状态导出为稳定、可审阅的 UTF-8 CSV。"""

from __future__ import annotations

import csv
from pathlib import Path

from .worker_state import TaskRecord, WorkerStateError


SUMMARY_FIELDS = (
    "task_id",
    "status",
    "attempts",
    "run_id",
    "failure_stage",
    "failure_reason",
)


def write_batch_summary(tasks: list[TaskRecord], path: Path) -> None:
    """原子写入最小任务摘要；失败时不留下半份正式文件。"""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            for task in tasks:
                writer.writerow(
                    {
                        "task_id": task.task_id,
                        "status": task.status.value,
                        "attempts": task.attempts,
                        "run_id": task.run_id or "",
                        "failure_stage": task.failure_stage or "",
                        "failure_reason": task.failure_reason or "",
                    }
                )
        temporary.replace(path)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise WorkerStateError(f"写入批量任务摘要失败: {path}: {exc}") from exc
