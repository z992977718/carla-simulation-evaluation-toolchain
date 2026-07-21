"""从真实 Worker 状态计算批次统计与阶段瓶颈。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .worker_state import TaskRecord, TaskStatus, WorkerStateError


STAGE_METRICS = (
    ("connection", "connection_duration_ms", 1.0),
    ("map_load", "map_load_duration_ms", 1.0),
    ("spawn", "spawn_duration_ms", 1.0),
    ("simulation", "simulation_wall_time_s", 1000.0),
    ("result_write", "result_write_duration_ms", 1.0),
)


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def calculate_batch_statistics(tasks: list[TaskRecord]) -> dict[str, Any]:
    total = len(tasks)
    succeeded = sum(task.status is TaskStatus.SUCCEEDED for task in tasks)
    failed = sum(task.status is TaskStatus.FAILED for task in tasks)
    pending = total - succeeded - failed
    wall_times = [
        value
        for task in tasks
        if (value := _finite_number(task.metrics.get("wall_time_s"))) is not None
    ]
    stage_averages: dict[str, float | None] = {}
    for label, field, multiplier in STAGE_METRICS:
        values = [
            value * multiplier
            for task in tasks
            if (value := _finite_number(task.metrics.get(field))) is not None
        ]
        stage_averages[f"{label}_average_ms"] = (
            sum(values) / len(values) if values else None
        )
    available_stages = {
        key.removesuffix("_average_ms"): value
        for key, value in stage_averages.items()
        if value is not None
    }
    bottleneck = (
        max(available_stages, key=available_stages.get)
        if available_stages
        else None
    )
    total_wall = sum(wall_times)
    failure_reasons: dict[str, int] = {}
    for task in tasks:
        if task.status is TaskStatus.FAILED:
            reason = task.failure_reason or "未记录原因"
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
    return {
        "total_tasks": total,
        "succeeded_tasks": succeeded,
        "failed_tasks": failed,
        "unfinished_tasks": pending,
        "success_rate": succeeded / total if total else 0.0,
        "failure_rate": failed / total if total else 0.0,
        "average_wall_time_s": sum(wall_times) / len(wall_times) if wall_times else None,
        "measured_total_wall_time_s": total_wall if wall_times else None,
        "throughput_tasks_per_minute": (
            len(wall_times) * 60.0 / total_wall if total_wall > 0 else None
        ),
        "stage_averages": stage_averages,
        "largest_average_stage": bottleneck,
        "failure_reasons": failure_reasons,
    }


def write_batch_statistics(tasks: list[TaskRecord], path: Path) -> dict[str, Any]:
    statistics = calculate_batch_statistics(tasks)
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(statistics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise WorkerStateError(f"写入批次性能统计失败: {path}: {exc}") from exc
    return statistics
