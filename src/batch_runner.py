"""扫描配置并通过单 CARLA Worker 顺序运行一个可恢复批次。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from core.batch_config import BatchManifest, build_batch_tasks
from core.batch_analysis import write_batch_statistics
from core.batch_summary import write_batch_summary
from core.simulation_worker import (
    SimulationWorker,
    create_port_health_check,
    create_subprocess_runner,
)
from core.worker_state import TaskRecord, TaskStatus, WorkerStateError, WorkerStateStore


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "configs" / "d12_batch.json"


def configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("batch_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def merge_previous_tasks(
    configured: list[TaskRecord], existing: list[TaskRecord]
) -> list[TaskRecord]:
    previous_by_id = {task.task_id: task for task in existing}
    merged: list[TaskRecord] = []
    for spec in configured:
        previous = previous_by_id.get(spec.task_id)
        if previous is None:
            merged.append(spec)
            continue
        previous.config_path = spec.config_path
        previous.timeout_seconds = spec.timeout_seconds
        previous.max_retries = spec.max_retries
        merged.append(previous)
    return merged


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行可恢复的 D12 CARLA 场景批次。")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        manifest = BatchManifest.from_json(args.manifest.resolve())
        batch_directory = PROJECT_ROOT / "results" / "batches" / manifest.batch_id
        logger = configure_logging(batch_directory / "batch.log")
        configured = build_batch_tasks(manifest, PROJECT_ROOT, batch_directory)
        store = WorkerStateStore(batch_directory / "worker_state.json")
        tasks = merge_previous_tasks(configured, store.load())
        write_batch_summary(tasks, batch_directory / "summary.csv")
        logger.info(
            "批次已加载: batch_id=%s, task_count=%d, seeds=%s",
            manifest.batch_id,
            len(tasks),
            list(manifest.random_seeds),
        )
        worker = SimulationWorker(
            tasks=tasks,
            state_store=store,
            health_check=create_port_health_check("127.0.0.1", 2000, 3.0),
            task_runner=create_subprocess_runner(
                PROJECT_ROOT,
                PROJECT_ROOT / "results" / "runs",
                logger,
                scenario_script="run_scenario.py",
            ),
            logger=logger,
        )
        worker.run()
        write_batch_summary(tasks, batch_directory / "summary.csv")
        statistics = write_batch_statistics(tasks, batch_directory / "statistics.json")
    except WorkerStateError as exc:
        logging.getLogger("batch_runner").error("批量运行准备或写入失败: %s", exc)
        return 2

    succeeded = sum(task.status is TaskStatus.SUCCEEDED for task in tasks)
    failed = sum(task.status is TaskStatus.FAILED for task in tasks)
    logger.info(
        "批次结束: total=%d, succeeded=%d, failed=%d",
        len(tasks),
        succeeded,
        failed,
    )
    logger.info(
        "批次性能: success_rate=%.2f%%, failure_rate=%.2f%%, average_wall_time_s=%s, largest_average_stage=%s",
        statistics["success_rate"] * 100.0,
        statistics["failure_rate"] * 100.0,
        statistics["average_wall_time_s"],
        statistics["largest_average_stage"],
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
