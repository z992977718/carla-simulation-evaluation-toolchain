"""运行单 CARLA Worker 任务清单。"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from core.simulation_worker import (
    SimulationWorker,
    create_port_health_check,
    create_subprocess_runner,
)
from core.batch_summary import write_batch_summary
from core.worker_state import TaskRecord, WorkerStateStore


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASKS = PROJECT_ROOT / "configs" / "worker_tasks.json"
DEFAULT_STATE = PROJECT_ROOT / "results" / "worker" / "worker_state.json"
DEFAULT_LOG = PROJECT_ROOT / "results" / "worker" / "worker.log"
DEFAULT_SUMMARY = PROJECT_ROOT / "results" / "worker" / "summary.csv"


def load_tasks(path: Path) -> list[TaskRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        TaskRecord(
            task_id=item["task_id"],
            config_path=item["config_path"],
            timeout_seconds=float(item["timeout_seconds"]),
            max_retries=int(item.get("max_retries", 0)),
        )
        for item in data["tasks"]
    ]


def configure_logging() -> logging.Logger:
    DEFAULT_LOG.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(DEFAULT_LOG, encoding="utf-8"),
        ],
    )
    return logging.getLogger("simulation_worker")


def main() -> int:
    parser = argparse.ArgumentParser(description="运行单 CARLA Worker。")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()
    logger = configure_logging()

    configured = load_tasks(args.tasks.resolve())
    store = WorkerStateStore(args.state.resolve())
    existing = {task.task_id: task for task in store.load()}
    tasks: list[TaskRecord] = []
    for spec in configured:
        previous = existing.get(spec.task_id)
        if previous is not None:
            previous.config_path = spec.config_path
            previous.timeout_seconds = spec.timeout_seconds
            previous.max_retries = spec.max_retries
            tasks.append(previous)
        else:
            tasks.append(spec)

    worker = SimulationWorker(
        tasks=tasks,
        state_store=store,
        health_check=create_port_health_check("127.0.0.1", 2000, 3.0),
        task_runner=create_subprocess_runner(
            PROJECT_ROOT,
            PROJECT_ROOT / "results" / "runs",
            logger,
        ),
        logger=logger,
    )
    worker.run()
    write_batch_summary(tasks, args.summary.resolve())
    logger.info("批量任务摘要已写入: %s", args.summary.resolve())
    return 0 if all(task.status.value == "succeeded" for task in tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
