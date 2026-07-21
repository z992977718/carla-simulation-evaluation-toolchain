"""SimulationWorker 失败隔离、重试和跳过测试。"""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import tempfile
import unittest

from core.simulation_worker import ExecutionResult, SimulationWorker
from core.worker_state import TaskRecord, TaskStatus, WorkerStateStore


class SimulationWorkerTest(unittest.TestCase):
    def test_failure_isolated_retry_and_success_skip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tasks = [
                TaskRecord("bad", "bad.json", 1.0, max_retries=1),
                TaskRecord("good", "good.json", 1.0),
            ]
            calls: dict[str, int] = {}

            def runner(task: TaskRecord) -> ExecutionResult:
                calls[task.task_id] = calls.get(task.task_id, 0) + 1
                if task.task_id == "bad":
                    return ExecutionResult(1, None, {}, "invalid")
                return ExecutionResult(0, "run-good", {"wall_time_s": 1.0})

            logger = logging.getLogger("test_worker")
            logger.handlers = [logging.NullHandler()]
            logger.propagate = False
            store = WorkerStateStore(Path(directory) / "state.json")
            worker = SimulationWorker(
                tasks,
                store,
                lambda: (True, None),
                runner,
                logger,
            )
            worker.run()

            self.assertEqual(tasks[0].status, TaskStatus.FAILED)
            self.assertEqual(tasks[0].attempts, 2)
            self.assertEqual(tasks[1].status, TaskStatus.SUCCEEDED)
            self.assertEqual(calls["good"], 1)

            worker.run()
            self.assertEqual(calls["good"], 1)

    def test_health_failure_does_not_call_runner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            record = TaskRecord("task", "config.json", 1.0)
            called = False

            def runner(task: TaskRecord) -> ExecutionResult:
                nonlocal called
                called = True
                return ExecutionResult(0, None, {})

            logger = logging.getLogger("test_worker_health")
            logger.handlers = [logging.NullHandler()]
            logger.propagate = False
            SimulationWorker(
                [record],
                WorkerStateStore(Path(directory) / "state.json"),
                lambda: (False, "offline"),
                runner,
                logger,
            ).run()
            self.assertFalse(called)
            self.assertEqual(record.failure_stage, "health_check")

    def test_timeout_is_recorded_and_next_task_continues(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tasks = [
                TaskRecord("slow", "slow.json", 0.1),
                TaskRecord("next", "next.json", 1.0),
            ]

            def runner(task: TaskRecord) -> ExecutionResult:
                if task.task_id == "slow":
                    raise subprocess.TimeoutExpired(["test"], 0.1)
                return ExecutionResult(0, "run-next", {})

            logger = logging.getLogger("test_worker_timeout")
            logger.handlers = [logging.NullHandler()]
            logger.propagate = False
            SimulationWorker(
                tasks,
                WorkerStateStore(Path(directory) / "state.json"),
                lambda: (True, None),
                runner,
                logger,
            ).run()
            self.assertEqual(tasks[0].failure_stage, "timeout")
            self.assertEqual(tasks[1].status, TaskStatus.SUCCEEDED)


if __name__ == "__main__":
    unittest.main()
