"""Worker 任务状态机测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from core.worker_state import (
    TaskRecord,
    TaskStatus,
    WorkerStateError,
    WorkerStateStore,
)


def task(max_retries: int = 1) -> TaskRecord:
    return TaskRecord("task-1", "config.json", 30.0, max_retries)


class WorkerStateTest(unittest.TestCase):
    def test_success_transition(self) -> None:
        record = task()
        record.start()
        record.succeed("run-1", {"wall_time_s": 1.0})
        self.assertEqual(record.status, TaskStatus.SUCCEEDED)
        self.assertEqual(record.attempts, 1)

    def test_failure_retry_then_success(self) -> None:
        record = task(max_retries=1)
        record.start()
        record.fail("execution", "failed", {})
        self.assertTrue(record.can_retry)
        record.schedule_retry()
        record.start()
        record.succeed("run-2", {})
        self.assertEqual(record.attempts, 2)

    def test_retry_limit_and_invalid_transition(self) -> None:
        record = task(max_retries=0)
        with self.assertRaises(WorkerStateError):
            record.succeed(None, {})
        record.start()
        record.fail("timeout", "late", {})
        self.assertFalse(record.can_retry)
        with self.assertRaises(WorkerStateError):
            record.schedule_retry()

    def test_store_recovers_interrupted_task(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = WorkerStateStore(Path(directory) / "state.json")
            record = task(max_retries=1)
            record.start()
            store.save([record])
            loaded = store.load()[0]
            self.assertEqual(loaded.status, TaskStatus.RETRY)
            self.assertEqual(loaded.failure_stage, "interrupted")

    def test_succeeded_task_survives_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = WorkerStateStore(Path(directory) / "state.json")
            record = task()
            record.start()
            record.succeed("run-1", {})
            store.save([record])
            self.assertEqual(store.load()[0].status, TaskStatus.SUCCEEDED)


if __name__ == "__main__":
    unittest.main()
