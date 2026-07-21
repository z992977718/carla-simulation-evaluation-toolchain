"""批量配置扫描、种子展开和恢复合并测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from batch_runner import merge_previous_tasks
from core.batch_config import BatchManifest, build_batch_tasks
from core.worker_state import TaskRecord, TaskStatus, WorkerStateError


class BatchConfigTest(unittest.TestCase):
    def test_scans_configs_and_expands_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configs = root / "configs"
            configs.mkdir()
            (configs / "scenario_a.json").write_text(
                json.dumps({"random_seed": 1, "name": "a"}), encoding="utf-8"
            )
            manifest = BatchManifest(
                "batch-1", "configs", "scenario_*.json", (7, 8), 10.0, 1,
                ({"task_id": "bad", "config_path": "missing.json"},),
            )
            tasks = build_batch_tasks(manifest, root, root / "results" / "batch")
            self.assertEqual([task.task_id for task in tasks], [
                "scenario_a-seed-7", "scenario_a-seed-8", "bad"
            ])
            generated = root / tasks[0].config_path
            self.assertEqual(json.loads(generated.read_text(encoding="utf-8"))["random_seed"], 7)

    def test_manifest_rejects_duplicate_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.json"
            path.write_text(json.dumps({
                "batch_id": "b", "config_directory": "configs",
                "config_pattern": "*.json", "random_seeds": [1, 1],
                "timeout_seconds": 10, "max_retries": 0
            }), encoding="utf-8")
            with self.assertRaisesRegex(WorkerStateError, "random_seeds"):
                BatchManifest.from_json(path)

    def test_merge_preserves_succeeded_task(self) -> None:
        configured = [TaskRecord("same", "new.json", 20.0)]
        previous = TaskRecord("same", "old.json", 10.0)
        previous.start()
        previous.succeed("run-1", {"wall_time_s": 1.0})
        merged = merge_previous_tasks(configured, [previous])
        self.assertEqual(merged[0].status, TaskStatus.SUCCEEDED)
        self.assertEqual(merged[0].run_id, "run-1")
        self.assertEqual(merged[0].config_path, "new.json")


if __name__ == "__main__":
    unittest.main()
