"""风险数据集执行器恢复、产物校验和失败隔离测试。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import unittest

from data_generation.risk_dataset_runner import (
    SampleJob,
    collect_rows,
    merge_jobs,
    run_jobs,
    validate_run_artifacts,
)
from test_driving_scenario import emergency_brake_mapping


class RiskDatasetRunnerTest(unittest.TestCase):
    def _write_run(self, root: Path, run_id: str, cleanup: bool = True) -> None:
        run = root / run_id
        run.mkdir(parents=True)
        (run / "metadata.json").write_text(json.dumps({
            "status": "succeeded", "actor_cleanup_verified": cleanup,
            "simulation_settings_restored": True,
        }), encoding="utf-8")
        (run / "metrics.json").write_text(json.dumps({
            "passed": True, "collision_count": 0, "minimum_distance_m": 5.0,
            "minimum_ttc_s": 2.0, "minimum_thw_s": 1.5,
            "maximum_deceleration_mps2": 3.0,
            "maximum_longitudinal_jerk_mps3": 20.0,
        }), encoding="utf-8")

    def test_scenario_failure_is_data_but_bad_cleanup_is_infrastructure_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            config = root / "configs" / "sample.json"
            config.write_text(json.dumps(emergency_brake_mapping()), encoding="utf-8")
            runs = root / "runs"
            jobs = [
                SampleJob("sample-001", "configs/sample.json", "default", 1.0),
                SampleJob("sample-002", "configs/sample.json", "default", 1.0),
            ]
            def execute(job: SampleJob, run_id: str) -> int:
                self._write_run(runs, run_id, cleanup=job.sample_id == "sample-001")
                return 1
            logger = logging.getLogger("risk-runner-test")
            logger.handlers = [logging.NullHandler()]
            logger.propagate = False
            state, dataset = root / "state.json", root / "dataset.csv"
            run_jobs(jobs, "test", root, runs, state, dataset, execute, logger)
            self.assertEqual(jobs[0].status, "completed")
            self.assertEqual(jobs[1].status, "infrastructure_failed")
            self.assertEqual(len(collect_rows(jobs, "test", root, runs)), 1)

    def test_merge_preserves_completed_job(self) -> None:
        previous = SampleJob("sample-001", "old.json", "old", 1.0, status="completed", run_id="run-1")
        configured = SampleJob("sample-001", "new.json", "default", 1.0)
        merged = merge_jobs([configured], [previous])
        self.assertEqual(merged[0].status, "completed")
        self.assertEqual(merged[0].config_path, "new.json")

    def test_validate_requires_cleanup_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_run(root, "ok")
            self.assertEqual(validate_run_artifacts(root / "ok"), (True, None))
            self.assertFalse(validate_run_artifacts(root / "missing")[0])

    def test_existing_orphan_run_directory_is_never_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            config = root / "configs" / "sample.json"
            config.write_text(json.dumps(emergency_brake_mapping()), encoding="utf-8")
            runs = root / "runs"
            self._write_run(runs, "risk_test_sample_001_a1")
            jobs = [SampleJob("sample-001", "configs/sample.json", "default", 1.0)]
            executed: list[str] = []

            def execute(job: SampleJob, run_id: str) -> int:
                executed.append(run_id)
                self._write_run(runs, run_id)
                return 0

            logger = logging.getLogger("risk-runner-orphan-test")
            logger.handlers = [logging.NullHandler()]
            logger.propagate = False
            run_jobs(
                jobs, "test", root, runs, root / "state.json",
                root / "dataset.csv", execute, logger,
            )
            self.assertEqual(executed, ["risk_test_sample_001_a2"])
            self.assertEqual(jobs[0].run_id, "risk_test_sample_001_a2")
            self.assertEqual(jobs[0].attempts, 2)


if __name__ == "__main__":
    unittest.main()
