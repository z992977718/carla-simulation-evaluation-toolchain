"""服务任务创建、非法配置和协作式取消测试。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import threading
import time
import unittest

from core.run_service import RunService, ServiceRequestError


VALID_CONFIG = {
    "scenario_type": "straight", "map_name": "Town01",
    "fixed_delta_seconds": 0.05, "duration_seconds": 1.0,
    "random_seed": 42, "traffic_manager_port": 8000,
    "ego_blueprint_id": "vehicle.tesla.model3", "lead_blueprint_id": None,
    "ego_spawn_point_index": 0, "ego_target_speed_kmh": 30.0,
    "lead_gap_m": None, "lead_target_speed_kmh": None,
    "brake_trigger_time_s": None, "brake_intensity": None,
    "minimum_safe_distance_m": 2.0,
    "ego_collision_avoidance_enabled": True,
}


class FakeProcess:
    pid = 123

    def __init__(self, return_code: int, gate: threading.Event | None = None) -> None:
        self.return_code = return_code
        self.gate = gate

    def wait(self) -> int:
        if self.gate is not None:
            self.gate.wait(2.0)
        return self.return_code


class RunServiceTest(unittest.TestCase):
    def _root(self, directory: str) -> Path:
        root = Path(directory)
        (root / "src").mkdir()
        (root / "configs").mkdir()
        (root / "configs" / "valid.json").write_text(json.dumps(VALID_CONFIG), encoding="utf-8")
        return root

    def test_rejects_invalid_config_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self._root(directory)
            service = RunService(root, logging.getLogger("service-invalid"))
            with self.assertRaisesRegex(ServiceRequestError, "场景配置无效"):
                service.submit({"config_path": "configs/missing.json"})

    def test_submit_creates_real_traceable_job(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self._root(directory)
            service = RunService(
                root, logging.getLogger("service-submit"),
                launcher=lambda command, cwd, stream: FakeProcess(0),
            )
            job = service.submit({"config_path": "configs/valid.json"})
            for _ in range(50):
                current = service.get_job(job["run_id"])
                if current["status"] == "succeeded":
                    break
                time.sleep(0.01)
            self.assertEqual(current["status"], "succeeded")
            self.assertEqual(current["run_id"], job["run_id"])
            self.assertTrue((root / "results" / "service" / "jobs.json").is_file())

    def test_cancel_writes_marker_and_waits_for_cooperative_exit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self._root(directory)
            gate = threading.Event()
            service = RunService(
                root, logging.getLogger("service-cancel"),
                launcher=lambda command, cwd, stream: FakeProcess(130, gate),
            )
            job = service.submit({"config_path": "configs/valid.json"})
            cancelling = service.cancel(job["run_id"])
            marker = root / "results" / "service" / "cancel" / f"{job['run_id']}.cancel"
            self.assertEqual(cancelling["status"], "cancelling")
            self.assertTrue(marker.exists())
            gate.set()
            for _ in range(50):
                current = service.get_job(job["run_id"])
                if current["status"] == "cancelled":
                    break
                time.sleep(0.01)
            self.assertEqual(current["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
