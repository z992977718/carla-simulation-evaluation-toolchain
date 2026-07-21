"""真实 Worker 指标的批次统计测试。"""

from __future__ import annotations

import unittest

from core.batch_analysis import calculate_batch_statistics
from core.worker_state import TaskRecord


class BatchAnalysisTest(unittest.TestCase):
    def test_statistics_and_bottleneck(self) -> None:
        good = TaskRecord("good", "a.json", 10.0)
        good.start()
        good.succeed("run-1", {"wall_time_s": 4.0, "connection_duration_ms": 20.0, "simulation_wall_time_s": 3.0})
        bad = TaskRecord("bad", "b.json", 10.0)
        bad.start()
        bad.fail("execution", "invalid", {"wall_time_s": 1.0, "connection_duration_ms": 10.0})
        result = calculate_batch_statistics([good, bad])
        self.assertEqual(result["succeeded_tasks"], 1)
        self.assertEqual(result["failed_tasks"], 1)
        self.assertEqual(result["average_wall_time_s"], 2.5)
        self.assertEqual(result["largest_average_stage"], "simulation")
        self.assertEqual(result["failure_reasons"], {"invalid": 1})

    def test_empty_statistics_do_not_invent_measurements(self) -> None:
        result = calculate_batch_statistics([])
        self.assertIsNone(result["average_wall_time_s"])
        self.assertIsNone(result["largest_average_stage"])


if __name__ == "__main__":
    unittest.main()
