"""Markdown 报告使用真实文件且无需 CARLA 的测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.reporting import generate_evaluation_report
from core.worker_state import TaskRecord, WorkerStateStore


class ReportingTest(unittest.TestCase):
    def test_generates_report_and_valid_svg_links(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            run = runs / "run-1"
            run.mkdir(parents=True)
            (run / "metadata.json").write_text(json.dumps({
                "run_id": "run-1", "scenario_type": "following", "target_map": "Town01",
                "random_seed": 7, "status": "succeeded"
            }), encoding="utf-8")
            (run / "metrics.json").write_text(json.dumps({
                "passed": True, "collision_count": 0, "minimum_distance_m": 4.0,
                "minimum_ttc_s": 2.0, "minimum_thw_s": 1.5
            }), encoding="utf-8")
            (run / "scenario_config.json").write_text(json.dumps({"random_seed": 7}), encoding="utf-8")
            (run / "trajectory.csv").write_text(
                "simulation_time_s,x_m,y_m,speed_kmh\n0,0,0,0\n1,2,1,7\n", encoding="utf-8"
            )
            (run / "relative_metrics.csv").write_text(
                "simulation_time_s,distance_m,ttc_s,thw_s\n0,5,3,2\n1,4,2,1.5\n", encoding="utf-8"
            )
            task = TaskRecord("task-1", "config.json", 10.0)
            task.start()
            task.succeed("run-1", {"wall_time_s": 2.0, "simulation_wall_time_s": 1.0})
            state = root / "state.json"
            WorkerStateStore(state).save([task])
            report = root / "reports" / "evaluation_report.md"
            result = generate_evaluation_report(state, runs, report)
            text = report.read_text(encoding="utf-8")
            self.assertEqual(result["run_count"], 1)
            self.assertIn("run-1", text)
            for name in ("run-1_trajectory.svg", "run-1_speed.svg", "run-1_relative.svg"):
                self.assertTrue((report.parent / "assets" / name).is_file())
                self.assertIn(f"assets/{name}", text)

    def test_no_run_data_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state.json"
            WorkerStateStore(state).save([TaskRecord("pending", "x.json", 1.0)])
            report = root / "report.md"
            generate_evaluation_report(state, root / "runs", report)
            self.assertIn("没有可追溯的真实 run 结果", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
