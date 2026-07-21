"""逐 tick 相对指标记录与汇总测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from core.relative_metrics import (
    RelativeMetricsError,
    RelativeMetricsRecorder,
    load_relative_metrics,
    summarize_relative_metrics,
)


class RelativeMetricsTest(unittest.TestCase):
    def test_record_load_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "relative.csv"
            recorder = RelativeMetricsRecorder(path)
            recorder.record(
                frame=1,
                simulation_time_s=0.05,
                distance_m=20.0,
                ego_speed_mps=10.0,
                lead_speed_mps=5.0,
            )
            recorder.record(
                frame=2,
                simulation_time_s=0.10,
                distance_m=19.0,
                ego_speed_mps=10.0,
                lead_speed_mps=10.0,
            )
            recorder.close()
            rows = load_relative_metrics(path)
            summary = summarize_relative_metrics(rows)
            self.assertEqual(recorder.row_count, 2)
            self.assertEqual(summary["minimum_distance_m"], 19.0)
            self.assertEqual(summary["minimum_ttc_s"], 4.0)
            self.assertEqual(summary["minimum_thw_s"], 1.9)

    def test_infinite_ttc_and_thw_become_none(self) -> None:
        summary = summarize_relative_metrics(
            [
                {
                    "distance_m": 10.0,
                    "ttc_s": float("inf"),
                    "thw_s": float("inf"),
                }
            ]
        )
        self.assertIsNone(summary["minimum_ttc_s"])
        self.assertIsNone(summary["minimum_thw_s"])

    def test_invalid_write_and_empty_summary_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = RelativeMetricsRecorder(Path(directory) / "relative.csv")
            with self.assertRaises(RelativeMetricsError):
                recorder.record(
                    frame=1,
                    simulation_time_s=0.1,
                    distance_m=-1.0,
                    ego_speed_mps=0.0,
                    lead_speed_mps=0.0,
                )
            recorder.close()
            with self.assertRaises(RelativeMetricsError):
                recorder.record(
                    frame=2,
                    simulation_time_s=0.2,
                    distance_m=1.0,
                    ego_speed_mps=0.0,
                    lead_speed_mps=0.0,
                )
        with self.assertRaises(RelativeMetricsError):
            summarize_relative_metrics([])


if __name__ == "__main__":
    unittest.main()
