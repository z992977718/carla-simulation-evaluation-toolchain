"""D13 风险标签与数据集行测试。"""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from data_generation.dataset_builder import (
    DATASET_FIELDS,
    build_dataset_row,
    calculate_risk_label,
    write_dataset,
)
from test_driving_scenario import emergency_brake_mapping


class DatasetBuilderTest(unittest.TestCase):
    def test_risk_rule_orders_safe_and_collision(self) -> None:
        safe = {"passed": True, "collision_count": 0, "minimum_ttc_s": 8.0, "minimum_distance_m": 20.0, "maximum_deceleration_mps2": 1.0, "maximum_longitudinal_jerk_mps3": 5.0}
        danger = {"passed": False, "collision_count": 1, "minimum_ttc_s": 0.2, "minimum_distance_m": 0.1, "maximum_deceleration_mps2": 10.0, "maximum_longitudinal_jerk_mps3": 100.0}
        safe_score, safe_level = calculate_risk_label(safe)
        danger_score, danger_level = calculate_risk_label(danger)
        self.assertLess(safe_score, danger_score)
        self.assertEqual(safe_level, "low")
        self.assertEqual(danger_level, "high")

    def test_build_and_write_traceable_row(self) -> None:
        metrics = {"passed": True, "collision_count": 0, "minimum_ttc_s": 2.0, "minimum_distance_m": 5.0, "minimum_thw_s": 1.5, "maximum_deceleration_mps2": 3.0, "maximum_longitudinal_jerk_mps3": 20.0}
        row = build_dataset_row("dataset-1", "sample-001", "run-1", emergency_brake_mapping(), {"status": "succeeded"}, metrics, "default", 1.0)
        self.assertEqual(tuple(row), DATASET_FIELDS)
        self.assertEqual(row["run_id"], "run-1")
        self.assertEqual(row["dataset_id"], "dataset-1")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            write_dataset([row], path)
            with path.open(encoding="utf-8", newline="") as stream:
                loaded = list(csv.DictReader(stream))
            self.assertEqual(loaded[0]["sample_id"], "sample-001")


if __name__ == "__main__":
    unittest.main()
