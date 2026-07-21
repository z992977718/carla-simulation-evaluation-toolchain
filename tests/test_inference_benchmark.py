"""推理基准数据加载和字段校验测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from inference.benchmark import load_benchmark_features


HEADER = (
    "ego_target_speed_kmh,lead_gap_m,lead_target_speed_kmh,"
    "brake_trigger_time_s,brake_intensity,ego_collision_avoidance_enabled\n"
)


class InferenceBenchmarkTest(unittest.TestCase):
    def test_loads_numeric_and_boolean_features_without_torch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            path.write_text(HEADER + "30,20,15,3,1,false\n", encoding="utf-8")
            features = load_benchmark_features(path)
        self.assertEqual(features.shape, (1, 6))
        self.assertEqual(features[0, -1], 0.0)

    def test_rejects_invalid_boolean_feature(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            path.write_text(HEADER + "30,20,15,3,1,unknown\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "布尔特征"):
                load_benchmark_features(path)


if __name__ == "__main__":
    unittest.main()
