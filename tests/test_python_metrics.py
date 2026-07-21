"""Python 指标手算测试。"""

from __future__ import annotations

import math
import unittest

from metrics.python_metrics import (
    calculate_metrics,
    time_headway,
    time_to_collision,
    trajectory_length,
)


class PythonMetricsTest(unittest.TestCase):
    def test_distance_ttc_and_thw(self) -> None:
        self.assertAlmostEqual(
            trajectory_length([(0, 0, 0), (3, 4, 0)]),
            5.0,
        )
        self.assertAlmostEqual(time_to_collision(20, 10, 5), 4.0)
        self.assertTrue(math.isinf(time_to_collision(20, 5, 10)))
        self.assertAlmostEqual(time_headway(20, 10), 2.0)

    def test_calculate_metrics_manual_sample(self) -> None:
        rows = [
            {
                "simulation_time_s": 0.0, "x_m": 0.0, "y_m": 0.0,
                "z_m": 0.0, "yaw_deg": 0.0, "speed_kmh": 0.0,
                "acceleration_x_mps2": 0.0, "acceleration_y_mps2": 0.0,
            },
            {
                "simulation_time_s": 1.0, "x_m": 3.0, "y_m": 4.0,
                "z_m": 0.0, "yaw_deg": 0.0, "speed_kmh": 18.0,
                "acceleration_x_mps2": -2.0, "acceleration_y_mps2": 1.0,
            },
        ]
        metrics = calculate_metrics(rows)
        self.assertAlmostEqual(metrics["trajectory_length_m"], 5.0)
        self.assertAlmostEqual(metrics["maximum_deceleration_mps2"], 2.0)
        self.assertAlmostEqual(
            metrics["maximum_longitudinal_jerk_mps3"], 2.0
        )
        self.assertAlmostEqual(metrics["maximum_lateral_jerk_mps3"], 1.0)


if __name__ == "__main__":
    unittest.main()
