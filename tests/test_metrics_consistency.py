"""Python/C++ 指标一致性工具测试。"""

from __future__ import annotations

import unittest

from compare_python_cpp_metrics import compare_metrics, parse_cpp_output


class MetricsConsistencyTest(unittest.TestCase):
    def test_parse_and_compare_equal_metrics(self) -> None:
        cpp_metrics = parse_cpp_output("row_count=2\nduration_s=1.0\n")
        result = compare_metrics(
            {"row_count": 2, "duration_s": 1.0},
            cpp_metrics,
            relative_tolerance=1e-12,
            absolute_tolerance=1e-12,
        )
        self.assertTrue(result["passed"])

    def test_compare_detects_difference(self) -> None:
        result = compare_metrics(
            {"row_count": 2, "duration_s": 1.0},
            {"row_count": 2, "duration_s": 1.1},
            relative_tolerance=1e-12,
            absolute_tolerance=1e-12,
        )
        self.assertFalse(result["passed"])

    def test_compare_rejects_different_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "字段不一致"):
            compare_metrics(
                {"row_count": 2},
                {"duration_s": 1.0},
                relative_tolerance=1e-12,
                absolute_tolerance=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
