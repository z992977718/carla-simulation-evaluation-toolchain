"""TrajectoryRecorder 单元测试。"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import tempfile
import unittest

from core.trajectory_recorder import (
    TRAJECTORY_FIELDS,
    TrajectoryRecorder,
    TrajectoryRecorderError,
)


def create_sample(frame: int) -> dict[str, float | int]:
    """创建一条字段完整的测试轨迹。"""
    return {
        "frame": frame,
        "simulation_time_s": frame * 0.05,
        "x_m": 1.0 + frame,
        "y_m": 2.0,
        "z_m": 0.3,
        "yaw_deg": 90.0,
        "velocity_x_mps": 0.0,
        "velocity_y_mps": 5.0,
        "velocity_z_mps": 0.0,
        "speed_kmh": 18.0,
        "acceleration_x_mps2": 0.0,
        "acceleration_y_mps2": 0.5,
        "acceleration_z_mps2": 0.0,
    }


class TrajectoryRecorderTest(unittest.TestCase):
    """验证轨迹字段、写入、关闭和错误保护。"""

    def setUp(self) -> None:
        test_logger = logging.getLogger(
            f"test_trajectory_recorder.{self._testMethodName}"
        )
        test_logger.handlers = [logging.NullHandler()]
        test_logger.propagate = False
        self.logger = test_logger

    def test_context_writes_header_and_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "trajectory.csv"

            with TrajectoryRecorder(
                output_path,
                logger=self.logger,
            ) as recorder:
                recorder.record(create_sample(1))
                recorder.record(create_sample(2))
                self.assertEqual(recorder.row_count, 2)

            with output_path.open(
                encoding="utf-8",
                newline="",
            ) as csv_file:
                reader = csv.DictReader(csv_file)
                rows = list(reader)

            self.assertEqual(
                reader.fieldnames,
                list(TRAJECTORY_FIELDS),
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["frame"], "1")
            self.assertEqual(rows[1]["simulation_time_s"], "0.1")

    def test_missing_and_extra_fields_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "trajectory.csv"
            recorder = TrajectoryRecorder(
                output_path,
                logger=self.logger,
            )
            missing_sample = create_sample(1)
            del missing_sample["speed_kmh"]

            with self.assertRaisesRegex(
                TrajectoryRecorderError,
                "missing=.*speed_kmh",
            ):
                recorder.record(missing_sample)

            extra_sample = create_sample(1)
            extra_sample["unexpected"] = 1.0
            with self.assertRaisesRegex(
                TrajectoryRecorderError,
                "extra=.*unexpected",
            ):
                recorder.record(extra_sample)
            recorder.close()

    def test_existing_file_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "trajectory.csv"
            output_path.write_text("existing\n", encoding="utf-8")

            with self.assertRaisesRegex(
                TrajectoryRecorderError,
                "拒绝覆盖",
            ):
                TrajectoryRecorder(
                    output_path,
                    logger=self.logger,
                )

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "existing\n",
            )

    def test_missing_parent_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory)
                / "missing"
                / "trajectory.csv"
            )

            with self.assertRaisesRegex(
                TrajectoryRecorderError,
                "输出目录不存在",
            ):
                TrajectoryRecorder(
                    output_path,
                    logger=self.logger,
                )

    def test_record_after_close_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "trajectory.csv"
            recorder = TrajectoryRecorder(
                output_path,
                logger=self.logger,
            )
            recorder.close()

            with self.assertRaisesRegex(
                TrajectoryRecorderError,
                "已经关闭",
            ):
                recorder.record(create_sample(1))


if __name__ == "__main__":
    unittest.main()
