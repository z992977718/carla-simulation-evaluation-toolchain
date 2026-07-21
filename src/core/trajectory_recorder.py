"""以固定字段写入单次仿真的轨迹 CSV。"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Mapping, TextIO


TRAJECTORY_FIELDS = (
    "frame",
    "simulation_time_s",
    "x_m",
    "y_m",
    "z_m",
    "yaw_deg",
    "velocity_x_mps",
    "velocity_y_mps",
    "velocity_z_mps",
    "speed_kmh",
    "acceleration_x_mps2",
    "acceleration_y_mps2",
    "acceleration_z_mps2",
)


class TrajectoryRecorderError(RuntimeError):
    """表示轨迹文件创建、校验或写入失败。"""


class TrajectoryRecorder:
    """创建 trajectory.csv，并按固定字段逐行写入样本。"""

    def __init__(
        self,
        output_path: Path,
        logger: logging.Logger | None = None,
    ) -> None:
        self._output_path = Path(output_path)
        self._logger = logger or logging.getLogger(__name__)
        self._file: TextIO | None = None
        self._writer: csv.DictWriter[str] | None = None
        self._row_count = 0
        self._open()

    @property
    def output_path(self) -> Path:
        """返回轨迹 CSV 路径。"""
        return self._output_path

    @property
    def row_count(self) -> int:
        """返回已经成功写入的数据行数。"""
        return self._row_count

    @property
    def closed(self) -> bool:
        """返回轨迹文件是否已经关闭。"""
        return self._file is None or self._file.closed

    def record(self, sample: Mapping[str, Any]) -> None:
        """校验并写入一条完整轨迹样本。"""
        if self.closed or self._writer is None or self._file is None:
            raise TrajectoryRecorderError("轨迹文件已经关闭。")

        sample_fields = set(sample)
        required_fields = set(TRAJECTORY_FIELDS)
        missing_fields = sorted(required_fields - sample_fields)
        extra_fields = sorted(sample_fields - required_fields)
        if missing_fields or extra_fields:
            raise TrajectoryRecorderError(
                "轨迹样本字段不匹配，"
                f"missing={missing_fields}, extra={extra_fields}。"
            )

        ordered_sample = {
            field_name: sample[field_name]
            for field_name in TRAJECTORY_FIELDS
        }
        try:
            self._writer.writerow(ordered_sample)
            self._file.flush()
        except (OSError, ValueError, csv.Error) as exc:
            raise TrajectoryRecorderError(
                f"写入轨迹失败，path={self._output_path}，原因: {exc}"
            ) from exc

        self._row_count += 1

    def close(self) -> None:
        """刷新并关闭轨迹文件；重复调用不会报错。"""
        if self._file is None or self._file.closed:
            return

        try:
            self._file.flush()
            self._file.close()
        except OSError as exc:
            raise TrajectoryRecorderError(
                f"关闭轨迹文件失败，path={self._output_path}，原因: {exc}"
            ) from exc

        self._logger.info(
            "轨迹文件已关闭: path=%s, rows=%d。",
            self._output_path,
            self._row_count,
        )

    def __enter__(self) -> TrajectoryRecorder:
        """返回当前 Recorder。"""
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: Any,
    ) -> bool:
        """退出上下文时关闭文件，并保留业务代码原始异常。"""
        try:
            self.close()
        except TrajectoryRecorderError:
            if exception_type is None:
                raise
            self._logger.exception(
                "业务异常退出时，轨迹文件关闭也发生失败。"
            )
        return False

    def _open(self) -> None:
        """以独占模式创建文件并写入表头。"""
        if not self._output_path.parent.is_dir():
            raise TrajectoryRecorderError(
                f"轨迹输出目录不存在: {self._output_path.parent}"
            )

        try:
            self._file = self._output_path.open(
                mode="x",
                encoding="utf-8",
                newline="",
            )
            self._writer = csv.DictWriter(
                self._file,
                fieldnames=list(TRAJECTORY_FIELDS),
                extrasaction="raise",
            )
            self._writer.writeheader()
            self._file.flush()
        except FileExistsError as exc:
            raise TrajectoryRecorderError(
                f"轨迹文件已经存在，拒绝覆盖: {self._output_path}"
            ) from exc
        except (OSError, ValueError, csv.Error) as exc:
            if self._file is not None and not self._file.closed:
                self._file.close()
            raise TrajectoryRecorderError(
                f"创建轨迹文件失败，path={self._output_path}，原因: {exc}"
            ) from exc

        self._logger.info("轨迹文件已创建: %s", self._output_path)
