"""记录并汇总自车与前车的逐 tick 相对指标。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping

from metrics.python_metrics import time_headway, time_to_collision


RELATIVE_METRIC_FIELDS = (
    "frame",
    "simulation_time_s",
    "distance_m",
    "ego_speed_mps",
    "lead_speed_mps",
    "ttc_s",
    "thw_s",
)


class RelativeMetricsError(RuntimeError):
    """表示相对指标记录或计算错误。"""


class RelativeMetricsRecorder:
    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        if self.output_path.exists():
            raise RelativeMetricsError(
                f"相对指标文件已存在，拒绝覆盖：{self.output_path}"
            )
        try:
            self._file = self.output_path.open("x", encoding="utf-8", newline="")
            self._writer = csv.DictWriter(
                self._file,
                fieldnames=RELATIVE_METRIC_FIELDS,
                extrasaction="raise",
            )
            self._writer.writeheader()
        except OSError as exc:
            raise RelativeMetricsError(f"创建相对指标文件失败：{exc}") from exc
        self._closed = False
        self._row_count = 0

    @property
    def row_count(self) -> int:
        return self._row_count

    def record(
        self,
        *,
        frame: int,
        simulation_time_s: float,
        distance_m: float,
        ego_speed_mps: float,
        lead_speed_mps: float,
    ) -> None:
        if self._closed:
            raise RelativeMetricsError("相对指标文件已关闭，不能继续写入。")
        values = (
            simulation_time_s,
            distance_m,
            ego_speed_mps,
            lead_speed_mps,
        )
        if (
            isinstance(frame, bool)
            or not isinstance(frame, int)
            or frame < 0
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in values
            )
            or simulation_time_s < 0
            or distance_m < 0
            or ego_speed_mps < 0
            or lead_speed_mps < 0
        ):
            raise RelativeMetricsError(
                "相对指标要求非负 frame 和有限非负时间、距离、速度。"
            )
        row = {
            "frame": frame,
            "simulation_time_s": simulation_time_s,
            "distance_m": distance_m,
            "ego_speed_mps": ego_speed_mps,
            "lead_speed_mps": lead_speed_mps,
            "ttc_s": time_to_collision(
                distance_m,
                ego_speed_mps,
                lead_speed_mps,
            ),
            "thw_s": time_headway(distance_m, ego_speed_mps),
        }
        try:
            self._writer.writerow(row)
        except (OSError, ValueError) as exc:
            raise RelativeMetricsError(f"写入相对指标失败：{exc}") from exc
        self._row_count += 1

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._file.flush()
            self._file.close()
        except OSError as exc:
            raise RelativeMetricsError(f"关闭相对指标文件失败：{exc}") from exc
        self._closed = True

    def __enter__(self) -> RelativeMetricsRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def load_relative_metrics(path: Path) -> list[dict[str, float]]:
    try:
        with Path(path).open(encoding="utf-8", newline="") as csv_file:
            rows = [
                {key: float(value) for key, value in row.items()}
                for row in csv.DictReader(csv_file)
            ]
    except (OSError, TypeError, ValueError) as exc:
        raise RelativeMetricsError(f"读取相对指标失败：{exc}") from exc
    return rows


def summarize_relative_metrics(
    rows: list[Mapping[str, float]],
) -> dict[str, float | int | None]:
    if not rows:
        raise RelativeMetricsError("相对指标不能为空。")
    minimum_ttc = min(
        (row["ttc_s"] for row in rows if math.isfinite(row["ttc_s"])),
        default=None,
    )
    minimum_thw = min(
        (row["thw_s"] for row in rows if math.isfinite(row["thw_s"])),
        default=None,
    )
    return {
        "relative_row_count": len(rows),
        "minimum_distance_m": min(row["distance_m"] for row in rows),
        "minimum_ttc_s": minimum_ttc,
        "minimum_thw_s": minimum_thw,
    }
