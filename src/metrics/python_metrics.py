"""从 trajectory.csv 计算确定性基础指标。"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable


def time_to_collision(
    distance_m: float,
    ego_speed_mps: float,
    lead_speed_mps: float,
) -> float:
    closing_speed = ego_speed_mps - lead_speed_mps
    return distance_m / closing_speed if distance_m >= 0 and closing_speed > 0 else math.inf


def time_headway(distance_m: float, ego_speed_mps: float) -> float:
    return distance_m / ego_speed_mps if distance_m >= 0 and ego_speed_mps > 0 else math.inf


def trajectory_length(points: Iterable[tuple[float, float, float]]) -> float:
    points = list(points)
    return sum(
        math.dist(points[index - 1], points[index])
        for index in range(1, len(points))
    )


def calculate_metrics(rows: list[dict[str, float]]) -> dict[str, float | int]:
    if not rows:
        raise ValueError("轨迹不能为空。")
    points = [(row["x_m"], row["y_m"], row["z_m"]) for row in rows]
    longitudinal_accel: list[float] = []
    lateral_accel: list[float] = []
    for row in rows:
        yaw = math.radians(row["yaw_deg"])
        ax, ay = row["acceleration_x_mps2"], row["acceleration_y_mps2"]
        longitudinal_accel.append(ax * math.cos(yaw) + ay * math.sin(yaw))
        lateral_accel.append(-ax * math.sin(yaw) + ay * math.cos(yaw))

    longitudinal_jerk: list[float] = []
    lateral_jerk: list[float] = []
    for index in range(1, len(rows)):
        dt = rows[index]["simulation_time_s"] - rows[index - 1]["simulation_time_s"]
        if dt <= 0:
            raise ValueError("simulation_time_s 必须严格递增。")
        longitudinal_jerk.append(
            (longitudinal_accel[index] - longitudinal_accel[index - 1]) / dt
        )
        lateral_jerk.append(
            (lateral_accel[index] - lateral_accel[index - 1]) / dt
        )

    return {
        "row_count": len(rows),
        "duration_s": rows[-1]["simulation_time_s"] - rows[0]["simulation_time_s"],
        "trajectory_length_m": trajectory_length(points),
        "maximum_speed_kmh": max(row["speed_kmh"] for row in rows),
        "minimum_speed_kmh": min(row["speed_kmh"] for row in rows),
        "maximum_deceleration_mps2": max(0.0, -min(longitudinal_accel)),
        "maximum_longitudinal_jerk_mps3": max(
            (abs(value) for value in longitudinal_jerk), default=0.0
        ),
        "maximum_lateral_jerk_mps3": max(
            (abs(value) for value in lateral_jerk), default=0.0
        ),
    }


def load_trajectory(path: Path) -> list[dict[str, float]]:
    with Path(path).open(encoding="utf-8", newline="") as csv_file:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(csv_file)
        ]


def calculate_run_metrics(run_directory: Path) -> dict[str, float | int]:
    run_directory = Path(run_directory)
    metrics = calculate_metrics(load_trajectory(run_directory / "trajectory.csv"))
    events_path = run_directory / "events.json"
    if events_path.exists():
        events = json.loads(events_path.read_text(encoding="utf-8"))
        metrics["collision_count"] = events["counts"]["collision"]
        metrics["lane_invasion_count"] = events["counts"]["lane_invasion"]
    return metrics
