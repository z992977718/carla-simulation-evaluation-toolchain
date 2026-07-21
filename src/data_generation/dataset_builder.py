"""从真实CARLA run参数和指标生成风险数据集行。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any


DATASET_FIELDS = (
    "dataset_id", "sample_id", "run_id", "scenario_status", "failure_reason",
    "ego_target_speed_kmh", "lead_gap_m", "lead_target_speed_kmh",
    "brake_trigger_time_s", "brake_intensity", "random_seed",
    "ego_collision_avoidance_enabled",
    "weather_preset", "road_friction", "collision_count",
    "minimum_distance_m", "minimum_ttc_s", "minimum_thw_s",
    "maximum_deceleration_mps2", "maximum_longitudinal_jerk_mps3",
    "passed", "risk_score", "risk_level",
)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _inverse_risk(value: object, safe_value: float) -> float:
    numeric = _finite(value)
    if numeric is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - numeric / safe_value))


def calculate_risk_label(metrics: dict[str, Any]) -> tuple[float, str]:
    """用公开、确定的规则产生训练标签，不人工润色单个样本。"""
    collision = 1.0 if int(metrics.get("collision_count") or 0) > 0 else 0.0
    failed = 0.0 if metrics.get("passed") is True else 1.0
    ttc_risk = _inverse_risk(metrics.get("minimum_ttc_s"), 5.0)
    distance_risk = _inverse_risk(metrics.get("minimum_distance_m"), 15.0)
    deceleration = min(1.0, max(0.0, (_finite(metrics.get("maximum_deceleration_mps2")) or 0.0) / 10.0))
    jerk = min(1.0, max(0.0, (_finite(metrics.get("maximum_longitudinal_jerk_mps3")) or 0.0) / 100.0))
    score = round(
        0.35 * collision + 0.20 * failed + 0.25 * ttc_risk
        + 0.15 * distance_risk + 0.03 * deceleration + 0.02 * jerk,
        6,
    )
    level = "low" if score < 0.30 else "medium" if score < 0.65 else "high"
    return score, level


def build_dataset_row(
    dataset_id: str,
    sample_id: str,
    run_id: str,
    config: dict[str, Any],
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    weather_preset: str,
    road_friction: float,
) -> dict[str, Any]:
    score, level = calculate_risk_label(metrics)
    row = {
        "dataset_id": dataset_id,
        "sample_id": sample_id,
        "run_id": run_id,
        "scenario_status": metadata.get("status", "unknown"),
        "failure_reason": metrics.get("failure_reason") or metadata.get("error_message") or "",
        "ego_target_speed_kmh": config["ego_target_speed_kmh"],
        "lead_gap_m": config["lead_gap_m"],
        "lead_target_speed_kmh": config["lead_target_speed_kmh"],
        "brake_trigger_time_s": config["brake_trigger_time_s"],
        "brake_intensity": config["brake_intensity"],
        "random_seed": config["random_seed"],
        "ego_collision_avoidance_enabled": config.get("ego_collision_avoidance_enabled", True),
        "weather_preset": weather_preset,
        "road_friction": road_friction,
        "collision_count": metrics.get("collision_count"),
        "minimum_distance_m": metrics.get("minimum_distance_m"),
        "minimum_ttc_s": metrics.get("minimum_ttc_s"),
        "minimum_thw_s": metrics.get("minimum_thw_s"),
        "maximum_deceleration_mps2": metrics.get("maximum_deceleration_mps2"),
        "maximum_longitudinal_jerk_mps3": metrics.get("maximum_longitudinal_jerk_mps3"),
        "passed": metrics.get("passed"),
        "risk_score": score,
        "risk_level": level,
    }
    return {field: row[field] for field in DATASET_FIELDS}


def write_dataset(rows: list[dict[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=DATASET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
