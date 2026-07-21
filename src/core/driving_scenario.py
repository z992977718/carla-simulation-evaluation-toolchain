"""D11 三个核心驾驶场景的严格配置与结果计算。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any


class DrivingScenarioError(ValueError):
    """表示核心驾驶场景配置或结果错误。"""


class DrivingScenarioType(str, Enum):
    STRAIGHT = "straight"
    FOLLOWING = "following"
    EMERGENCY_BRAKE = "emergency_brake"


@dataclass(frozen=True)
class DrivingScenarioConfig:
    scenario_type: DrivingScenarioType
    map_name: str
    fixed_delta_seconds: float
    duration_seconds: float
    random_seed: int
    traffic_manager_port: int
    ego_blueprint_id: str
    lead_blueprint_id: str | None
    ego_spawn_point_index: int
    ego_target_speed_kmh: float
    lead_gap_m: float | None
    lead_target_speed_kmh: float | None
    brake_trigger_time_s: float | None
    brake_intensity: float | None
    minimum_safe_distance_m: float
    ego_collision_avoidance_enabled: bool

    @property
    def tick_count(self) -> int:
        return int(round(self.duration_seconds / self.fixed_delta_seconds))

    @classmethod
    def from_json(cls, path: Path) -> DrivingScenarioConfig:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DrivingScenarioError(
                f"读取核心场景配置失败，path={path}，原因: {exc}"
            ) from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DrivingScenarioError(
                f"核心场景配置不是有效 JSON，path={path}，"
                f"line={exc.lineno}, column={exc.colno}。"
            ) from exc
        if not isinstance(data, dict):
            raise DrivingScenarioError("核心场景配置根节点必须是 JSON 对象。")
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> DrivingScenarioConfig:
        required = set(cls.__dataclass_fields__)
        actual = set(data)
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        if missing or extra:
            raise DrivingScenarioError(
                f"核心场景配置字段不匹配，missing={missing}, extra={extra}。"
            )
        try:
            scenario_type = DrivingScenarioType(data["scenario_type"])
        except (TypeError, ValueError) as exc:
            raise DrivingScenarioError(
                "scenario_type 必须是 straight、following 或 emergency_brake。"
            ) from exc

        cls._require_string(data, "map_name")
        cls._require_number(data, "fixed_delta_seconds")
        cls._require_number(data, "duration_seconds")
        cls._require_integer(data, "random_seed")
        cls._require_integer(data, "traffic_manager_port")
        cls._require_string(data, "ego_blueprint_id")
        cls._require_optional_string(data, "lead_blueprint_id")
        cls._require_integer(data, "ego_spawn_point_index")
        cls._require_number(data, "ego_target_speed_kmh")
        for field_name in (
            "lead_gap_m",
            "lead_target_speed_kmh",
            "brake_trigger_time_s",
            "brake_intensity",
        ):
            cls._require_optional_number(data, field_name)
        cls._require_number(data, "minimum_safe_distance_m")
        cls._require_boolean(data, "ego_collision_avoidance_enabled")

        copied = dict(data)
        copied["scenario_type"] = scenario_type
        config = cls(**copied)
        config._validate_ranges()
        config._validate_scenario_fields()
        return config

    def _validate_ranges(self) -> None:
        self._require_range(
            self.fixed_delta_seconds,
            "fixed_delta_seconds",
            0.001,
            0.2,
        )
        self._require_range(
            self.duration_seconds,
            "duration_seconds",
            0.1,
            3600.0,
        )
        self._require_range(
            self.ego_target_speed_kmh,
            "ego_target_speed_kmh",
            0.0,
            150.0,
        )
        self._require_range(
            self.minimum_safe_distance_m,
            "minimum_safe_distance_m",
            0.0,
            100.0,
        )
        if not 0 <= self.random_seed <= 2_147_483_647:
            raise DrivingScenarioError("random_seed 超出有效范围。")
        if not 1 <= self.traffic_manager_port <= 65535:
            raise DrivingScenarioError(
                "traffic_manager_port 必须在 [1, 65535] 范围内。"
            )
        if self.ego_spawn_point_index < 0:
            raise DrivingScenarioError("ego_spawn_point_index 不能小于0。")

    def _validate_scenario_fields(self) -> None:
        lead_fields = (
            self.lead_blueprint_id,
            self.lead_gap_m,
            self.lead_target_speed_kmh,
        )
        brake_fields = (self.brake_trigger_time_s, self.brake_intensity)
        if self.scenario_type is DrivingScenarioType.STRAIGHT:
            if any(value is not None for value in lead_fields + brake_fields):
                raise DrivingScenarioError(
                    "straight 场景的前车和制动字段必须为 null。"
                )
            return
        if any(value is None for value in lead_fields):
            raise DrivingScenarioError(
                f"{self.scenario_type.value} 场景必须配置完整前车字段。"
            )
        self._require_range(self.lead_gap_m, "lead_gap_m", 5.0, 100.0)
        self._require_range(
            self.lead_target_speed_kmh,
            "lead_target_speed_kmh",
            0.0,
            150.0,
        )
        if self.scenario_type is DrivingScenarioType.FOLLOWING:
            if any(value is not None for value in brake_fields):
                raise DrivingScenarioError(
                    "following 场景的制动字段必须为 null。"
                )
            return
        if any(value is None for value in brake_fields):
            raise DrivingScenarioError(
                "emergency_brake 场景必须配置制动触发时间和强度。"
            )
        self._require_range(
            self.brake_trigger_time_s,
            "brake_trigger_time_s",
            0.0,
            self.duration_seconds,
        )
        self._require_range(self.brake_intensity, "brake_intensity", 0.0, 1.0)

    @staticmethod
    def _require_range(
        value: float | None,
        name: str,
        minimum: float,
        maximum: float,
    ) -> None:
        if (
            value is None
            or not math.isfinite(value)
            or not minimum <= value <= maximum
        ):
            raise DrivingScenarioError(
                f"{name} 必须在 [{minimum:g}, {maximum:g}] 范围内。"
            )

    @staticmethod
    def _require_string(data: dict[str, Any], field: str) -> None:
        value = data[field]
        if not isinstance(value, str) or not value.strip():
            raise DrivingScenarioError(f"{field} 必须是非空字符串。")

    @staticmethod
    def _require_optional_string(data: dict[str, Any], field: str) -> None:
        value = data[field]
        if value is not None and (
            not isinstance(value, str) or not value.strip()
        ):
            raise DrivingScenarioError(f"{field} 必须是 null 或非空字符串。")

    @staticmethod
    def _require_number(data: dict[str, Any], field: str) -> None:
        value = data[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DrivingScenarioError(f"{field} 必须是数字。")

    @classmethod
    def _require_optional_number(cls, data: dict[str, Any], field: str) -> None:
        if data[field] is not None:
            cls._require_number(data, field)

    @staticmethod
    def _require_integer(data: dict[str, Any], field: str) -> None:
        value = data[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise DrivingScenarioError(f"{field} 必须是整数。")

    @staticmethod
    def _require_boolean(data: dict[str, Any], field: str) -> None:
        if not isinstance(data[field], bool):
            raise DrivingScenarioError(f"{field} 必须是布尔值。")
