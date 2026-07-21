"""读取并校验最小 CARLA 场景 JSON 配置。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


class ScenarioConfigError(ValueError):
    """表示配置读取、结构、类型或范围错误。"""


@dataclass(frozen=True)
class ScenarioConfig:
    """双车基础场景所需的最小配置。"""

    map_name: str
    fixed_delta_seconds: float
    duration_seconds: float
    random_seed: int
    traffic_manager_port: int
    ego_blueprint_id: str
    npc_blueprint_id: str
    ego_spawn_point_index: int
    npc_count: int

    @property
    def tick_count(self) -> int:
        """根据持续时间和固定时间步计算 tick 数。"""
        return int(round(self.duration_seconds / self.fixed_delta_seconds))

    @classmethod
    def from_json(cls, path: Path) -> ScenarioConfig:
        """读取 UTF-8 JSON 文件并返回已校验配置。"""
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ScenarioConfigError(
                f"读取场景配置失败，path={path}，原因: {exc}"
            ) from exc

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ScenarioConfigError(
                f"场景配置不是有效 JSON，path={path}，"
                f"line={exc.lineno}, column={exc.colno}。"
            ) from exc

        if not isinstance(data, dict):
            raise ScenarioConfigError("场景配置根节点必须是 JSON 对象。")
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> ScenarioConfig:
        """校验字典结构、字段类型和取值范围。"""
        required_fields = set(cls.__dataclass_fields__)
        actual_fields = set(data)
        missing = sorted(required_fields - actual_fields)
        extra = sorted(actual_fields - required_fields)
        if missing or extra:
            raise ScenarioConfigError(
                f"场景配置字段不匹配，missing={missing}, extra={extra}。"
            )

        cls._require_string(data, "map_name")
        cls._require_number(data, "fixed_delta_seconds")
        cls._require_number(data, "duration_seconds")
        cls._require_integer(data, "random_seed")
        cls._require_integer(data, "traffic_manager_port")
        cls._require_string(data, "ego_blueprint_id")
        cls._require_string(data, "npc_blueprint_id")
        cls._require_integer(data, "ego_spawn_point_index")
        cls._require_integer(data, "npc_count")

        config = cls(**data)
        config._validate_ranges()
        return config

    def _validate_ranges(self) -> None:
        if not 0.001 <= self.fixed_delta_seconds <= 0.2:
            raise ScenarioConfigError(
                "fixed_delta_seconds 必须在 [0.001, 0.2] 范围内。"
            )
        if not 0.1 <= self.duration_seconds <= 3600.0:
            raise ScenarioConfigError(
                "duration_seconds 必须在 [0.1, 3600] 范围内。"
            )
        if not 0 <= self.random_seed <= 2_147_483_647:
            raise ScenarioConfigError("random_seed 超出有效范围。")
        if not 1 <= self.traffic_manager_port <= 65535:
            raise ScenarioConfigError(
                "traffic_manager_port 必须在 [1, 65535] 范围内。"
            )
        if self.ego_spawn_point_index < 0:
            raise ScenarioConfigError(
                "ego_spawn_point_index 不能小于0。"
            )
        if not 0 <= self.npc_count <= 20:
            raise ScenarioConfigError("npc_count 必须在 [0, 20] 范围内。")

    @staticmethod
    def _require_string(data: dict[str, Any], field: str) -> None:
        value = data[field]
        if not isinstance(value, str) or not value.strip():
            raise ScenarioConfigError(f"{field} 必须是非空字符串。")

    @staticmethod
    def _require_number(data: dict[str, Any], field: str) -> None:
        value = data[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ScenarioConfigError(f"{field} 必须是数字。")

    @staticmethod
    def _require_integer(data: dict[str, Any], field: str) -> None:
        value = data[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ScenarioConfigError(f"{field} 必须是整数。")
