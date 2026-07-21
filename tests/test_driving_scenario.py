"""D11 核心驾驶场景配置测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.driving_scenario import (
    DrivingScenarioConfig,
    DrivingScenarioError,
    DrivingScenarioType,
)


def straight_mapping() -> dict[str, object]:
    return {
        "scenario_type": "straight",
        "map_name": "Town01",
        "fixed_delta_seconds": 0.05,
        "duration_seconds": 20.0,
        "random_seed": 42,
        "traffic_manager_port": 8000,
        "ego_blueprint_id": "vehicle.tesla.model3",
        "lead_blueprint_id": None,
        "ego_spawn_point_index": 0,
        "ego_target_speed_kmh": 30.0,
        "lead_gap_m": None,
        "lead_target_speed_kmh": None,
        "brake_trigger_time_s": None,
        "brake_intensity": None,
        "minimum_safe_distance_m": 2.0,
        "ego_collision_avoidance_enabled": True,
    }


def following_mapping() -> dict[str, object]:
    data = straight_mapping()
    data.update(
        {
            "scenario_type": "following",
            "lead_blueprint_id": "vehicle.audi.tt",
            "lead_gap_m": 25.0,
            "lead_target_speed_kmh": 20.0,
        }
    )
    return data


def emergency_brake_mapping() -> dict[str, object]:
    data = following_mapping()
    data.update(
        {
            "scenario_type": "emergency_brake",
            "brake_trigger_time_s": 3.0,
            "brake_intensity": 1.0,
        }
    )
    return data


class DrivingScenarioConfigTest(unittest.TestCase):
    def test_straight_mapping_and_tick_count(self) -> None:
        config = DrivingScenarioConfig.from_mapping(straight_mapping())
        self.assertEqual(config.scenario_type, DrivingScenarioType.STRAIGHT)
        self.assertEqual(config.tick_count, 400)

    def test_straight_json_is_loaded_as_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "场景.json"
            path.write_text(
                json.dumps(straight_mapping(), ensure_ascii=False),
                encoding="utf-8",
            )
            self.assertEqual(
                DrivingScenarioConfig.from_json(path).map_name,
                "Town01",
            )

    def test_missing_extra_and_unknown_type_are_rejected(self) -> None:
        missing = straight_mapping()
        missing.pop("map_name")
        with self.assertRaisesRegex(DrivingScenarioError, "missing"):
            DrivingScenarioConfig.from_mapping(missing)
        extra = straight_mapping()
        extra["unexpected"] = 1
        with self.assertRaisesRegex(DrivingScenarioError, "extra"):
            DrivingScenarioConfig.from_mapping(extra)
        unknown = straight_mapping()
        unknown["scenario_type"] = "unknown"
        with self.assertRaisesRegex(DrivingScenarioError, "scenario_type"):
            DrivingScenarioConfig.from_mapping(unknown)

    def test_straight_rejects_lead_and_brake_fields(self) -> None:
        for field, value in (
            ("lead_blueprint_id", "vehicle.audi.tt"),
            ("lead_gap_m", 20.0),
            ("lead_target_speed_kmh", 20.0),
            ("brake_trigger_time_s", 5.0),
            ("brake_intensity", 1.0),
        ):
            with self.subTest(field=field):
                data = straight_mapping()
                data[field] = value
                with self.assertRaisesRegex(DrivingScenarioError, "必须为 null"):
                    DrivingScenarioConfig.from_mapping(data)

    def test_invalid_types_and_ranges_are_rejected(self) -> None:
        for field, value in (
            ("duration_seconds", float("nan")),
            ("fixed_delta_seconds", True),
            ("traffic_manager_port", 0),
            ("ego_spawn_point_index", -1),
            ("ego_target_speed_kmh", 151),
            ("ego_collision_avoidance_enabled", 1),
        ):
            with self.subTest(field=field, value=value):
                data = straight_mapping()
                data[field] = value
                with self.assertRaises(DrivingScenarioError):
                    DrivingScenarioConfig.from_mapping(data)

    def test_following_requires_lead_and_rejects_brake_fields(self) -> None:
        config = DrivingScenarioConfig.from_mapping(following_mapping())
        self.assertEqual(config.scenario_type, DrivingScenarioType.FOLLOWING)
        self.assertEqual(config.lead_gap_m, 25.0)
        for field in (
            "lead_blueprint_id",
            "lead_gap_m",
            "lead_target_speed_kmh",
        ):
            with self.subTest(field=field):
                data = following_mapping()
                data[field] = None
                with self.assertRaisesRegex(DrivingScenarioError, "完整前车字段"):
                    DrivingScenarioConfig.from_mapping(data)
        data = following_mapping()
        data["brake_trigger_time_s"] = 5.0
        with self.assertRaisesRegex(DrivingScenarioError, "制动字段必须为 null"):
            DrivingScenarioConfig.from_mapping(data)

    def test_emergency_brake_requires_valid_trigger_and_intensity(self) -> None:
        config = DrivingScenarioConfig.from_mapping(emergency_brake_mapping())
        self.assertEqual(
            config.scenario_type,
            DrivingScenarioType.EMERGENCY_BRAKE,
        )
        self.assertEqual(config.brake_trigger_time_s, 3.0)
        for field in ("brake_trigger_time_s", "brake_intensity"):
            data = emergency_brake_mapping()
            data[field] = None
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                    DrivingScenarioError,
                    "必须配置制动触发时间和强度",
                ):
                    DrivingScenarioConfig.from_mapping(data)
        for field, value in (
            ("brake_trigger_time_s", 21.0),
            ("brake_intensity", 1.1),
        ):
            data = emergency_brake_mapping()
            data[field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(DrivingScenarioError):
                    DrivingScenarioConfig.from_mapping(data)


if __name__ == "__main__":
    unittest.main()
