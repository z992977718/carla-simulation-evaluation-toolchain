"""ScenarioConfig 单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.scenario_config import ScenarioConfig, ScenarioConfigError


def valid_config() -> dict[str, object]:
    return {
        "map_name": "Town01",
        "fixed_delta_seconds": 0.05,
        "duration_seconds": 20.0,
        "random_seed": 42,
        "traffic_manager_port": 8000,
        "ego_blueprint_id": "vehicle.tesla.model3",
        "npc_blueprint_id": "vehicle.audi.tt",
        "ego_spawn_point_index": 0,
        "npc_count": 1,
    }


class ScenarioConfigTest(unittest.TestCase):
    def test_valid_mapping_and_tick_count(self) -> None:
        config = ScenarioConfig.from_mapping(valid_config())
        self.assertEqual(config.map_name, "Town01")
        self.assertEqual(config.tick_count, 400)

    def test_utf8_json_file_is_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "场景.json"
            path.write_text(
                json.dumps(valid_config(), ensure_ascii=False),
                encoding="utf-8",
            )
            self.assertEqual(
                ScenarioConfig.from_json(path).npc_count,
                1,
            )

    def test_missing_and_extra_fields_are_rejected(self) -> None:
        data = valid_config()
        del data["npc_count"]
        data["unknown"] = 1
        with self.assertRaisesRegex(
            ScenarioConfigError,
            "missing=.*npc_count.*extra=.*unknown",
        ):
            ScenarioConfig.from_mapping(data)

    def test_invalid_json_reports_location(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text('{"map_name": }', encoding="utf-8")
            with self.assertRaisesRegex(
                ScenarioConfigError,
                "line=1",
            ):
                ScenarioConfig.from_json(path)

    def test_bool_is_not_accepted_as_number_or_integer(self) -> None:
        data = valid_config()
        data["random_seed"] = True
        with self.assertRaisesRegex(
            ScenarioConfigError,
            "random_seed 必须是整数",
        ):
            ScenarioConfig.from_mapping(data)

    def test_out_of_range_values_are_rejected(self) -> None:
        data = valid_config()
        data["traffic_manager_port"] = 70000
        with self.assertRaisesRegex(
            ScenarioConfigError,
            "traffic_manager_port",
        ):
            ScenarioConfig.from_mapping(data)


if __name__ == "__main__":
    unittest.main()
