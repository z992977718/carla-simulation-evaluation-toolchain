"""核心场景入口的服务控制钩子测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from run_scenario import (
    ScenarioCancelledError,
    configure_pair_collision_avoidance,
    evaluate_scenario_acceptance,
    raise_if_cancelled,
)
from core.driving_scenario import DrivingScenarioType
from core.scenario_runtime import ScenarioState


class RunScenarioControlTest(unittest.TestCase):
    def test_missing_cancel_marker_does_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raise_if_cancelled(Path(directory) / "missing.cancel")
            raise_if_cancelled(None)

    def test_existing_cancel_marker_stops_cooperatively(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "run.cancel"
            marker.touch()
            with self.assertRaisesRegex(ScenarioCancelledError, "取消标记"):
                raise_if_cancelled(marker)

    def test_collision_avoidance_configuration_is_explicit(self) -> None:
        class TrafficManager:
            def __init__(self) -> None:
                self.calls: list[tuple[object, ...]] = []
            def collision_detection(self, *args: object) -> None:
                self.calls.append(("collision",) + args)
            def distance_to_leading_vehicle(self, *args: object) -> None:
                self.calls.append(("distance",) + args)
        manager = TrafficManager()
        ego, lead = object(), object()
        configure_pair_collision_avoidance(manager, ego, lead, False)
        self.assertEqual(manager.calls, [
            ("collision", ego, lead, False),
            ("distance", ego, 0.0),
        ])

    def test_emergency_brake_accepts_short_lead_movement_after_action(self) -> None:
        passed, reason = evaluate_scenario_acceptance(
            DrivingScenarioType.EMERGENCY_BRAKE,
            ScenarioState.SUCCEEDED,
            "场景达到完成时间。",
            ego_movement_m=8.0,
            lead_movement_m=0.54,
            action_executed=True,
        )
        self.assertTrue(passed)
        self.assertIsNone(reason)

    def test_following_still_requires_lead_movement(self) -> None:
        passed, reason = evaluate_scenario_acceptance(
            DrivingScenarioType.FOLLOWING,
            ScenarioState.SUCCEEDED,
            "场景达到完成时间。",
            ego_movement_m=8.0,
            lead_movement_m=0.54,
            action_executed=False,
        )
        self.assertFalse(passed)
        self.assertIn("前车位移", reason or "")

    def test_acceptance_reports_runtime_failure_reason(self) -> None:
        passed, reason = evaluate_scenario_acceptance(
            DrivingScenarioType.EMERGENCY_BRAKE,
            ScenarioState.FAILED,
            "车辆发生碰撞。",
            ego_movement_m=8.0,
            lead_movement_m=4.0,
            action_executed=True,
        )
        self.assertFalse(passed)
        self.assertEqual(reason, "车辆发生碰撞。")

    def test_emergency_brake_requires_action(self) -> None:
        passed, reason = evaluate_scenario_acceptance(
            DrivingScenarioType.EMERGENCY_BRAKE,
            ScenarioState.SUCCEEDED,
            "场景达到完成时间。",
            ego_movement_m=8.0,
            lead_movement_m=4.0,
            action_executed=False,
        )
        self.assertFalse(passed)
        self.assertEqual(reason, "急刹动作未触发。")


if __name__ == "__main__":
    unittest.main()
