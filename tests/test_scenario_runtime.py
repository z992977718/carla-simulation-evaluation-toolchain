"""轻量场景运行时测试。"""

from __future__ import annotations

import unittest

from core.scenario_runtime import (
    ApplyBrake,
    CollisionCondition,
    CompletionCondition,
    DisableAutopilot,
    DistanceCondition,
    DistanceTrigger,
    EnableAutopilot,
    PositionTrigger,
    ScenarioRuntime,
    ScenarioRuntimeError,
    ScenarioState,
    ScenarioStateMachine,
    SetTargetSpeed,
    TTCTrigger,
    TimeTrigger,
    TimeoutCondition,
)


class ScenarioStateMachineTest(unittest.TestCase):
    def test_initial_state_and_success_path(self) -> None:
        machine = ScenarioStateMachine()
        self.assertEqual(machine.state, ScenarioState.INITIALIZED)
        with self.assertLogs("core.scenario_runtime", level="INFO") as logs:
            machine.transition_to(ScenarioState.RUNNING)
            machine.transition_to(ScenarioState.TRIGGERED)
            machine.transition_to(ScenarioState.SUCCEEDED)
        self.assertEqual(machine.state, ScenarioState.SUCCEEDED)
        self.assertIn(
            "initialized -> running",
            "\n".join(logs.output),
        )

    def test_running_can_finish_without_trigger(self) -> None:
        for terminal in (
            ScenarioState.SUCCEEDED,
            ScenarioState.FAILED,
            ScenarioState.TIMED_OUT,
        ):
            with self.subTest(terminal=terminal):
                machine = ScenarioStateMachine()
                machine.transition_to(ScenarioState.RUNNING)
                machine.transition_to(terminal)
                self.assertEqual(machine.state, terminal)

    def test_invalid_and_terminal_transitions_are_rejected(self) -> None:
        machine = ScenarioStateMachine()
        with self.assertRaisesRegex(
            ScenarioRuntimeError,
            "不能从 initialized 转为 succeeded",
        ):
            machine.transition_to(ScenarioState.SUCCEEDED)
        machine.transition_to(ScenarioState.RUNNING)
        machine.transition_to(ScenarioState.FAILED)
        with self.assertRaisesRegex(
            ScenarioRuntimeError,
            "不能从 failed 转为 running",
        ):
            machine.transition_to(ScenarioState.RUNNING)

    def test_non_state_target_is_rejected(self) -> None:
        machine = ScenarioStateMachine()
        with self.assertRaisesRegex(ScenarioRuntimeError, "目标状态无效"):
            machine.transition_to("running")  # type: ignore[arg-type]


class TimeTriggerTest(unittest.TestCase):
    def test_triggers_at_threshold_and_stays_triggered(self) -> None:
        trigger = TimeTrigger(2.0)
        self.assertFalse(trigger.evaluate(1.999))
        self.assertFalse(trigger.triggered)
        with self.assertLogs("core.scenario_runtime", level="INFO") as logs:
            self.assertTrue(trigger.evaluate(2.0))
        self.assertTrue(trigger.triggered)
        self.assertTrue(trigger.evaluate(0.0))
        self.assertIn("TimeTrigger 已触发", "\n".join(logs.output))

    def test_zero_threshold_triggers_immediately(self) -> None:
        self.assertTrue(TimeTrigger(0).evaluate(0))

    def test_invalid_threshold_is_rejected(self) -> None:
        for value in (-0.1, float("inf"), float("nan"), True, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ScenarioRuntimeError,
                    "阈值必须是有限非负数",
                ):
                    TimeTrigger(value)  # type: ignore[arg-type]

    def test_invalid_elapsed_time_is_rejected(self) -> None:
        trigger = TimeTrigger(1.0)
        for value in (-0.1, float("inf"), float("nan"), False, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ScenarioRuntimeError,
                    "运行时间必须是有限非负数",
                ):
                    trigger.evaluate(value)  # type: ignore[arg-type]


class SpatialTriggerTest(unittest.TestCase):
    def test_position_trigger_uses_three_dimensional_distance(self) -> None:
        trigger = PositionTrigger((1.0, 2.0, 3.0), tolerance_m=0.5)
        self.assertTrue(trigger.evaluate((1.3, 2.4, 3.0)))
        self.assertFalse(trigger.evaluate((1.0, 2.0, 3.6)))

    def test_distance_trigger_uses_inclusive_threshold(self) -> None:
        trigger = DistanceTrigger(5.0)
        self.assertFalse(trigger.evaluate(5.001))
        self.assertTrue(trigger.evaluate(5.0))

    def test_ttc_trigger_requires_positive_closing_speed(self) -> None:
        trigger = TTCTrigger(2.0)
        self.assertTrue(trigger.evaluate(10.0, 10.0, 5.0))
        self.assertFalse(trigger.evaluate(10.1, 10.0, 5.0))
        self.assertFalse(trigger.evaluate(1.0, 5.0, 5.0))
        self.assertFalse(trigger.evaluate(1.0, 4.0, 5.0))

    def test_invalid_trigger_inputs_are_rejected(self) -> None:
        with self.assertRaises(ScenarioRuntimeError):
            PositionTrigger((1.0, 2.0), 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ScenarioRuntimeError):
            DistanceTrigger(-1)
        with self.assertRaises(ScenarioRuntimeError):
            TTCTrigger(1).evaluate(1, -1, 0)


class TerminationConditionTest(unittest.TestCase):
    def test_timeout_and_completion_boundaries(self) -> None:
        timeout = TimeoutCondition(3.0)
        completion = CompletionCondition(2.0)
        self.assertFalse(timeout.evaluate(2.999))
        self.assertTrue(timeout.evaluate(3.0))
        self.assertFalse(completion.evaluate(1.999))
        self.assertTrue(completion.evaluate(2.0))

    def test_collision_condition_uses_allowed_count(self) -> None:
        condition = CollisionCondition(maximum_allowed_collisions=1)
        self.assertFalse(condition.evaluate(1))
        self.assertTrue(condition.evaluate(2))

    def test_distance_condition_detects_unsafe_gap(self) -> None:
        condition = DistanceCondition(2.0)
        self.assertFalse(condition.evaluate(2.0))
        self.assertTrue(condition.evaluate(1.999))

    def test_invalid_condition_configuration_is_rejected(self) -> None:
        for factory, value in (
            (TimeoutCondition, 0),
            (TimeoutCondition, float("inf")),
            (CompletionCondition, -1),
            (DistanceCondition, -0.1),
            (CollisionCondition, True),
        ):
            with self.subTest(factory=factory.__name__, value=value):
                with self.assertRaises(ScenarioRuntimeError):
                    factory(value)  # type: ignore[arg-type]

    def test_invalid_condition_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ScenarioRuntimeError, "场景运行时间"):
            TimeoutCondition(1).evaluate(-1)
        with self.assertRaisesRegex(ScenarioRuntimeError, "collision_count"):
            CollisionCondition().evaluate(True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ScenarioRuntimeError, "车辆间距"):
            DistanceCondition(1).evaluate(float("nan"))


class FakeControl:
    def __init__(self) -> None:
        self.throttle = 0.6
        self.brake = 0.0
        self.steer = 0.25


class FakeVehicle:
    def __init__(self, *, fail_apply: bool = False) -> None:
        self.control = FakeControl()
        self.fail_apply = fail_apply
        self.applied_control: FakeControl | None = None
        self.apply_count = 0
        self.autopilot_calls: list[tuple[bool, int]] = []

    def get_control(self) -> FakeControl:
        return self.control

    def apply_control(self, control: FakeControl) -> None:
        if self.fail_apply:
            raise RuntimeError("vehicle unavailable")
        self.applied_control = control
        self.apply_count += 1

    def set_autopilot(self, enabled: bool, port: int) -> None:
        self.autopilot_calls.append((enabled, port))


class FakeTrafficManager:
    def __init__(self) -> None:
        self.speed_calls: list[tuple[FakeVehicle, float]] = []

    def set_desired_speed(self, vehicle: FakeVehicle, speed_kmh: float) -> None:
        self.speed_calls.append((vehicle, speed_kmh))


class ApplyBrakeTest(unittest.TestCase):
    def test_execute_applies_zero_throttle_and_brake(self) -> None:
        vehicle = FakeVehicle()
        with self.assertLogs("core.scenario_runtime", level="INFO") as logs:
            ApplyBrake(0.75).execute(vehicle)
        self.assertIs(vehicle.applied_control, vehicle.control)
        self.assertEqual(vehicle.control.throttle, 0.0)
        self.assertEqual(vehicle.control.brake, 0.75)
        self.assertEqual(vehicle.control.steer, 0.25)
        self.assertIn("ApplyBrake 已执行", "\n".join(logs.output))

    def test_zero_and_full_brake_are_valid(self) -> None:
        for intensity in (0, 1):
            with self.subTest(intensity=intensity):
                vehicle = FakeVehicle()
                ApplyBrake(intensity).execute(vehicle)
                self.assertEqual(vehicle.control.brake, float(intensity))

    def test_invalid_intensity_is_rejected(self) -> None:
        for value in (-0.1, 1.1, float("inf"), float("nan"), True, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ScenarioRuntimeError,
                    "制动强度必须是0到1之间",
                ):
                    ApplyBrake(value)  # type: ignore[arg-type]

    def test_missing_vehicle_and_actor_failure_are_clear(self) -> None:
        with self.assertRaisesRegex(ScenarioRuntimeError, "缺少目标车辆"):
            ApplyBrake().execute(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(
            ScenarioRuntimeError,
            "应用车辆控制失败.*vehicle unavailable",
        ):
            ApplyBrake().execute(FakeVehicle(fail_apply=True))


class VehicleActionTest(unittest.TestCase):
    def test_set_target_speed_calls_traffic_manager(self) -> None:
        vehicle = FakeVehicle()
        traffic_manager = FakeTrafficManager()
        SetTargetSpeed(traffic_manager, 25.0).execute(vehicle)
        self.assertEqual(traffic_manager.speed_calls, [(vehicle, 25.0)])

    def test_enable_and_disable_autopilot(self) -> None:
        vehicle = FakeVehicle()
        EnableAutopilot(8000).execute(vehicle)
        DisableAutopilot(8000).execute(vehicle)
        self.assertEqual(
            vehicle.autopilot_calls,
            [(True, 8000), (False, 8000)],
        )

    def test_invalid_action_configuration_is_rejected(self) -> None:
        with self.assertRaises(ScenarioRuntimeError):
            SetTargetSpeed(None, 20)  # type: ignore[arg-type]
        with self.assertRaises(ScenarioRuntimeError):
            SetTargetSpeed(FakeTrafficManager(), -1)
        with self.assertRaises(ScenarioRuntimeError):
            EnableAutopilot(0)
        with self.assertRaises(ScenarioRuntimeError):
            DisableAutopilot(True)  # type: ignore[arg-type]


class ScenarioRuntimeTest(unittest.TestCase):
    def test_start_and_tick_before_threshold(self) -> None:
        runtime = ScenarioRuntime(TimeTrigger(2.0), ApplyBrake(0.8))
        vehicle = FakeVehicle()
        with self.assertLogs("core.scenario_runtime", level="INFO") as logs:
            runtime.start()
        self.assertEqual(runtime.state, ScenarioState.RUNNING)
        self.assertFalse(runtime.tick(1.9, vehicle))
        self.assertFalse(runtime.action_executed)
        self.assertEqual(vehicle.apply_count, 0)
        self.assertIn("ScenarioRuntime 已启动", "\n".join(logs.output))

    def test_action_executes_only_once_at_threshold(self) -> None:
        runtime = ScenarioRuntime(TimeTrigger(2.0), ApplyBrake(0.8))
        vehicle = FakeVehicle()
        runtime.start()
        with self.assertLogs("core.scenario_runtime", level="INFO") as logs:
            self.assertTrue(runtime.tick(2.0, vehicle))
        self.assertEqual(runtime.state, ScenarioState.TRIGGERED)
        self.assertTrue(runtime.action_executed)
        self.assertEqual(vehicle.apply_count, 1)
        self.assertFalse(runtime.tick(3.0, vehicle))
        self.assertEqual(vehicle.apply_count, 1)
        self.assertIn("已触发并完成动作", "\n".join(logs.output))

    def test_tick_before_start_and_repeated_start_are_rejected(self) -> None:
        runtime = ScenarioRuntime(TimeTrigger(1.0), ApplyBrake())
        with self.assertRaisesRegex(
            ScenarioRuntimeError,
            "不能在 initialized 状态执行 tick",
        ):
            runtime.tick(0.0, FakeVehicle())
        runtime.start()
        with self.assertRaisesRegex(
            ScenarioRuntimeError,
            "只能从 initialized 启动",
        ):
            runtime.start()

    def test_action_failure_marks_runtime_failed(self) -> None:
        runtime = ScenarioRuntime(TimeTrigger(0), ApplyBrake())
        runtime.start()
        with self.assertLogs("core.scenario_runtime", level="ERROR") as logs:
            with self.assertRaisesRegex(
                ScenarioRuntimeError,
                "动作执行失败.*vehicle unavailable",
            ):
                runtime.tick(0, FakeVehicle(fail_apply=True))
        self.assertEqual(runtime.state, ScenarioState.FAILED)
        self.assertFalse(runtime.action_executed)
        self.assertIn("动作执行失败", "\n".join(logs.output))
        with self.assertRaisesRegex(
            ScenarioRuntimeError,
            "不能在 failed 状态执行 tick",
        ):
            runtime.tick(1.0, FakeVehicle())

    def test_invalid_components_are_rejected(self) -> None:
        with self.assertRaisesRegex(ScenarioRuntimeError, "必须是 TimeTrigger"):
            ScenarioRuntime(object(), ApplyBrake())  # type: ignore[arg-type]
        with self.assertRaisesRegex(ScenarioRuntimeError, "可调用的 execute"):
            ScenarioRuntime(TimeTrigger(1), object())  # type: ignore[arg-type]
        with self.assertRaisesRegex(ScenarioRuntimeError, "必须同时提供"):
            ScenarioRuntime(TimeTrigger(1), None)

    def test_completion_condition_marks_succeeded(self) -> None:
        runtime = ScenarioRuntime(
            completion_condition=CompletionCondition(2.0),
        )
        runtime.start()
        self.assertFalse(runtime.tick(1.9))
        self.assertFalse(runtime.tick(2.0))
        self.assertEqual(runtime.state, ScenarioState.SUCCEEDED)
        self.assertEqual(runtime.termination_reason, "场景达到完成时间。")

    def test_timeout_condition_marks_timed_out(self) -> None:
        runtime = ScenarioRuntime(timeout_condition=TimeoutCondition(2.0))
        runtime.start()
        self.assertFalse(runtime.tick(2.0))
        self.assertEqual(runtime.state, ScenarioState.TIMED_OUT)
        self.assertEqual(runtime.termination_reason, "场景运行超时。")

    def test_collision_and_distance_conditions_mark_failed(self) -> None:
        collision_runtime = ScenarioRuntime(
            collision_condition=CollisionCondition(),
        )
        collision_runtime.start()
        collision_runtime.tick(0.5, collision_count=1)
        self.assertEqual(collision_runtime.state, ScenarioState.FAILED)
        self.assertEqual(collision_runtime.termination_reason, "检测到碰撞。")

        distance_runtime = ScenarioRuntime(
            distance_condition=DistanceCondition(2.0),
        )
        distance_runtime.start()
        distance_runtime.tick(0.5, distance_m=1.5)
        self.assertEqual(distance_runtime.state, ScenarioState.FAILED)
        self.assertIn("低于安全阈值", distance_runtime.termination_reason or "")

    def test_distance_condition_requires_tick_distance(self) -> None:
        runtime = ScenarioRuntime(
            distance_condition=DistanceCondition(2.0),
        )
        runtime.start()
        with self.assertRaisesRegex(ScenarioRuntimeError, "必须提供 distance_m"):
            runtime.tick(0.5)

    def test_trigger_and_completion_can_happen_on_same_tick(self) -> None:
        runtime = ScenarioRuntime(
            TimeTrigger(2.0),
            ApplyBrake(1.0),
            completion_condition=CompletionCondition(2.0),
        )
        vehicle = FakeVehicle()
        runtime.start()
        self.assertTrue(runtime.tick(2.0, vehicle))
        self.assertEqual(vehicle.apply_count, 1)
        self.assertEqual(runtime.state, ScenarioState.SUCCEEDED)

    def test_multiple_actions_execute_in_order(self) -> None:
        vehicle = FakeVehicle()
        runtime = ScenarioRuntime(
            TimeTrigger(0),
            [DisableAutopilot(8000), ApplyBrake(1.0)],
        )
        runtime.start()
        self.assertTrue(runtime.tick(0, vehicle))
        self.assertEqual(vehicle.autopilot_calls, [(False, 8000)])
        self.assertEqual(vehicle.apply_count, 1)


if __name__ == "__main__":
    unittest.main()
