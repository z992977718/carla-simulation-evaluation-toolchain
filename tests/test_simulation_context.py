"""SimulationContext 单元测试。"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import unittest

from core.simulation_context import (
    SimulationContext,
    SimulationContextError,
)


@dataclass
class FakeWorldSettings:
    """模拟测试所需的 CARLA WorldSettings 字段。"""

    synchronous_mode: bool
    fixed_delta_seconds: float | None


class FakeWorld:
    """记录 World Settings 的读取和应用。"""

    def __init__(
        self,
        synchronous_mode: bool = False,
        fixed_delta_seconds: float | None = None,
    ) -> None:
        self.current_settings = FakeWorldSettings(
            synchronous_mode=synchronous_mode,
            fixed_delta_seconds=fixed_delta_seconds,
        )
        self.applied_settings: list[FakeWorldSettings] = []
        self.failed_apply_calls: set[int] = set()

    def get_settings(self) -> FakeWorldSettings:
        return FakeWorldSettings(
            synchronous_mode=self.current_settings.synchronous_mode,
            fixed_delta_seconds=(
                self.current_settings.fixed_delta_seconds
            ),
        )

    def apply_settings(self, settings: FakeWorldSettings) -> None:
        apply_call_number = len(self.applied_settings) + 1
        self.applied_settings.append(
            FakeWorldSettings(
                synchronous_mode=settings.synchronous_mode,
                fixed_delta_seconds=settings.fixed_delta_seconds,
            )
        )
        if apply_call_number in self.failed_apply_calls:
            raise RuntimeError(
                f"world apply failure {apply_call_number}"
            )
        self.current_settings = FakeWorldSettings(
            synchronous_mode=settings.synchronous_mode,
            fixed_delta_seconds=settings.fixed_delta_seconds,
        )


class FakeTrafficManager:
    """记录 Traffic Manager 同步模式和随机种子调用。"""

    def __init__(self) -> None:
        self.synchronous_mode = False
        self.random_seed: int | None = None
        self.sync_calls: list[bool] = []
        self.fail_sync_values: set[bool] = set()

    def set_synchronous_mode(self, enabled: bool) -> None:
        self.sync_calls.append(enabled)
        if enabled in self.fail_sync_values:
            raise RuntimeError(f"traffic manager failure {enabled}")
        self.synchronous_mode = enabled

    def set_random_device_seed(self, random_seed: int) -> None:
        self.random_seed = random_seed


class SimulationContextTest(unittest.TestCase):
    """验证同步设置的启用、恢复和故障回滚。"""

    def setUp(self) -> None:
        test_logger = logging.getLogger(
            f"test_simulation_context.{self._testMethodName}"
        )
        test_logger.handlers = [logging.NullHandler()]
        test_logger.propagate = False
        self.logger = test_logger

    def create_context(
        self,
        world: FakeWorld,
        traffic_manager: FakeTrafficManager,
    ) -> SimulationContext:
        return SimulationContext(
            world=world,
            traffic_manager=traffic_manager,
            fixed_delta_seconds=0.05,
            random_seed=42,
            logger=self.logger,
        )

    def test_context_enables_and_restores_settings(self) -> None:
        world = FakeWorld()
        traffic_manager = FakeTrafficManager()
        context = self.create_context(world, traffic_manager)

        with context:
            self.assertTrue(context.enabled)
            self.assertTrue(world.current_settings.synchronous_mode)
            self.assertEqual(
                world.current_settings.fixed_delta_seconds,
                0.05,
            )
            self.assertTrue(traffic_manager.synchronous_mode)
            self.assertEqual(traffic_manager.random_seed, 42)

        self.assertFalse(context.enabled)
        self.assertFalse(world.current_settings.synchronous_mode)
        self.assertIsNone(
            world.current_settings.fixed_delta_seconds
        )
        self.assertFalse(traffic_manager.synchronous_mode)
        self.assertTrue(context.restore_succeeded)

    def test_context_refuses_already_synchronous_world(self) -> None:
        world = FakeWorld(
            synchronous_mode=True,
            fixed_delta_seconds=0.05,
        )
        traffic_manager = FakeTrafficManager()
        context = self.create_context(world, traffic_manager)

        with self.assertRaisesRegex(
            SimulationContextError,
            "已处于同步模式",
        ):
            context.enable()

        self.assertEqual(world.applied_settings, [])
        self.assertEqual(traffic_manager.sync_calls, [])

    def test_body_exception_still_restores_settings(self) -> None:
        world = FakeWorld()
        traffic_manager = FakeTrafficManager()
        context = self.create_context(world, traffic_manager)

        with self.assertRaisesRegex(ValueError, "scenario failure"):
            with context:
                raise ValueError("scenario failure")

        self.assertFalse(world.current_settings.synchronous_mode)
        self.assertIsNone(
            world.current_settings.fixed_delta_seconds
        )
        self.assertFalse(traffic_manager.synchronous_mode)
        self.assertTrue(context.restore_succeeded)

    def test_enable_failure_rolls_back_world_settings(self) -> None:
        world = FakeWorld()
        traffic_manager = FakeTrafficManager()
        traffic_manager.fail_sync_values.add(True)
        context = self.create_context(world, traffic_manager)

        with self.assertRaisesRegex(
            RuntimeError,
            "traffic manager failure True",
        ):
            context.enable()

        self.assertFalse(world.current_settings.synchronous_mode)
        self.assertIsNone(
            world.current_settings.fixed_delta_seconds
        )
        self.assertFalse(context.enabled)
        self.assertTrue(context.restore_succeeded)

    def test_restore_failure_does_not_skip_world_restore(self) -> None:
        world = FakeWorld()
        traffic_manager = FakeTrafficManager()
        context = self.create_context(world, traffic_manager)
        context.enable()
        traffic_manager.fail_sync_values.add(False)

        first_restore_succeeded = context.restore()

        self.assertFalse(first_restore_succeeded)
        self.assertFalse(world.current_settings.synchronous_mode)
        self.assertIsNone(
            world.current_settings.fixed_delta_seconds
        )
        self.assertTrue(traffic_manager.synchronous_mode)

        with self.assertRaisesRegex(
            SimulationContextError,
            "尚未完全恢复",
        ):
            context.enable()

        traffic_manager.fail_sync_values.remove(False)
        second_restore_succeeded = context.restore()

        self.assertTrue(second_restore_succeeded)
        self.assertFalse(traffic_manager.synchronous_mode)
        self.assertFalse(context.enabled)


if __name__ == "__main__":
    unittest.main()
