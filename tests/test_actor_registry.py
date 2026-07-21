"""ActorRegistry 单元测试。"""

from __future__ import annotations

import logging
import unittest

from core.actor_registry import ActorRegistry


class FakeActor:
    """提供 ActorRegistry 测试所需的最小 Actor 接口。"""

    def __init__(
        self,
        actor_id: int,
        action_log: list[str],
        destroy_succeeds: bool = True,
    ) -> None:
        self.id = actor_id
        self.is_alive = True
        self.destroy_succeeds = destroy_succeeds
        self._action_log = action_log

    def set_autopilot(self, enabled: bool, port: int) -> None:
        self._action_log.append(
            f"autopilot:{self.id}:{enabled}:{port}"
        )

    def destroy(self) -> bool:
        self._action_log.append(f"destroy:{self.id}")
        if self.destroy_succeeds:
            self.is_alive = False
            return True
        return False

    def stop(self) -> None:
        self._action_log.append(f"stop:{self.id}")


class ActorRegistryTest(unittest.TestCase):
    """验证 ActorRegistry 的登记和清理行为。"""

    def setUp(self) -> None:
        self.action_log: list[str] = []
        test_logger = logging.getLogger(
            f"test_actor_registry.{self._testMethodName}"
        )
        test_logger.handlers = [logging.NullHandler()]
        test_logger.propagate = False
        self.registry = ActorRegistry(
            traffic_manager_port=8000,
            logger=test_logger,
        )

    def test_cleanup_uses_reverse_registration_order(self) -> None:
        ego_actor = FakeActor(1, self.action_log)
        npc_actor = FakeActor(2, self.action_log)
        self.registry.register("自车", ego_actor)
        self.registry.register("NPC", npc_actor)
        self.registry.mark_autopilot_enabled(ego_actor)
        self.registry.mark_autopilot_enabled(npc_actor)

        cleanup_succeeded = self.registry.cleanup()

        self.assertTrue(cleanup_succeeded)
        self.assertEqual(self.registry.registered_count, 0)
        self.assertEqual(
            self.action_log,
            [
                "autopilot:2:False:8000",
                "autopilot:1:False:8000",
                "destroy:2",
                "destroy:1",
            ],
        )

    def test_cleanup_retains_live_actor_for_retry(self) -> None:
        ego_actor = FakeActor(1, self.action_log)
        npc_actor = FakeActor(
            2,
            self.action_log,
            destroy_succeeds=False,
        )
        self.registry.register("自车", ego_actor)
        self.registry.register("NPC", npc_actor)
        self.registry.mark_autopilot_enabled(ego_actor)
        self.registry.mark_autopilot_enabled(npc_actor)

        first_cleanup_succeeded = self.registry.cleanup()

        self.assertFalse(first_cleanup_succeeded)
        self.assertEqual(self.registry.registered_count, 1)
        self.assertTrue(npc_actor.is_alive)

        npc_actor.destroy_succeeds = True
        second_cleanup_succeeded = self.registry.cleanup()

        self.assertTrue(second_cleanup_succeeded)
        self.assertEqual(self.registry.registered_count, 0)
        self.assertFalse(npc_actor.is_alive)

    def test_duplicate_actor_registration_is_rejected(self) -> None:
        ego_actor = FakeActor(1, self.action_log)
        self.registry.register("自车", ego_actor)

        with self.assertRaisesRegex(ValueError, "已经登记"):
            self.registry.register("重复自车", ego_actor)

    def test_unregistered_actor_cannot_be_marked(self) -> None:
        unknown_actor = FakeActor(99, self.action_log)

        with self.assertRaisesRegex(ValueError, "未登记 Actor"):
            self.registry.mark_autopilot_enabled(unknown_actor)

    def test_sensor_is_stopped_before_destroy(self) -> None:
        sensor = FakeActor(3, self.action_log)
        self.registry.register(
            "碰撞传感器",
            sensor,
            stop_before_destroy=True,
        )
        self.assertTrue(self.registry.cleanup())
        self.assertEqual(self.action_log, ["stop:3", "destroy:3"])


if __name__ == "__main__":
    unittest.main()
