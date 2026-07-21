"""CarlaConnection 单元测试。"""

from __future__ import annotations

import logging
import unittest

from core.carla_connection import (
    CarlaConnection,
    CarlaConnectionError,
)


class FakeMap:
    """模拟 CARLA Map。"""

    def __init__(self, name: str) -> None:
        self.name = name


class FakeWorld:
    """模拟只提供地图信息的 CARLA World。"""

    def __init__(self, map_name: str) -> None:
        self._map = FakeMap(map_name)

    def get_map(self) -> FakeMap:
        return self._map


class FakeClient:
    """模拟 CARLA Client 的连接和地图加载行为。"""

    def __init__(self, current_map: str = "Carla/Maps/Town01") -> None:
        self.timeouts: list[float] = []
        self.current_world = FakeWorld(current_map)
        self.loaded_maps: list[str] = []
        self.connection_error: Exception | None = None
        self.load_error: Exception | None = None

    def set_timeout(self, timeout_seconds: float) -> None:
        self.timeouts.append(timeout_seconds)

    def get_client_version(self) -> str:
        return "0.9.16"

    def get_server_version(self) -> str:
        if self.connection_error is not None:
            raise self.connection_error
        return "0.9.16"

    def get_world(self) -> FakeWorld:
        return self.current_world

    def load_world(self, target_map: str) -> FakeWorld:
        self.loaded_maps.append(target_map)
        if self.load_error is not None:
            raise self.load_error
        self.current_world = FakeWorld(f"Carla/Maps/{target_map}")
        return self.current_world


class FakeCarlaModule:
    """返回预设 FakeClient 的 CARLA 模块替身。"""

    def __init__(self, client: FakeClient) -> None:
        self.client = client
        self.client_arguments: list[tuple[str, int]] = []

    def Client(self, host: str, port: int) -> FakeClient:
        self.client_arguments.append((host, port))
        return self.client


class CarlaConnectionTest(unittest.TestCase):
    """验证连接、超时、地图加载和错误信息。"""

    def setUp(self) -> None:
        test_logger = logging.getLogger(
            f"test_carla_connection.{self._testMethodName}"
        )
        test_logger.handlers = [logging.NullHandler()]
        test_logger.propagate = False
        self.logger = test_logger

    def create_connection(
        self,
        client: FakeClient,
    ) -> CarlaConnection:
        return CarlaConnection(
            carla_module=FakeCarlaModule(client),
            host="127.0.0.1",
            port=2000,
            connection_timeout_seconds=5.0,
            operation_timeout_seconds=60.0,
            logger=self.logger,
        )

    def test_connect_uses_two_timeouts_and_keeps_current_map(self) -> None:
        client = FakeClient(current_map="Carla/Maps/Town01")
        connection = self.create_connection(client)

        world = connection.connect(target_map="Town01")

        self.assertIs(world, client.current_world)
        self.assertIs(connection.client, client)
        self.assertEqual(client.timeouts, [5.0, 60.0])
        self.assertEqual(client.loaded_maps, [])

    def test_connect_loads_target_map_when_needed(self) -> None:
        client = FakeClient(current_map="Carla/Maps/Town10HD_Opt")
        connection = self.create_connection(client)

        world = connection.connect(target_map="Town01")

        self.assertEqual(client.loaded_maps, ["Town01"])
        self.assertIs(world, client.current_world)
        self.assertEqual(world.get_map().name, "Carla/Maps/Town01")

    def test_connection_failure_contains_endpoint(self) -> None:
        client = FakeClient()
        client.connection_error = TimeoutError("server timeout")
        connection = self.create_connection(client)

        with self.assertRaisesRegex(
            CarlaConnectionError,
            r"127\.0\.0\.1:2000.*server timeout",
        ):
            connection.connect(target_map="Town01")

    def test_map_load_failure_contains_target_map(self) -> None:
        client = FakeClient(current_map="Carla/Maps/Town10HD_Opt")
        client.load_error = RuntimeError("map unavailable")
        connection = self.create_connection(client)

        with self.assertRaisesRegex(
            CarlaConnectionError,
            "Town01.*map unavailable",
        ):
            connection.connect(target_map="Town01")

    def test_client_and_world_require_connection(self) -> None:
        connection = self.create_connection(FakeClient())

        with self.assertRaisesRegex(
            CarlaConnectionError,
            "Client 尚未连接",
        ):
            _ = connection.client
        with self.assertRaisesRegex(
            CarlaConnectionError,
            "World 尚未获取",
        ):
            _ = connection.world


if __name__ == "__main__":
    unittest.main()
