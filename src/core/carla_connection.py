"""建立 CARLA Client 连接并按需加载目标地图。"""

from __future__ import annotations

import logging
import time
from types import ModuleType
from typing import Any


class CarlaConnectionError(RuntimeError):
    """表示 CARLA 连接或地图加载失败。"""


class CarlaConnection:
    """管理 CARLA Client、超时、版本信息和当前 World。"""

    def __init__(
        self,
        carla_module: ModuleType,
        host: str,
        port: int,
        connection_timeout_seconds: float,
        operation_timeout_seconds: float,
        logger: logging.Logger | None = None,
    ) -> None:
        self._carla_module = carla_module
        self._host = host
        self._port = port
        self._connection_timeout_seconds = connection_timeout_seconds
        self._operation_timeout_seconds = operation_timeout_seconds
        self._logger = logger or logging.getLogger(__name__)
        self._client: Any | None = None
        self._world: Any | None = None
        self.connection_duration_ms: float | None = None
        self.map_load_duration_ms: float = 0.0

    @property
    def endpoint(self) -> str:
        """返回 host:port 格式的连接端点。"""
        return f"{self._host}:{self._port}"

    @property
    def client(self) -> Any:
        """返回已连接的 CARLA Client。"""
        if self._client is None:
            raise CarlaConnectionError("CARLA Client 尚未连接。")
        return self._client

    @property
    def world(self) -> Any:
        """返回当前 CARLA World。"""
        if self._world is None:
            raise CarlaConnectionError("CARLA World 尚未获取。")
        return self._world

    def connect(self, target_map: str | None = None) -> Any:
        """连接 Server，并在需要时加载目标地图。"""
        self._logger.info(
            "正在连接 CARLA Server: %s",
            self.endpoint,
        )

        started = time.perf_counter()
        try:
            client = self._carla_module.Client(self._host, self._port)
            client.set_timeout(self._connection_timeout_seconds)
            client_version = client.get_client_version()
            server_version = client.get_server_version()
            client.set_timeout(self._operation_timeout_seconds)
            world = client.get_world()
        except Exception as exc:
            raise CarlaConnectionError(
                f"无法连接 CARLA Server ({self.endpoint})。"
                f"请确认 Server 已启动且端口可用。原因: {exc}"
            ) from exc

        self._client = client
        self._world = world
        self.connection_duration_ms = (
            time.perf_counter() - started
        ) * 1000.0
        self._logger.info(
            "CARLA 连接成功: Client=%s, Server=%s。",
            client_version,
            server_version,
        )

        if target_map is not None:
            self.ensure_map(target_map)

        return self.world

    def ensure_map(self, target_map: str) -> Any:
        """确保当前 World 使用目标地图，并返回最新 World。"""
        try:
            current_map_name = self.world.get_map().name
        except Exception as exc:
            raise CarlaConnectionError(
                f"读取 CARLA 当前地图失败。原因: {exc}"
            ) from exc

        self._logger.info("当前地图: %s", current_map_name)
        current_short_name = current_map_name.rsplit("/", maxsplit=1)[-1]
        if current_short_name == target_map:
            self._logger.info(
                "当前已经是目标地图 %s，无需重新加载。",
                target_map,
            )
            return self.world

        self._logger.info("正在加载地图 %s...", target_map)
        started = time.perf_counter()
        try:
            loaded_world = self.client.load_world(target_map)
            loaded_map_name = loaded_world.get_map().name
        except Exception as exc:
            raise CarlaConnectionError(
                f"加载 CARLA 地图 {target_map} 失败。原因: {exc}"
            ) from exc

        self._world = loaded_world
        self.map_load_duration_ms = (
            time.perf_counter() - started
        ) * 1000.0
        self._logger.info("地图加载完成: %s", loaded_map_name)
        return self.world
