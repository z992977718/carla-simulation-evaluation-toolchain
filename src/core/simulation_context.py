"""管理 CARLA World 和 Traffic Manager 的同步模式生命周期。"""

from __future__ import annotations

import logging
from typing import Any


class SimulationContextError(RuntimeError):
    """表示同步模式启用或恢复失败。"""


class SimulationContext:
    """保存、启用并恢复 CARLA 仿真同步设置。"""

    def __init__(
        self,
        world: Any,
        traffic_manager: Any,
        fixed_delta_seconds: float,
        random_seed: int,
        logger: logging.Logger | None = None,
    ) -> None:
        self._world = world
        self._traffic_manager = traffic_manager
        self._fixed_delta_seconds = fixed_delta_seconds
        self._random_seed = random_seed
        self._logger = logger or logging.getLogger(__name__)
        self._original_world_settings: Any | None = None
        self._world_settings_changed = False
        self._traffic_manager_sync_enabled = False
        self.restore_succeeded: bool | None = None

    @property
    def enabled(self) -> bool:
        """返回同步设置是否已经完整启用。"""
        return (
            self._world_settings_changed
            and self._traffic_manager_sync_enabled
        )

    def enable(self) -> None:
        """保存原设置并启用固定时间步同步模式。"""
        if (
            self._world_settings_changed
            or self._traffic_manager_sync_enabled
        ):
            if self.enabled:
                raise SimulationContextError(
                    "同步仿真上下文已经启用。"
                )
            raise SimulationContextError(
                "同步仿真上下文尚未完全恢复，不能再次启用。"
            )

        self._original_world_settings = self._world.get_settings()
        self._logger.info(
            "已保存原始 World Settings: synchronous_mode=%s, "
            "fixed_delta_seconds=%s。",
            self._original_world_settings.synchronous_mode,
            self._original_world_settings.fixed_delta_seconds,
        )

        if self._original_world_settings.synchronous_mode:
            self._logger.error(
                "当前 World 已处于同步模式。为避免接管其他同步客户端，"
                "拒绝启用新的 SimulationContext。"
            )
            raise SimulationContextError(
                "当前 World 已处于同步模式，请先恢复异步模式或重启 Server。"
            )

        try:
            synchronous_settings = self._world.get_settings()
            synchronous_settings.synchronous_mode = True
            synchronous_settings.fixed_delta_seconds = (
                self._fixed_delta_seconds
            )
            self._logger.info(
                "正在应用同步模式: fixed_delta_seconds=%.3f...",
                self._fixed_delta_seconds,
            )
            self._world.apply_settings(synchronous_settings)
            self._world_settings_changed = True
            self._logger.info("CARLA World 同步模式已启用。")

            self._traffic_manager.set_synchronous_mode(True)
            self._traffic_manager_sync_enabled = True
            self._traffic_manager.set_random_device_seed(self._random_seed)
            self._logger.info(
                "Traffic Manager 同步模式已启用: seed=%d。",
                self._random_seed,
            )
        except Exception:
            self._logger.error(
                "同步设置启用失败，正在回滚已经修改的仿真设置。"
            )
            rollback_succeeded = self.restore()
            if not rollback_succeeded:
                self._logger.error(
                    "同步设置启用失败后的自动回滚未全部成功。"
                )
            raise

    def restore(self) -> bool:
        """恢复 Traffic Manager 和 World 原始设置。"""
        restore_succeeded = True

        if self._traffic_manager_sync_enabled:
            self._logger.info("正在恢复 Traffic Manager 异步模式...")
            try:
                self._traffic_manager.set_synchronous_mode(False)
            except Exception as exc:
                self._logger.error(
                    "恢复 Traffic Manager 异步模式失败: %s",
                    exc,
                )
                restore_succeeded = False
            else:
                self._traffic_manager_sync_enabled = False
                self._logger.info("Traffic Manager 已恢复为异步模式。")

        if (
            self._world_settings_changed
            and self._original_world_settings is not None
        ):
            self._logger.info("正在恢复原始 CARLA World Settings...")
            try:
                self._world.apply_settings(
                    self._original_world_settings
                )
            except Exception as exc:
                self._logger.error(
                    "恢复原始 World Settings 失败: %s",
                    exc,
                )
                restore_succeeded = False
            else:
                self._world_settings_changed = False
                self._logger.info(
                    "原始 World Settings 已恢复: synchronous_mode=%s, "
                    "fixed_delta_seconds=%s。",
                    self._original_world_settings.synchronous_mode,
                    self._original_world_settings.fixed_delta_seconds,
                )

        self.restore_succeeded = restore_succeeded
        return restore_succeeded

    def __enter__(self) -> SimulationContext:
        """启用同步模式并返回当前上下文。"""
        self.enable()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: Any,
    ) -> bool:
        """退出上下文时恢复设置，并保留业务代码原始异常。"""
        restore_succeeded = self.restore()
        if not restore_succeeded and exception_type is None:
            raise SimulationContextError(
                "SimulationContext 退出时未能恢复全部仿真设置。"
            )
        return False
