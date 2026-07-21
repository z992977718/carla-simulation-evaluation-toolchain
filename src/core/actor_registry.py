"""登记并清理当前仿真任务创建的 CARLA Actor。"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any


@dataclass
class _ActorRecord:
    """保存一个 Actor 的清理信息。"""

    name: str
    actor: Any
    autopilot_enabled: bool = False
    stop_before_destroy: bool = False


class ActorRegistry:
    """统一登记、关闭控制并逆序销毁 Actor。"""

    def __init__(
        self,
        traffic_manager_port: int,
        logger: logging.Logger | None = None,
    ) -> None:
        self._traffic_manager_port = traffic_manager_port
        self._logger = logger or logging.getLogger(__name__)
        self._records: list[_ActorRecord] = []

    @property
    def registered_count(self) -> int:
        """返回当前仍由 Registry 管理的 Actor 数量。"""
        return len(self._records)

    def register(
        self,
        name: str,
        actor: Any,
        stop_before_destroy: bool = False,
    ) -> Any:
        """登记一个已经成功创建的 Actor，并返回原 Actor。"""
        if actor is None:
            raise ValueError(f"不能登记空 Actor，name={name!r}。")
        if self._find_record(actor) is not None:
            actor_id = getattr(actor, "id", "unknown")
            raise ValueError(
                f"Actor 已经登记，name={name!r}, id={actor_id}。"
            )

        record = _ActorRecord(
            name=name,
            actor=actor,
            stop_before_destroy=stop_before_destroy,
        )
        self._records.append(record)
        self._logger.info(
            "%s Actor 已登记，id=%s，当前登记数量=%d。",
            name,
            getattr(actor, "id", "unknown"),
            self.registered_count,
        )
        return actor

    def mark_autopilot_enabled(self, actor: Any) -> None:
        """标记 Actor 已启用 autopilot，需要在清理时关闭。"""
        record = self._find_record(actor)
        if record is None:
            actor_id = getattr(actor, "id", "unknown")
            raise ValueError(
                f"无法标记未登记 Actor 的 autopilot，id={actor_id}。"
            )
        record.autopilot_enabled = True

    def cleanup(self) -> bool:
        """逆序关闭 autopilot 和销毁 Actor，并返回是否全部成功。"""
        cleanup_succeeded = True
        cleanup_count = self.registered_count

        for record in reversed(self._records):
            if record.stop_before_destroy:
                try:
                    record.actor.stop()
                except Exception as exc:
                    self._logger.error(
                        "停止%s监听失败，id=%s，原因: %s",
                        record.name,
                        getattr(record.actor, "id", "unknown"),
                        exc,
                    )
                    cleanup_succeeded = False

        for record in reversed(self._records):
            if record.autopilot_enabled:
                if self._disable_autopilot(record):
                    record.autopilot_enabled = False
                else:
                    cleanup_succeeded = False

        for record in reversed(self._records):
            if not self._destroy_actor(record):
                cleanup_succeeded = False

        remaining_records: list[_ActorRecord] = []
        for record in self._records:
            try:
                actor_is_alive = bool(record.actor.is_alive)
            except Exception as exc:
                self._logger.error(
                    "%s Actor 存活状态检查失败，id=%s，原因: %s",
                    record.name,
                    getattr(record.actor, "id", "unknown"),
                    exc,
                )
                cleanup_succeeded = False
                remaining_records.append(record)
                continue

            if actor_is_alive:
                self._logger.error(
                    "%s Actor 句柄仍处于存活状态，id=%s。",
                    record.name,
                    getattr(record.actor, "id", "unknown"),
                )
                cleanup_succeeded = False
                remaining_records.append(record)

        self._records = remaining_records
        if not remaining_records:
            self._logger.info(
                "ActorRegistry 清理检查通过，%d 个 Actor 句柄均已失效。",
                cleanup_count,
            )
        else:
            self._logger.error(
                "ActorRegistry 清理未完成，仍有 %d 个 Actor 待清理。",
                len(remaining_records),
            )

        return cleanup_succeeded

    def _find_record(self, actor: Any) -> _ActorRecord | None:
        """按对象身份查找已经登记的 Actor。"""
        for record in self._records:
            if record.actor is actor:
                return record
        return None

    def _disable_autopilot(self, record: _ActorRecord) -> bool:
        """关闭单个 Actor 的 autopilot。"""
        actor_id = getattr(record.actor, "id", "unknown")
        self._logger.info(
            "正在关闭%s autopilot，id=%s...",
            record.name,
            actor_id,
        )
        try:
            record.actor.set_autopilot(
                False,
                self._traffic_manager_port,
            )
        except Exception as exc:
            self._logger.error(
                "关闭%s autopilot 失败，id=%s，原因: %s",
                record.name,
                actor_id,
                exc,
            )
            return False

        self._logger.info(
            "%s autopilot 已关闭，id=%s。",
            record.name,
            actor_id,
        )
        return True

    def _destroy_actor(self, record: _ActorRecord) -> bool:
        """销毁单个 Actor。"""
        actor_id = getattr(record.actor, "id", "unknown")
        self._logger.info(
            "正在销毁%s Actor，id=%s...",
            record.name,
            actor_id,
        )
        try:
            destroyed = record.actor.destroy()
        except Exception as exc:
            self._logger.error(
                "%s Actor 销毁失败，id=%s，原因: %s",
                record.name,
                actor_id,
                exc,
            )
            return False

        if not destroyed:
            self._logger.error(
                "CARLA 未确认%s Actor 已销毁，id=%s。",
                record.name,
                actor_id,
            )
            return False

        self._logger.info(
            "%s Actor 已销毁，id=%s。",
            record.name,
            actor_id,
        )
        return True
