"""线程安全记录 CARLA 传感器事件并写入 events.json。"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any


class EventRecorderError(RuntimeError):
    """表示事件文件写入失败。"""


class EventRecorder:
    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record_collision(self, event: Any) -> None:
        impulse = event.normal_impulse
        self._append(
            {
                "type": "collision",
                "frame": event.frame,
                "other_actor_id": getattr(event.other_actor, "id", None),
                "other_actor_type": getattr(
                    event.other_actor, "type_id", None
                ),
                "impulse": {
                    "x": impulse.x,
                    "y": impulse.y,
                    "z": impulse.z,
                },
            }
        )

    def record_lane_invasion(self, event: Any) -> None:
        markings = [
            str(marking.type) for marking in event.crossed_lane_markings
        ]
        self._append(
            {
                "type": "lane_invasion",
                "frame": event.frame,
                "crossed_lane_markings": markings,
            }
        )

    def write(self) -> int:
        with self._lock:
            events = list(self._events)
        payload = {
            "events": events,
            "counts": {
                "collision": sum(
                    event["type"] == "collision" for event in events
                ),
                "lane_invasion": sum(
                    event["type"] == "lane_invasion" for event in events
                ),
                "total": len(events),
            },
        }
        try:
            self.output_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            raise EventRecorderError(
                f"写入事件文件失败: {exc}"
            ) from exc
        return len(events)

    def count(self, event_type: str | None = None) -> int:
        """线程安全返回全部事件数或指定类型事件数。"""
        if event_type is not None and event_type not in {
            "collision",
            "lane_invasion",
        }:
            raise EventRecorderError(f"不支持的事件类型：{event_type}。")
        with self._lock:
            if event_type is None:
                return len(self._events)
            return sum(
                event["type"] == event_type for event in self._events
            )

    def _append(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(event)
