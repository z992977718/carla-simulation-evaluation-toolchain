"""EventRecorder 测试。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from core.event_recorder import EventRecorder, EventRecorderError


class EventRecorderTest(unittest.TestCase):
    def test_empty_and_sensor_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.json"
            recorder = EventRecorder(path)
            self.assertEqual(recorder.write(), 0)
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["events"],
                [],
            )
            recorder.record_collision(
                SimpleNamespace(
                    frame=1,
                    other_actor=SimpleNamespace(id=8, type_id="vehicle.test"),
                    normal_impulse=SimpleNamespace(x=1.0, y=2.0, z=3.0),
                )
            )
            recorder.record_lane_invasion(
                SimpleNamespace(
                    frame=2,
                    crossed_lane_markings=[SimpleNamespace(type="Solid")],
                )
            )
            recorder.write()
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["counts"], {
                "collision": 1,
                "lane_invasion": 1,
                "total": 2,
            })

    def test_event_counts_and_unknown_type(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = EventRecorder(Path(directory) / "events.json")
            recorder.record_collision(
                SimpleNamespace(
                    frame=1,
                    other_actor=SimpleNamespace(id=8, type_id="vehicle.test"),
                    normal_impulse=SimpleNamespace(x=1.0, y=2.0, z=3.0),
                )
            )
            recorder.record_lane_invasion(
                SimpleNamespace(
                    frame=2,
                    crossed_lane_markings=[SimpleNamespace(type="Solid")],
                )
            )
            self.assertEqual(recorder.count(), 2)
            self.assertEqual(recorder.count("collision"), 1)
            self.assertEqual(recorder.count("lane_invasion"), 1)
            with self.assertRaisesRegex(EventRecorderError, "不支持"):
                recorder.count("unknown")


if __name__ == "__main__":
    unittest.main()
