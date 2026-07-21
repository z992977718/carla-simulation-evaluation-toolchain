"""RunSession 单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.run_session import RunSession, RunSessionError


class RunSessionTest(unittest.TestCase):
    """验证 run_id、目录和 metadata 写入行为。"""

    def test_create_generates_unique_run_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "runs"

            first_session = RunSession.create(
                output_root=output_root,
                scenario_name="basic_scenario",
            )
            second_session = RunSession.create(
                output_root=output_root,
                scenario_name="basic_scenario",
            )

            self.assertNotEqual(
                first_session.run_id,
                second_session.run_id,
            )
            self.assertRegex(
                first_session.run_id,
                r"^\d{8}T\d{12}Z_[0-9a-f]{8}$",
            )
            self.assertTrue(first_session.metadata_path.is_file())
            self.assertTrue(second_session.metadata_path.is_file())

    def test_create_writes_utf8_metadata_and_reserved_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            session = RunSession.create(
                output_root=Path(temporary_directory),
                scenario_name="基础双车场景",
                initial_metadata={
                    "map": "Town01",
                    "status": "should_be_overridden",
                    "run_id": "should_be_overridden",
                },
                run_id="test_run_001",
            )

            metadata = json.loads(
                session.metadata_path.read_text(encoding="utf-8")
            )

            self.assertEqual(metadata["run_id"], "test_run_001")
            self.assertEqual(metadata["scenario_name"], "基础双车场景")
            self.assertEqual(metadata["status"], "created")
            self.assertEqual(metadata["map"], "Town01")
            self.assertTrue(metadata["created_at_utc"].endswith("Z"))

    def test_update_metadata_replaces_file_and_keeps_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            session = RunSession.create(
                output_root=Path(temporary_directory),
                scenario_name="basic_scenario",
                run_id="update_test",
            )

            session.update_metadata(
                status="succeeded",
                movement_m=57.41,
                run_id="attempted_override",
            )
            metadata = json.loads(
                session.metadata_path.read_text(encoding="utf-8")
            )

            self.assertEqual(metadata["run_id"], "update_test")
            self.assertEqual(metadata["status"], "succeeded")
            self.assertEqual(metadata["movement_m"], 57.41)
            self.assertFalse(
                (session.run_directory / ".metadata.json.tmp").exists()
            )

    def test_existing_run_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            RunSession.create(
                output_root=output_root,
                scenario_name="first",
                run_id="duplicate_run",
            )

            with self.assertRaisesRegex(
                RunSessionError,
                "运行目录已经存在",
            ):
                RunSession.create(
                    output_root=output_root,
                    scenario_name="second",
                    run_id="duplicate_run",
                )

    def test_invalid_run_id_and_unserializable_metadata_are_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            with self.assertRaisesRegex(ValueError, "run_id"):
                RunSession.create(
                    output_root=output_root,
                    scenario_name="unsafe",
                    run_id="../outside",
                )

            session = RunSession.create(
                output_root=output_root,
                scenario_name="serialization",
                run_id="serialization_test",
            )
            original_text = session.metadata_path.read_text(
                encoding="utf-8"
            )

            with self.assertRaisesRegex(
                RunSessionError,
                "无法序列化",
            ):
                session.update_metadata(invalid_value=object())

            self.assertEqual(
                session.metadata_path.read_text(encoding="utf-8"),
                original_text,
            )


if __name__ == "__main__":
    unittest.main()
