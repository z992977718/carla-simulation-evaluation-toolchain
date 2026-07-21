"""批量任务 summary.csv 测试。"""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from core.batch_summary import SUMMARY_FIELDS, write_batch_summary
from core.worker_state import TaskRecord


class BatchSummaryTest(unittest.TestCase):
    def test_writes_one_utf8_row_per_task(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            succeeded = TaskRecord("成功任务", "ok.json", 10.0)
            succeeded.start()
            succeeded.succeed("run-1", {})
            failed = TaskRecord("bad", "bad.json", 10.0)
            failed.start()
            failed.fail("execution", "配置无效", {})
            output = Path(directory) / "summary.csv"

            write_batch_summary([succeeded, failed], output)

            with output.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
            self.assertEqual(tuple(reader.fieldnames or ()), SUMMARY_FIELDS)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["task_id"], "成功任务")
            self.assertEqual(rows[0]["run_id"], "run-1")
            self.assertEqual(rows[1]["failure_stage"], "execution")
            self.assertEqual(rows[1]["failure_reason"], "配置无效")

    def test_replaces_existing_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "summary.csv"
            output.write_text("old", encoding="utf-8")
            write_batch_summary([], output)
            self.assertEqual(
                output.read_text(encoding="utf-8").strip(),
                ",".join(SUMMARY_FIELDS),
            )
            self.assertFalse(output.with_suffix(".csv.tmp").exists())


if __name__ == "__main__":
    unittest.main()
