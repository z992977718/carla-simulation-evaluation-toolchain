"""生成 D12 Markdown 批量评测报告。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from core.reporting import generate_evaluation_report
from core.worker_state import WorkerStateError


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="从真实批次产物生成 Markdown 报告。")
    parser.add_argument(
        "--state",
        type=Path,
        default=PROJECT_ROOT / "results" / "batches" / "d12-core-scenes" / "worker_state.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "reports" / "evaluation_report.md",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        result = generate_evaluation_report(
            args.state.resolve(),
            PROJECT_ROOT / "results" / "runs",
            args.output.resolve(),
            PROJECT_ROOT / "requirements.txt",
        )
    except WorkerStateError as exc:
        logging.error("生成评测报告失败: %s", exc)
        return 1
    logging.info(
        "评测报告已生成: path=%s, tasks=%d, runs=%d, warnings=%d",
        args.output.resolve(), result["task_count"], result["run_count"], len(result["warnings"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
