"""从多个真实小样本状态重建并合并风险数据集。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from data_generation.dataset_builder import write_dataset
from data_generation.risk_dataset_runner import (
    RiskDatasetRunnerError,
    collect_rows,
    load_jobs,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="合并多个可追溯风险小样本。")
    parser.add_argument("--state", type=Path, action="append", required=True)
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "datasets" / "scenario_risk_dataset.csv",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    rows = []
    try:
        for state in args.state:
            state = state.resolve()
            dataset_id = state.parent.name
            jobs = load_jobs(state)
            dataset_rows = collect_rows(
                jobs, dataset_id, PROJECT_ROOT,
                PROJECT_ROOT / "results" / "runs",
            )
            logging.info("已读取数据集: dataset_id=%s, rows=%d", dataset_id, len(dataset_rows))
            rows.extend(dataset_rows)
        if len({row["run_id"] for row in rows}) != len(rows):
            raise RiskDatasetRunnerError("合并数据集包含重复run_id。")
        write_dataset(rows, args.output.resolve())
    except (OSError, RiskDatasetRunnerError) as exc:
        logging.error("合并风险数据集失败: %s", exc)
        return 1
    logging.info("风险数据集合并完成: rows=%d, output=%s", len(rows), args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
