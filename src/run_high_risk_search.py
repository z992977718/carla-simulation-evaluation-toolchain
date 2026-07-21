"""执行 D13 模型引导高风险搜索和 CARLA 回灌。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import logging
from pathlib import Path

from data_generation.risk_dataset_runner import (
    SampleJob, check_carla_server, create_subprocess_executor,
    load_jobs, merge_jobs, run_jobs, save_jobs,
)
from search.high_risk_search import (
    HighRiskSearchError, build_validation_summary, load_manifest, prepare_search,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="执行模型引导高风险场景搜索。")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--candidate-count", type=int, default=1000)
    parser.add_argument("--selection-count", type=int, default=3)
    args = parser.parse_args()
    output_root = PROJECT_ROOT / "results" / "search" / "d13_high_risk"
    output_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output_root / "search.log", encoding="utf-8")],
    )
    logger = logging.getLogger("high_risk_search")
    try:
        manifest = prepare_search(
            PROJECT_ROOT, PROJECT_ROOT / "configs" / "risk_sampling.json",
            PROJECT_ROOT / "models" / "risk_model.onnx", output_root,
            args.candidate_count, args.selection_count,
        )
        jobs = [
            SampleJob(
                item["candidate_id"], item["config_path"], "Town01-default", 1.0,
            )
            for item in manifest
        ]
        state_path = output_root / "state.json"
        jobs = merge_jobs(jobs, load_jobs(state_path))
        save_jobs(jobs, state_path)
        logger.info(
            "候选搜索完成: virtual=%d, model_guided=%d, random_baseline=%d",
            args.candidate_count, args.selection_count, args.selection_count,
        )
        if args.prepare_only:
            return 0
        check_carla_server()
        validation_dataset = output_root / "validation_dataset.csv"
        run_jobs(
            jobs, "d13-search-validation", PROJECT_ROOT,
            PROJECT_ROOT / "results" / "runs", state_path, validation_dataset,
            create_subprocess_executor(PROJECT_ROOT, logger), logger,
        )
        summary = build_validation_summary(
            load_manifest(output_root / "manifest.json"),
            {job.sample_id: asdict(job) for job in jobs},
            PROJECT_ROOT / "results" / "runs",
            output_root / "high_risk_scenarios.csv",
            output_root / "summary.json",
        )
    except Exception as exc:
        logger.error("高风险搜索失败: %s", exc)
        return 1
    logger.info("CARLA 回灌完成: completed=%d/%d", summary["completed_count"], summary["selected_count"])
    return 0 if summary["completed_count"] == summary["selected_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
