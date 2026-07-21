"""生成并执行 D13 前车急刹小样本风险数据集。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from data_generation.parameter_sampler import RiskSamplingConfig, RiskSamplingError
from data_generation.risk_dataset_runner import (
    RiskDatasetRunnerError,
    check_carla_server,
    create_subprocess_executor,
    load_jobs,
    merge_jobs,
    prepare_jobs,
    run_jobs,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="运行D13急刹风险数据集小样本。")
    parser.add_argument("--sampling-config", type=Path, default=PROJECT_ROOT / "configs" / "risk_sampling.json")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        sampling = RiskSamplingConfig.from_json(args.sampling_config.resolve())
        dataset_root = PROJECT_ROOT / "results" / "datasets" / sampling.dataset_id
        dataset_root.mkdir(parents=True, exist_ok=True)
        log_path = dataset_root / "dataset.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
        )
        logger = logging.getLogger("risk_dataset")
        configured = prepare_jobs(PROJECT_ROOT, sampling, dataset_root)
        state_path = dataset_root / "state.json"
        jobs = merge_jobs(configured, load_jobs(state_path))
        if args.prepare_only:
            from data_generation.risk_dataset_runner import save_jobs
            save_jobs(jobs, state_path)
            logger.info("风险配置已生成: count=%d, path=%s", len(jobs), dataset_root / "generated_configs")
            return 0
        check_carla_server()
        run_jobs(
            jobs, sampling.dataset_id, PROJECT_ROOT,
            PROJECT_ROOT / "results" / "runs", state_path,
            PROJECT_ROOT / "datasets" / "scenario_risk_dataset.csv",
            create_subprocess_executor(PROJECT_ROOT, logger), logger,
        )
    except (RiskSamplingError, RiskDatasetRunnerError, OSError) as exc:
        logging.getLogger("risk_dataset").error("风险数据集任务失败: %s", exc)
        return 1
    completed = sum(job.status == "completed" for job in jobs)
    failed = sum(job.status == "infrastructure_failed" for job in jobs)
    logger.info("风险数据集结束: total=%d, completed=%d, infrastructure_failed=%d", len(jobs), completed, failed)
    return 0 if completed == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
