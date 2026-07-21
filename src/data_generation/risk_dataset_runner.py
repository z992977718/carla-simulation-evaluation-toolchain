"""顺序执行急刹风险样本，并持续写入可恢复状态与数据集。"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
from typing import Any, Callable

from .dataset_builder import build_dataset_row, write_dataset
from .parameter_sampler import (
    RiskSamplingConfig,
    RiskSamplingError,
    sample_emergency_brake_configs,
    write_sampled_configs,
)


class RiskDatasetRunnerError(RuntimeError):
    """表示数据集执行或产物完整性失败。"""


@dataclass
class SampleJob:
    sample_id: str
    config_path: str
    weather_preset: str
    road_friction: float
    status: str = "pending"
    attempts: int = 0
    run_id: str | None = None
    return_code: int | None = None
    failure_reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SampleJob":
        return cls(**data)


SampleExecutor = Callable[[SampleJob, str], int]


def _read_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RiskDatasetRunnerError(f"读取JSON失败: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RiskDatasetRunnerError(f"JSON根节点必须是对象: {path}")
    return data


def save_jobs(jobs: list[SampleJob], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps({"jobs": [asdict(job) for job in jobs]}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_jobs(path: Path) -> list[SampleJob]:
    if not Path(path).exists():
        return []
    data = _read_object(path)
    try:
        jobs = [SampleJob.from_dict(item) for item in data["jobs"]]
    except (KeyError, TypeError) as exc:
        raise RiskDatasetRunnerError(f"样本状态格式无效: {path}: {exc}") from exc
    for job in jobs:
        if job.status == "running":
            job.status = "pending"
            job.failure_reason = "上次执行中断，等待重新运行。"
    return jobs


def prepare_jobs(
    project_root: Path,
    sampling: RiskSamplingConfig,
    dataset_root: Path,
) -> list[SampleJob]:
    base_path = (Path(project_root) / sampling.base_config_path).resolve()
    base = _read_object(base_path)
    samples = sample_emergency_brake_configs(sampling, base)
    manifest = write_sampled_configs(sampling, samples, Path(dataset_root) / "generated_configs")
    return [
        SampleJob(
            sample_id=item["sample_id"],
            config_path=str(Path(item["config_path"]).resolve().relative_to(Path(project_root).resolve())),
            weather_preset=item["weather_preset"],
            road_friction=item["road_friction"],
        )
        for item in manifest
    ]


def merge_jobs(configured: list[SampleJob], existing: list[SampleJob]) -> list[SampleJob]:
    previous = {job.sample_id: job for job in existing}
    merged: list[SampleJob] = []
    for spec in configured:
        old = previous.get(spec.sample_id)
        if old is None:
            merged.append(spec)
            continue
        old.config_path = spec.config_path
        old.weather_preset = spec.weather_preset
        old.road_friction = spec.road_friction
        merged.append(old)
    return merged


def collect_rows(
    jobs: list[SampleJob],
    dataset_id: str,
    project_root: Path,
    runs_root: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for job in jobs:
        if job.status != "completed" or not job.run_id:
            continue
        run_root = Path(runs_root) / job.run_id
        config = _read_object(Path(project_root) / job.config_path)
        metadata = _read_object(run_root / "metadata.json")
        metrics = _read_object(run_root / "metrics.json")
        rows.append(build_dataset_row(
            dataset_id, job.sample_id, job.run_id, config, metadata, metrics,
            job.weather_preset, job.road_friction,
        ))
    return rows


def validate_run_artifacts(run_root: Path) -> tuple[bool, str | None]:
    metadata_path, metrics_path = run_root / "metadata.json", run_root / "metrics.json"
    if not metadata_path.exists() or not metrics_path.exists():
        return False, "run 缺少 metadata.json 或 metrics.json。"
    try:
        metadata = _read_object(metadata_path)
    except RiskDatasetRunnerError as exc:
        return False, str(exc)
    if metadata.get("actor_cleanup_verified") is not True:
        return False, "Actor清理未通过。"
    if metadata.get("simulation_settings_restored") is not True:
        return False, "同步设置恢复未通过。"
    return True, None


def create_subprocess_executor(
    project_root: Path,
    logger: logging.Logger,
    timeout_seconds: float = 120.0,
) -> SampleExecutor:
    def execute(job: SampleJob, run_id: str) -> int:
        command = [
            sys.executable, str(Path(project_root) / "src" / "run_scenario.py"),
            "--config", str(Path(project_root) / job.config_path),
            "--run-id", run_id,
        ]
        completed = subprocess.run(
            command,
            cwd=project_root,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        if completed.stdout:
            logger.debug("样本 %s stdout:\n%s", job.sample_id, completed.stdout)
        if completed.stderr:
            logger.debug("样本 %s stderr:\n%s", job.sample_id, completed.stderr)
        if completed.returncode != 0:
            logger.warning(
                "样本场景以非零码结束并保留为风险数据: sample_id=%s, return_code=%d, 详情见对应run.log。",
                job.sample_id,
                completed.returncode,
            )
        return completed.returncode
    return execute


def check_carla_server(host: str = "127.0.0.1", port: int = 2000) -> None:
    try:
        with socket.create_connection((host, port), timeout=3.0):
            return
    except OSError as exc:
        raise RiskDatasetRunnerError(f"CARLA Server不可用: {host}:{port}: {exc}") from exc


def run_jobs(
    jobs: list[SampleJob],
    dataset_id: str,
    project_root: Path,
    runs_root: Path,
    state_path: Path,
    dataset_path: Path,
    executor: SampleExecutor,
    logger: logging.Logger,
) -> None:
    normalized_id = dataset_id.replace("-", "_").replace(".", "_")
    save_jobs(jobs, state_path)
    for job in jobs:
        if job.status == "completed":
            logger.info("跳过已完成风险样本: %s, run_id=%s", job.sample_id, job.run_id)
            continue
        sample_token = job.sample_id.replace("-", "_")
        while True:
            job.attempts += 1
            candidate_run_id = (
                f"risk_{normalized_id}_{sample_token}_a{job.attempts}"
            )
            if not (Path(runs_root) / candidate_run_id).exists():
                break
            logger.warning(
                "run_id 已存在，跳过以避免误读历史产物: run_id=%s",
                candidate_run_id,
            )
        job.status = "running"
        job.run_id = candidate_run_id
        save_jobs(jobs, state_path)
        logger.info("开始风险样本: sample_id=%s, run_id=%s", job.sample_id, job.run_id)
        try:
            job.return_code = executor(job, job.run_id)
            valid, reason = validate_run_artifacts(Path(runs_root) / job.run_id)
        except (OSError, subprocess.TimeoutExpired, RiskDatasetRunnerError) as exc:
            valid, reason = False, str(exc)
        if valid:
            job.status = "completed"
            job.failure_reason = None
            logger.info(
                "风险样本产物有效: sample_id=%s, scenario_return_code=%s",
                job.sample_id, job.return_code,
            )
        else:
            job.status = "infrastructure_failed"
            job.failure_reason = reason
            logger.error("风险样本基础设施失败: sample_id=%s, reason=%s", job.sample_id, reason)
        save_jobs(jobs, state_path)
        write_dataset(collect_rows(jobs, dataset_id, project_root, runs_root), dataset_path)

    write_dataset(collect_rows(jobs, dataset_id, project_root, runs_root), dataset_path)
