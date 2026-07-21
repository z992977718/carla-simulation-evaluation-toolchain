"""批量任务清单校验、配置扫描和随机种子展开。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from .worker_state import TaskRecord, WorkerStateError


BATCH_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class BatchManifest:
    batch_id: str
    config_directory: str
    config_pattern: str
    random_seeds: tuple[int, ...]
    timeout_seconds: float
    max_retries: int
    extra_tasks: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_json(cls, path: Path) -> "BatchManifest":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkerStateError(f"读取批量任务清单失败: {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise WorkerStateError("批量任务清单根节点必须是对象。")
        required = {
            "batch_id",
            "config_directory",
            "config_pattern",
            "random_seeds",
            "timeout_seconds",
            "max_retries",
        }
        missing = sorted(required - raw.keys())
        unknown = sorted(
            raw.keys() - required - {"extra_tasks"}
        )
        if missing:
            raise WorkerStateError(f"批量任务清单缺少字段: {', '.join(missing)}。")
        if unknown:
            raise WorkerStateError(f"批量任务清单包含未知字段: {', '.join(unknown)}。")
        batch_id = raw["batch_id"]
        if not isinstance(batch_id, str) or not BATCH_ID_PATTERN.fullmatch(batch_id):
            raise WorkerStateError("batch_id 只能包含字母、数字、点、下划线和短横线。")
        config_directory = raw["config_directory"]
        config_pattern = raw["config_pattern"]
        if not isinstance(config_directory, str) or not config_directory.strip():
            raise WorkerStateError("config_directory 必须是非空字符串。")
        if not isinstance(config_pattern, str) or not config_pattern.strip():
            raise WorkerStateError("config_pattern 必须是非空字符串。")
        seeds = raw["random_seeds"]
        if (
            not isinstance(seeds, list)
            or not seeds
            or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
            or any(seed < 0 or seed > 2_147_483_647 for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise WorkerStateError("random_seeds 必须是非空、不重复的有效整数列表。")
        timeout = raw["timeout_seconds"]
        retries = raw["max_retries"]
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise WorkerStateError("timeout_seconds 必须大于0。")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise WorkerStateError("max_retries 必须是非负整数。")
        extra = raw.get("extra_tasks", [])
        if not isinstance(extra, list) or any(not isinstance(item, dict) for item in extra):
            raise WorkerStateError("extra_tasks 必须是对象列表。")
        return cls(
            batch_id=batch_id,
            config_directory=config_directory,
            config_pattern=config_pattern,
            random_seeds=tuple(seeds),
            timeout_seconds=float(timeout),
            max_retries=retries,
            extra_tasks=tuple(extra),
        )


def build_batch_tasks(
    manifest: BatchManifest,
    project_root: Path,
    batch_directory: Path,
) -> list[TaskRecord]:
    """扫描配置并为每个随机种子生成独立配置与任务。"""
    project_root = Path(project_root).resolve()
    config_root = (project_root / manifest.config_directory).resolve()
    if not config_root.is_relative_to(project_root):
        raise WorkerStateError("config_directory 不允许指向项目目录之外。")
    if not config_root.is_dir():
        raise WorkerStateError(f"配置目录不存在: {config_root}")
    source_paths = sorted(path for path in config_root.glob(manifest.config_pattern) if path.is_file())
    if not source_paths:
        raise WorkerStateError(
            f"没有找到批量配置: directory={config_root}, pattern={manifest.config_pattern}"
        )

    generated_root = Path(batch_directory) / "generated_configs"
    generated_root.mkdir(parents=True, exist_ok=True)
    tasks: list[TaskRecord] = []
    for source in source_paths:
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkerStateError(f"读取待展开配置失败: {source}: {exc}") from exc
        if not isinstance(raw, dict):
            raise WorkerStateError(f"待展开配置根节点必须是对象: {source}")
        for seed in manifest.random_seeds:
            generated = generated_root / f"{source.stem}_seed_{seed}.json"
            content = dict(raw)
            content["random_seed"] = seed
            try:
                generated.write_text(
                    json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            except OSError as exc:
                raise WorkerStateError(f"写入批量场景配置失败: {generated}: {exc}") from exc
            tasks.append(
                TaskRecord(
                    task_id=f"{source.stem}-seed-{seed}",
                    config_path=str(generated.resolve().relative_to(project_root)),
                    timeout_seconds=manifest.timeout_seconds,
                    max_retries=manifest.max_retries,
                )
            )

    for index, item in enumerate(manifest.extra_tasks):
        try:
            task = TaskRecord(
                task_id=str(item["task_id"]),
                config_path=str(item["config_path"]),
                timeout_seconds=float(item.get("timeout_seconds", manifest.timeout_seconds)),
                max_retries=int(item.get("max_retries", manifest.max_retries)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkerStateError(f"extra_tasks[{index}] 无效: {exc}") from exc
        if not task.task_id.strip() or task.timeout_seconds <= 0 or task.max_retries < 0:
            raise WorkerStateError(f"extra_tasks[{index}] 的任务参数无效。")
        tasks.append(task)

    identifiers = [task.task_id for task in tasks]
    if len(set(identifiers)) != len(identifiers):
        raise WorkerStateError("批量任务 task_id 存在重复。")
    return tasks
