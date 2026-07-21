"""创建可追溯的单次运行目录和 metadata.json。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Mapping
import uuid


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class RunSessionError(RuntimeError):
    """表示运行目录或 metadata 写入失败。"""


class RunSession:
    """管理一个 run_id 对应的运行目录和 metadata。"""

    def __init__(
        self,
        run_id: str,
        run_directory: Path,
        metadata: dict[str, Any],
    ) -> None:
        self._run_id = run_id
        self._run_directory = run_directory
        self._metadata = metadata

    @classmethod
    def create(
        cls,
        output_root: Path,
        scenario_name: str,
        initial_metadata: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunSession:
        """创建唯一运行目录并写入初始 metadata.json。"""
        normalized_scenario_name = scenario_name.strip()
        if not normalized_scenario_name:
            raise ValueError("scenario_name 不能为空。")

        created_at_utc = cls._utc_timestamp()
        selected_run_id = run_id or cls._generate_run_id()
        cls._validate_run_id(selected_run_id)

        metadata = dict(initial_metadata or {})
        metadata.update(
            {
                "run_id": selected_run_id,
                "scenario_name": normalized_scenario_name,
                "status": "created",
                "created_at_utc": created_at_utc,
                "updated_at_utc": created_at_utc,
            }
        )
        metadata_text = cls._serialize_metadata(metadata)

        output_root = Path(output_root)
        run_directory = output_root / selected_run_id
        try:
            run_directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise RunSessionError(
                f"运行目录已经存在，run_id={selected_run_id}, "
                f"path={run_directory}。"
            ) from exc
        except OSError as exc:
            raise RunSessionError(
                f"创建运行目录失败，path={run_directory}，原因: {exc}"
            ) from exc

        session = cls(
            run_id=selected_run_id,
            run_directory=run_directory,
            metadata=metadata,
        )
        session._write_metadata_text(metadata_text)
        return session

    @property
    def run_id(self) -> str:
        """返回当前运行 ID。"""
        return self._run_id

    @property
    def run_directory(self) -> Path:
        """返回当前运行目录。"""
        return self._run_directory

    @property
    def metadata_path(self) -> Path:
        """返回 metadata.json 路径。"""
        return self._run_directory / "metadata.json"

    @property
    def metadata(self) -> dict[str, Any]:
        """返回 metadata 的浅拷贝。"""
        return dict(self._metadata)

    def update_metadata(self, **fields: Any) -> None:
        """更新 metadata，并以临时文件替换方式写入磁盘。"""
        updated_metadata = dict(self._metadata)
        updated_metadata.update(fields)
        updated_metadata["run_id"] = self._run_id
        updated_metadata["updated_at_utc"] = self._utc_timestamp()
        metadata_text = self._serialize_metadata(updated_metadata)
        self._write_metadata_text(metadata_text)
        self._metadata = updated_metadata

    def _write_metadata_text(self, metadata_text: str) -> None:
        """将已经序列化的 metadata 原子写入运行目录。"""
        temporary_path = self._run_directory / ".metadata.json.tmp"
        try:
            temporary_path.write_text(metadata_text, encoding="utf-8")
            temporary_path.replace(self.metadata_path)
        except OSError as exc:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise RunSessionError(
                f"写入 metadata 失败，path={self.metadata_path}，"
                f"原因: {exc}"
            ) from exc

    @staticmethod
    def _generate_run_id() -> str:
        """生成按 UTC 时间可排序且低碰撞的 run_id。"""
        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S%fZ"
        )
        return f"{timestamp}_{uuid.uuid4().hex[:8]}"

    @staticmethod
    def _validate_run_id(run_id: str) -> None:
        """拒绝可能逃逸输出目录的 run_id。"""
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(
                "run_id 只能包含字母、数字、下划线、连字符和点，"
                "且必须以字母或数字开头。"
            )

    @staticmethod
    def _serialize_metadata(metadata: Mapping[str, Any]) -> str:
        """将 metadata 序列化为 UTF-8 JSON 文本。"""
        try:
            return (
                json.dumps(
                    metadata,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
        except (TypeError, ValueError) as exc:
            raise RunSessionError(
                f"metadata 无法序列化为 JSON。原因: {exc}"
            ) from exc

    @staticmethod
    def _utc_timestamp() -> str:
        """返回 ISO 8601 UTC 时间。"""
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
