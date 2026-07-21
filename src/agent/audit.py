"""Agent 调用审计：原子写入trace、tool calls和evaluation。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Callable
import uuid

from .contracts import AgentToolError


SESSION_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise AgentToolError("audit_write_failed", f"写入Agent审计失败: {path}: {exc}") from exc


class AuditSession:
    def __init__(self, root: Path, session_id: str | None = None) -> None:
        if session_id is not None and not SESSION_PATTERN.fullmatch(session_id):
            raise AgentToolError("invalid_arguments", "session_id格式无效。")
        base_id = session_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        candidate = base_id
        root = Path(root)
        while (root / candidate).exists():
            candidate = f"{base_id}-{uuid.uuid4().hex[:6]}"
        self.session_id = candidate
        self.root = root / candidate
        self.root.mkdir(parents=True, exist_ok=False)
        self.calls: list[dict[str, Any]] = []
        self.trace: dict[str, Any] = {
            "session_id": self.session_id,
            "created_at_utc": _now(),
            "planner": "deterministic_evidence_grounded",
            "llm_used": False,
            "status": "running",
            "events": [],
        }
        self._flush()

    def _flush(self) -> None:
        _write_json(self.root / "agent_trace.json", self.trace)
        _write_json(self.root / "tool_calls.json", {"calls": self.calls})

    def event(self, event_type: str, details: dict[str, Any]) -> None:
        self.trace["events"].append({
            "timestamp_utc": _now(), "type": event_type, "details": details,
        })
        self._flush()

    def call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        operation: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        call_id = uuid.uuid4().hex
        started_at = _now()
        started = time.perf_counter()
        try:
            result = operation()
        except AgentToolError as exc:
            record = {
                "call_id": call_id, "tool_name": tool_name, "arguments": arguments,
                "started_at_utc": started_at, "duration_ms": (time.perf_counter() - started) * 1000.0,
                "status": "failed", "error": {"code": exc.code, "message": str(exc)},
                "artifact_refs": [],
            }
            self.calls.append(record)
            self._flush()
            raise
        except Exception as exc:
            wrapped = AgentToolError("execution_failed", f"{tool_name}执行失败: {exc}")
            self.calls.append({
                "call_id": call_id, "tool_name": tool_name, "arguments": arguments,
                "started_at_utc": started_at, "duration_ms": (time.perf_counter() - started) * 1000.0,
                "status": "failed", "error": {"code": wrapped.code, "message": str(wrapped)},
                "artifact_refs": [],
            })
            self._flush()
            raise wrapped from exc
        self.calls.append({
            "call_id": call_id, "tool_name": tool_name, "arguments": arguments,
            "started_at_utc": started_at, "duration_ms": (time.perf_counter() - started) * 1000.0,
            "status": "succeeded", "result": result,
            "artifact_refs": list(result.get("artifact_refs", [])),
        })
        self._flush()
        return result

    def complete(self, objective: str, conclusion: dict[str, Any]) -> None:
        self.trace.update({
            "status": "completed",
            "completed_at_utc": _now(),
            "objective": objective,
            "conclusion": conclusion,
            "tool_call_count": len(self.calls),
        })
        self._flush()

    def fail(self, objective: str, error: AgentToolError) -> None:
        self.trace.update({
            "status": "failed", "completed_at_utc": _now(), "objective": objective,
            "error": {"code": error.code, "message": str(error)},
            "tool_call_count": len(self.calls),
        })
        self._flush()

    def write_evaluation(self, evaluation: dict[str, Any]) -> Path:
        path = self.root / "agent_evaluation.json"
        _write_json(path, evaluation)
        return path
