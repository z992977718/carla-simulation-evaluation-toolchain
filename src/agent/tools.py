"""D14真实平台工具实现，不包含LLM或虚构数据源。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from core.batch_config import BatchManifest
from core.driving_scenario import DrivingScenarioConfig, DrivingScenarioError

from .contracts import AgentToolError, validate_tool_arguments


ProcessLauncher = Callable[[list[str], Path], Any]


def _launch_process(command: list[str], cwd: Path) -> subprocess.Popen[bytes]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AgentToolError("not_found", f"读取文件失败: {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise AgentToolError("data_invalid", f"JSON格式无效: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AgentToolError("data_invalid", f"JSON根节点必须是对象: {path}")
    return value


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


class PlatformTools:
    def __init__(
        self,
        project_root: Path,
        report_root: Path | None = None,
        service_url: str = "http://127.0.0.1:8080",
        opener: Callable[..., Any] = urlopen,
        process_launcher: ProcessLauncher = _launch_process,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.runs_root = self.project_root / "results" / "runs"
        self.report_root = Path(report_root).resolve() if report_root else self.project_root / "results" / "agent" / "reports"
        self.service_url = service_url.rstrip("/")
        self.opener = opener
        self.process_launcher = process_launcher
        self.logger = logging.getLogger("agent.tools")

    def execute(self, tool_name: str, arguments: object) -> dict[str, Any]:
        validated = validate_tool_arguments(tool_name, arguments)
        operation = getattr(self, f"_{tool_name}", None)
        if operation is None:
            raise AgentToolError("unknown_tool", f"工具未实现: {tool_name}")
        result = operation(validated)
        if not isinstance(result, dict):
            raise AgentToolError("data_invalid", f"{tool_name}返回值不是对象。")
        return result

    def _project_path(self, value: str, *, must_exist: bool = True) -> Path:
        path = (self.project_root / value).resolve()
        if not path.is_relative_to(self.project_root):
            raise AgentToolError("invalid_arguments", "路径不允许指向项目目录之外。")
        if must_exist and not path.exists():
            raise AgentToolError("not_found", f"项目文件不存在: {value}")
        return path

    def _run_directory(self, run_id: str) -> Path:
        path = (self.runs_root / run_id).resolve()
        if not path.is_relative_to(self.runs_root) or not path.is_dir():
            raise AgentToolError("not_found", f"run目录不存在: {run_id}")
        return path

    def _http_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.service_url + path, data=body, method=method,
            headers={"Content-Type": "application/json; charset=utf-8"},
        )
        try:
            with self.opener(request, timeout=5.0) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                details = exc.read().decode("utf-8")
            except Exception:
                details = str(exc)
            raise AgentToolError("service_error", f"平台服务返回HTTP {exc.code}: {details}") from exc
        except (URLError, OSError) as exc:
            raise AgentToolError(
                "service_unavailable", f"本地仿真服务不可用，请先启动src/service_api.py: {exc}"
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AgentToolError("data_invalid", f"平台服务返回无效JSON: {exc}") from exc
        if not isinstance(result, dict):
            raise AgentToolError("data_invalid", "平台服务响应根节点不是对象。")
        return result

    def _submit_scenario(self, args: dict[str, Any]) -> dict[str, Any]:
        config = self._project_path(args["config_path"])
        try:
            DrivingScenarioConfig.from_json(config)
        except DrivingScenarioError as exc:
            raise AgentToolError("invalid_arguments", f"场景配置无效: {exc}") from exc
        result = self._http_json("POST", "/runs", {"config_path": _relative(config, self.project_root)})
        run_id = result.get("run_id")
        if not isinstance(run_id, str):
            raise AgentToolError("data_invalid", "提交响应缺少run_id。")
        return {
            "run_id": run_id, "status": result.get("status"),
            "artifact_refs": ["results/service/jobs.json"],
        }

    def _submit_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        manifest = self._project_path(args["manifest_path"])
        try:
            parsed = BatchManifest.from_json(manifest)
        except Exception as exc:
            raise AgentToolError("invalid_arguments", f"批次清单无效: {exc}") from exc
        command = [sys.executable, str(self.project_root / "src" / "batch_runner.py"), "--manifest", str(manifest)]
        try:
            process = self.process_launcher(command, self.project_root)
        except Exception as exc:
            raise AgentToolError("execution_failed", f"启动批次失败: {exc}") from exc
        return {
            "process_id": getattr(process, "pid", None), "status": "submitted",
            "batch_id": parsed.batch_id,
            "artifact_refs": [f"results/batches/{parsed.batch_id}"],
        }

    def _service_jobs(self) -> dict[str, Any]:
        path = self.project_root / "results" / "service" / "jobs.json"
        if not path.exists():
            return {}
        value = _read_object(path).get("jobs", {})
        if not isinstance(value, dict):
            raise AgentToolError("data_invalid", f"服务jobs字段无效: {path}")
        return value

    def _get_run_status(self, args: dict[str, Any]) -> dict[str, Any]:
        run_id = args["run_id"]
        service_job = self._service_jobs().get(run_id)
        refs: list[str] = []
        if isinstance(service_job, dict):
            refs.append("results/service/jobs.json")
            result = dict(service_job)
            result.update({"run_id": run_id, "source": "service_state", "artifact_refs": refs})
            return result
        run = self._run_directory(run_id)
        metadata_path = run / "metadata.json"
        metadata = _read_object(metadata_path)
        refs.append(_relative(metadata_path, self.project_root))
        return {
            "run_id": run_id, "status": metadata.get("status", "unknown"),
            "source": "run_metadata", "metadata": metadata, "artifact_refs": refs,
        }

    def _read_metrics(self, args: dict[str, Any]) -> dict[str, Any]:
        run = self._run_directory(args["run_id"])
        path = run / "metrics.json"
        metrics = _read_object(path)
        return {
            "run_id": args["run_id"], "metrics": metrics,
            "artifact_refs": [_relative(path, self.project_root)],
        }

    def _compare_runs(self, args: dict[str, Any]) -> dict[str, Any]:
        baseline = self._read_metrics({"run_id": args["baseline_run_id"]})
        candidate = self._read_metrics({"run_id": args["candidate_run_id"]})
        first, second = baseline["metrics"], candidate["metrics"]
        differences: dict[str, dict[str, float]] = {}
        for name in sorted(set(first) & set(second)):
            before, after = _finite_number(first[name]), _finite_number(second[name])
            if before is not None and after is not None:
                differences[name] = {
                    "baseline": before, "candidate": after, "delta": after - before,
                }
        return {
            "baseline_run_id": args["baseline_run_id"],
            "candidate_run_id": args["candidate_run_id"],
            "baseline_passed": first.get("passed"), "candidate_passed": second.get("passed"),
            "differences": differences,
            "artifact_refs": baseline["artifact_refs"] + candidate["artifact_refs"],
        }

    def _classification_inputs(self, run_id: str) -> tuple[dict[str, Any], dict[str, Any], str, list[str]]:
        run = self._run_directory(run_id)
        refs: list[str] = []
        metadata_path, metrics_path, log_path = run / "metadata.json", run / "metrics.json", run / "run.log"
        metadata = _read_object(metadata_path) if metadata_path.exists() else {}
        metrics = _read_object(metrics_path) if metrics_path.exists() else {}
        refs.extend(_relative(path, self.project_root) for path in (metadata_path, metrics_path) if path.exists())
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")[-200_000:] if log_path.exists() else ""
        except OSError as exc:
            raise AgentToolError("data_invalid", f"读取run日志失败: {log_path}: {exc}") from exc
        if log_path.exists():
            refs.append(_relative(log_path, self.project_root))
        return metadata, metrics, log_text, refs

    def _classify_failure(self, args: dict[str, Any]) -> dict[str, Any]:
        run_id = args["run_id"]
        metadata, metrics, log_text, refs = self._classification_inputs(run_id)
        status = str(metadata.get("status", "unknown"))
        reason_parts = [
            str(metadata.get("error_type") or ""), str(metadata.get("error_message") or ""),
            str(metadata.get("termination_reason") or ""), str(metrics.get("failure_reason") or ""), log_text,
        ]
        evidence_text = "\n".join(reason_parts)
        evidence_lines = evidence_text.splitlines()
        collision_count = int(metrics.get("collision_count") or metadata.get("collision_count") or 0)
        cleanup, restored = metadata.get("actor_cleanup_verified"), metadata.get("simulation_settings_restored")
        category, confidence, uncertain, evidence = "unknown", 0.35, True, []
        if status == "cancelled" or "取消标记" in evidence_text or "ScenarioCancelled" in evidence_text:
            category, confidence, uncertain, evidence = "cancelled", 1.0, False, ["status或日志明确记录协作式取消"]
        elif cleanup is False:
            category, confidence, uncertain, evidence = "infrastructure_cleanup", 1.0, False, ["actor_cleanup_verified=false"]
        elif restored is False:
            category, confidence, uncertain, evidence = "infrastructure_restore", 1.0, False, ["simulation_settings_restored=false"]
        elif collision_count > 0 or "检测到碰撞" in evidence_text:
            category, confidence, uncertain, evidence = "safety_collision", 1.0, False, [f"collision_count={collision_count}"]
        elif "低于安全阈值" in evidence_text or "安全距离" in evidence_text:
            category, confidence, uncertain, evidence = "safety_distance", 0.95, False, ["日志或指标记录安全距离失败"]
        elif "ScenarioConfig" in evidence_text or "配置校验失败" in evidence_text or "配置无效" in evidence_text:
            category, confidence, uncertain, evidence = "configuration_error", 0.95, False, ["错误类型或日志指向配置校验"]
        elif any(
            "连接 CARLA" in line and ("失败" in line or "不可用" in line)
            for line in evidence_lines
        ):
            category, confidence, uncertain, evidence = "connection_error", 0.9, False, ["日志指向CARLA连接失败"]
        elif any(
            "地图" in line and ("失败" in line or "超时" in line)
            for line in evidence_lines
        ):
            category, confidence, uncertain, evidence = "map_error", 0.85, False, ["日志指向地图阶段失败"]
        elif "生成失败" in evidence_text or "spawn" in evidence_text.lower() and "fail" in evidence_text.lower():
            category, confidence, uncertain, evidence = "actor_spawn_error", 0.9, False, ["日志指向Actor生成失败"]
        elif "超时" in evidence_text or status == "timed_out":
            category, confidence, uncertain, evidence = "timeout", 0.9, False, ["状态或日志记录超时"]
        elif status == "succeeded" and metrics.get("passed") is True:
            category, confidence, uncertain, evidence = "no_failure", 1.0, False, ["metadata成功且metrics.passed=true"]
        elif "位移" in evidence_text and ("验收" in evidence_text or "小于" in evidence_text):
            category, confidence, uncertain, evidence = "scenario_validation", 0.9, False, ["日志记录位移验收失败"]
        elif status in {"running", "pending", "unknown"} or not metrics:
            category, confidence, uncertain, evidence = "incomplete_run", 0.7, True, ["run尚未结束或缺少metrics"]
        elif status == "failed":
            evidence = ["run状态为failed，但现有文件不足以确定唯一根因"]
        return {
            "run_id": run_id, "category": category, "confidence": confidence,
            "uncertain": uncertain, "evidence": evidence, "artifact_refs": refs,
        }

    @staticmethod
    def _query_terms(query: str) -> list[str]:
        lowered = query.lower()
        terms = set(re.findall(r"[a-z0-9_.-]+", lowered))
        for segment in re.findall(r"[\u4e00-\u9fff]+", lowered):
            terms.add(segment)
            terms.update(segment[index:index + 2] for index in range(max(0, len(segment) - 1)))
        return sorted((term for term in terms if term), key=len, reverse=True)

    @staticmethod
    def _document_chunks(path: Path, text: str) -> list[tuple[int, str, str]]:
        chunks: list[tuple[int, str, str]] = []
        heading, start, lines = path.name, 1, []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if line.startswith("#") and lines:
                chunks.append((start, heading, "\n".join(lines).strip()))
                heading, start, lines = line.lstrip("# "), line_number, [line]
            else:
                if line.startswith("#"):
                    heading, start = line.lstrip("# "), line_number
                lines.append(line)
        if lines:
            chunks.append((start, heading, "\n".join(lines).strip()))
        return [chunk for chunk in chunks if chunk[2]]

    def _search_problem_records(self, args: dict[str, Any]) -> dict[str, Any]:
        query, limit = args["query"].strip(), args.get("limit", 5)
        documents = [
            self.project_root / "docs" / "problem_record.md",
            self.project_root / "docs" / "project_plan.md",
            self.project_root / "README.md",
        ]
        if args.get("include_run_logs", False):
            logs = sorted(self.runs_root.glob("*/run.log"), key=lambda path: path.stat().st_mtime, reverse=True)
            documents.extend(logs[:50])
        terms = self._query_terms(query)
        scored: list[tuple[int, Path, int, str, str]] = []
        for path in documents:
            if not path.exists():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line_number, heading, chunk in self._document_chunks(path, text):
                lowered = chunk.lower()
                score = sum(
                    min(lowered.count(term), 3) * max(1, len(term))
                    for term in terms
                )
                score += sum(
                    4 * max(1, len(term)) for term in terms
                    if term in heading.lower()
                )
                if score and path.name == "problem_record.md":
                    score += 25
                if score:
                    scored.append((score, path, line_number, heading, chunk))
        scored.sort(key=lambda item: (-item[0], str(item[1]), item[2]))
        matches = [{
            "path": _relative(path, self.project_root), "line": line,
            "heading": heading, "score": score, "excerpt": chunk[:800],
        } for score, path, line, heading, chunk in scored[:limit]]
        refs = list(dict.fromkeys(match["path"] for match in matches))
        return {"query": query, "matches": matches, "artifact_refs": refs}

    def _generate_report(self, args: dict[str, Any]) -> dict[str, Any]:
        output_name = args["output_name"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.md", output_name):
            raise AgentToolError("invalid_arguments", "output_name必须是安全的.md文件名。")
        run_ids = args["run_ids"]
        records, cited = [], []
        knowledge_refs: list[str] = []
        for value in args.get("knowledge_refs", []):
            path = self._project_path(value)
            if not path.is_file():
                raise AgentToolError("invalid_arguments", f"知识引用不是文件: {value}")
            knowledge_refs.append(_relative(path, self.project_root))
        for run_id in run_ids:
            status = self._get_run_status({"run_id": run_id})
            try:
                metrics = self._read_metrics({"run_id": run_id})
            except AgentToolError as exc:
                if exc.code != "not_found":
                    raise
                metrics = {"run_id": run_id, "metrics": {}, "artifact_refs": []}
            classification = self._classify_failure({"run_id": run_id})
            records.append((status, metrics, classification))
            cited.extend(status["artifact_refs"] + metrics["artifact_refs"] + classification["artifact_refs"])
        comparison = self._compare_runs({
            "baseline_run_id": run_ids[0], "candidate_run_id": run_ids[1],
        }) if len(run_ids) == 2 else None
        if comparison:
            cited.extend(comparison["artifact_refs"])
        cited = list(dict.fromkeys(cited + knowledge_refs))
        lines = [
            f"# {args.get('title', 'Agent仿真分析报告')}", "",
            "> 本报告由确定性工具工作流从下列真实文件生成；未使用LLM，不补全缺失事实。", "",
            f"生成时间（UTC）：`{datetime.now(timezone.utc).isoformat(timespec='seconds')}`", "",
        ]
        for status, metrics, classification in records:
            lines.extend([
                f"## `{status['run_id']}`", "",
                f"- 状态：`{status.get('status')}`",
                f"- passed：`{metrics['metrics'].get('passed', '无数据')}`",
                f"- collision_count：`{metrics['metrics'].get('collision_count', '无数据')}`",
                f"- 失败分类：`{classification['category']}`，confidence={classification['confidence']:.2f}，uncertain={classification['uncertain']}",
                f"- 分类证据：{'；'.join(classification['evidence']) or '无充分证据'}", "",
            ])
        if comparison:
            lines.extend(["## 两次运行比较", "", "| 指标 | baseline | candidate | delta |", "|---|---:|---:|---:|"])
            for name, value in comparison["differences"].items():
                lines.append(f"| {name} | {value['baseline']:.6g} | {value['candidate']:.6g} | {value['delta']:.6g} |")
            lines.append("")
        if knowledge_refs:
            lines.extend(["## 检索到的项目知识", ""])
            lines.extend(f"- `{path}`" for path in knowledge_refs)
            lines.append("")
        lines.extend(["## 文件证据", ""] + [f"- `{path}`" for path in cited] + [""])
        output = (self.report_root / output_name).resolve()
        if not output.is_relative_to(self.report_root.resolve()):
            raise AgentToolError("invalid_arguments", "报告输出路径越界。")
        temporary = output.with_suffix(output.suffix + ".tmp")
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text("\n".join(lines), encoding="utf-8")
            temporary.replace(output)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise AgentToolError("execution_failed", f"写入Agent报告失败: {output}: {exc}") from exc
        report_ref = _relative(output, self.project_root)
        return {
            "report_path": report_ref, "cited_files": cited,
            "artifact_refs": [report_ref] + cited,
        }
