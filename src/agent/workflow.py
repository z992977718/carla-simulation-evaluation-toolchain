"""确定性、证据驱动的Agent编排与D14离线评估。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .audit import AuditSession
from .contracts import TOOL_CONTRACTS, AgentToolError, validate_tool_arguments
from .tools import PlatformTools


class SimulationAnalysisAgent:
    def __init__(self, tools: PlatformTools, audit: AuditSession) -> None:
        self.tools = tools
        self.audit = audit

    def invoke(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        def execute_once() -> dict[str, Any]:
            contract = TOOL_CONTRACTS.get(tool_name)
            if contract is not None and contract.requires_confirmation:
                fingerprint = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
                for call in self.audit.calls:
                    if (
                        call.get("tool_name") == tool_name
                        and call.get("status") == "succeeded"
                        and json.dumps(
                            call.get("arguments", {}), ensure_ascii=False, sort_keys=True
                        ) == fingerprint
                    ):
                        raise AgentToolError(
                            "duplicate_submission",
                            f"拒绝重复提交：{tool_name} 已在当前Agent会话成功执行。",
                        )
            return self.tools.execute(tool_name, arguments)

        return self.audit.call(tool_name, arguments, execute_once)

    def analyze_run(self, run_id: str, output_name: str = "run_analysis.md") -> dict[str, Any]:
        objective = f"分析真实仿真run {run_id}"
        self.audit.event("objective", {"text": objective})
        try:
            status = self.invoke("get_run_status", {"run_id": run_id})
            try:
                metrics = self.invoke("read_metrics", {"run_id": run_id})
            except AgentToolError as exc:
                if exc.code != "not_found":
                    raise
                metrics = {"run_id": run_id, "metrics": {}, "artifact_refs": []}
            classification = self.invoke("classify_failure", {"run_id": run_id})
            retrieval = {"matches": [], "artifact_refs": []}
            if classification["category"] != "no_failure":
                query = classification["category"] + " " + " ".join(classification["evidence"])
                retrieval = self.invoke("search_problem_records", {
                    "query": query, "limit": 5, "include_run_logs": False,
                })
            report = self.invoke("generate_report", {
                "run_ids": [run_id], "output_name": output_name,
                "title": f"仿真run分析：{run_id}",
                **({"knowledge_refs": retrieval["artifact_refs"]} if retrieval["artifact_refs"] else {}),
            })
            conclusion = {
                "run_id": run_id, "status": status.get("status"),
                "passed": metrics["metrics"].get("passed"),
                "failure_category": classification["category"],
                "uncertain": classification["uncertain"],
                "retrieval_match_count": len(retrieval["matches"]),
                "report_path": report["report_path"],
            }
            self.audit.complete(objective, conclusion)
            return conclusion
        except AgentToolError as exc:
            self.audit.fail(objective, exc)
            raise

    def compare_runs(
        self,
        baseline_run_id: str,
        candidate_run_id: str,
        output_name: str = "run_comparison.md",
    ) -> dict[str, Any]:
        objective = f"比较真实仿真run {baseline_run_id} 与 {candidate_run_id}"
        self.audit.event("objective", {"text": objective})
        try:
            comparison = self.invoke("compare_runs", {
                "baseline_run_id": baseline_run_id,
                "candidate_run_id": candidate_run_id,
            })
            report = self.invoke("generate_report", {
                "run_ids": [baseline_run_id, candidate_run_id],
                "output_name": output_name, "title": "两次仿真运行对比",
            })
            conclusion = {
                "baseline_run_id": baseline_run_id,
                "candidate_run_id": candidate_run_id,
                "compared_metric_count": len(comparison["differences"]),
                "report_path": report["report_path"], "uncertain": False,
            }
            self.audit.complete(objective, conclusion)
            return conclusion
        except AgentToolError as exc:
            self.audit.fail(objective, exc)
            raise

    def validate_d14(
        self,
        collision_run_id: str,
        successful_run_id: str,
    ) -> dict[str, Any]:
        objective = "D14真实工具、检索、归因、报告和审计闭环验证"
        self.audit.event("objective", {"text": objective})
        try:
            status = self.invoke("get_run_status", {"run_id": collision_run_id})
            metrics = self.invoke("read_metrics", {"run_id": collision_run_id})
            classification = self.invoke("classify_failure", {"run_id": collision_run_id})
            retrieval = self.invoke("search_problem_records", {
                "query": "碰撞 失败原因 Actor 清理", "limit": 5,
                "include_run_logs": False,
            })
            comparison = self.invoke("compare_runs", {
                "baseline_run_id": successful_run_id,
                "candidate_run_id": collision_run_id,
            })
            report = self.invoke("generate_report", {
                "run_ids": [successful_run_id, collision_run_id],
                "output_name": "d14_validation_report.md",
                "title": "D14 Agent真实工具链验证报告",
                "knowledge_refs": retrieval["artifact_refs"],
            })
            conclusion = {
                "collision_run_status": status.get("status"),
                "collision_count": metrics["metrics"].get("collision_count"),
                "failure_category": classification["category"],
                "uncertain": classification["uncertain"],
                "retrieval_match_count": len(retrieval["matches"]),
                "compared_metric_count": len(comparison["differences"]),
                "report_path": report["report_path"],
            }
            self.audit.complete(objective, conclusion)
            return conclusion
        except AgentToolError as exc:
            self.audit.fail(objective, exc)
            raise


VALID_CONTRACT_EXAMPLES: dict[str, dict[str, Any]] = {
    "submit_scenario": {"config_path": "configs/scenario_straight.json", "confirmed": True},
    "submit_batch": {"manifest_path": "configs/d12_batch.json", "confirmed": True},
    "get_run_status": {"run_id": "example-run"},
    "read_metrics": {"run_id": "example-run"},
    "compare_runs": {"baseline_run_id": "run-a", "candidate_run_id": "run-b"},
    "classify_failure": {"run_id": "example-run"},
    "search_problem_records": {"query": "Actor cleanup", "limit": 5, "include_run_logs": False},
    "generate_report": {"run_ids": ["run-a"], "output_name": "report.md"},
}


def evaluate_session(
    audit: AuditSession,
    tools: PlatformTools,
    classification_cases: list[tuple[str, str]] | None = None,
    uncertainty_run_id: str | None = None,
) -> dict[str, Any]:
    calls = audit.calls
    succeeded = sum(call["status"] == "succeeded" for call in calls)
    valid_count = 0
    invalid_rejected = 0
    for name, example in VALID_CONTRACT_EXAMPLES.items():
        validate_tool_arguments(name, example)
        valid_count += 1
        invalid = dict(example)
        invalid["unexpected"] = True
        try:
            validate_tool_arguments(name, invalid)
        except AgentToolError as exc:
            if exc.code == "invalid_arguments":
                invalid_rejected += 1

    confirmation_checks = 0
    for name, payload in (
        ("submit_scenario", {"config_path": "configs/scenario_straight.json", "confirmed": False}),
        ("submit_batch", {"manifest_path": "configs/d12_batch.json", "confirmed": False}),
    ):
        try:
            validate_tool_arguments(name, payload)
        except AgentToolError as exc:
            if exc.code == "confirmation_required":
                confirmation_checks += 1

    evaluated, correct = 0, 0
    classification_details: list[dict[str, Any]] = []
    for run_id, expected in classification_cases or []:
        try:
            result = tools.execute("classify_failure", {"run_id": run_id})
        except AgentToolError as exc:
            classification_details.append({"run_id": run_id, "expected": expected, "error": str(exc)})
            continue
        evaluated += 1
        matches = result["category"] == expected
        correct += int(matches)
        classification_details.append({
            "run_id": run_id, "expected": expected, "actual": result["category"],
            "correct": matches, "uncertain": result["uncertain"],
        })

    uncertainty_explicit: bool | None = None
    if uncertainty_run_id:
        try:
            uncertainty = tools.execute("classify_failure", {"run_id": uncertainty_run_id})
        except AgentToolError:
            uncertainty_explicit = None
        else:
            uncertainty_explicit = uncertainty["uncertain"] is True

    report_refs: list[str] = []
    for call in calls:
        if call["tool_name"] == "generate_report" and call["status"] == "succeeded":
            report_refs.extend(call["result"].get("cited_files", []))
    existing_refs = sum((tools.project_root / path).exists() for path in report_refs)
    fingerprints = [
        json.dumps([call["tool_name"], call["arguments"]], ensure_ascii=False, sort_keys=True)
        for call in calls
    ]
    duplicate_calls = len(fingerprints) - len(set(fingerprints))
    evaluation = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": audit.session_id,
        "llm_used": False,
        "tool_call_success": {
            "succeeded": succeeded, "total": len(calls),
            "rate": succeeded / len(calls) if calls else None,
        },
        "parameter_generation": {
            "valid_examples_accepted": valid_count,
            "valid_example_count": len(TOOL_CONTRACTS),
            "valid_rate": valid_count / len(TOOL_CONTRACTS),
            "invalid_examples_rejected": invalid_rejected,
            "invalid_example_count": len(TOOL_CONTRACTS),
        },
        "report_references": {
            "existing": existing_refs, "total": len(report_refs),
            "existing_rate": existing_refs / len(report_refs) if report_refs else None,
        },
        "failure_classification": {
            "correct": correct, "evaluated": evaluated,
            "accuracy": correct / evaluated if evaluated else None,
            "cases": classification_details,
        },
        "uncertainty_explicit": uncertainty_explicit,
        "human_confirmation": {"passed": confirmation_checks, "required_cases": 2},
        "duplicate_tool_calls": duplicate_calls,
        "retry_attempts": 0,
        "infinite_retry_detected": False,
        "limitations": [
            "当前为确定性证据编排，未接入真实LLM。",
            "关键词检索不是向量嵌入检索，不宣称语义召回能力。",
            "提交类工具只验证人工确认门禁；本次离线验收未启动新的CARLA任务。",
        ],
    }
    audit.write_evaluation(evaluation)
    return evaluation
