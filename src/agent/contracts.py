"""Agent 工具契约与统一参数校验。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")


class AgentToolError(RuntimeError):
    """带稳定错误码的工具错误。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class FieldContract:
    kind: str
    required: bool = True
    description: str = ""


@dataclass(frozen=True)
class ToolContract:
    name: str
    description: str
    arguments: dict[str, FieldContract]
    output_fields: tuple[str, ...]
    mutates_state: bool = False
    requires_confirmation: bool = False

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["output_fields"] = list(self.output_fields)
        return value


TOOL_CONTRACTS: dict[str, ToolContract] = {
    "submit_scenario": ToolContract(
        "submit_scenario", "通过本地D12服务提交一个真实CARLA场景。",
        {
            "config_path": FieldContract("string", description="项目内场景JSON路径"),
            "confirmed": FieldContract("boolean", description="人工确认标记"),
        },
        ("run_id", "status", "artifact_refs"), True, True,
    ),
    "submit_batch": ToolContract(
        "submit_batch", "启动现有单Worker批次入口。",
        {
            "manifest_path": FieldContract("string", description="项目内批次清单路径"),
            "confirmed": FieldContract("boolean", description="高成本批次人工确认标记"),
        },
        ("process_id", "status", "artifact_refs"), True, True,
    ),
    "get_run_status": ToolContract(
        "get_run_status", "从服务状态或run元数据读取任务状态。",
        {"run_id": FieldContract("string")},
        ("run_id", "status", "source", "artifact_refs"),
    ),
    "read_metrics": ToolContract(
        "read_metrics", "读取真实run的metrics.json。",
        {"run_id": FieldContract("string")},
        ("run_id", "metrics", "artifact_refs"),
    ),
    "compare_runs": ToolContract(
        "compare_runs", "比较两个真实run的公共指标。",
        {
            "baseline_run_id": FieldContract("string"),
            "candidate_run_id": FieldContract("string"),
        },
        ("baseline_run_id", "candidate_run_id", "differences", "artifact_refs"),
    ),
    "classify_failure": ToolContract(
        "classify_failure", "基于metadata、metrics和日志对失败进行证据归类。",
        {"run_id": FieldContract("string")},
        ("run_id", "category", "confidence", "uncertain", "evidence", "artifact_refs"),
    ),
    "search_problem_records": ToolContract(
        "search_problem_records", "检索问题记录、项目书和可选历史run日志。",
        {
            "query": FieldContract("string"),
            "limit": FieldContract("integer", required=False),
            "include_run_logs": FieldContract("boolean", required=False),
        },
        ("query", "matches", "artifact_refs"),
    ),
    "generate_report": ToolContract(
        "generate_report", "仅根据真实run文件生成可追溯Markdown分析报告。",
        {
            "run_ids": FieldContract("string_list"),
            "output_name": FieldContract("string"),
            "title": FieldContract("string", required=False),
            "knowledge_refs": FieldContract("string_list", required=False),
        },
        ("report_path", "cited_files", "artifact_refs"), True, False,
    ),
}


def _matches_kind(value: object, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, str) and bool(value.strip())
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "string_list":
        return (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(item, str) and bool(item.strip()) for item in value)
        )
    return False


def validate_tool_arguments(tool_name: str, arguments: object) -> dict[str, Any]:
    contract = TOOL_CONTRACTS.get(tool_name)
    if contract is None:
        raise AgentToolError("unknown_tool", f"未知Agent工具: {tool_name}")
    if not isinstance(arguments, dict):
        raise AgentToolError("invalid_arguments", "工具参数必须是JSON对象。")
    unknown = sorted(set(arguments) - set(contract.arguments))
    missing = sorted(
        name for name, field in contract.arguments.items()
        if field.required and name not in arguments
    )
    if missing or unknown:
        raise AgentToolError(
            "invalid_arguments",
            f"{tool_name}参数字段不匹配，missing={missing}, unknown={unknown}。",
        )
    result = dict(arguments)
    for name, value in result.items():
        expected = contract.arguments[name].kind
        if not _matches_kind(value, expected):
            raise AgentToolError(
                "invalid_arguments", f"{tool_name}.{name}必须是{expected}。"
            )
    for name in ("run_id", "baseline_run_id", "candidate_run_id"):
        value = result.get(name)
        if value is not None and not RUN_ID_PATTERN.fullmatch(value):
            raise AgentToolError("invalid_arguments", f"{name}格式无效。")
    for run_id in result.get("run_ids", []):
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise AgentToolError("invalid_arguments", f"run_ids包含无效值: {run_id}")
    if "limit" in result and not 1 <= result["limit"] <= 20:
        raise AgentToolError("invalid_arguments", "limit必须在[1, 20]范围内。")
    if contract.requires_confirmation and result.get("confirmed") is not True:
        raise AgentToolError(
            "confirmation_required", f"{tool_name}会启动仿真，必须显式人工确认。"
        )
    return result
