"""D14仿真研发Agent命令行入口。"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from agent.audit import AuditSession
from agent.contracts import TOOL_CONTRACTS, AgentToolError
from agent.tools import PlatformTools
from agent.workflow import SimulationAnalysisAgent, evaluate_session


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COLLISION_RUN = "risk_d13_search_validation_candidate_00995_a1"
DEFAULT_SUCCESS_RUN = "risk_d13_search_validation_candidate_00800_a2"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行D14确定性证据驱动仿真研发Agent。")
    parser.add_argument("--session-id")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list-tools")
    analyze = subparsers.add_parser("analyze-run")
    analyze.add_argument("--run-id", required=True)
    compare = subparsers.add_parser("compare-runs")
    compare.add_argument("--baseline-run-id", required=True)
    compare.add_argument("--candidate-run-id", required=True)
    search = subparsers.add_parser("search-problems")
    search.add_argument("--query", required=True)
    scenario = subparsers.add_parser("submit-scenario")
    scenario.add_argument("--config", required=True)
    scenario.add_argument("--confirm", action="store_true")
    batch = subparsers.add_parser("submit-batch")
    batch.add_argument("--manifest", required=True)
    batch.add_argument("--confirm", action="store_true")
    validate = subparsers.add_parser("validate")
    validate.add_argument("--collision-run-id", default=DEFAULT_COLLISION_RUN)
    validate.add_argument("--successful-run-id", default=DEFAULT_SUCCESS_RUN)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if args.command == "list-tools":
        print(json.dumps(
            {name: contract.to_dict() for name, contract in TOOL_CONTRACTS.items()},
            ensure_ascii=False, indent=2, sort_keys=True,
        ))
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    audit: AuditSession | None = None
    try:
        audit = AuditSession(PROJECT_ROOT / "results" / "agent" / "sessions", args.session_id)
        tools = PlatformTools(PROJECT_ROOT, report_root=audit.root)
        agent = SimulationAnalysisAgent(tools, audit)
        classification_cases: list[tuple[str, str]] = []
        uncertainty_run_id = None
        if args.command == "analyze-run":
            result = agent.analyze_run(args.run_id)
        elif args.command == "compare-runs":
            result = agent.compare_runs(args.baseline_run_id, args.candidate_run_id)
        elif args.command == "search-problems":
            result = agent.invoke("search_problem_records", {
                "query": args.query, "limit": 5, "include_run_logs": False,
            })
            audit.complete(f"检索问题记录: {args.query}", {
                "match_count": len(result["matches"]), "uncertain": not bool(result["matches"]),
            })
        elif args.command == "submit-scenario":
            result = agent.invoke("submit_scenario", {
                "config_path": args.config, "confirmed": args.confirm,
            })
            audit.complete("人工确认后提交单场景", result)
        elif args.command == "submit-batch":
            result = agent.invoke("submit_batch", {
                "manifest_path": args.manifest, "confirmed": args.confirm,
            })
            audit.complete("人工确认后提交批次", result)
        else:
            result = agent.validate_d14(args.collision_run_id, args.successful_run_id)
            classification_cases = [
                (args.collision_run_id, "safety_collision"),
                (args.successful_run_id, "no_failure"),
                ("api_20260720T104622567512Z_62d9c5d1", "cancelled"),
                ("risk_emergency_brake_small_v1_sample_014_a1", "scenario_validation"),
            ]
            uncertainty_run_id = "risk_emergency_brake_small_v3_sample_001_a1"
        evaluation = evaluate_session(audit, tools, classification_cases, uncertainty_run_id)
    except AgentToolError as exc:
        if audit is not None and audit.trace.get("status") == "running":
            audit.fail(f"D14命令: {args.command}", exc)
        logging.error("D14 Agent执行失败[%s]: %s", exc.code, exc)
        return 1
    print(json.dumps({
        "session_id": audit.session_id,
        "session_directory": str(audit.root),
        "result": result,
        "evaluation": evaluation,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
