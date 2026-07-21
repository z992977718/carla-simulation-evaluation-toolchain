"""D14工具契约、真实文件工具、审计和工作流测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from agent.audit import AuditSession
from agent.contracts import TOOL_CONTRACTS, AgentToolError, validate_tool_arguments
from agent.tools import PlatformTools
from agent.workflow import SimulationAnalysisAgent, evaluate_session
from test_driving_scenario import straight_mapping


class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class AgentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "results" / "runs").mkdir(parents=True)
        (self.root / "results" / "service").mkdir(parents=True)
        (self.root / "configs").mkdir()
        (self.root / "docs").mkdir()
        (self.root / "configs" / "scenario.json").write_text(
            json.dumps(straight_mapping()), encoding="utf-8"
        )
        (self.root / "configs" / "batch.json").write_text(json.dumps({
            "batch_id": "agent-test", "config_directory": "configs",
            "config_pattern": "scenario.json", "random_seeds": [42],
            "timeout_seconds": 30, "max_retries": 0,
        }), encoding="utf-8")
        (self.root / "docs" / "problem_record.md").write_text(
            "# 问题记录\n\n## 碰撞问题\n碰撞传感器记录后必须检查Actor清理。\n",
            encoding="utf-8",
        )
        (self.root / "docs" / "project_plan.md").write_text("# 项目书\nAgent工具调用。\n", encoding="utf-8")
        (self.root / "README.md").write_text("# README\n", encoding="utf-8")
        self._write_run("success", "succeeded", True, 0, "完成。")
        self._write_run("collision", "failed", False, 1, "检测到碰撞。")
        self._write_run(
            "validation", "failed", False, 0,
            "正在连接 CARLA Server。\n前车位移 0.5m 小于验收阈值。",
        )
        self._write_run("cancelled", "cancelled", False, 0, "检测到取消标记。")
        incomplete = self.root / "results" / "runs" / "incomplete"
        incomplete.mkdir()
        (incomplete / "metadata.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
        (self.root / "results" / "service" / "jobs.json").write_text(json.dumps({
            "jobs": {"cancelled": {"run_id": "cancelled", "status": "cancelled"}}
        }), encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_run(
        self, run_id: str, status: str, passed: bool, collision: int, log: str
    ) -> None:
        run = self.root / "results" / "runs" / run_id
        run.mkdir()
        (run / "metadata.json").write_text(json.dumps({
            "status": status, "actor_cleanup_verified": True,
            "simulation_settings_restored": True,
            "error_message": None if status == "succeeded" else log,
        }), encoding="utf-8")
        (run / "metrics.json").write_text(json.dumps({
            "passed": passed, "collision_count": collision,
            "minimum_distance_m": 5.0 if not collision else 1.0,
            "maximum_speed_kmh": 30.0,
            "failure_reason": None if passed else log,
        }), encoding="utf-8")
        (run / "run.log").write_text(log + "\n", encoding="utf-8")

    def test_all_eight_contracts_are_strict(self) -> None:
        self.assertEqual(len(TOOL_CONTRACTS), 8)
        valid = validate_tool_arguments("read_metrics", {"run_id": "run-1"})
        self.assertEqual(valid["run_id"], "run-1")
        with self.assertRaisesRegex(AgentToolError, "unknown"):
            validate_tool_arguments("read_metrics", {"run_id": "run-1", "unknown": 1})
        with self.assertRaisesRegex(AgentToolError, "格式"):
            validate_tool_arguments("read_metrics", {"run_id": "../escape"})

    def test_submission_requires_explicit_confirmation(self) -> None:
        for name, payload in (
            ("submit_scenario", {"config_path": "configs/scenario.json", "confirmed": False}),
            ("submit_batch", {"manifest_path": "configs/batch.json", "confirmed": False}),
        ):
            with self.assertRaises(AgentToolError) as context:
                validate_tool_arguments(name, payload)
            self.assertEqual(context.exception.code, "confirmation_required")

    def test_status_metrics_comparison_and_classification_use_real_files(self) -> None:
        tools = PlatformTools(self.root)
        self.assertEqual(tools.execute("get_run_status", {"run_id": "success"})["status"], "succeeded")
        self.assertTrue(tools.execute("read_metrics", {"run_id": "success"})["metrics"]["passed"])
        comparison = tools.execute("compare_runs", {
            "baseline_run_id": "success", "candidate_run_id": "collision",
        })
        self.assertEqual(comparison["differences"]["collision_count"]["delta"], 1.0)
        expected = {
            "success": ("no_failure", False),
            "collision": ("safety_collision", False),
            "validation": ("scenario_validation", False),
            "cancelled": ("cancelled", False),
            "incomplete": ("incomplete_run", True),
        }
        for run_id, value in expected.items():
            result = tools.execute("classify_failure", {"run_id": run_id})
            self.assertEqual((result["category"], result["uncertain"]), value)

    def test_problem_search_and_report_have_existing_references(self) -> None:
        report_root = self.root / "results" / "agent" / "report-test"
        tools = PlatformTools(self.root, report_root=report_root)
        search = tools.execute("search_problem_records", {
            "query": "碰撞 Actor 清理", "limit": 3, "include_run_logs": False,
        })
        self.assertTrue(search["matches"])
        self.assertEqual(search["matches"][0]["path"], "docs/problem_record.md")
        report = tools.execute("generate_report", {
            "run_ids": ["success", "collision"], "output_name": "report.md",
            "knowledge_refs": search["artifact_refs"],
        })
        self.assertTrue((self.root / report["report_path"]).is_file())
        self.assertTrue(all((self.root / path).exists() for path in report["cited_files"]))

    def test_confirmed_submission_calls_real_adapters(self) -> None:
        requests: list[object] = []
        launched: list[list[str]] = []

        def opener(request: object, timeout: float) -> _Response:
            requests.append(request)
            return _Response({"run_id": "api-test", "status": "running"})

        class Process:
            pid = 123

        def launcher(command: list[str], cwd: Path) -> Process:
            launched.append(command)
            return Process()

        tools = PlatformTools(self.root, opener=opener, process_launcher=launcher)
        scenario = tools.execute("submit_scenario", {
            "config_path": "configs/scenario.json", "confirmed": True,
        })
        batch = tools.execute("submit_batch", {
            "manifest_path": "configs/batch.json", "confirmed": True,
        })
        self.assertEqual(scenario["run_id"], "api-test")
        self.assertEqual(batch["process_id"], 123)
        self.assertEqual(len(requests), 1)
        self.assertIn("batch_runner.py", " ".join(launched[0]))

        audit = AuditSession(self.root / "audit", "duplicate-guard")
        agent = SimulationAnalysisAgent(tools, audit)
        arguments = {"config_path": "configs/scenario.json", "confirmed": True}
        agent.invoke("submit_scenario", arguments)
        with self.assertRaises(AgentToolError) as context:
            agent.invoke("submit_scenario", arguments)
        self.assertEqual(context.exception.code, "duplicate_submission")
        self.assertEqual(len(requests), 2)
        self.assertEqual([call["status"] for call in audit.calls], ["succeeded", "failed"])

    def test_audit_records_success_and_structured_failure(self) -> None:
        audit = AuditSession(self.root / "audit", "test")
        result = audit.call("ok", {}, lambda: {"value": 1, "artifact_refs": []})
        self.assertEqual(result["value"], 1)
        with self.assertRaises(AgentToolError):
            audit.call("bad", {}, lambda: (_ for _ in ()).throw(AgentToolError("not_found", "missing")))
        audit.complete("test", {"ok": True})
        self.assertTrue((audit.root / "agent_trace.json").is_file())
        calls = json.loads((audit.root / "tool_calls.json").read_text(encoding="utf-8"))["calls"]
        self.assertEqual([call["status"] for call in calls], ["succeeded", "failed"])

    def test_agent_workflow_generates_three_audit_artifacts(self) -> None:
        audit = AuditSession(self.root / "results" / "agent" / "sessions", "workflow")
        tools = PlatformTools(self.root, report_root=audit.root)
        agent = SimulationAnalysisAgent(tools, audit)
        conclusion = agent.analyze_run("collision")
        evaluation = evaluate_session(
            audit, tools,
            [("collision", "safety_collision"), ("success", "no_failure")],
            "incomplete",
        )
        self.assertEqual(conclusion["failure_category"], "safety_collision")
        self.assertEqual(evaluation["failure_classification"]["accuracy"], 1.0)
        self.assertTrue(evaluation["uncertainty_explicit"])
        for name in ("agent_trace.json", "tool_calls.json", "agent_evaluation.json"):
            self.assertTrue((audit.root / name).is_file())


if __name__ == "__main__":
    unittest.main()
