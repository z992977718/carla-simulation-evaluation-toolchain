"""使用 ONNX 风险模型筛选急刹候选，并汇总真实 CARLA 回灌结果。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

from ai.risk_schema import FEATURE_NAMES
from core.driving_scenario import DrivingScenarioConfig, DrivingScenarioError
from data_generation.parameter_sampler import RiskSamplingConfig
from inference.onnx_predictor import OnnxRiskPredictor


SEARCH_FIELDS = (
    "candidate_id", "strategy", "predicted_risk_level", "predicted_risk_score",
    "predicted_high_probability", *FEATURE_NAMES, "random_seed", "config_path",
)
VALIDATION_FIELDS = (
    *SEARCH_FIELDS, "run_id", "scenario_status", "actual_risk_score",
    "actual_risk_level", "collision_count", "passed",
    "actor_cleanup_verified", "simulation_settings_restored",
)


class HighRiskSearchError(ValueError):
    """表示搜索输入或回灌产物不完整。"""


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HighRiskSearchError(f"读取 JSON 失败: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise HighRiskSearchError(f"JSON 根节点必须是对象: {path}")
    return value


def generate_candidates(
    sampling: RiskSamplingConfig,
    base_config: dict[str, Any],
    candidate_count: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    if not 20 <= candidate_count <= 100_000:
        raise HighRiskSearchError("candidate_count 必须在 [20, 100000] 范围内。")
    rng = random.Random(random_seed)
    ranges = {
        "ego_target_speed_kmh": sampling.ego_speed_kmh,
        "lead_target_speed_kmh": sampling.lead_speed_kmh,
        "lead_gap_m": sampling.lead_gap_m,
        "brake_trigger_time_s": sampling.brake_trigger_time_s,
        "brake_intensity": sampling.brake_intensity,
    }
    candidates: list[dict[str, Any]] = []
    for index in range(candidate_count):
        config = dict(base_config)
        for name, bounds in ranges.items():
            config[name] = round(rng.uniform(bounds.minimum, bounds.maximum), 6)
        config["scenario_type"] = "emergency_brake"
        config["random_seed"] = 200_000 + index
        config["minimum_safe_distance_m"] = 0.0
        config["ego_collision_avoidance_enabled"] = bool(index % 2)
        try:
            DrivingScenarioConfig.from_mapping(config)
        except DrivingScenarioError as exc:
            raise HighRiskSearchError(f"候选 {index + 1} 无法运行: {exc}") from exc
        candidates.append({"candidate_id": f"candidate-{index + 1:05d}", "config": config})
    return candidates


def _feature_matrix(candidates: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([
        [float(item["config"][name]) for name in FEATURE_NAMES]
        for item in candidates
    ], dtype=np.float32)


def select_candidates(
    candidates: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    selection_count: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    if len(candidates) != len(predictions):
        raise HighRiskSearchError("候选数量与预测数量不一致。")
    if selection_count < 1 or selection_count * 2 > len(candidates):
        raise HighRiskSearchError("selection_count 无法形成不重叠的模型组和随机组。")
    scored = []
    for candidate, prediction in zip(candidates, predictions):
        high_probability = float(prediction["probabilities"]["high"])
        scored.append({
            **candidate,
            "predicted_risk_level": prediction["risk_level"],
            "predicted_risk_score": float(prediction["risk_score"]),
            "predicted_high_probability": high_probability,
        })
    ranked = sorted(
        scored,
        key=lambda item: (
            item["predicted_high_probability"], item["predicted_risk_score"],
            item["candidate_id"],
        ),
        reverse=True,
    )
    guided = [{**item, "strategy": "model_guided"} for item in ranked[:selection_count]]
    guided_ids = {item["candidate_id"] for item in guided}
    baseline_pool = [item for item in scored if item["candidate_id"] not in guided_ids]
    baseline = random.Random(random_seed).sample(baseline_pool, selection_count)
    baseline = [{**item, "strategy": "random_baseline"} for item in baseline]
    return guided + baseline


def prepare_search(
    project_root: Path,
    sampling_path: Path,
    model_path: Path,
    output_root: Path,
    candidate_count: int = 1000,
    selection_count: int = 3,
    random_seed: int = 20260721,
) -> list[dict[str, Any]]:
    sampling = RiskSamplingConfig.from_json(sampling_path)
    base = _read_object(Path(project_root) / sampling.base_config_path)
    candidates = generate_candidates(sampling, base, candidate_count, random_seed)
    predictor = OnnxRiskPredictor(model_path, backend="cpu")
    selected = select_candidates(
        candidates, predictor.predict(_feature_matrix(candidates)), selection_count, random_seed + 1,
    )
    config_root = Path(output_root) / "configs"
    config_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for item in selected:
        config_path = config_root / f"{item['strategy']}_{item['candidate_id']}.json"
        config_path.write_text(
            json.dumps(item["config"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        relative_path = config_path.resolve().relative_to(Path(project_root).resolve())
        manifest.append({
            **{key: item[key] for key in (
                "candidate_id", "strategy", "predicted_risk_level",
                "predicted_risk_score", "predicted_high_probability",
            )},
            **{name: item["config"][name] for name in FEATURE_NAMES},
            "random_seed": item["config"]["random_seed"],
            "config_path": str(relative_path),
        })
    manifest_path = Path(output_root) / "manifest.json"
    manifest_path.write_text(
        json.dumps({
            "candidate_count": candidate_count,
            "selection_count_per_strategy": selection_count,
            "random_seed": random_seed,
            "selected": manifest,
        }, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(manifest, SEARCH_FIELDS, Path(output_root) / "selected_candidates.csv")
    return manifest


def _write_csv(rows: list[dict[str, Any]], fields: tuple[str, ...], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
    temporary.replace(path)


def load_manifest(path: Path) -> list[dict[str, Any]]:
    data = _read_object(path)
    selected = data.get("selected")
    if not isinstance(selected, list) or not selected:
        raise HighRiskSearchError(f"搜索清单缺少 selected: {path}")
    return selected


def build_validation_summary(
    manifest: list[dict[str, Any]],
    jobs_by_candidate: dict[str, dict[str, Any]],
    runs_root: Path,
    output_csv: Path,
    output_json: Path,
) -> dict[str, Any]:
    validation_dataset_path = Path(output_csv).parent / "validation_dataset.csv"
    try:
        with validation_dataset_path.open(encoding="utf-8", newline="") as stream:
            dataset_rows = list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        raise HighRiskSearchError(f"读取回灌数据集失败: {validation_dataset_path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for selected in manifest:
        job = jobs_by_candidate.get(selected["candidate_id"])
        if not job or job.get("status") != "completed" or not job.get("run_id"):
            continue
        run_id = job["run_id"]
        run_root = Path(runs_root) / run_id
        metadata = _read_object(run_root / "metadata.json")
        metrics = _read_object(run_root / "metrics.json")
        actual = next((row for row in dataset_rows if row["run_id"] == run_id), None)
        if actual is None:
            raise HighRiskSearchError(f"回灌数据集中找不到 run_id={run_id}")
        rows.append({
            **selected,
            "run_id": run_id,
            "scenario_status": metadata.get("status"),
            "actual_risk_score": actual["risk_score"],
            "actual_risk_level": actual["risk_level"],
            "collision_count": metrics.get("collision_count"),
            "passed": metrics.get("passed"),
            "actor_cleanup_verified": metadata.get("actor_cleanup_verified"),
            "simulation_settings_restored": metadata.get("simulation_settings_restored"),
        })
    _write_csv(rows, VALIDATION_FIELDS, output_csv)
    strategies: dict[str, Any] = {}
    for strategy in ("model_guided", "random_baseline"):
        subset = [row for row in rows if row["strategy"] == strategy]
        strategies[strategy] = {
            "completed": len(subset),
            "actual_high_count": sum(row["actual_risk_level"] == "high" for row in subset),
            "actual_high_rate": (
                sum(row["actual_risk_level"] == "high" for row in subset) / len(subset)
                if subset else None
            ),
            "collision_run_count": sum(int(row["collision_count"] or 0) > 0 for row in subset),
        }
    summary = {
        "selected_count": len(manifest),
        "completed_count": len(rows),
        "all_actor_cleanup_verified": bool(rows) and all(row["actor_cleanup_verified"] is True for row in rows),
        "all_settings_restored": bool(rows) and all(row["simulation_settings_restored"] is True for row in rows),
        "strategies": strategies,
    }
    output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
