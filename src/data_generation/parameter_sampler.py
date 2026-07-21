"""可复现的前车急刹 Latin-hypercube 风格参数采样。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

from core.driving_scenario import DrivingScenarioConfig, DrivingScenarioError


class RiskSamplingError(ValueError):
    """表示风险采样配置或输出无效。"""


@dataclass(frozen=True)
class NumericRange:
    minimum: float
    maximum: float

    @classmethod
    def from_value(cls, name: str, value: object) -> "NumericRange":
        if (
            not isinstance(value, list)
            or len(value) != 2
            or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value)
        ):
            raise RiskSamplingError(f"{name} 必须是包含两个数字的列表。")
        minimum, maximum = map(float, value)
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum > maximum:
            raise RiskSamplingError(f"{name} 范围无效。")
        return cls(minimum, maximum)

    def interpolate(self, ratio: float) -> float:
        return self.minimum + (self.maximum - self.minimum) * ratio


@dataclass(frozen=True)
class RiskSamplingConfig:
    dataset_id: str
    sample_count: int
    sampler_seed: int
    base_config_path: str
    ego_speed_kmh: NumericRange
    lead_speed_kmh: NumericRange
    lead_gap_m: NumericRange
    brake_trigger_time_s: NumericRange
    brake_intensity: NumericRange
    ego_collision_avoidance_enabled: bool
    simulation_seed_minimum: int
    weather_preset: str
    road_friction: float

    @classmethod
    def from_json(cls, path: Path) -> "RiskSamplingConfig":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RiskSamplingError(f"读取风险采样配置失败: {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise RiskSamplingError("风险采样配置根节点必须是对象。")
        required = {
            "dataset_id", "sample_count", "sampler_seed", "base_config_path",
            "ego_speed_kmh", "lead_speed_kmh", "lead_gap_m",
            "brake_trigger_time_s", "brake_intensity",
            "ego_collision_avoidance_enabled",
            "simulation_seed_minimum", "weather_preset", "road_friction",
        }
        missing, extra = sorted(required - data.keys()), sorted(data.keys() - required)
        if missing or extra:
            raise RiskSamplingError(f"风险采样配置字段不匹配，missing={missing}, extra={extra}。")
        for field in ("dataset_id", "base_config_path", "weather_preset"):
            if not isinstance(data[field], str) or not data[field].strip():
                raise RiskSamplingError(f"{field} 必须是非空字符串。")
        for field in ("sample_count", "sampler_seed", "simulation_seed_minimum"):
            value = data[field]
            if isinstance(value, bool) or not isinstance(value, int):
                raise RiskSamplingError(f"{field} 必须是整数。")
        if not 20 <= data["sample_count"] <= 500:
            raise RiskSamplingError("sample_count 必须在 [20, 500] 范围内。")
        if data["sampler_seed"] < 0 or data["simulation_seed_minimum"] < 0:
            raise RiskSamplingError("随机种子不能为负数。")
        if not isinstance(data["ego_collision_avoidance_enabled"], bool):
            raise RiskSamplingError("ego_collision_avoidance_enabled 必须是布尔值。")
        friction = data["road_friction"]
        if isinstance(friction, bool) or not isinstance(friction, (int, float)) or not 0 < friction <= 2:
            raise RiskSamplingError("road_friction 必须在 (0, 2] 范围内。")
        return cls(
            dataset_id=data["dataset_id"],
            sample_count=data["sample_count"],
            sampler_seed=data["sampler_seed"],
            base_config_path=data["base_config_path"],
            ego_speed_kmh=NumericRange.from_value("ego_speed_kmh", data["ego_speed_kmh"]),
            lead_speed_kmh=NumericRange.from_value("lead_speed_kmh", data["lead_speed_kmh"]),
            lead_gap_m=NumericRange.from_value("lead_gap_m", data["lead_gap_m"]),
            brake_trigger_time_s=NumericRange.from_value("brake_trigger_time_s", data["brake_trigger_time_s"]),
            brake_intensity=NumericRange.from_value("brake_intensity", data["brake_intensity"]),
            ego_collision_avoidance_enabled=data["ego_collision_avoidance_enabled"],
            simulation_seed_minimum=data["simulation_seed_minimum"],
            weather_preset=data["weather_preset"],
            road_friction=float(friction),
        )


def _stratified_values(bounds: NumericRange, count: int, rng: random.Random) -> list[float]:
    values = [bounds.interpolate((index + rng.random()) / count) for index in range(count)]
    rng.shuffle(values)
    return values


def sample_emergency_brake_configs(
    sampling: RiskSamplingConfig,
    base_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """生成不重复且能通过 DrivingScenarioConfig 的实际CARLA配置。"""
    rng = random.Random(sampling.sampler_seed)
    columns = {
        "ego_target_speed_kmh": _stratified_values(sampling.ego_speed_kmh, sampling.sample_count, rng),
        "lead_target_speed_kmh": _stratified_values(sampling.lead_speed_kmh, sampling.sample_count, rng),
        "lead_gap_m": _stratified_values(sampling.lead_gap_m, sampling.sample_count, rng),
        "brake_trigger_time_s": _stratified_values(sampling.brake_trigger_time_s, sampling.sample_count, rng),
        "brake_intensity": _stratified_values(sampling.brake_intensity, sampling.sample_count, rng),
    }
    samples: list[dict[str, Any]] = []
    for index in range(sampling.sample_count):
        item = dict(base_config)
        item.update({name: round(values[index], 6) for name, values in columns.items()})
        item["scenario_type"] = "emergency_brake"
        item["random_seed"] = sampling.simulation_seed_minimum + index
        item["minimum_safe_distance_m"] = 0.0
        item["ego_collision_avoidance_enabled"] = sampling.ego_collision_avoidance_enabled
        try:
            DrivingScenarioConfig.from_mapping(item)
        except DrivingScenarioError as exc:
            raise RiskSamplingError(f"采样结果 {index} 无法运行: {exc}") from exc
        samples.append(item)
    signatures = {json.dumps(item, sort_keys=True) for item in samples}
    if len(signatures) != len(samples):
        raise RiskSamplingError("采样结果包含重复配置。")
    return samples


def write_sampled_configs(
    sampling: RiskSamplingConfig,
    samples: list[dict[str, Any]],
    output_directory: Path,
) -> list[dict[str, Any]]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        sample_id = f"sample-{index:03d}"
        path = output_directory / f"{sample_id}.json"
        path.write_text(json.dumps(sample, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest.append({
            "sample_id": sample_id,
            "config_path": str(path),
            "weather_preset": sampling.weather_preset,
            "road_friction": sampling.road_friction,
        })
    return manifest
