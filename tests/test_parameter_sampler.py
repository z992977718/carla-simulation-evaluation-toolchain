"""D13 急刹风险参数采样测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from data_generation.parameter_sampler import (
    RiskSamplingConfig,
    RiskSamplingError,
    sample_emergency_brake_configs,
    write_sampled_configs,
)
from test_driving_scenario import emergency_brake_mapping


class ParameterSamplerTest(unittest.TestCase):
    def _sampling(self) -> RiskSamplingConfig:
        return RiskSamplingConfig.from_json(
            Path(__file__).resolve().parent.parent / "configs" / "risk_sampling.json"
        )

    def test_is_reproducible_unique_and_valid(self) -> None:
        sampling = self._sampling()
        first = sample_emergency_brake_configs(sampling, emergency_brake_mapping())
        second = sample_emergency_brake_configs(sampling, emergency_brake_mapping())
        self.assertEqual(first, second)
        self.assertEqual(len(first), 24)
        self.assertEqual(len({json.dumps(item, sort_keys=True) for item in first}), 24)
        self.assertEqual({item["random_seed"] for item in first}, set(range(13000, 13024)))
        self.assertTrue(all(item["minimum_safe_distance_m"] == 0.0 for item in first))
        self.assertTrue(all(item["ego_collision_avoidance_enabled"] is True for item in first))

    def test_writes_manifest_and_configs(self) -> None:
        sampling = self._sampling()
        samples = sample_emergency_brake_configs(sampling, emergency_brake_mapping())
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_sampled_configs(sampling, samples[:2], Path(directory))
            self.assertEqual([item["sample_id"] for item in manifest], ["sample-001", "sample-002"])
            self.assertTrue(all(Path(item["config_path"]).is_file() for item in manifest))

    def test_rejects_too_small_sample_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sampling.json"
            data = json.loads((Path(__file__).resolve().parent.parent / "configs" / "risk_sampling.json").read_text(encoding="utf-8"))
            data["sample_count"] = 19
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(RiskSamplingError, "sample_count"):
                RiskSamplingConfig.from_json(path)

    def test_collision_avoidance_mode_is_explicit_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(__file__).resolve().parent.parent / "configs" / "risk_sampling.json"
            data = json.loads(source.read_text(encoding="utf-8"))
            data["ego_collision_avoidance_enabled"] = False
            path = Path(directory) / "sampling.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            sampling = RiskSamplingConfig.from_json(path)
            samples = sample_emergency_brake_configs(sampling, emergency_brake_mapping())
            self.assertTrue(all(item["ego_collision_avoidance_enabled"] is False for item in samples))

            data["ego_collision_avoidance_enabled"] = 1
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(RiskSamplingError, "必须是布尔值"):
                RiskSamplingConfig.from_json(path)


if __name__ == "__main__":
    unittest.main()
