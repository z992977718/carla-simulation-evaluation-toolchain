"""D13 模型引导高风险搜索测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from data_generation.parameter_sampler import RiskSamplingConfig
from search.high_risk_search import generate_candidates, select_candidates
from tests.test_driving_scenario import emergency_brake_mapping


class HighRiskSearchTest(unittest.TestCase):
    def _sampling(self) -> RiskSamplingConfig:
        return RiskSamplingConfig.from_json(
            Path(__file__).resolve().parent.parent / "configs" / "risk_sampling.json"
        )

    def test_candidate_generation_is_reproducible_and_valid(self) -> None:
        first = generate_candidates(self._sampling(), emergency_brake_mapping(), 20, 7)
        second = generate_candidates(self._sampling(), emergency_brake_mapping(), 20, 7)
        self.assertEqual(first, second)
        self.assertEqual(len({json.dumps(item["config"], sort_keys=True) for item in first}), 20)
        self.assertEqual(
            {item["config"]["ego_collision_avoidance_enabled"] for item in first},
            {True, False},
        )

    def test_selection_uses_highest_scores_and_disjoint_baseline(self) -> None:
        candidates = generate_candidates(self._sampling(), emergency_brake_mapping(), 20, 8)
        predictions = [
            {
                "risk_level": "high" if index >= 17 else "low",
                "risk_score": index / 20,
                "probabilities": {"low": 1 - index / 20, "medium": 0.0, "high": index / 20},
            }
            for index in range(20)
        ]
        selected = select_candidates(candidates, predictions, 3, 9)
        guided = [item for item in selected if item["strategy"] == "model_guided"]
        baseline = [item for item in selected if item["strategy"] == "random_baseline"]
        self.assertEqual([item["predicted_high_probability"] for item in guided], [0.95, 0.9, 0.85])
        self.assertFalse({item["candidate_id"] for item in guided} & {item["candidate_id"] for item in baseline})


if __name__ == "__main__":
    unittest.main()
