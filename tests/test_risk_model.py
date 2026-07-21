"""D13风险模型数据、划分和MLP形状测试。"""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ai.risk_model import FEATURE_NAMES, RiskMLP, RiskModelError, load_risk_dataset, split_dataset


class RiskModelTest(unittest.TestCase):
    def _dataset(self, path: Path, duplicate: bool = False) -> None:
        fields = list(FEATURE_NAMES) + ["risk_level", "risk_score", "run_id"]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            levels = ["low"] * 12 + ["medium"] * 8 + ["high"] * 10
            for index, level in enumerate(levels):
                writer.writerow({
                    "ego_target_speed_kmh": 20 + index,
                    "lead_gap_m": 10 + index,
                    "lead_target_speed_kmh": 15 + index,
                    "brake_trigger_time_s": 1 + index / 10,
                    "brake_intensity": 0.5 + index / 100,
                    "ego_collision_avoidance_enabled": str(index % 2 == 0),
                    "risk_level": level,
                    "risk_score": index / 30,
                    "run_id": "run-0" if duplicate and index == 1 else f"run-{index}",
                })

    def test_load_and_split_have_no_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            self._dataset(path)
            data = load_risk_dataset(path)
            split = split_dataset(data)
            sets = [set(part.tolist()) for part in (split.train, split.validation, split.test)]
            self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
            self.assertEqual(sum(map(len, sets)), 30)
            group_sets = [
                {data.parameter_group_ids[index] for index in part}
                for part in (split.train, split.validation, split.test)
            ]
            self.assertFalse(
                group_sets[0] & group_sets[1]
                or group_sets[0] & group_sets[2]
                or group_sets[1] & group_sets[2]
            )

    def test_paired_interventions_stay_in_same_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired.csv"
            fields = list(FEATURE_NAMES) + ["risk_level", "risk_score", "run_id"]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for group in range(15):
                    for mode in (True, False):
                        writer.writerow({
                            "ego_target_speed_kmh": 20 + group,
                            "lead_gap_m": 10 + group,
                            "lead_target_speed_kmh": 15 + group,
                            "brake_trigger_time_s": 1 + group / 10,
                            "brake_intensity": 0.5 + group / 100,
                            "ego_collision_avoidance_enabled": str(mode),
                            "risk_level": ("medium" if group < 5 else "low") if mode else "high",
                            "risk_score": 0.4 if mode else 0.9,
                            "run_id": f"pair-{group}-{mode}",
                        })
            data = load_risk_dataset(path)
            split = split_dataset(data)
        ownership: dict[str, int] = {}
        for split_index, indices in enumerate((split.train, split.validation, split.test)):
            for index in indices:
                group_id = data.parameter_group_ids[index]
                if group_id in ownership:
                    self.assertEqual(ownership[group_id], split_index)
                ownership[group_id] = split_index
        self.assertEqual(len(ownership), 15)

    def test_duplicate_run_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            self._dataset(path, duplicate=True)
            with self.assertRaisesRegex(RiskModelError, "重复run_id"):
                load_risk_dataset(path)

    def test_mlp_output_shapes(self) -> None:
        model = RiskMLP(np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32))
        logits, scores = model(torch.zeros((4, 6)))
        self.assertEqual(tuple(logits.shape), (4, 3))
        self.assertEqual(tuple(scores.shape), (4, 1))
        self.assertTrue(torch.all((scores >= 0) & (scores <= 1)))


if __name__ == "__main__":
    unittest.main()
