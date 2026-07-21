"""风险数据加载、无泄漏划分、小型多任务MLP和评价工具。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ai.risk_schema import FEATURE_NAMES, RISK_LEVELS, RISK_TO_INDEX

class RiskModelError(ValueError):
    """表示数据集或模型参数无法用于训练。"""


@dataclass(frozen=True)
class RiskDataset:
    features: np.ndarray
    class_targets: np.ndarray
    score_targets: np.ndarray
    run_ids: tuple[str, ...]
    parameter_group_ids: tuple[str, ...]


@dataclass(frozen=True)
class DatasetSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def _parse_bool(value: str) -> float:
    normalized = value.strip().lower()
    if normalized == "true":
        return 1.0
    if normalized == "false":
        return 0.0
    raise RiskModelError(f"布尔特征值无效: {value!r}")


def load_risk_dataset(path: Path) -> RiskDataset:
    try:
        with Path(path).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        raise RiskModelError(f"读取风险数据集失败: {path}: {exc}") from exc
    if len(rows) < 20:
        raise RiskModelError("风险数据集至少需要20条真实样本。")
    features, classes, scores, run_ids, parameter_group_ids = [], [], [], [], []
    for row_number, row in enumerate(rows, start=2):
        try:
            feature_row = [
                _parse_bool(row[name]) if name == "ego_collision_avoidance_enabled" else float(row[name])
                for name in FEATURE_NAMES
            ]
            level = row["risk_level"]
            class_index = RISK_TO_INDEX[level]
            score = float(row["risk_score"])
            run_id = row["run_id"].strip()
        except (KeyError, TypeError, ValueError, RiskModelError) as exc:
            raise RiskModelError(f"风险数据集第{row_number}行无效: {exc}") from exc
        if not run_id:
            raise RiskModelError(f"风险数据集第{row_number}行缺少run_id。")
        features.append(feature_row)
        classes.append(class_index)
        scores.append(score)
        run_ids.append(run_id)
        parameter_group_ids.append("|".join(f"{value:.6f}" for value in feature_row[:-1]))
    if len(set(run_ids)) != len(run_ids):
        raise RiskModelError("风险数据集存在重复run_id，可能导致数据泄漏。")
    if set(classes) != set(range(len(RISK_LEVELS))):
        raise RiskModelError("风险数据集必须同时包含low、medium和high。")
    return RiskDataset(
        features=np.asarray(features, dtype=np.float32),
        class_targets=np.asarray(classes, dtype=np.int64),
        score_targets=np.asarray(scores, dtype=np.float32),
        run_ids=tuple(run_ids),
        parameter_group_ids=tuple(parameter_group_ids),
    )


def split_dataset(dataset: RiskDataset, random_seed: int = 42) -> DatasetSplit:
    groups: dict[str, list[int]] = {}
    for index, group_id in enumerate(dataset.parameter_group_ids):
        groups.setdefault(group_id, []).append(index)
    group_ids = np.asarray(list(groups), dtype=object)
    # 每组用风险最低成员的等级分层；配对干预组通常包含安全模式和危险模式。
    group_classes = np.asarray([
        int(dataset.class_targets[groups[group_id]].min()) for group_id in group_ids
    ])
    try:
        train_groups, remaining_groups = train_test_split(
            group_ids,
            test_size=0.40,
            random_state=random_seed,
            stratify=group_classes,
        )
        remaining_class_by_group = {
            group_id: int(dataset.class_targets[groups[group_id]].min())
            for group_id in remaining_groups
        }
        validation_groups, test_groups = train_test_split(
            remaining_groups,
            test_size=0.50,
            random_state=random_seed,
            stratify=[remaining_class_by_group[group_id] for group_id in remaining_groups],
        )
    except ValueError as exc:
        raise RiskModelError(f"参数组分层划分失败: {exc}") from exc

    def expand(selected: np.ndarray) -> np.ndarray:
        return np.sort(np.asarray([
            index for group_id in selected for index in groups[str(group_id)]
        ], dtype=np.int64))

    return DatasetSplit(expand(train_groups), expand(validation_groups), expand(test_groups))


class RiskMLP(nn.Module):
    def __init__(
        self,
        feature_mean: np.ndarray | torch.Tensor,
        feature_scale: np.ndarray | torch.Tensor,
        hidden_sizes: tuple[int, int] = (16, 8),
    ) -> None:
        super().__init__()
        mean = torch.as_tensor(feature_mean, dtype=torch.float32)
        scale = torch.as_tensor(feature_scale, dtype=torch.float32)
        if mean.shape != (len(FEATURE_NAMES),) or scale.shape != mean.shape:
            raise RiskModelError("MLP标准化参数形状无效。")
        if torch.any(scale <= 0):
            raise RiskModelError("MLP标准化scale必须大于0。")
        self.register_buffer("feature_mean", mean)
        self.register_buffer("feature_scale", scale)
        self.shared = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(hidden_sizes[1], len(RISK_LEVELS))
        self.regressor = nn.Sequential(nn.Linear(hidden_sizes[1], 1), nn.Sigmoid())

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = (features - self.feature_mean) / self.feature_scale
        hidden = self.shared(normalized)
        return self.classifier(hidden), self.regressor(hidden)


def classification_metrics(
    true_classes: np.ndarray,
    predicted_classes: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(true_classes, predicted_classes)),
        "precision_macro": float(precision_score(true_classes, predicted_classes, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(true_classes, predicted_classes, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(true_classes, predicted_classes, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(true_classes, predicted_classes, labels=range(len(RISK_LEVELS))).tolist(),
        "class_order": list(RISK_LEVELS),
    }
    try:
        result["roc_auc_ovr_macro"] = float(
            roc_auc_score(true_classes, probabilities, multi_class="ovr", average="macro")
        )
        result["roc_auc_unavailable_reason"] = None
    except ValueError as exc:
        result["roc_auc_ovr_macro"] = None
        result["roc_auc_unavailable_reason"] = str(exc)
    return result


def evaluate_predictions(
    true_classes: np.ndarray,
    true_scores: np.ndarray,
    probabilities: np.ndarray,
    predicted_scores: np.ndarray,
) -> dict[str, Any]:
    result = classification_metrics(true_classes, probabilities.argmax(axis=1), probabilities)
    result["risk_score_mae"] = float(mean_absolute_error(true_scores, predicted_scores))
    return result


def set_deterministic_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
