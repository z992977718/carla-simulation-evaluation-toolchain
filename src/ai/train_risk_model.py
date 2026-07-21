"""训练Random Forest基线与小型PyTorch多任务MLP。"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import time
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import torch
from torch import nn

from .risk_model import (
    FEATURE_NAMES,
    RISK_LEVELS,
    DatasetSplit,
    RiskMLP,
    RiskModelError,
    evaluate_predictions,
    load_risk_dataset,
    set_deterministic_seeds,
    split_dataset,
)


def _atomic_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _portable_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _split_record(split: DatasetSplit, run_ids: tuple[str, ...]) -> dict[str, list[str]]:
    return {
        "train_run_ids": [run_ids[index] for index in split.train],
        "validation_run_ids": [run_ids[index] for index in split.validation],
        "test_run_ids": [run_ids[index] for index in split.test],
    }


def train_models(
    dataset_path: Path,
    models_root: Path,
    results_root: Path,
    random_seed: int = 42,
    maximum_epochs: int = 500,
) -> dict[str, Any]:
    set_deterministic_seeds(random_seed)
    dataset = load_risk_dataset(dataset_path)
    split = split_dataset(dataset, random_seed)
    models_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)
    project_root = models_root.resolve().parent
    split_record = _split_record(split, dataset.run_ids)
    split_groups = {
        name: sorted({dataset.parameter_group_ids[index] for index in indices})
        for name, indices in (
            ("train", split.train), ("validation", split.validation), ("test", split.test)
        )
    }
    group_overlap = bool(
        set(split_groups["train"]) & set(split_groups["validation"])
        or set(split_groups["train"]) & set(split_groups["test"])
        or set(split_groups["validation"]) & set(split_groups["test"])
    )
    if group_overlap:
        raise RiskModelError("参数组在训练、验证或测试集合之间发生泄漏。")
    split_record.update({
        "random_seed": random_seed,
        "sample_count": len(dataset.run_ids),
        "parameter_group_count": len(set(dataset.parameter_group_ids)),
        "parameter_group_overlap": group_overlap,
        "split_parameter_group_counts": {
            name: len(group_ids) for name, group_ids in split_groups.items()
        },
    })
    _atomic_json(split_record, results_root / "data_split.json")

    rf_started = time.perf_counter()
    classifier = RandomForestClassifier(
        n_estimators=300,
        random_state=random_seed,
        class_weight="balanced",
        min_samples_leaf=1,
    )
    regressor = RandomForestRegressor(n_estimators=300, random_state=random_seed)
    classifier.fit(dataset.features[split.train], dataset.class_targets[split.train])
    regressor.fit(dataset.features[split.train], dataset.score_targets[split.train])
    rf_probabilities = classifier.predict_proba(dataset.features[split.test])
    # predict_proba列按已见class排序，扩展到固定三列。
    aligned = np.zeros((len(split.test), len(RISK_LEVELS)), dtype=np.float64)
    aligned[:, classifier.classes_.astype(int)] = rf_probabilities
    rf_scores = regressor.predict(dataset.features[split.test])
    rf_metrics = evaluate_predictions(
        dataset.class_targets[split.test], dataset.score_targets[split.test], aligned, rf_scores
    )
    rf_metrics["training_wall_time_s"] = time.perf_counter() - rf_started
    rf_metrics["feature_importance"] = {
        name: float(value) for name, value in zip(FEATURE_NAMES, classifier.feature_importances_)
    }
    rf_path = models_root / "risk_random_forest.joblib"
    joblib.dump({
        "classifier": classifier,
        "regressor": regressor,
        "feature_names": FEATURE_NAMES,
        "risk_levels": RISK_LEVELS,
    }, rf_path)

    train_features = dataset.features[split.train]
    feature_mean = train_features.mean(axis=0)
    feature_scale = train_features.std(axis=0)
    feature_scale[feature_scale < 1e-8] = 1.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RiskMLP(feature_mean, feature_scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    class_loss = nn.CrossEntropyLoss()
    score_loss = nn.MSELoss()

    x = torch.from_numpy(dataset.features).to(device)
    y_class = torch.from_numpy(dataset.class_targets).to(device)
    y_score = torch.from_numpy(dataset.score_targets).unsqueeze(1).to(device)
    train_index = torch.from_numpy(split.train).to(device)
    validation_index = torch.from_numpy(split.validation).to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = float("inf")
    best_epoch = 0
    patience, stale = 60, 0
    mlp_started = time.perf_counter()
    for epoch in range(1, maximum_epochs + 1):
        model.train()
        logits, scores = model(x[train_index])
        loss = class_loss(logits, y_class[train_index]) + score_loss(scores, y_score[train_index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits, val_scores = model(x[validation_index])
            validation_loss = (
                class_loss(val_logits, y_class[validation_index])
                + score_loss(val_scores, y_score[validation_index])
            ).item()
        if validation_loss < best_validation - 1e-7:
            best_validation = validation_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RiskModelError("MLP训练没有产生有效模型状态。")
    model.load_state_dict(best_state)
    model.eval()
    test_index = torch.from_numpy(split.test).to(device)
    with torch.no_grad():
        logits, scores = model(x[test_index])
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        predicted_scores = scores.squeeze(1).cpu().numpy()
    mlp_metrics = evaluate_predictions(
        dataset.class_targets[split.test], dataset.score_targets[split.test],
        probabilities, predicted_scores,
    )
    mlp_metrics.update({
        "training_wall_time_s": time.perf_counter() - mlp_started,
        "device": str(device),
        "best_epoch": best_epoch,
        "epochs_executed": epoch,
        "best_validation_loss": best_validation,
    })
    mlp_path = models_root / "risk_mlp.pt"
    torch.save({
        "state_dict": best_state,
        "feature_mean": feature_mean,
        "feature_scale": feature_scale,
        "feature_names": FEATURE_NAMES,
        "risk_levels": RISK_LEVELS,
        "random_seed": random_seed,
    }, mlp_path)

    result: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_path": _portable_path(dataset_path, project_root),
        "sample_count": len(dataset.run_ids),
        "feature_names": list(FEATURE_NAMES),
        "risk_levels": list(RISK_LEVELS),
        "split_counts": {
            "train": len(split.train), "validation": len(split.validation), "test": len(split.test)
        },
        "parameter_group_count": len(set(dataset.parameter_group_ids)),
        "parameter_group_overlap": group_overlap,
        "split_parameter_group_counts": {
            name: len(group_ids) for name, group_ids in split_groups.items()
        },
        "random_forest": rf_metrics,
        "pytorch_mlp": mlp_metrics,
        "environment": {
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
        },
        "artifacts": {
            "random_forest": _portable_path(rf_path, project_root),
            "pytorch_mlp": _portable_path(mlp_path, project_root),
        },
    }
    _atomic_json(result, results_root / "model_metrics.json")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="训练D13风险预测模型。")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--dataset", type=Path, default=project_root / "datasets" / "scenario_risk_dataset.csv")
    parser.add_argument("--models-dir", type=Path, default=project_root / "models")
    parser.add_argument("--results-dir", type=Path, default=project_root / "results" / "ai")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        result = train_models(args.dataset.resolve(), args.models_dir.resolve(), args.results_dir.resolve(), args.seed)
    except (OSError, RiskModelError, ValueError) as exc:
        logging.error("风险模型训练失败: %s", exc)
        return 1
    logging.info(
        "风险模型训练完成: samples=%d, RF_F1=%.4f, MLP_F1=%.4f, MLP_device=%s",
        result["sample_count"], result["random_forest"]["f1_macro"],
        result["pytorch_mlp"]["f1_macro"], result["pytorch_mlp"]["device"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
