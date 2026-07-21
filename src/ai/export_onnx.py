"""导出动态batch ONNX并比较PyTorch/ONNX Runtime CPU输出。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ai.risk_model import RiskMLP, load_risk_dataset
from inference.onnx_predictor import OnnxRiskPredictor


def export_and_validate(
    checkpoint_path: Path,
    dataset_path: Path,
    output_path: Path,
    result_path: Path,
    tolerance: float = 1e-5,
) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = RiskMLP(checkpoint["feature_mean"], checkpoint["feature_scale"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.onnx")
    example = torch.zeros((2, len(checkpoint["feature_names"])), dtype=torch.float32)
    torch.onnx.export(
        model,
        example,
        temporary,
        input_names=["features"],
        output_names=["risk_logits", "risk_score"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "risk_logits": {0: "batch_size"},
            "risk_score": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    checked = onnx.load(str(temporary))
    onnx.checker.check_model(checked)
    temporary.replace(output_path)

    dataset = load_risk_dataset(dataset_path)
    sample = dataset.features
    with torch.no_grad():
        torch_logits, torch_scores = model(torch.from_numpy(sample))
    predictor = OnnxRiskPredictor(output_path, backend="cpu")
    onnx_logits, onnx_scores = predictor.predict_arrays(sample)
    logits_difference = float(np.max(np.abs(torch_logits.numpy() - onnx_logits)))
    score_difference = float(np.max(np.abs(torch_scores.numpy().reshape(-1) - onnx_scores)))
    if logits_difference > tolerance or score_difference > tolerance:
        raise RuntimeError(
            f"PyTorch/ONNX输出超过容差: logits={logits_difference}, score={score_difference}, tolerance={tolerance}"
        )
    result: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint_path": str(checkpoint_path),
        "onnx_path": str(output_path),
        "opset_version": 17,
        "dynamic_batch": True,
        "validation_samples": len(sample),
        "maximum_logits_absolute_difference": logits_difference,
        "maximum_score_absolute_difference": score_difference,
        "tolerance": tolerance,
        "onnx_model_size_bytes": output_path.stat().st_size,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "active_providers": list(predictor.active_providers),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="导出并验证D13风险MLP ONNX模型。")
    parser.add_argument("--checkpoint", type=Path, default=project_root / "models" / "risk_mlp.pt")
    parser.add_argument("--dataset", type=Path, default=project_root / "datasets" / "scenario_risk_dataset.csv")
    parser.add_argument("--output", type=Path, default=project_root / "models" / "risk_model.onnx")
    parser.add_argument("--result", type=Path, default=project_root / "results" / "ai" / "onnx_validation.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        result = export_and_validate(
            args.checkpoint.resolve(), args.dataset.resolve(),
            args.output.resolve(), args.result.resolve(),
        )
    except Exception as exc:
        logging.error("ONNX导出或一致性验证失败: %s", exc)
        return 1
    logging.info(
        "ONNX导出完成: samples=%d, logits_max_diff=%.3g, score_max_diff=%.3g, size=%d bytes",
        result["validation_samples"], result["maximum_logits_absolute_difference"],
        result["maximum_score_absolute_difference"], result["onnx_model_size_bytes"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
