"""严格选择CPU/CUDA Execution Provider的ONNX风险预测器。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from ai.risk_schema import FEATURE_NAMES, RISK_LEVELS


class InferenceBackendUnavailable(RuntimeError):
    """表示请求的推理后端没有真正激活。"""


def preload_cuda_runtime() -> None:
    """从 ONNX Runtime extra 安装的 NVIDIA 包预加载 CUDA/cuDNN DLL。"""
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        raise InferenceBackendUnavailable(
            "当前ONNX Runtime不支持preload_dlls，请安装onnxruntime-gpu 1.21或更高版本。"
        )
    try:
        preload(directory="")
    except Exception as exc:
        raise InferenceBackendUnavailable(f"预加载CUDA/cuDNN DLL失败: {exc}") from exc


class OnnxRiskPredictor:
    def __init__(self, model_path: Path, backend: str = "cpu") -> None:
        normalized = backend.strip().lower()
        if normalized not in {"cpu", "cuda"}:
            raise ValueError("backend 必须是 cpu 或 cuda。")
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX模型不存在: {model_path}")
        available = ort.get_available_providers()
        if normalized == "cuda":
            if "CUDAExecutionProvider" not in available:
                raise InferenceBackendUnavailable(
                    f"ONNX Runtime未注册CUDAExecutionProvider，available={available}。"
                )
            preload_cuda_runtime()
            requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            requested = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=requested)
        active = self.session.get_providers()
        if normalized == "cuda" and (not active or active[0] != "CUDAExecutionProvider"):
            raise InferenceBackendUnavailable(
                f"CUDAExecutionProvider创建失败并发生回退，active={active}。"
            )
        self.backend = normalized
        self.active_providers = tuple(active)
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _validate(features: np.ndarray | list[list[float]]) -> np.ndarray:
        array = np.asarray(features, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"features形状必须是 [batch, {len(FEATURE_NAMES)}]。")
        if not np.isfinite(array).all():
            raise ValueError("features包含非有限数值。")
        return np.ascontiguousarray(array)

    def predict_arrays(
        self, features: np.ndarray | list[list[float]]
    ) -> tuple[np.ndarray, np.ndarray]:
        array = self._validate(features)
        logits, scores = self.session.run(None, {self.input_name: array})
        return np.asarray(logits), np.asarray(scores).reshape(-1)

    def predict(self, features: np.ndarray | list[list[float]]) -> list[dict[str, Any]]:
        logits, scores = self.predict_arrays(features)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        indices = probabilities.argmax(axis=1)
        return [
            {
                "risk_level": RISK_LEVELS[int(index)],
                "risk_score": float(scores[row]),
                "probabilities": {
                    level: float(probabilities[row, column])
                    for column, level in enumerate(RISK_LEVELS)
                },
                "backend": self.backend,
            }
            for row, index in enumerate(indices)
        ]
