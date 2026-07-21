"""ONNX直接批处理与并发动态批处理真实性能测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import platform
import statistics
import subprocess
import threading
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from ai.risk_schema import FEATURE_NAMES
from .dynamic_batch_worker import DynamicBatchWorker, InferenceResponse
from .onnx_predictor import InferenceBackendUnavailable, OnnxRiskPredictor


def load_benchmark_features(path: Path) -> np.ndarray:
    try:
        with Path(path).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        raise ValueError(f"读取推理基准数据集失败: {path}: {exc}") from exc
    if not rows:
        raise ValueError(f"推理基准数据集为空: {path}")
    features: list[list[float]] = []
    for row_number, row in enumerate(rows, start=2):
        try:
            values = [
                (1.0 if row[name].strip().lower() == "true" else 0.0)
                if name == "ego_collision_avoidance_enabled"
                else float(row[name])
                for name in FEATURE_NAMES
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"推理基准数据集第{row_number}行无效: {exc}") from exc
        boolean_value = row["ego_collision_avoidance_enabled"].strip().lower()
        if boolean_value not in {"true", "false"}:
            raise ValueError(f"推理基准数据集第{row_number}行布尔特征无效。")
        features.append(values)
    result = np.asarray(features, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("推理基准数据集包含非有限特征。")
    return result


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _gpu_memory_mb() -> float | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        values = [float(line.strip()) for line in completed.stdout.splitlines() if line.strip()]
        return max(values) if completed.returncode == 0 and values else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


class GpuMemorySampler:
    def __init__(self) -> None:
        self.baseline_mb = _gpu_memory_mb()
        self.peak_mb = self.baseline_mb
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            value = _gpu_memory_mb()
            if value is not None:
                self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)

    def __enter__(self) -> "GpuMemorySampler":
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self._stop.set()
        self._thread.join(6.0)
        value = _gpu_memory_mb()
        if value is not None:
            self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)

    @property
    def delta_mb(self) -> float | None:
        if self.baseline_mb is None or self.peak_mb is None:
            return None
        return max(0.0, self.peak_mb - self.baseline_mb)


def benchmark_direct(
    predictor: OnnxRiskPredictor,
    source_features: np.ndarray,
    batch_size: int,
    iterations: int,
) -> dict[str, Any]:
    repeats = int(np.ceil(batch_size / len(source_features)))
    batch = np.tile(source_features, (repeats, 1))[:batch_size]
    for _ in range(20):
        predictor.predict_arrays(batch)
    latencies: list[float] = []
    with GpuMemorySampler() as memory:
        started = time.perf_counter()
        for _ in range(iterations):
            call_started = time.perf_counter_ns()
            predictor.predict_arrays(batch)
            latencies.append((time.perf_counter_ns() - call_started) / 1_000_000)
        elapsed = time.perf_counter() - started
    return {
        "batch_size": batch_size,
        "iterations": iterations,
        "queue_wait_ms": 0.0,
        "average_inference_latency_ms": statistics.fmean(latencies),
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "throughput_samples_per_second": batch_size * iterations / elapsed,
        "gpu_memory_baseline_mb": memory.baseline_mb,
        "peak_gpu_memory_mb": memory.peak_mb,
        "gpu_memory_delta_mb": memory.delta_mb,
        "backend": predictor.backend,
        "active_providers": list(predictor.active_providers),
    }


def benchmark_concurrent(
    predictor: OnnxRiskPredictor,
    source_features: np.ndarray,
    request_count: int = 512,
    producer_count: int = 4,
) -> dict[str, Any]:
    futures = []
    lock = threading.Lock()
    barrier = threading.Barrier(producer_count)
    worker = DynamicBatchWorker(predictor, maximum_batch_size=32, batch_window_ms=2.0)

    def produce(worker_index: int) -> None:
        local = []
        barrier.wait()
        for offset in range(worker_index, request_count, producer_count):
            local.append(worker.submit(source_features[offset % len(source_features)]))
        with lock:
            futures.extend(local)

    with GpuMemorySampler() as memory:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=producer_count) as executor:
            for index in range(producer_count):
                executor.submit(produce, index)
        responses: list[InferenceResponse] = [future.result(timeout=30.0) for future in futures]
        elapsed = time.perf_counter() - started
    records = worker.records()
    worker.close()
    total_latencies = [response.total_latency_ms for response in responses]
    queue_waits = [response.queue_wait_ms for response in responses]
    inference_latencies = [record["inference_latency_ms"] for record in records]
    batch_distribution: dict[str, int] = {}
    for record in records:
        key = str(record["batch_size"])
        batch_distribution[key] = batch_distribution.get(key, 0) + 1
    return {
        "request_count": request_count,
        "producer_count": producer_count,
        "maximum_batch_size": 32,
        "batch_window_ms": 2.0,
        "batch_size_distribution": batch_distribution,
        "average_batch_size": statistics.fmean(record["batch_size"] for record in records),
        "average_queue_wait_ms": statistics.fmean(queue_waits),
        "average_inference_latency_ms": statistics.fmean(inference_latencies),
        "p50_latency_ms": _percentile(total_latencies, 50),
        "p95_latency_ms": _percentile(total_latencies, 95),
        "throughput_samples_per_second": request_count / elapsed,
        "gpu_memory_baseline_mb": memory.baseline_mb,
        "peak_gpu_memory_mb": memory.peak_mb,
        "gpu_memory_delta_mb": memory.delta_mb,
        "backend": predictor.backend,
        "active_providers": list(predictor.active_providers),
        "result_count": len(responses),
    }


def run_benchmarks(model_path: Path, dataset_path: Path, output_path: Path) -> dict[str, Any]:
    features = load_benchmark_features(dataset_path)
    result: dict[str, Any] = {
        "platform": platform.platform(),
        "onnxruntime_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "batch_sizes": [1, 8, 16, 32],
        "backends": {},
    }
    for backend in ("cpu", "cuda"):
        try:
            session_memory_before_mb = _gpu_memory_mb()
            predictor = OnnxRiskPredictor(model_path, backend=backend)
            session_memory_after_mb = _gpu_memory_mb()
            direct = [
                benchmark_direct(
                    predictor,
                    features,
                    batch_size,
                    iterations=max(100, 3200 // batch_size),
                )
                for batch_size in (1, 8, 16, 32)
            ]
            concurrent = benchmark_concurrent(predictor, features)
        except (InferenceBackendUnavailable, OSError, RuntimeError) as exc:
            result["backends"][backend] = {"available": False, "error": str(exc)}
        else:
            result["backends"][backend] = {
                "available": True,
                "session_creation_gpu_memory_before_mb": session_memory_before_mb,
                "session_creation_gpu_memory_after_mb": session_memory_after_mb,
                "session_creation_gpu_memory_delta_mb": (
                    max(0.0, session_memory_after_mb - session_memory_before_mb)
                    if session_memory_before_mb is not None and session_memory_after_mb is not None
                    else None
                ),
                "direct_batch_benchmarks": direct,
                "concurrent_dynamic_batch": concurrent,
            }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
