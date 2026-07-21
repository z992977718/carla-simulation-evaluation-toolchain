"""带请求队列、动态批处理和结果分发的单推理Worker。"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import asdict, dataclass
import queue
import statistics
import threading
import time
from typing import Any, Protocol

import numpy as np

from ai.risk_schema import FEATURE_NAMES


class BatchPredictor(Protocol):
    backend: str

    def predict(self, features: np.ndarray) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class InferenceResponse:
    prediction: dict[str, Any]
    batch_size: int
    queue_wait_ms: float
    inference_latency_ms: float
    total_latency_ms: float


@dataclass(frozen=True)
class BatchRecord:
    batch_size: int
    average_queue_wait_ms: float
    maximum_queue_wait_ms: float
    inference_latency_ms: float
    backend: str


@dataclass
class _Request:
    features: np.ndarray
    submitted_ns: int
    future: Future[InferenceResponse]


class DynamicBatchWorker:
    def __init__(
        self,
        predictor: BatchPredictor,
        maximum_batch_size: int = 32,
        batch_window_ms: float = 2.0,
    ) -> None:
        if maximum_batch_size <= 0:
            raise ValueError("maximum_batch_size必须大于0。")
        if batch_window_ms < 0:
            raise ValueError("batch_window_ms不能为负数。")
        self.predictor = predictor
        self.maximum_batch_size = maximum_batch_size
        self.batch_window_ms = batch_window_ms
        self._queue: queue.Queue[_Request | None] = queue.Queue()
        self._records: list[BatchRecord] = []
        self._records_lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="dynamic-batch-worker", daemon=True)
        self._thread.start()

    def submit(self, features: list[float] | np.ndarray) -> Future[InferenceResponse]:
        if self._closed:
            raise RuntimeError("推理Worker已经关闭。")
        array = np.asarray(features, dtype=np.float32)
        if array.shape != (len(FEATURE_NAMES),) or not np.isfinite(array).all():
            raise ValueError(f"单请求features必须是{len(FEATURE_NAMES)}个有限数值。")
        future: Future[InferenceResponse] = Future()
        self._queue.put(_Request(np.ascontiguousarray(array), time.perf_counter_ns(), future))
        return future

    def _run(self) -> None:
        stop_after_batch = False
        while True:
            first = self._queue.get()
            if first is None:
                return
            requests = [first]
            deadline_ns = time.perf_counter_ns() + int(self.batch_window_ms * 1_000_000)
            while len(requests) < self.maximum_batch_size:
                remaining_s = (deadline_ns - time.perf_counter_ns()) / 1_000_000_000
                if remaining_s <= 0:
                    break
                try:
                    item = self._queue.get(timeout=remaining_s)
                except queue.Empty:
                    break
                if item is None:
                    stop_after_batch = True
                    break
                requests.append(item)

            inference_started_ns = time.perf_counter_ns()
            waits = [(inference_started_ns - item.submitted_ns) / 1_000_000 for item in requests]
            try:
                predictions = self.predictor.predict(np.stack([item.features for item in requests]))
                if len(predictions) != len(requests):
                    raise RuntimeError("推理结果数量与请求数量不一致。")
            except Exception as exc:
                for item in requests:
                    item.future.set_exception(exc)
            else:
                completed_ns = time.perf_counter_ns()
                inference_ms = (completed_ns - inference_started_ns) / 1_000_000
                for item, prediction, wait_ms in zip(requests, predictions, waits):
                    item.future.set_result(InferenceResponse(
                        prediction=prediction,
                        batch_size=len(requests),
                        queue_wait_ms=wait_ms,
                        inference_latency_ms=inference_ms,
                        total_latency_ms=(completed_ns - item.submitted_ns) / 1_000_000,
                    ))
                with self._records_lock:
                    self._records.append(BatchRecord(
                        batch_size=len(requests),
                        average_queue_wait_ms=statistics.fmean(waits),
                        maximum_queue_wait_ms=max(waits),
                        inference_latency_ms=inference_ms,
                        backend=self.predictor.backend,
                    ))
            if stop_after_batch:
                return

    def records(self) -> list[dict[str, Any]]:
        with self._records_lock:
            return [asdict(record) for record in self._records]

    def close(self, timeout_seconds: float = 10.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout_seconds)
        if self._thread.is_alive():
            raise RuntimeError("推理Worker未在超时时间内退出。")

    def __enter__(self) -> "DynamicBatchWorker":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
