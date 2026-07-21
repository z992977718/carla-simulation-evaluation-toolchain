"""动态批处理、结果分发和关闭测试。"""

from __future__ import annotations

import unittest

import numpy as np

from inference.dynamic_batch_worker import DynamicBatchWorker


class FakePredictor:
    backend = "fake"

    def predict(self, features: np.ndarray) -> list[dict[str, object]]:
        return [{"value": float(row[0]), "backend": self.backend} for row in features]


class DynamicBatchWorkerTest(unittest.TestCase):
    def test_batches_and_distributes_results(self) -> None:
        worker = DynamicBatchWorker(FakePredictor(), maximum_batch_size=4, batch_window_ms=20)
        futures = [worker.submit([index, 0, 0, 0, 0, 0]) for index in range(10)]
        responses = [future.result(timeout=2) for future in futures]
        worker.close()
        self.assertEqual([response.prediction["value"] for response in responses], list(map(float, range(10))))
        self.assertEqual(sum(record["batch_size"] for record in worker.records()), 10)
        self.assertTrue(all(1 <= response.batch_size <= 4 for response in responses))

    def test_invalid_request_and_submit_after_close_are_rejected(self) -> None:
        worker = DynamicBatchWorker(FakePredictor())
        with self.assertRaisesRegex(ValueError, "6个"):
            worker.submit([1, 2])
        worker.close()
        with self.assertRaisesRegex(RuntimeError, "已经关闭"):
            worker.submit([0, 0, 0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
