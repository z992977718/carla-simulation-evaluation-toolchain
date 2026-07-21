"""ONNX预测器输入校验测试。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from inference.onnx_predictor import OnnxRiskPredictor, preload_cuda_runtime


class OnnxPredictorTest(unittest.TestCase):
    def test_feature_shape_and_values_are_strict(self) -> None:
        with self.assertRaisesRegex(ValueError, "形状"):
            OnnxRiskPredictor._validate(np.zeros((2, 5), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "非有限"):
            values = np.zeros((2, 6), dtype=np.float32)
            values[0, 0] = np.nan
            OnnxRiskPredictor._validate(values)

    def test_valid_input_becomes_contiguous_float32(self) -> None:
        result = OnnxRiskPredictor._validate([[1, 2, 3, 4, 5, 0]])
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(result.flags.c_contiguous)

    def test_cuda_runtime_uses_nvidia_site_packages(self) -> None:
        with patch("inference.onnx_predictor.ort.preload_dlls") as preload:
            preload_cuda_runtime()
        preload.assert_called_once_with(directory="")


if __name__ == "__main__":
    unittest.main()
