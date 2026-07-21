"""执行D13 ONNX CPU/GPU、批量和并发基准。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from inference.benchmark import run_benchmarks


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="运行ONNX风险模型真实性能基准。")
    parser.add_argument("--model", type=Path, default=root / "models" / "risk_model.onnx")
    parser.add_argument("--dataset", type=Path, default=root / "datasets" / "scenario_risk_dataset.csv")
    parser.add_argument("--output", type=Path, default=root / "results" / "ai" / "inference_benchmark.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        result = run_benchmarks(args.model.resolve(), args.dataset.resolve(), args.output.resolve())
    except Exception as exc:
        logging.error("推理基准失败: %s", exc)
        return 1
    cpu = result["backends"]["cpu"]
    cuda = result["backends"]["cuda"]
    logging.info(
        "推理基准完成: CPU=%s, CUDA=%s, output=%s",
        cpu["available"], cuda["available"], args.output.resolve(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
