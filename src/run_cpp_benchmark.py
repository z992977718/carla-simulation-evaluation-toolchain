"""运行 C++ 指标基准并记录可追溯环境信息。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import platform
import subprocess


LOGGER = logging.getLogger("cpp_metrics_benchmark")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--cpp-executable", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-type", default="Release")
    parser.add_argument("--compile-options", default="/O2 /W4 /permissive-")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.iterations <= 0:
        LOGGER.error("iterations 必须大于0。")
        return 2
    if not args.trajectory.is_file():
        LOGGER.error("轨迹文件不存在：%s", args.trajectory)
        return 2
    if not args.cpp_executable.is_file():
        LOGGER.error("C++ 基准程序不存在：%s", args.cpp_executable)
        return 2

    LOGGER.info(
        "运行 C++ 指标基准：rows 文件=%s，iterations=%d",
        args.trajectory,
        args.iterations,
    )
    process = subprocess.run(
        [
            str(args.cpp_executable),
            str(args.trajectory),
            str(args.iterations),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if process.returncode != 0:
        LOGGER.error(
            "C++ 基准程序退出码为 %d：%s",
            process.returncode,
            process.stderr.strip() or "无错误输出",
        )
        return 1
    try:
        benchmark = json.loads(process.stdout)
        elapsed_ms = float(benchmark["elapsed_ms"])
        if elapsed_ms <= 0:
            raise ValueError("elapsed_ms 必须大于0")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        LOGGER.error("C++ 基准输出无效：%s", error)
        return 1

    benchmark.update(
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "trajectory_path": str(args.trajectory.resolve()),
            "cpp_executable": str(args.cpp_executable.resolve()),
            "build_type": args.build_type,
            "cxx_standard": "C++17",
            "compile_options": args.compile_options,
            "operating_system": platform.platform(),
            "processor": os.environ.get("PROCESSOR_IDENTIFIER")
            or platform.processor()
            or "unknown",
            "average_ms_per_iteration": elapsed_ms / benchmark["iterations"],
            "calculations_per_second": benchmark["iterations"]
            / (elapsed_ms / 1000.0),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("基准结果已写入：%s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
