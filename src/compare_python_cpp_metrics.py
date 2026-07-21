"""对同一轨迹执行 Python/C++ 指标一致性检查。"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import subprocess

from metrics.python_metrics import calculate_metrics, load_trajectory


LOGGER = logging.getLogger("metrics_consistency")


def parse_cpp_output(output: str) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        key, separator, value = line.partition("=")
        if not separator or not key or not value:
            raise ValueError(f"C++ 指标输出格式无效：{line!r}")
        metrics[key] = int(value) if key == "row_count" else float(value)
    if not metrics:
        raise ValueError("C++ 指标程序未输出任何指标。")
    return metrics


def compare_metrics(
    python_metrics: dict[str, float | int],
    cpp_metrics: dict[str, float | int],
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> dict[str, object]:
    if python_metrics.keys() != cpp_metrics.keys():
        missing_cpp = sorted(python_metrics.keys() - cpp_metrics.keys())
        missing_python = sorted(cpp_metrics.keys() - python_metrics.keys())
        raise ValueError(
            "Python/C++ 指标字段不一致："
            f"C++ 缺少 {missing_cpp}，Python 缺少 {missing_python}。"
        )

    comparisons: dict[str, object] = {}
    all_passed = True
    for key, python_value in python_metrics.items():
        cpp_value = cpp_metrics[key]
        passed = (
            python_value == cpp_value
            if key == "row_count"
            else math.isclose(
                float(python_value),
                float(cpp_value),
                rel_tol=relative_tolerance,
                abs_tol=absolute_tolerance,
            )
        )
        all_passed = all_passed and passed
        comparisons[key] = {
            "python": python_value,
            "cpp": cpp_value,
            "absolute_difference": abs(float(python_value) - float(cpp_value)),
            "passed": passed,
        }
    return {
        "passed": all_passed,
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
        "metrics": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cpp-executable", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--relative-tolerance", type=float, default=1e-12)
    parser.add_argument("--absolute-tolerance", type=float, default=1e-12)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    trajectory_path = args.run_dir / "trajectory.csv"
    output_path = args.output or args.run_dir / "cpp_consistency.json"
    if not trajectory_path.is_file():
        LOGGER.error("轨迹文件不存在：%s", trajectory_path)
        return 2
    if not args.cpp_executable.is_file():
        LOGGER.error("C++ 指标程序不存在：%s", args.cpp_executable)
        return 2

    try:
        LOGGER.info("计算 Python 指标：%s", trajectory_path)
        python_metrics = calculate_metrics(load_trajectory(trajectory_path))
        LOGGER.info("运行 C++ 指标程序：%s", args.cpp_executable)
        process = subprocess.run(
            [str(args.cpp_executable), str(trajectory_path)],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if process.returncode != 0:
            raise RuntimeError(
                f"C++ 指标程序退出码为 {process.returncode}："
                f"{process.stderr.strip() or '无错误输出'}"
            )
        cpp_metrics = parse_cpp_output(process.stdout)
        result = compare_metrics(
            python_metrics,
            cpp_metrics,
            relative_tolerance=args.relative_tolerance,
            absolute_tolerance=args.absolute_tolerance,
        )
        result["trajectory_path"] = str(trajectory_path.resolve())
        result["cpp_executable"] = str(args.cpp_executable.resolve())
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, RuntimeError) as error:
        LOGGER.error("指标一致性检查失败：%s", error)
        return 1

    if not result["passed"]:
        LOGGER.error("Python/C++ 指标超出容差，详情：%s", output_path)
        return 1
    LOGGER.info("Python/C++ 指标在容差内一致：%s", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
