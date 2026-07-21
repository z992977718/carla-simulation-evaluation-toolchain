"""计算单个 run 的 Python 指标并写入 metrics.json。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metrics.python_metrics import calculate_run_metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    metrics = calculate_run_metrics(args.run_dir)
    output = args.run_dir / "metrics.json"
    output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
