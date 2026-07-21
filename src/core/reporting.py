"""从真实批次状态与 run 产物生成无需 CARLA 的 Markdown 评测报告。"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any, Iterable

from .batch_analysis import calculate_batch_statistics
from .worker_state import TaskRecord, WorkerStateError


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkerStateError(f"读取报告数据失败: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise WorkerStateError(f"报告数据根节点必须是对象: {path}")
    return value


def load_tasks_without_recovery(path: Path) -> list[TaskRecord]:
    data = _load_json(path)
    try:
        return [TaskRecord.from_dict(item) for item in data["tasks"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkerStateError(f"批次状态格式无效: {path}: {exc}") from exc


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        raise WorkerStateError(f"读取图表数据失败: {path}: {exc}") from exc


def _number(value: object) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _line_points(
    rows: Iterable[dict[str, str]], x_field: str, y_field: str
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for row in rows:
        x = _number(row.get(x_field))
        y = _number(row.get(y_field))
        if x is not None and y is not None:
            points.append((x, y))
    return points


def _write_svg_chart(
    path: Path,
    title: str,
    series: list[tuple[str, list[tuple[float, float]], str]],
    x_label: str,
    y_label: str,
) -> bool:
    available = [(label, points, color) for label, points, color in series if points]
    if not available:
        return False
    all_points = [point for _, points, _ in available for point in points]
    x_values = [point[0] for point in all_points]
    y_values = [point[1] for point in all_points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 1.0
    width, height = 760, 400
    left, top, plot_width, plot_height = 70, 45, 650, 290

    def transform(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        return (
            left + (x - x_min) / (x_max - x_min) * plot_width,
            top + plot_height - (y - y_min) / (y_max - y_min) * plot_height,
        )

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="16">{escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#333"/>',
        f'<text x="{left + plot_width / 2}" y="382" text-anchor="middle" font-family="sans-serif" font-size="12">{escape(x_label)}</text>',
        f'<text x="18" y="{top + plot_height / 2}" text-anchor="middle" transform="rotate(-90 18 {top + plot_height / 2})" font-family="sans-serif" font-size="12">{escape(y_label)}</text>',
        f'<text x="{left}" y="{top + plot_height + 18}" text-anchor="middle" font-family="monospace" font-size="10">{x_min:.3g}</text>',
        f'<text x="{left + plot_width}" y="{top + plot_height + 18}" text-anchor="middle" font-family="monospace" font-size="10">{x_max:.3g}</text>',
        f'<text x="{left - 7}" y="{top + plot_height}" text-anchor="end" font-family="monospace" font-size="10">{y_min:.3g}</text>',
        f'<text x="{left - 7}" y="{top + 4}" text-anchor="end" font-family="monospace" font-size="10">{y_max:.3g}</text>',
    ]
    legend_x = left + 8
    for index, (label, points, color) in enumerate(available):
        coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in map(transform, points))
        elements.append(
            f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="1.6"/>'
        )
        elements.append(
            f'<text x="{legend_x + index * 150}" y="{height - 4}" font-family="sans-serif" font-size="11" fill="{color}">{escape(label)}</text>'
        )
    elements.append("</svg>\n")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(elements), encoding="utf-8")
    except OSError as exc:
        raise WorkerStateError(f"写入报告图表失败: {path}: {exc}") from exc
    return True


def _fmt(value: object, digits: int = 3) -> str:
    number = _number(value)
    return f"{number:.{digits}f}" if number is not None else "无数据"


def _markdown_cell(value: object) -> str:
    return str(value if value not in (None, "") else "-").replace("|", "\\|").replace("\n", " ")


def generate_evaluation_report(
    state_path: Path,
    runs_root: Path,
    output_path: Path,
    requirements_path: Path | None = None,
) -> dict[str, Any]:
    tasks = load_tasks_without_recovery(Path(state_path))
    statistics = calculate_batch_statistics(tasks)
    runs_root = Path(runs_root).resolve()
    output_path = Path(output_path)
    assets_root = output_path.parent / "assets"
    run_records: list[dict[str, Any]] = []
    data_warnings: list[str] = []

    for task in tasks:
        if not task.run_id:
            continue
        run_directory = (runs_root / task.run_id).resolve()
        if not run_directory.is_relative_to(runs_root) or not run_directory.is_dir():
            data_warnings.append(f"任务 {task.task_id} 的 run 目录不存在：{task.run_id}")
            continue
        metadata_path = run_directory / "metadata.json"
        metrics_path = run_directory / "metrics.json"
        config_path = run_directory / "scenario_config.json"
        try:
            metadata = _load_json(metadata_path)
            metrics = _load_json(metrics_path) if metrics_path.exists() else {}
            config = _load_json(config_path) if config_path.exists() else {}
        except WorkerStateError as exc:
            data_warnings.append(str(exc))
            continue

        charts: list[tuple[str, str]] = []
        trajectory_path = run_directory / "trajectory.csv"
        if trajectory_path.exists():
            trajectory = _read_csv(trajectory_path)
            chart_path = assets_root / f"{task.run_id}_trajectory.svg"
            if _write_svg_chart(chart_path, f"{task.run_id} 轨迹", [
                ("ego trajectory", _line_points(trajectory, "x_m", "y_m"), "#2563eb")
            ], "x (m)", "y (m)"):
                charts.append(("轨迹", chart_path.name))
            speed_path = assets_root / f"{task.run_id}_speed.svg"
            if _write_svg_chart(speed_path, f"{task.run_id} 速度", [
                ("ego speed", _line_points(trajectory, "simulation_time_s", "speed_kmh"), "#16a34a")
            ], "simulation time (s)", "speed (km/h)"):
                charts.append(("速度", speed_path.name))
        relative_path = run_directory / "relative_metrics.csv"
        if relative_path.exists():
            relative = _read_csv(relative_path)
            relative_chart = assets_root / f"{task.run_id}_relative.svg"
            if _write_svg_chart(relative_chart, f"{task.run_id} 相对指标", [
                ("distance (m)", _line_points(relative, "simulation_time_s", "distance_m"), "#2563eb"),
                ("TTC (s)", _line_points(relative, "simulation_time_s", "ttc_s"), "#dc2626"),
                ("THW (s)", _line_points(relative, "simulation_time_s", "thw_s"), "#9333ea"),
            ], "simulation time (s)", "value"):
                charts.append(("距离、TTC、THW", relative_chart.name))
        run_records.append({
            "task": task, "metadata": metadata, "metrics": metrics,
            "config": config, "charts": charts,
        })

    requirements = "未记录"
    if requirements_path and Path(requirements_path).exists():
        requirements = ", ".join(
            line.strip() for line in Path(requirements_path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ) or "空"
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# 自动驾驶仿真批量评测报告", "",
        "> 本报告由磁盘上的真实 Worker 状态和 run 产物生成；生成报告不连接 CARLA Server。", "",
        "## 环境与版本", "",
        f"- 报告生成时间（UTC）：`{generated_at}`",
        f"- 报告生成平台：`{platform.platform()}`",
        f"- Python：`{sys.version.split()[0]}`",
        f"- Python 依赖声明：`{requirements}`", "",
        "## 批次概览", "",
        "| 总任务 | 成功 | 失败 | 未完成 | 成功率 | 失败率 | 平均墙钟时间(s) | 吞吐(任务/min) | 最大平均阶段 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        "| {total_tasks} | {succeeded_tasks} | {failed_tasks} | {unfinished_tasks} | {success:.2f}% | {failure:.2f}% | {average} | {throughput} | {bottleneck} |".format(
            **statistics,
            success=statistics["success_rate"] * 100,
            failure=statistics["failure_rate"] * 100,
            average=_fmt(statistics["average_wall_time_s"]),
            throughput=_fmt(statistics["throughput_tasks_per_minute"]),
            bottleneck=statistics["largest_average_stage"] or "无数据",
        ), "",
        "## 任务状态", "",
        "| task_id | status | attempts | run_id | failure_stage | failure_reason |",
        "|---|---|---:|---|---|---|",
    ]
    for task in tasks:
        lines.append("| " + " | ".join(_markdown_cell(value) for value in (
            task.task_id, task.status.value, task.attempts, task.run_id,
            task.failure_stage, task.failure_reason,
        )) + " |")

    lines.extend(["", "## 单次运行结果", ""])
    if not run_records:
        lines.extend(["没有可追溯的真实 run 结果，无法生成指标表和图表。", ""])
    for record in run_records:
        task = record["task"]
        metadata, metrics, config = record["metadata"], record["metrics"], record["config"]
        lines.extend([
            f"### {task.task_id} / `{task.run_id}`", "",
            "| 场景 | 地图 | 随机种子 | 状态 | passed | 碰撞数 | 最小距离(m) | 最小TTC(s) | 最小THW(s) |",
            "|---|---|---:|---|---|---:|---:|---:|---:|",
            "| " + " | ".join(_markdown_cell(value) for value in (
                metadata.get("scenario_type"), metadata.get("target_map"),
                config.get("random_seed", metadata.get("random_seed")), metadata.get("status"),
                metrics.get("passed"), metrics.get("collision_count"),
                _fmt(metrics.get("minimum_distance_m")), _fmt(metrics.get("minimum_ttc_s")),
                _fmt(metrics.get("minimum_thw_s")),
            )) + " |", "",
            "场景参数：", "",
            "```json", json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True), "```", "",
            "阶段耗时：连接 `{}` ms，地图 `{}` ms，生成 `{}` ms，仿真 `{}` s，写结果 `{}` ms。".format(
                _fmt(task.metrics.get("connection_duration_ms")),
                _fmt(task.metrics.get("map_load_duration_ms")),
                _fmt(task.metrics.get("spawn_duration_ms")),
                _fmt(task.metrics.get("simulation_wall_time_s")),
                _fmt(task.metrics.get("result_write_duration_ms")),
            ), "",
        ])
        if record["charts"]:
            for label, filename in record["charts"]:
                lines.extend([f"![{label}](assets/{filename})", ""])
        else:
            lines.extend(["该 run 没有可绘制的真实 CSV 数据。", ""])

    lines.extend(["## 性能阶段均值", ""])
    lines.extend(["| 阶段 | 平均耗时(ms) |", "|---|---:|"])
    for name, value in statistics["stage_averages"].items():
        lines.append(f"| {name.removesuffix('_average_ms')} | {_fmt(value)} |")
    lines.extend(["", "## 失败原因分布", ""])
    if statistics["failure_reasons"]:
        for reason, count in statistics["failure_reasons"].items():
            lines.append(f"- {count} 次：{_markdown_cell(reason)}")
    else:
        lines.append("未记录失败任务。")
    if data_warnings:
        lines.extend(["", "## 数据完整性提示", ""])
        lines.extend(f"- {_markdown_cell(warning)}" for warning in data_warnings)
    lines.extend([
        "", "## 结论", "",
        "该结论仅基于本报告列出的真实批次数据；性能瓶颈按已记录阶段的平均墙钟耗时判定。",
        "", "问题与修复记录见 [problem_record.md](../../docs/problem_record.md)。", "",
    ])
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text("\n".join(lines), encoding="utf-8")
        temporary.replace(output_path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise WorkerStateError(f"写入 Markdown 报告失败: {output_path}: {exc}") from exc
    return {"task_count": len(tasks), "run_count": len(run_records), "warnings": data_warnings}
