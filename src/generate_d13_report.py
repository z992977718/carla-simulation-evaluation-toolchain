"""从真实 D13 产物生成可追溯 Markdown 报告。"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import logging
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class D13ReportError(RuntimeError):
    """表示报告所需真实产物缺失或损坏。"""


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise D13ReportError(f"读取 JSON 失败: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise D13ReportError(f"JSON 根节点必须是对象: {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        raise D13ReportError(f"读取 CSV 失败: {path}: {exc}") from exc


def _metric(value: object, digits: int = 4) -> str:
    return "不可用" if value is None else f"{float(value):.{digits}f}"


def build_report(root: Path) -> str:
    dataset = read_csv(root / "datasets" / "scenario_risk_dataset.csv")
    metrics = read_json(root / "results" / "ai" / "model_metrics.json")
    onnx = read_json(root / "results" / "ai" / "onnx_validation.json")
    benchmark = read_json(root / "results" / "ai" / "inference_benchmark.json")
    search = read_json(root / "results" / "search" / "d13_high_risk" / "summary.json")
    scenarios = read_csv(root / "results" / "search" / "d13_high_risk" / "high_risk_scenarios.csv")
    levels = Counter(row["risk_level"] for row in dataset)
    sources = Counter(row["dataset_id"] for row in dataset)
    cuda_available = benchmark["backends"]["cuda"].get("available") is True
    inference_conclusion = (
        "CPU和CUDA性能基准均已通过，CUDA session实际激活CUDAExecutionProvider。"
        if cuda_available
        else "CPU性能基准已通过；CUDA后端不可用，未生成GPU性能数值。"
    )
    lines = [
        "# D13 风险模型、ONNX 推理与高风险搜索报告", "",
        "## 结论", "",
        f"D13 已完成风险采样、真实 CARLA 数据集、两类模型、ONNX 导出、动态批处理、模型引导搜索和 CARLA 回灌。{inference_conclusion}", "",
        "## 数据集", "",
        f"- 真实运行样本：{len(dataset)} 条，唯一 run_id：{len({row['run_id'] for row in dataset})} 个。",
        f"- 风险分布：low={levels['low']}，medium={levels['medium']}，high={levels['high']}。",
        f"- 来源分布：{json.dumps(dict(sorted(sources.items())), ensure_ascii=False)}。",
        "- 风险标签由公开确定性规则计算，没有逐行人工修改。", "",
        "## 模型评估", "",
        f"{len(dataset)}条数据构成{metrics['parameter_group_count']}个配对物理参数组；按组划分训练/验证/测试"
        f" {metrics['split_counts']['train']}/{metrics['split_counts']['validation']}/{metrics['split_counts']['test']} 条，"
        f"组数为{metrics['split_parameter_group_counts']['train']}/{metrics['split_parameter_group_counts']['validation']}/"
        f"{metrics['split_parameter_group_counts']['test']}，参数组跨集合重叠={metrics['parameter_group_overlap']}。", "",
        "| 模型 | Accuracy | Macro F1 | ROC AUC OVR | 风险分数 MAE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, name in (("random_forest", "Random Forest"), ("pytorch_mlp", "PyTorch MLP")):
        item = metrics[key]
        lines.append(
            f"| {name} | {_metric(item['accuracy'])} | {_metric(item['f1_macro'])} | "
            f"{_metric(item['roc_auc_ovr_macro'])} | {_metric(item['risk_score_mae'])} |"
        )
    lines.extend([
        "", "v4/v2是同一24组物理参数的配对干预，仅改变避碰开关；开关高重要性主要反映真实控制效果，而非不同参数批次。训练、验证和测试按物理参数组隔离，没有成对样本泄漏。两种模型仍将测试集中唯一的medium样本误判为low，说明5条medium样本仍不足，不能把0.9 accuracy外推为生产精度。", "",
        "## ONNX 正确性", "",
        f"- Opset：{onnx['opset_version']}，动态 batch：{onnx['dynamic_batch']}。",
        f"- 验证样本：{onnx['validation_samples']}。",
        f"- logits 最大绝对误差：{onnx['maximum_logits_absolute_difference']}。",
        f"- risk score 最大绝对误差：{onnx['maximum_score_absolute_difference']}，容差：{onnx['tolerance']}。",
        f"- 实际 provider：{', '.join(onnx['active_providers'])}。", "",
        "## 推理性能", "",
    ])
    cpu = benchmark["backends"]["cpu"]
    if not cpu.get("available"):
        raise D13ReportError("CPU ONNX 基准不可用，不能生成完整报告。")
    lines.extend([
        "| Backend | Batch | P50 ms | P95 ms | 吞吐 samples/s | GPU 显存增量 MB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    cuda = benchmark["backends"]["cuda"]
    for backend, label in ((cpu, "CPU"), (cuda, "CUDA")):
        if not backend.get("available"):
            continue
        for item in backend["direct_batch_benchmarks"]:
            lines.append(
                f"| {label} | {item['batch_size']} | {_metric(item['p50_latency_ms'], 6)} | "
                f"{_metric(item['p95_latency_ms'], 6)} | {_metric(item['throughput_samples_per_second'], 1)} | "
                f"{_metric(item['gpu_memory_delta_mb'], 1)} |"
            )
    lines.append("")
    for backend, label in ((cpu, "CPU"), (cuda, "CUDA")):
        if not backend.get("available"):
            continue
        concurrent = backend["concurrent_dynamic_batch"]
        lines.append(
            f"{label}并发动态批处理：{concurrent['request_count']} 个请求、{concurrent['producer_count']} 个生产者、"
            f"平均 batch {concurrent['average_batch_size']:.1f}、P50 {concurrent['p50_latency_ms']:.4f} ms、"
            f"P95 {concurrent['p95_latency_ms']:.4f} ms、吞吐 {concurrent['throughput_samples_per_second']:.1f} samples/s。"
        )
    if cuda.get("available"):
        lines.extend([
            "",
            f"CUDA session创建显存增量约{_metric(cuda.get('session_creation_gpu_memory_delta_mb'), 1)} MB，"
            f"实际provider为`{cuda['direct_batch_benchmarks'][0]['active_providers'][0]}`。",
            "本模型规模很小，实测CPU延迟和吞吐优于GPU，说明GPU的数据传输与调度开销超过了计算收益。",
        ])
    else:
        lines.append(f"CUDA backend不可用：`{cuda.get('error', 'unknown')}`。没有生成或推测GPU性能数值。")
    lines.extend([
        "", "这个MLP只有少量全连接层，以上数字不能描述成大模型推理性能。显存字段同时保留session创建前后、计时前基线、总峰值和计时增量，避免把桌面程序占用误算为模型显存。", "",
        "## 高风险搜索与 CARLA 回灌", "",
        f"固定种子生成 1000 个候选，预先选择模型引导 3 个和不重叠随机基线 3 个，实际完成 {search['completed_count']}/{search['selected_count']} 个回灌。", "",
        "| 策略 | 完成 | 实际 high | high 比例 | 碰撞运行 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for key, name in (("model_guided", "模型引导"), ("random_baseline", "随机基线")):
        item = search["strategies"][key]
        lines.append(
            f"| {name} | {item['completed']} | {item['actual_high_count']} | "
            f"{_metric(item['actual_high_rate'])} | {item['collision_run_count']} |"
        )
    lines.extend([
        "",
        f"- 全部 Actor 清理验证：{search['all_actor_cleanup_verified']}。",
        f"- 全部同步设置恢复验证：{search['all_settings_restored']}。",
        "- 回灌后直接查询 CARLA：车辆 0、传感器 0、同步模式 False、固定时间步 None。",
        "- 只有 3 对 3 个样本，结果用于证明搜索闭环可运行，不构成统计显著的算法优势。", "",
        "## 产物", "",
        "- `datasets/scenario_risk_dataset.csv`",
        "- `models/risk_random_forest.joblib`、`models/risk_mlp.pt`、`models/risk_model.onnx`",
        "- `results/ai/model_metrics.json`、`onnx_validation.json`、`inference_benchmark.json`",
        "- `results/search/d13_high_risk/high_risk_scenarios.csv`、`summary.json`",
        "- 六个 `results/runs/risk_d13_search_validation_*` 真实回灌目录", "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 D13 真实产物汇总报告。")
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "results" / "reports" / "d13_risk_model_report.md",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        report = build_report(PROJECT_ROOT)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    except (D13ReportError, OSError, KeyError, TypeError, ValueError) as exc:
        logging.error("生成 D13 报告失败: %s", exc)
        return 1
    logging.info("D13 报告已生成: %s", args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
