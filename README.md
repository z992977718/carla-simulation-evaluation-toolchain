# CARLA Simulation Evaluation Toolchain

基于 CARLA 0.9.16 的单机自动驾驶仿真任务编排与量化评测工具链。项目围绕场景执行、资源安全、指标计算、批量回归、风险建模和结果分析建立了一条可复现链路，适用于自动驾驶算法的仿真验证与工程实验。

本项目不修改 CARLA 或 Unreal Engine 源码，重点实现仿真器上层的软件能力：把场景配置转换为可控任务，记录逐帧数据，计算安全与舒适性指标，并将运行结果交给模型和分析工具继续处理。

## 主要能力

- **配置化场景：** 使用 JSON 描述直行、跟车和前车急刹场景，提供严格字段、类型和范围校验。
- **仿真运行内核：** 封装 CARLA 连接、同步模式、Actor 生命周期、触发器、动作、终止条件和场景状态机。
- **资源安全：** 所有 Actor 统一登记并逆序销毁；传感器先停止监听；World 和 Traffic Manager 设置在正常退出、异常和取消路径中恢复。
- **量化评测：** 记录轨迹、碰撞、车道侵入、最小距离、TTC、THW、减速度和 Jerk，生成 JSON、CSV、Markdown 和 SVG 结果。
- **Python/C++ 双实现：** 使用 C++17 重写 8 个稳定指标，并提供 CMake、CTest、跨语言一致性检查和基准程序。
- **批量任务与服务：** 支持单 Worker 调度、有限重试、中断恢复、协作式取消，以及 HTTP 任务提交和状态查询。
- **风险建模：** 基于真实 CARLA 急刹样本训练 Random Forest 和 PyTorch MLP，导出动态 batch ONNX，并测试 CPU/CUDA 推理。
- **分析工具：** 提供带参数契约、人工确认和调用审计的工具编排，用于读取运行证据、比较结果、定位已知问题和生成报告。

详细模块关系见 [系统架构](docs/architecture.md)，真实场景图表与结果摘要见 [运行效果与评测结果](docs/showcase.md)。

## 运行效果

以下图表来自 Town01 前车急刹场景的真实运行数据。场景完成 400 个同步 tick，记录 0 次碰撞，最小距离 5.490 m，最小 TTC 和 THW 均为 1.978 s；Actor 清理和仿真设置恢复检查均通过。

![前车急刹场景自车速度](docs/assets/emergency_brake_speed.svg)

![前车急刹场景自车轨迹](docs/assets/emergency_brake_trajectory.svg)

## 项目结构

```text
configs/                 场景、批次和采样配置
cpp/                     C++17 指标库、CLI、测试与基准
datasets/                风险分类数据集
models/                  已导出的模型文件
src/
  agent/                 工具契约、证据分析和调用审计
  ai/                    风险模型训练与 ONNX 导出
  core/                  连接、生命周期、运行时、调度与报告
  data_generation/       参数采样和风险数据生成
  inference/             ONNX 推理与动态 batch
  metrics/               Python 指标实现
  search/                高风险候选搜索
tests/                   不依赖 CARLA Server 的单元测试
```

运行产物默认写入 `results/`。该目录不进入版本控制。

## 环境要求

- Python 3.10
- CARLA Server 0.9.16
- CARLA Python API 0.9.16
- CMake 与支持 C++17 的编译器（构建 C++ 指标模块时需要）
- CUDA 环境为可选项；没有 CUDA 时仍可使用 CPU 推理

已验证的开发环境包括 Windows、Ubuntu 24.04 WSL2、MSVC、GCC 13 和 Clang 18。

## 安装

在项目根目录创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

确认 Python API 与 CARLA Server 版本一致。Windows 下可以使用低画质窗口启动 Server：

```powershell
& "D:\CARLA\CarlaUE4.exe" -quality-level=Low -ResX=1280 -ResY=720 -windowed -nosound
```

如果 CARLA 安装在其他目录，请替换命令中的路径。

## 环境检查

CARLA Server 完成地图加载后运行：

```powershell
.\.venv\Scripts\python.exe src\check_environment.py
```

连接成功时会输出 Python、操作系统、CARLA Client/Server 版本和当前地图。连接失败或版本不匹配时，脚本返回非零退出码并给出明确原因。

## 运行场景

每次只运行一个场景配置：

```powershell
.\.venv\Scripts\python.exe src\run_scenario.py --config .\configs\scenario_straight.json
.\.venv\Scripts\python.exe src\run_scenario.py --config .\configs\scenario_following.json
.\.venv\Scripts\python.exe src\run_scenario.py --config .\configs\scenario_emergency_brake.json
```

跟车和急刹场景会生成自车、前车、碰撞传感器和车道侵入传感器。默认配置运行 400 个同步 tick。无论场景成功、失败、超时或取消，退出日志都应包含 Actor 清理和同步设置恢复结果。

单次运行目录结构如下：

```text
results/runs/<run_id>/
├── metadata.json
├── scenario_config.json
├── trajectory.csv
├── relative_metrics.csv
├── events.json
├── metrics.json
└── run.log
```

`metadata.json`记录运行状态、退出码、随机种子、产物路径、Actor 清理和设置恢复状态。跟车和急刹场景额外记录逐帧相对距离、TTC 与 THW。

## 批量回归与报告

示例批次包含三个场景、两个随机种子和一个用于验证失败隔离的非法任务：

```powershell
.\.venv\Scripts\python.exe src\batch_runner.py --manifest .\configs\d12_batch.json
```

非法任务会独立失败，其余任务继续执行。再次使用同一状态文件运行时，已成功任务和已耗尽重试的任务不会重复执行。

CARLA Server 关闭后仍可根据已有产物生成报告：

```powershell
.\.venv\Scripts\python.exe src\generate_report.py `
  --state .\results\batches\d12-core-scenes\worker_state.json `
  --output .\results\reports\evaluation_report.md
```

报告只引用实际存在的运行数据；数据缺失时会显示警告，不生成占位结果。

## HTTP 任务服务

启动本地服务：

```powershell
.\.venv\Scripts\python.exe src\service_api.py --host 127.0.0.1 --port 8080
```

接口包括：

```text
POST /runs
GET  /runs/{run_id}
POST /runs/{run_id}/cancel
GET  /runs/{run_id}/metrics
GET  /health
```

取消请求采用协作式退出：场景循环检测取消标记后进入统一清理逻辑，确保 Actor 销毁和仿真设置恢复。

## 风险模型与 ONNX 推理

仓库包含 48 条真实 CARLA 急刹样本，对应 24 组成对物理参数。每组只改变自车避碰策略，训练、验证和测试按参数组隔离，避免同组样本泄漏。

重新训练并导出 ONNX：

```powershell
.\.venv\Scripts\python.exe src\train_risk_model.py
.\.venv\Scripts\python.exe src\export_onnx.py
.\.venv\Scripts\python.exe src\benchmark_inference.py
```

推理模块支持动态 batch，并记录实际激活的 ONNX Runtime Provider、延迟和吞吐。本项目中的 MLP 规模较小，实测 CPU 优于 CUDA；基准结果只用于说明当前模型与硬件组合，不外推为通用 GPU 性能结论。

## 分析与审计工具

离线分析不需要启动 CARLA Server：

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe src\run_agent.py list-tools
.\.venv\Scripts\python.exe src\run_agent.py validate
.\.venv\Scripts\python.exe src\run_agent.py analyze-run --run-id <run_id>
```

分析过程生成工具调用、证据引用和评估记录。高成本任务提交需要显式确认，相同会话中的重复提交会被拒绝。当前实现采用确定性工具编排与本地关键词检索，没有接入外部大语言模型，也不将关键词匹配描述为向量语义检索。

## C++ 指标模块

在 `cpp/` 目录构建：

```powershell
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --config Release
ctest --test-dir cpp/build -C Release --output-on-failure
```

对同一轨迹执行 Python/C++ 一致性检查：

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe src\compare_python_cpp_metrics.py `
  --run-dir .\results\runs\<run_id> `
  --cpp-executable .\cpp\build\Release\metrics_cli.exe
```

Linux 下可以分别使用 GCC Release 和 Clang ASan/UBSan 构建。不同系统的基准结果受编译器、硬件和运行环境影响，不应直接作为严格的跨平台性能对比。

## 测试

Python 单元测试不需要启动 CARLA Server：

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

当前回归集包含 141 项测试，覆盖配置校验、状态机、资源恢复、指标、调度、服务、模型、推理和分析工具。

语法检查：

```powershell
.\.venv\Scripts\python.exe -m compileall -q src tests
```

## 已验证结果

截至 2026-07-20，已完成以下验证：

- 直行、跟车和前车急刹场景均完成 400 个同步 tick，Actor 全部销毁，World 与 Traffic Manager 设置恢复；
- Python/C++ 对同一 400 帧真实轨迹的 8 个公共指标在 `1e-12` 容差内一致；
- C++ 模块通过 Windows MSVC、Ubuntu GCC 及 Clang ASan/UBSan 构建和测试；
- 批次中 6 个有效任务成功完成，1 个故意非法任务被隔离；
- 风险数据集、Random Forest、PyTorch MLP、动态 batch ONNX 及 CPU/CUDA 推理链路完成验证；
- Python 回归测试 141 项通过。

数值结果会随硬件、随机种子和 CARLA 运行状态变化。仓库不提供伪造的运行截图或占位结果。

## 当前边界

- 单 Worker、单 CARLA Server，不包含多 Server 集群调度；
- 场景集中在直行、跟车和前车急刹，尚未覆盖完整交通场景库；
- 风险模型用于验证数据与推理链路，不代表可部署的自动驾驶决策模型；
- 未修改 CARLA/Unreal 仿真引擎源码；
- 未接入真实大语言模型、向量数据库、ROS 或 Apollo；
- 未完成实车闭环验证。
