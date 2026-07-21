# 系统架构

## 1. 设计目标

该工具链位于 CARLA Server 之上，负责场景配置、任务执行、数据记录、量化评测、风险建模和结果分析。设计重点包括：

- 场景行为由配置驱动，输入错误在启动仿真前被拒绝；
- Actor 和同步模式具有明确生命周期，异常路径与正常路径使用同一清理机制；
- 单次运行生成独立、可追溯的目录，指标和报告只引用真实产物；
- 批量任务之间相互隔离，失败不会阻断后续有效任务；
- Python 与 C++ 指标对同一轨迹保持数值一致；
- 模型、搜索和分析层不绕过底层场景验证与资源安全边界。

## 2. 总体架构

```mermaid
flowchart LR
    U[JSON / CLI / HTTP] --> V[配置与参数校验]

    subgraph O[任务编排]
        S[单场景入口]
        B[批次与单 Worker]
        H[HTTP 任务服务]
        T[分析工具]
    end

    V --> S
    V --> B
    V --> H
    V --> T
    B --> S
    H --> S

    subgraph C[仿真运行内核]
        CC[CarlaConnection]
        SC[SimulationContext]
        AR[ActorRegistry]
        SR[ScenarioRuntime]
        ER[Trajectory / Event Recorder]
    end

    S --> C
    C <--> CARLA[CARLA Server 0.9.16]

    C --> R[(Run Artifacts)]
    R --> M[Python / C++ Metrics]
    M --> RP[Batch Statistics / Report]

    R --> D[Risk Dataset]
    D --> ML[Random Forest / PyTorch MLP]
    ML --> ONNX[ONNX Runtime]
    ONNX --> HS[High-risk Candidate Search]
    HS --> S

    R --> T
    RP --> T
    T --> AU[(Trace / Tool Calls / Evaluation)]
```

## 3. 模块职责

| 层次 | 主要模块 | 职责 |
| --- | --- | --- |
| 配置 | `core/scenario_config.py`、`core/driving_scenario.py`、`core/batch_config.py` | JSON加载，字段、类型、范围和场景约束校验 |
| 连接 | `core/carla_connection.py` | 超时、版本检查、连接重试和地图加载 |
| 资源 | `core/actor_registry.py`、`core/simulation_context.py` | Actor登记与逆序销毁，同步模式保存、故障回滚和恢复 |
| 场景 | `core/scenario_runtime.py` | 状态机、触发器、动作、终止条件和场景协调 |
| 数据 | `core/trajectory_recorder.py`、`core/event_recorder.py`、`core/run_session.py` | 轨迹、事件、日志、metadata及产物路径管理 |
| 评测 | `metrics/`、`cpp/` | Python/C++指标、跨语言一致性检查和性能基准 |
| 调度 | `core/simulation_worker.py`、`core/run_service.py` | 单Worker、有限重试、恢复、状态查询和协作式取消 |
| 报告 | `core/batch_summary.py`、`core/reporting.py` | 批次统计、Markdown报告和SVG图表 |
| 模型 | `data_generation/`、`ai/`、`inference/`、`search/` | 风险数据、模型训练、ONNX推理、动态batch和候选搜索 |
| 分析 | `agent/` | 工具参数契约、证据读取、结果比较、故障归因和调用审计 |

## 4. 单场景执行流程

```mermaid
sequenceDiagram
    participant CLI as CLI / Service
    participant CFG as Config Validator
    participant SIM as SimulationContext
    participant RUN as ScenarioRuntime
    participant CARLA as CARLA Server
    participant OUT as Run Artifacts

    CLI->>CFG: 加载并校验场景配置
    CFG-->>CLI: 返回严格配置对象
    CLI->>SIM: 保存并启用同步设置
    SIM->>CARLA: 加载地图并生成 Actor / Sensor
    CLI->>RUN: 启动状态机
    loop 每个同步 tick
        RUN->>CARLA: 读取状态并执行动作
        RUN->>OUT: 写入轨迹、事件和相对指标
    end
    RUN->>OUT: 写入状态、指标和失败原因
    CLI->>CARLA: 停止传感器并逆序销毁 Actor
    CLI->>SIM: 恢复 Traffic Manager 与 World Settings
    CLI->>OUT: 记录清理和恢复验证结果
```

## 5. 资源安全边界

每次真实仿真运行都执行以下约束：

1. Actor 创建成功后立即进入统一登记表；
2. 传感器在 Actor 销毁前停止监听；
3. Actor 按依赖关系逆序销毁，失败时有限重试；
4. World 与 Traffic Manager 原始设置在进入同步模式前保存；
5. 初始化失败、运行异常、超时和取消全部进入统一 `finally` 清理路径；
6. 清理结果与设置恢复状态写入 `metadata.json`，不能仅依赖终端日志判断；
7. 批量任务结束后，单个任务的失败状态不会覆盖其他任务产物。

## 6. 数据与评测链路

单次运行以唯一 `run_id` 建立目录，保存：

```text
metadata.json          运行状态、配置摘要、产物索引和清理验证
scenario_config.json   本次运行使用的原始配置副本
trajectory.csv         自车逐帧位置、速度、加速度和控制量
relative_metrics.csv   与目标车辆的距离、TTC和THW
events.json            碰撞和车道侵入事件
metrics.json           汇总指标
run.log                关键操作日志
```

Python 指标用于数据处理和报告，C++17指标用于验证跨语言实现及构建流程。两种实现读取同一轨迹文件，并将差异写入独立一致性报告。

风险数据生成以成对物理参数为基本分组，只改变自车避碰策略。训练、验证和测试按组划分，避免同一物理场景的成对样本进入不同数据集。

## 7. 调度与恢复

Worker 使用持久化状态文件记录任务状态、尝试次数、运行标识和失败原因。调度行为遵循：

- 同一时间只运行一个需要 CARLA Server 的任务；
- 超时或子进程异常返回明确状态；
- 重试次数有限，不进入无限循环；
- 已成功任务重新启动后直接跳过；
- 非法配置只影响对应任务；
- HTTP取消写入协作式标记，由场景循环主动退出并执行统一清理。

## 8. 模型与分析层边界

风险模型用于验证数据构建、训练、ONNX导出、CPU/CUDA推理和候选搜索链路。模型给出的高风险候选仍需回到 CARLA 中执行，最终结果以真实仿真产物为准。

分析工具只读取已存在的运行、指标和报告，并保存参数、返回值、证据引用和执行状态。任务提交需要显式确认，重复的高成本调用会被拒绝。当前检索为本地关键词匹配，没有接入外部大语言模型或向量数据库。

## 9. 系统边界

- CARLA 提供世界、车辆、传感器与物理仿真，本项目不修改其引擎源码；
- 当前采用单 Worker 和单 CARLA Server；
- 当前场景为直行、跟车和前车急刹；
- 风险模型不是自动驾驶规划或控制模型；
- 未接入ROS、Apollo、实车数据或车端部署链路。

