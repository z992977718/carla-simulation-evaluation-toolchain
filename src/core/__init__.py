"""CARLA 仿真运行的最小公共能力。"""

from .actor_registry import ActorRegistry
from .carla_connection import (
    CarlaConnection,
    CarlaConnectionError,
)
from .simulation_context import (
    SimulationContext,
    SimulationContextError,
)
from .run_session import RunSession, RunSessionError
from .trajectory_recorder import (
    TRAJECTORY_FIELDS,
    TrajectoryRecorder,
    TrajectoryRecorderError,
)
from .scenario_config import ScenarioConfig, ScenarioConfigError
from .worker_state import (
    TaskRecord,
    TaskStatus,
    WorkerStateError,
    WorkerStateStore,
)
from .simulation_worker import ExecutionResult, SimulationWorker
from .event_recorder import EventRecorder, EventRecorderError
from .driving_scenario import (
    DrivingScenarioConfig,
    DrivingScenarioError,
    DrivingScenarioType,
)
from .relative_metrics import (
    RELATIVE_METRIC_FIELDS,
    RelativeMetricsError,
    RelativeMetricsRecorder,
    load_relative_metrics,
    summarize_relative_metrics,
)
from .scenario_runtime import (
    ApplyBrake,
    CollisionCondition,
    CompletionCondition,
    DisableAutopilot,
    DistanceCondition,
    DistanceTrigger,
    EnableAutopilot,
    PositionTrigger,
    ScenarioRuntime,
    ScenarioRuntimeError,
    ScenarioState,
    ScenarioStateMachine,
    SetTargetSpeed,
    TTCTrigger,
    TimeTrigger,
    TimeoutCondition,
)

__all__ = [
    "ActorRegistry",
    "CarlaConnection",
    "CarlaConnectionError",
    "SimulationContext",
    "SimulationContextError",
    "RunSession",
    "RunSessionError",
    "TRAJECTORY_FIELDS",
    "TrajectoryRecorder",
    "TrajectoryRecorderError",
    "ScenarioConfig",
    "ScenarioConfigError",
    "TaskRecord",
    "TaskStatus",
    "WorkerStateError",
    "WorkerStateStore",
    "ExecutionResult",
    "SimulationWorker",
    "EventRecorder",
    "EventRecorderError",
    "DrivingScenarioConfig",
    "DrivingScenarioError",
    "DrivingScenarioType",
    "RELATIVE_METRIC_FIELDS",
    "RelativeMetricsError",
    "RelativeMetricsRecorder",
    "load_relative_metrics",
    "summarize_relative_metrics",
    "ApplyBrake",
    "CollisionCondition",
    "CompletionCondition",
    "DisableAutopilot",
    "DistanceCondition",
    "DistanceTrigger",
    "EnableAutopilot",
    "PositionTrigger",
    "ScenarioRuntime",
    "ScenarioRuntimeError",
    "ScenarioState",
    "ScenarioStateMachine",
    "SetTargetSpeed",
    "TTCTrigger",
    "TimeTrigger",
    "TimeoutCondition",
]
