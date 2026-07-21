"""轻量场景运行时的状态、触发器和动作。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import math


LOGGER = logging.getLogger(__name__)


class ScenarioRuntimeError(RuntimeError):
    """表示场景运行时配置或执行错误。"""


class ScenarioState(str, Enum):
    INITIALIZED = "initialized"
    RUNNING = "running"
    TRIGGERED = "triggered"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


_ALLOWED_TRANSITIONS = {
    ScenarioState.INITIALIZED: {ScenarioState.RUNNING},
    ScenarioState.RUNNING: {
        ScenarioState.TRIGGERED,
        ScenarioState.SUCCEEDED,
        ScenarioState.FAILED,
        ScenarioState.TIMED_OUT,
    },
    ScenarioState.TRIGGERED: {
        ScenarioState.SUCCEEDED,
        ScenarioState.FAILED,
        ScenarioState.TIMED_OUT,
    },
    ScenarioState.SUCCEEDED: set(),
    ScenarioState.FAILED: set(),
    ScenarioState.TIMED_OUT: set(),
}


class ScenarioStateMachine:
    """只允许显式定义的场景状态迁移。"""

    def __init__(self) -> None:
        self._state = ScenarioState.INITIALIZED

    @property
    def state(self) -> ScenarioState:
        return self._state

    def transition_to(self, target: ScenarioState) -> None:
        if not isinstance(target, ScenarioState):
            raise ScenarioRuntimeError(
                f"场景目标状态无效：{target!r}。"
            )
        if target not in _ALLOWED_TRANSITIONS[self._state]:
            raise ScenarioRuntimeError(
                f"场景不能从 {self._state.value} 转为 {target.value}。"
            )
        previous = self._state
        self._state = target
        LOGGER.info(
            "场景状态已迁移：%s -> %s",
            previous.value,
            target.value,
        )


@dataclass
class TimeTrigger:
    """在仿真运行时间达到阈值后保持触发状态。"""

    threshold_s: float
    _triggered: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.threshold_s, bool)
            or not isinstance(self.threshold_s, (int, float))
            or not math.isfinite(self.threshold_s)
            or self.threshold_s < 0
        ):
            raise ScenarioRuntimeError(
                "TimeTrigger 阈值必须是有限非负数。"
            )
        self.threshold_s = float(self.threshold_s)

    @property
    def triggered(self) -> bool:
        return self._triggered

    def evaluate(self, elapsed_time_s: float) -> bool:
        if (
            isinstance(elapsed_time_s, bool)
            or not isinstance(elapsed_time_s, (int, float))
            or not math.isfinite(elapsed_time_s)
            or elapsed_time_s < 0
        ):
            raise ScenarioRuntimeError(
                "场景运行时间必须是有限非负数。"
            )
        if not self._triggered and elapsed_time_s >= self.threshold_s:
            self._triggered = True
            LOGGER.info(
                "TimeTrigger 已触发：elapsed_time_s=%.3f, threshold_s=%.3f",
                elapsed_time_s,
                self.threshold_s,
            )
        return self._triggered


@dataclass
class PositionTrigger:
    target_position_m: tuple[float, float, float]
    tolerance_m: float = 1.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.target_position_m, tuple)
            or len(self.target_position_m) != 3
        ):
            raise ScenarioRuntimeError(
                "PositionTrigger target_position_m 必须是三个数值组成的元组。"
            )
        self.target_position_m = tuple(
            _require_finite_number(
                value,
                name="PositionTrigger 坐标",
                minimum=-float("inf"),
                minimum_inclusive=True,
            )
            for value in self.target_position_m
        )
        self.tolerance_m = _require_finite_number(
            self.tolerance_m,
            name="PositionTrigger tolerance_m",
            minimum=0.0,
            minimum_inclusive=False,
        )

    def evaluate(self, position_m: tuple[float, float, float]) -> bool:
        if not isinstance(position_m, tuple) or len(position_m) != 3:
            raise ScenarioRuntimeError("当前位置必须是三个数值组成的元组。")
        position = tuple(
            _require_finite_number(
                value,
                name="当前位置坐标",
                minimum=-float("inf"),
                minimum_inclusive=True,
            )
            for value in position_m
        )
        return math.dist(position, self.target_position_m) <= self.tolerance_m


@dataclass
class DistanceTrigger:
    threshold_m: float

    def __post_init__(self) -> None:
        self.threshold_m = _require_finite_number(
            self.threshold_m,
            name="DistanceTrigger threshold_m",
            minimum=0.0,
            minimum_inclusive=True,
        )

    def evaluate(self, distance_m: float) -> bool:
        distance = _require_finite_number(
            distance_m,
            name="车辆间距",
            minimum=0.0,
            minimum_inclusive=True,
        )
        return distance <= self.threshold_m


@dataclass
class TTCTrigger:
    threshold_s: float

    def __post_init__(self) -> None:
        self.threshold_s = _require_finite_number(
            self.threshold_s,
            name="TTCTrigger threshold_s",
            minimum=0.0,
            minimum_inclusive=False,
        )

    def evaluate(
        self,
        distance_m: float,
        ego_speed_mps: float,
        lead_speed_mps: float,
    ) -> bool:
        distance = _require_finite_number(
            distance_m,
            name="车辆间距",
            minimum=0.0,
            minimum_inclusive=True,
        )
        ego_speed = _require_finite_number(
            ego_speed_mps,
            name="自车速度",
            minimum=0.0,
            minimum_inclusive=True,
        )
        lead_speed = _require_finite_number(
            lead_speed_mps,
            name="前车速度",
            minimum=0.0,
            minimum_inclusive=True,
        )
        closing_speed = ego_speed - lead_speed
        if closing_speed <= 0:
            return False
        return distance / closing_speed <= self.threshold_s

@dataclass
class ApplyBrake:
    """将车辆当前控制切换为零油门和指定制动强度。"""

    intensity: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.intensity, bool)
            or not isinstance(self.intensity, (int, float))
            or not math.isfinite(self.intensity)
            or not 0 <= self.intensity <= 1
        ):
            raise ScenarioRuntimeError(
                "ApplyBrake 制动强度必须是0到1之间的有限数值。"
            )
        self.intensity = float(self.intensity)

    def execute(self, vehicle: object) -> None:
        if vehicle is None:
            raise ScenarioRuntimeError("ApplyBrake 缺少目标车辆。")
        try:
            control = vehicle.get_control()  # type: ignore[attr-defined]
            control.throttle = 0.0
            control.brake = self.intensity
        except Exception as exc:
            raise ScenarioRuntimeError(
                f"ApplyBrake 读取或修改车辆控制失败：{exc}"
            ) from exc
        try:
            vehicle.apply_control(control)  # type: ignore[attr-defined]
        except Exception as exc:
            raise ScenarioRuntimeError(
                f"ApplyBrake 应用车辆控制失败：{exc}"
            ) from exc
        LOGGER.info("ApplyBrake 已执行：brake=%.3f", self.intensity)


@dataclass
class SetTargetSpeed:
    traffic_manager: object
    speed_kmh: float

    def __post_init__(self) -> None:
        if self.traffic_manager is None:
            raise ScenarioRuntimeError("SetTargetSpeed 缺少 Traffic Manager。")
        self.speed_kmh = _require_finite_number(
            self.speed_kmh,
            name="SetTargetSpeed speed_kmh",
            minimum=0.0,
            minimum_inclusive=True,
        )

    def execute(self, vehicle: object) -> None:
        if vehicle is None:
            raise ScenarioRuntimeError("SetTargetSpeed 缺少目标车辆。")
        try:
            self.traffic_manager.set_desired_speed(vehicle, self.speed_kmh)  # type: ignore[attr-defined]
        except Exception as exc:
            raise ScenarioRuntimeError(
                f"SetTargetSpeed 设置目标速度失败：{exc}"
            ) from exc
        LOGGER.info("SetTargetSpeed 已执行：speed_kmh=%.3f", self.speed_kmh)


@dataclass
class EnableAutopilot:
    traffic_manager_port: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.traffic_manager_port, bool)
            or not isinstance(self.traffic_manager_port, int)
            or not 1 <= self.traffic_manager_port <= 65535
        ):
            raise ScenarioRuntimeError(
                "EnableAutopilot traffic_manager_port 必须在1到65535之间。"
            )

    def execute(self, vehicle: object) -> None:
        _set_autopilot(vehicle, True, self.traffic_manager_port)


@dataclass
class DisableAutopilot:
    traffic_manager_port: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.traffic_manager_port, bool)
            or not isinstance(self.traffic_manager_port, int)
            or not 1 <= self.traffic_manager_port <= 65535
        ):
            raise ScenarioRuntimeError(
                "DisableAutopilot traffic_manager_port 必须在1到65535之间。"
            )

    def execute(self, vehicle: object) -> None:
        _set_autopilot(vehicle, False, self.traffic_manager_port)


def _set_autopilot(vehicle: object, enabled: bool, port: int) -> None:
    if vehicle is None:
        raise ScenarioRuntimeError("自动驾驶动作缺少目标车辆。")
    try:
        vehicle.set_autopilot(enabled, port)  # type: ignore[attr-defined]
    except Exception as exc:
        action_name = "启用" if enabled else "关闭"
        raise ScenarioRuntimeError(
            f"{action_name} autopilot 失败：{exc}"
        ) from exc
    LOGGER.info(
        "autopilot 状态已设置：enabled=%s, traffic_manager_port=%d",
        enabled,
        port,
    )


def _require_finite_number(
    value: float,
    *,
    name: str,
    minimum: float,
    minimum_inclusive: bool,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (
            value < minimum
            if minimum_inclusive
            else value <= minimum
        )
    ):
        comparison = "大于等于" if minimum_inclusive else "大于"
        raise ScenarioRuntimeError(
            f"{name}必须是{comparison}{minimum:g}的有限数值。"
        )
    return float(value)


@dataclass
class TimeoutCondition:
    timeout_s: float

    def __post_init__(self) -> None:
        self.timeout_s = _require_finite_number(
            self.timeout_s,
            name="TimeoutCondition timeout_s",
            minimum=0.0,
            minimum_inclusive=False,
        )

    def evaluate(self, elapsed_time_s: float) -> bool:
        elapsed = _require_finite_number(
            elapsed_time_s,
            name="场景运行时间",
            minimum=0.0,
            minimum_inclusive=True,
        )
        return elapsed + 1e-9 >= self.timeout_s


@dataclass
class CompletionCondition:
    duration_s: float

    def __post_init__(self) -> None:
        self.duration_s = _require_finite_number(
            self.duration_s,
            name="CompletionCondition duration_s",
            minimum=0.0,
            minimum_inclusive=False,
        )

    def evaluate(self, elapsed_time_s: float) -> bool:
        elapsed = _require_finite_number(
            elapsed_time_s,
            name="场景运行时间",
            minimum=0.0,
            minimum_inclusive=True,
        )
        return elapsed + 1e-9 >= self.duration_s


@dataclass
class CollisionCondition:
    maximum_allowed_collisions: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.maximum_allowed_collisions, bool)
            or not isinstance(self.maximum_allowed_collisions, int)
            or self.maximum_allowed_collisions < 0
        ):
            raise ScenarioRuntimeError(
                "CollisionCondition maximum_allowed_collisions "
                "必须是非负整数。"
            )

    def evaluate(self, collision_count: int) -> bool:
        if (
            isinstance(collision_count, bool)
            or not isinstance(collision_count, int)
            or collision_count < 0
        ):
            raise ScenarioRuntimeError("collision_count 必须是非负整数。")
        return collision_count > self.maximum_allowed_collisions


@dataclass
class DistanceCondition:
    minimum_distance_m: float

    def __post_init__(self) -> None:
        self.minimum_distance_m = _require_finite_number(
            self.minimum_distance_m,
            name="DistanceCondition minimum_distance_m",
            minimum=0.0,
            minimum_inclusive=True,
        )

    def evaluate(self, distance_m: float) -> bool:
        distance = _require_finite_number(
            distance_m,
            name="车辆间距",
            minimum=0.0,
            minimum_inclusive=True,
        )
        return distance < self.minimum_distance_m


class ScenarioRuntime:
    """组合时间触发器和制动动作的最小场景协调器。"""

    def __init__(
        self,
        trigger: TimeTrigger | None = None,
        action: object | list[object] | tuple[object, ...] | None = None,
        *,
        timeout_condition: TimeoutCondition | None = None,
        completion_condition: CompletionCondition | None = None,
        collision_condition: CollisionCondition | None = None,
        distance_condition: DistanceCondition | None = None,
    ) -> None:
        if trigger is not None and not isinstance(trigger, TimeTrigger):
            raise ScenarioRuntimeError(
                "ScenarioRuntime trigger 必须是 TimeTrigger 或 None。"
            )
        if action is None:
            actions: tuple[object, ...] = ()
        elif isinstance(action, (list, tuple)):
            actions = tuple(action)
        else:
            actions = (action,)
        if any(not callable(getattr(item, "execute", None)) for item in actions):
            raise ScenarioRuntimeError(
                "ScenarioRuntime action 必须提供可调用的 execute()。"
            )
        if (trigger is None) != (not actions):
            raise ScenarioRuntimeError(
                "ScenarioRuntime trigger 和 action 必须同时提供或同时省略。"
            )
        self._trigger = trigger
        self._actions = actions
        self._timeout_condition = timeout_condition
        self._completion_condition = completion_condition
        self._collision_condition = collision_condition
        self._distance_condition = distance_condition
        self._state_machine = ScenarioStateMachine()
        self._action_executed = False
        self._termination_reason: str | None = None

    @property
    def state(self) -> ScenarioState:
        return self._state_machine.state

    @property
    def action_executed(self) -> bool:
        return self._action_executed

    @property
    def termination_reason(self) -> str | None:
        return self._termination_reason

    def start(self) -> None:
        if self.state is not ScenarioState.INITIALIZED:
            raise ScenarioRuntimeError(
                f"ScenarioRuntime 只能从 initialized 启动，当前状态为 "
                f"{self.state.value}。"
            )
        self._state_machine.transition_to(ScenarioState.RUNNING)
        LOGGER.info("ScenarioRuntime 已启动。")

    def tick(
        self,
        elapsed_time_s: float,
        vehicle: object | None = None,
        *,
        collision_count: int = 0,
        distance_m: float | None = None,
    ) -> bool:
        if self.state not in {
            ScenarioState.RUNNING,
            ScenarioState.TRIGGERED,
        }:
            raise ScenarioRuntimeError(
                f"ScenarioRuntime 不能在 {self.state.value} 状态执行 tick。"
            )
        if (
            self._collision_condition is not None
            and self._collision_condition.evaluate(collision_count)
        ):
            self._terminate(ScenarioState.FAILED, "检测到碰撞。")
            return False
        if self._distance_condition is not None:
            if distance_m is None:
                raise ScenarioRuntimeError(
                    "ScenarioRuntime 配置了 DistanceCondition，tick 必须提供 "
                    "distance_m。"
                )
            if self._distance_condition.evaluate(distance_m):
                self._terminate(
                    ScenarioState.FAILED,
                    f"车辆间距 {distance_m:.3f}m 低于安全阈值 "
                    f"{self._distance_condition.minimum_distance_m:.3f}m。",
                )
                return False
        if (
            self._timeout_condition is not None
            and self._timeout_condition.evaluate(elapsed_time_s)
        ):
            self._terminate(ScenarioState.TIMED_OUT, "场景运行超时。")
            return False

        action_executed_now = False
        if (
            self.state is ScenarioState.RUNNING
            and self._trigger is not None
            and self._trigger.evaluate(elapsed_time_s)
        ):
            try:
                for action in self._actions:
                    action.execute(vehicle)  # type: ignore[attr-defined]
            except ScenarioRuntimeError as exc:
                self._terminate(
                    ScenarioState.FAILED,
                    f"场景动作执行失败：{exc}",
                )
                LOGGER.error("ScenarioRuntime 动作执行失败：%s", exc)
                raise ScenarioRuntimeError(
                    f"ScenarioRuntime 动作执行失败：{exc}"
                ) from exc
            self._action_executed = True
            action_executed_now = True
            self._state_machine.transition_to(ScenarioState.TRIGGERED)
            LOGGER.info(
                "ScenarioRuntime 已触发并完成动作：count=%d。",
                len(self._actions),
            )

        if (
            self._completion_condition is not None
            and self._completion_condition.evaluate(elapsed_time_s)
        ):
            self._terminate(ScenarioState.SUCCEEDED, "场景达到完成时间。")
        return action_executed_now

    def _terminate(self, target: ScenarioState, reason: str) -> None:
        self._state_machine.transition_to(target)
        self._termination_reason = reason
        level = logging.INFO if target is ScenarioState.SUCCEEDED else logging.WARNING
        LOGGER.log(
            level,
            "ScenarioRuntime 已终止：state=%s, reason=%s",
            target.value,
            reason,
        )
