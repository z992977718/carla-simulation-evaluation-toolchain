"""运行 D11 逐步实现的核心驾驶场景。"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import shutil
import sys
import time
from types import ModuleType
from typing import Any

from core.actor_registry import ActorRegistry
from core.carla_connection import CarlaConnection
from core.driving_scenario import (
    DrivingScenarioConfig,
    DrivingScenarioError,
    DrivingScenarioType,
)
from core.event_recorder import EventRecorder, EventRecorderError
from core.run_session import RunSession, RunSessionError
from core.relative_metrics import (
    RelativeMetricsError,
    RelativeMetricsRecorder,
    load_relative_metrics,
    summarize_relative_metrics,
)
from core.scenario_runtime import (
    ApplyBrake,
    CollisionCondition,
    CompletionCondition,
    DistanceCondition,
    DisableAutopilot,
    EnableAutopilot,
    ScenarioRuntime,
    ScenarioRuntimeError,
    ScenarioState,
    SetTargetSpeed,
    TimeTrigger,
    TimeoutCondition,
)
from core.simulation_context import SimulationContext
from core.trajectory_recorder import (
    TrajectoryRecorder,
    TrajectoryRecorderError,
)
from metrics.python_metrics import calculate_run_metrics
from run_basic_scenario import (
    CARLA_HOST,
    CARLA_PORT,
    CONNECTION_TIMEOUT_SECONDS,
    OPERATION_TIMEOUT_SECONDS,
    PROGRESS_LOG_INTERVAL_TICKS,
    calculate_distance,
    calculate_speed_kmh,
    close_run_log_handler,
    configure_logging,
    create_run_log_handler,
    format_transform,
    load_carla_module,
    position_spectator,
    update_run_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_OUTPUT_ROOT = PROJECT_ROOT / "results" / "runs"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "scenario_straight.json"
MINIMUM_EXPECTED_MOVEMENT_METERS = 1.0
SPECTATOR_DISTANCE_BEHIND_METERS = 12.0
SPECTATOR_HEIGHT_METERS = 7.0
SPECTATOR_PITCH_DEGREES = -25.0

LOGGER = logging.getLogger("run_scenario")


class ScenarioCancelledError(RuntimeError):
    """表示服务接口请求了协作式取消。"""


def raise_if_cancelled(cancel_file: Path | None) -> None:
    if cancel_file is not None and cancel_file.exists():
        raise ScenarioCancelledError(f"检测到取消标记: {cancel_file}")


def evaluate_scenario_acceptance(
    scenario_type: DrivingScenarioType,
    runtime_state: ScenarioState,
    runtime_reason: str | None,
    ego_movement_m: float,
    lead_movement_m: float | None,
    action_executed: bool,
) -> tuple[bool, str | None]:
    """按场景目标验收运行结果，并返回可写入指标的准确失败原因。"""
    if runtime_state is not ScenarioState.SUCCEEDED:
        return False, runtime_reason or f"场景运行状态为 {runtime_state.value}。"
    if ego_movement_m < MINIMUM_EXPECTED_MOVEMENT_METERS:
        return False, (
            f"自车位移 {ego_movement_m:.2f}m 小于验收阈值 "
            f"{MINIMUM_EXPECTED_MOVEMENT_METERS:.2f}m。"
        )
    if scenario_type is DrivingScenarioType.FOLLOWING and (
        lead_movement_m is None
        or lead_movement_m < MINIMUM_EXPECTED_MOVEMENT_METERS
    ):
        return False, (
            f"前车位移 {(lead_movement_m or 0.0):.2f}m 小于验收阈值 "
            f"{MINIMUM_EXPECTED_MOVEMENT_METERS:.2f}m。"
        )
    if scenario_type is DrivingScenarioType.EMERGENCY_BRAKE:
        if lead_movement_m is None:
            return False, "急刹场景未记录到前车运动状态。"
        if not action_executed:
            return False, "急刹动作未触发。"
    return True, None


def configure_pair_collision_avoidance(
    traffic_manager: Any,
    ego_vehicle: Any,
    lead_vehicle: Any,
    enabled: bool,
) -> None:
    """显式配置自车是否对指定前车执行Traffic Manager避碰。"""
    traffic_manager.collision_detection(ego_vehicle, lead_vehicle, enabled)
    if not enabled:
        traffic_manager.distance_to_leading_vehicle(ego_vehicle, 0.0)
    LOGGER.info(
        "自车-前车碰撞检测已配置：enabled=%s%s。",
        enabled,
        "，最小跟车距离=0.0m" if not enabled else "",
    )


def position_single_vehicle_spectator(
    carla_module: ModuleType,
    world: Any,
    transform: Any,
) -> None:
    """将观察视角固定在自车后上方。"""
    location = transform.location
    forward = transform.get_forward_vector()
    world.get_spectator().set_transform(
        carla_module.Transform(
            carla_module.Location(
                x=location.x - forward.x * SPECTATOR_DISTANCE_BEHIND_METERS,
                y=location.y - forward.y * SPECTATOR_DISTANCE_BEHIND_METERS,
                z=location.z + SPECTATOR_HEIGHT_METERS,
            ),
            carla_module.Rotation(
                pitch=SPECTATOR_PITCH_DEGREES,
                yaw=transform.rotation.yaw,
                roll=0.0,
            ),
        )
    )


def _record_ego_trajectory(
    recorder: TrajectoryRecorder,
    ego_vehicle: Any,
    frame: int,
    simulation_time_s: float,
) -> Any:
    transform = ego_vehicle.get_transform()
    velocity = ego_vehicle.get_velocity()
    acceleration = ego_vehicle.get_acceleration()
    recorder.record(
        {
            "frame": frame,
            "simulation_time_s": simulation_time_s,
            "x_m": transform.location.x,
            "y_m": transform.location.y,
            "z_m": transform.location.z,
            "yaw_deg": transform.rotation.yaw,
            "velocity_x_mps": velocity.x,
            "velocity_y_mps": velocity.y,
            "velocity_z_mps": velocity.z,
            "speed_kmh": calculate_speed_kmh(velocity),
            "acceleration_x_mps2": acceleration.x,
            "acceleration_y_mps2": acceleration.y,
            "acceleration_z_mps2": acceleration.z,
        }
    )
    return transform


def _write_metrics(
    run_session: RunSession,
    relative_summary: dict[str, float | int | None] | None = None,
    scenario_evaluation: dict[str, object] | None = None,
) -> Path:
    metrics = calculate_run_metrics(run_session.run_directory)
    if relative_summary is not None:
        metrics.update(relative_summary)
    if scenario_evaluation is not None:
        metrics.update(scenario_evaluation)
    metrics_path = run_session.run_directory / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Python 指标已写入：%s", metrics_path)
    return metrics_path


def select_lead_spawn_transform(
    world_map: Any,
    ego_transform: Any,
    lead_gap_m: float,
) -> Any:
    """沿自车所在车道向前选择前车出生位置。"""
    waypoint = world_map.get_waypoint(ego_transform.location)
    if waypoint is None:
        raise DrivingScenarioError("无法获取自车出生点对应的道路 Waypoint。")
    candidates = waypoint.next(lead_gap_m)
    if not candidates:
        raise DrivingScenarioError(
            f"无法在自车前方 {lead_gap_m:.2f}m 找到前车 Waypoint。"
        )
    lead_transform = candidates[0].transform
    lead_transform.location.z += 0.2
    LOGGER.info(
        "已选择同车道前车出生位置：gap=%.2fm, %s",
        lead_gap_m,
        format_transform(lead_transform),
    )
    return lead_transform


def run_driving_scenario(
    carla_module: ModuleType,
    run_session: RunSession,
    config: DrivingScenarioConfig,
    cancel_file: Path | None = None,
) -> bool:
    """运行已实现的核心场景并保证资源最终清理。"""
    trigger = None
    actions = None
    if config.scenario_type is DrivingScenarioType.EMERGENCY_BRAKE:
        if config.brake_trigger_time_s is None or config.brake_intensity is None:
            raise DrivingScenarioError("急刹场景缺少触发时间或制动强度。")
        trigger = TimeTrigger(config.brake_trigger_time_s)
        actions = [
            DisableAutopilot(config.traffic_manager_port),
            ApplyBrake(config.brake_intensity),
        ]

    actors = ActorRegistry(
        traffic_manager_port=config.traffic_manager_port,
        logger=LOGGER,
    )
    event_recorder = EventRecorder(run_session.run_directory / "events.json")
    trajectory_recorder: TrajectoryRecorder | None = None
    relative_recorder: RelativeMetricsRecorder | None = None
    simulation_context: SimulationContext | None = None
    connection: CarlaConnection | None = None
    runtime = ScenarioRuntime(
        trigger,
        actions,
        timeout_condition=TimeoutCondition(
            config.duration_seconds + max(1.0, config.fixed_delta_seconds * 2)
        ),
        completion_condition=CompletionCondition(config.duration_seconds),
        collision_condition=CollisionCondition(),
        distance_condition=(
            None
            if config.scenario_type is DrivingScenarioType.STRAIGHT
            else DistanceCondition(config.minimum_safe_distance_m)
        ),
    )
    scenario_succeeded = False
    acceptance_failure_reason: str | None = None
    output_succeeded = True
    cleanup_succeeded = True
    restore_succeeded = True
    active_exception = False
    movement_m = 0.0
    lead_movement_m: float | None = None
    lead_vehicle: Any | None = None
    spawn_duration_ms: float | None = None
    simulation_wall_time_s: float | None = None

    try:
        trajectory_recorder = TrajectoryRecorder(
            run_session.run_directory / "trajectory.csv",
            logger=LOGGER,
        )
        if config.scenario_type is not DrivingScenarioType.STRAIGHT:
            relative_recorder = RelativeMetricsRecorder(
                run_session.run_directory / "relative_metrics.csv"
            )
        connection = CarlaConnection(
            carla_module=carla_module,
            host=CARLA_HOST,
            port=CARLA_PORT,
            connection_timeout_seconds=CONNECTION_TIMEOUT_SECONDS,
            operation_timeout_seconds=OPERATION_TIMEOUT_SECONDS,
            logger=LOGGER,
        )
        world = connection.connect(target_map=config.map_name)
        traffic_manager = connection.client.get_trafficmanager(
            config.traffic_manager_port
        )
        simulation_context = SimulationContext(
            world=world,
            traffic_manager=traffic_manager,
            fixed_delta_seconds=config.fixed_delta_seconds,
            random_seed=config.random_seed,
            logger=LOGGER,
        )
        simulation_context.enable()

        spawn_started = time.perf_counter()
        blueprints = world.get_blueprint_library()
        try:
            ego_blueprint = blueprints.find(config.ego_blueprint_id)
            lead_blueprint = (
                blueprints.find(config.lead_blueprint_id)
                if config.lead_blueprint_id is not None
                else None
            )
        except IndexError as exc:
            raise DrivingScenarioError(
                "车辆 Blueprint 不存在，请检查配置和CARLA资源。"
            ) from exc
        if ego_blueprint.has_attribute("role_name"):
            ego_blueprint.set_attribute("role_name", "ego_vehicle")
        if (
            lead_blueprint is not None
            and lead_blueprint.has_attribute("role_name")
        ):
            lead_blueprint.set_attribute("role_name", "lead_vehicle")
        world_map = world.get_map()
        spawn_points = world_map.get_spawn_points()
        if config.ego_spawn_point_index >= len(spawn_points):
            raise DrivingScenarioError(
                f"自车出生点索引 {config.ego_spawn_point_index} 超出范围，"
                f"地图只有 {len(spawn_points)} 个出生点。"
            )
        spawn_transform = spawn_points[config.ego_spawn_point_index]
        lead_spawn_transform = None
        if lead_blueprint is not None:
            if config.lead_gap_m is None:
                raise DrivingScenarioError("前车场景缺少 lead_gap_m。")
            lead_spawn_transform = select_lead_spawn_transform(
                world_map,
                spawn_transform,
                config.lead_gap_m,
            )
            LOGGER.info(
                "正在生成前车：blueprint=%s, %s",
                config.lead_blueprint_id,
                format_transform(lead_spawn_transform),
            )
            lead_vehicle = world.try_spawn_actor(
                lead_blueprint,
                lead_spawn_transform,
            )
            if lead_vehicle is None:
                raise DrivingScenarioError("前车生成失败，目标位置可能被占用。")
            actors.register("前车", lead_vehicle)
            LOGGER.info("前车生成成功：id=%d。", lead_vehicle.id)
        LOGGER.info(
            "正在生成场景自车：blueprint=%s, index=%d, %s",
            config.ego_blueprint_id,
            config.ego_spawn_point_index,
            format_transform(spawn_transform),
        )
        ego_vehicle = world.try_spawn_actor(ego_blueprint, spawn_transform)
        if ego_vehicle is None:
            raise DrivingScenarioError("自车生成失败，出生点可能被占用。")
        actors.register("自车", ego_vehicle)
        LOGGER.info("自车生成成功：id=%d。", ego_vehicle.id)

        collision_sensor = world.spawn_actor(
            blueprints.find("sensor.other.collision"),
            carla_module.Transform(),
            attach_to=ego_vehicle,
        )
        actors.register("碰撞传感器", collision_sensor, stop_before_destroy=True)
        collision_sensor.listen(event_recorder.record_collision)
        lane_sensor = world.spawn_actor(
            blueprints.find("sensor.other.lane_invasion"),
            carla_module.Transform(),
            attach_to=ego_vehicle,
        )
        actors.register("车道侵入传感器", lane_sensor, stop_before_destroy=True)
        lane_sensor.listen(event_recorder.record_lane_invasion)
        spawn_duration_ms = (time.perf_counter() - spawn_started) * 1000.0
        LOGGER.info("碰撞与车道侵入传感器已启动。")
        LOGGER.info("Actor 与传感器生成阶段完成：%.3fms。", spawn_duration_ms)

        EnableAutopilot(config.traffic_manager_port).execute(ego_vehicle)
        actors.mark_autopilot_enabled(ego_vehicle)
        SetTargetSpeed(traffic_manager, config.ego_target_speed_kmh).execute(
            ego_vehicle
        )
        if lead_vehicle is not None:
            if config.lead_target_speed_kmh is None:
                raise DrivingScenarioError(
                    "前车场景缺少 lead_target_speed_kmh。"
                )
            EnableAutopilot(config.traffic_manager_port).execute(lead_vehicle)
            actors.mark_autopilot_enabled(lead_vehicle)
            SetTargetSpeed(
                traffic_manager,
                config.lead_target_speed_kmh,
            ).execute(lead_vehicle)
            configure_pair_collision_avoidance(
                traffic_manager,
                ego_vehicle,
                lead_vehicle,
                config.ego_collision_avoidance_enabled,
            )
        runtime.start()

        initial_location = spawn_transform.location
        lead_initial_location = (
            lead_spawn_transform.location
            if lead_spawn_transform is not None
            else None
        )
        initial_snapshot = world.get_snapshot()
        initial_simulation_time = initial_snapshot.timestamp.elapsed_seconds
        simulation_started = time.perf_counter()
        LOGGER.info(
            "核心场景开始：type=%s, ticks=%d, ego_target_speed=%.2fkm/h。",
            config.scenario_type.value,
            config.tick_count,
            config.ego_target_speed_kmh,
        )
        for tick_number in range(1, config.tick_count + 1):
            raise_if_cancelled(cancel_file)
            frame = world.tick(OPERATION_TIMEOUT_SECONDS)
            snapshot = world.get_snapshot()
            elapsed_time_s = (
                snapshot.timestamp.elapsed_seconds - initial_simulation_time
            )
            transform = _record_ego_trajectory(
                trajectory_recorder,
                ego_vehicle,
                frame,
                elapsed_time_s,
            )
            movement_m = calculate_distance(initial_location, transform.location)
            distance_m = None
            ego_speed_kmh = calculate_speed_kmh(ego_vehicle.get_velocity())
            lead_speed_kmh = None
            if lead_vehicle is not None:
                lead_transform = lead_vehicle.get_transform()
                distance_m = calculate_distance(
                    transform.location,
                    lead_transform.location,
                )
                lead_speed_kmh = calculate_speed_kmh(
                    lead_vehicle.get_velocity()
                )
                if relative_recorder is None:
                    raise DrivingScenarioError(
                        "前车已生成但相对指标记录器未创建。"
                    )
                relative_recorder.record(
                    frame=frame,
                    simulation_time_s=elapsed_time_s,
                    distance_m=distance_m,
                    ego_speed_mps=ego_speed_kmh / 3.6,
                    lead_speed_mps=lead_speed_kmh / 3.6,
                )
                if lead_initial_location is not None:
                    lead_movement_m = calculate_distance(
                        lead_initial_location,
                        lead_transform.location,
                    )
                position_spectator(
                    carla_module,
                    world,
                    transform,
                    lead_transform,
                )
            else:
                position_single_vehicle_spectator(
                    carla_module,
                    world,
                    transform,
                )
            runtime.tick(
                elapsed_time_s,
                lead_vehicle,
                collision_count=event_recorder.count("collision"),
                distance_m=distance_m,
            )
            if tick_number == 1 or tick_number % PROGRESS_LOG_INTERVAL_TICKS == 0:
                if lead_vehicle is None:
                    LOGGER.info(
                        "直行进度：tick=%d/%d, sim_time=%.2fs, "
                        "speed=%.2fkm/h, movement=%.2fm, state=%s。",
                        tick_number,
                        config.tick_count,
                        elapsed_time_s,
                        ego_speed_kmh,
                        movement_m,
                        runtime.state.value,
                    )
                else:
                    LOGGER.info(
                        "%s进度：tick=%d/%d, sim_time=%.2fs, "
                        "ego_speed=%.2fkm/h, lead_speed=%.2fkm/h, "
                        "distance=%.2fm, state=%s。",
                        config.scenario_type.value,
                        tick_number,
                        config.tick_count,
                        elapsed_time_s,
                        ego_speed_kmh,
                        lead_speed_kmh,
                        distance_m,
                        runtime.state.value,
                    )
            if runtime.state in {
                ScenarioState.SUCCEEDED,
                ScenarioState.FAILED,
                ScenarioState.TIMED_OUT,
            }:
                break
        simulation_wall_time_s = time.perf_counter() - simulation_started

        scenario_succeeded, acceptance_failure_reason = evaluate_scenario_acceptance(
            config.scenario_type,
            runtime.state,
            runtime.termination_reason,
            movement_m,
            lead_movement_m,
            runtime.action_executed,
        )
        if scenario_succeeded:
            LOGGER.info(
                "核心场景主体验收通过：type=%s, ego_movement=%.2fm, "
                "lead_movement=%s, collisions=%d。",
                config.scenario_type.value,
                movement_m,
                (
                    f"{lead_movement_m:.2f}m"
                    if lead_movement_m is not None
                    else "not_applicable"
                ),
                event_recorder.count("collision"),
            )
        else:
            LOGGER.error(
                "核心场景验收失败：type=%s, state=%s, reason=%s",
                config.scenario_type.value,
                runtime.state.value,
                acceptance_failure_reason,
            )
    except Exception:
        active_exception = True
        raise
    finally:
        result_write_started = time.perf_counter()
        if trajectory_recorder is not None:
            try:
                trajectory_recorder.close()
            except TrajectoryRecorderError as exc:
                LOGGER.error("轨迹文件关闭失败：%s", exc)
                output_succeeded = False
        if relative_recorder is not None:
            try:
                relative_recorder.close()
            except RelativeMetricsError as exc:
                LOGGER.error("相对指标文件关闭失败：%s", exc)
                output_succeeded = False
        relative_summary = None
        if relative_recorder is not None and output_succeeded:
            try:
                relative_summary = summarize_relative_metrics(
                    load_relative_metrics(relative_recorder.output_path)
                )
            except RelativeMetricsError as exc:
                LOGGER.error("相对指标汇总失败：%s", exc)
                output_succeeded = False
            if (
                trajectory_recorder is not None
                and relative_recorder.row_count != trajectory_recorder.row_count
            ):
                LOGGER.error(
                    "轨迹与相对指标行数不一致：trajectory=%d, relative=%d。",
                    trajectory_recorder.row_count,
                    relative_recorder.row_count,
                )
                output_succeeded = False
        try:
            event_count = event_recorder.write()
        except EventRecorderError as exc:
            LOGGER.error("事件文件写入失败：%s", exc)
            event_count = 0
            output_succeeded = False
        if trajectory_recorder is not None and output_succeeded:
            try:
                scenario_evaluation = {
                    "scenario_type": config.scenario_type.value,
                    "runtime_state": runtime.state.value,
                    "brake_triggered": runtime.action_executed,
                    "passed": scenario_succeeded,
                    "failure_reason": acceptance_failure_reason,
                }
                metrics_path = _write_metrics(
                    run_session,
                    relative_summary,
                    scenario_evaluation,
                )
            except (
                OSError,
                ValueError,
                KeyError,
                json.JSONDecodeError,
                RelativeMetricsError,
            ) as exc:
                LOGGER.error("指标写入失败：%s", exc)
                metrics_path = None
                output_succeeded = False
        else:
            metrics_path = None
        result_write_duration_ms = (
            time.perf_counter() - result_write_started
        ) * 1000.0
        LOGGER.info("结果文件写入阶段完成：%.3fms。", result_write_duration_ms)
        update_run_metadata(
            run_session,
            runtime_state=runtime.state.value,
            termination_reason=runtime.termination_reason,
            validation_failure_reason=acceptance_failure_reason,
            brake_triggered=runtime.action_executed,
            movement_m=movement_m,
            lead_movement_m=lead_movement_m,
            collision_count=event_recorder.count("collision"),
            event_count=event_count,
            trajectory_rows=(
                trajectory_recorder.row_count
                if trajectory_recorder is not None
                else 0
            ),
            trajectory_path=(
                str(trajectory_recorder.output_path)
                if trajectory_recorder is not None
                else None
            ),
            events_path=str(event_recorder.output_path),
            metrics_path=str(metrics_path) if metrics_path is not None else None,
            relative_metrics_path=(
                str(relative_recorder.output_path)
                if relative_recorder is not None
                else None
            ),
            relative_metrics_rows=(
                relative_recorder.row_count
                if relative_recorder is not None
                else 0
            ),
            relative_metrics=relative_summary,
            simulation_wall_time_s=simulation_wall_time_s,
            connection_duration_ms=(
                connection.connection_duration_ms
                if connection is not None
                else None
            ),
            map_load_duration_ms=(
                connection.map_load_duration_ms
                if connection is not None
                else None
            ),
            spawn_duration_ms=spawn_duration_ms,
            result_write_duration_ms=result_write_duration_ms,
        )
        cleanup_succeeded = actors.cleanup()
        if simulation_context is not None:
            restore_succeeded = simulation_context.restore()
        update_run_metadata(
            run_session,
            actor_cleanup_verified=cleanup_succeeded,
            simulation_settings_restored=restore_succeeded,
        )
        if (
            not active_exception
            and (not output_succeeded or not cleanup_succeeded or not restore_succeeded)
        ):
            raise RuntimeError(
                "场景主体结束，但结果写入、Actor清理或同步设置恢复失败。"
            )

    return (
        scenario_succeeded
        and output_succeeded
        and cleanup_succeeded
        and restore_succeeded
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 D11 核心驾驶场景。")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--run-id", type=str)
    parser.add_argument("--cancel-file", type=Path)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    arguments = parse_arguments()
    config_path = arguments.config.resolve()
    try:
        config = DrivingScenarioConfig.from_json(config_path)
    except DrivingScenarioError as exc:
        LOGGER.error("核心场景配置校验失败：%s", exc)
        return 1
    carla_module = load_carla_module()
    if carla_module is None:
        return 1

    try:
        run_session = RunSession.create(
            RUN_OUTPUT_ROOT,
            f"core_{config.scenario_type.value}",
            {
                "config_path": str(config_path),
                "scenario_type": config.scenario_type.value,
                "target_map": config.map_name,
                "fixed_delta_seconds": config.fixed_delta_seconds,
                "simulation_duration_seconds": config.duration_seconds,
                "simulation_tick_count": config.tick_count,
                "random_seed": config.random_seed,
            },
            run_id=arguments.run_id,
        )
        copied_config = run_session.run_directory / "scenario_config.json"
        shutil.copyfile(config_path, copied_config)
        log_handler = create_run_log_handler(run_session)
    except (RunSessionError, OSError, ValueError) as exc:
        LOGGER.error("创建场景运行会话失败：%s", exc)
        return 1

    update_run_metadata(
        run_session,
        status="running",
        output_directory=str(run_session.run_directory),
        copied_config_path=str(copied_config),
        run_log_path=str(run_session.run_directory / "run.log"),
    )
    try:
        succeeded = run_driving_scenario(
            carla_module,
            run_session,
            config,
            arguments.cancel_file.resolve() if arguments.cancel_file else None,
        )
    except ScenarioCancelledError as exc:
        LOGGER.warning("任务已协作式取消，资源清理和设置恢复已执行：%s", exc)
        update_run_metadata(
            run_session,
            status="cancelled",
            exit_code=130,
            error_type="ScenarioCancelledError",
            error_message=str(exc),
        )
        close_run_log_handler(log_handler)
        return 130
    except KeyboardInterrupt:
        LOGGER.warning("用户中断，资源清理和设置恢复已执行。")
        update_run_metadata(
            run_session,
            status="interrupted",
            exit_code=130,
            error_type="KeyboardInterrupt",
            error_message="用户中断运行。",
        )
        close_run_log_handler(log_handler)
        return 130
    except Exception as exc:
        LOGGER.error("核心场景运行失败：%s", exc)
        update_run_metadata(
            run_session,
            status="failed",
            exit_code=1,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        close_run_log_handler(log_handler)
        return 1

    exit_code = 0 if succeeded else 1
    update_run_metadata(
        run_session,
        status="succeeded" if succeeded else "failed",
        exit_code=exit_code,
        error_type=None if succeeded else "ScenarioValidationError",
        error_message=None if succeeded else "场景运行或验收失败。",
    )
    if succeeded:
        LOGGER.info("核心场景完成：%s。", config.scenario_type.value)
    else:
        LOGGER.error("核心场景失败：%s。", config.scenario_type.value)
    if not close_run_log_handler(log_handler):
        return 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
