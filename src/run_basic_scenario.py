"""使用同步模式运行一辆自车和一辆 NPC 的 CARLA 基础场景。"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
import shutil
import sys
import time
from types import ModuleType
from typing import Any, Optional

from core.actor_registry import ActorRegistry
from core.carla_connection import CarlaConnection
from core.event_recorder import EventRecorder, EventRecorderError
from core.run_session import RunSession, RunSessionError
from core.scenario_config import ScenarioConfig, ScenarioConfigError
from core.simulation_context import SimulationContext
from core.trajectory_recorder import (
    TrajectoryRecorder,
    TrajectoryRecorderError,
)


CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000
CONNECTION_TIMEOUT_SECONDS = 5.0
OPERATION_TIMEOUT_SECONDS = 60.0

PROGRESS_LOG_INTERVAL_TICKS = 100
MINIMUM_EXPECTED_MOVEMENT_METERS = 1.0

MINIMUM_NPC_SPAWN_DISTANCE_METERS = 12.0
PREFERRED_NPC_SPAWN_DISTANCE_METERS = 35.0
MAXIMUM_PREFERRED_YAW_DIFFERENCE_DEGREES = 45.0

SPECTATOR_DISTANCE_BEHIND_METERS = 12.0
SPECTATOR_HEIGHT_METERS = 8.0
SPECTATOR_PITCH_DEGREES = -28.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_OUTPUT_ROOT = PROJECT_ROOT / "results" / "runs"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "basic_scenario.json"
SCENARIO_NAME = "basic_synchronous_traffic"

LOGGER = logging.getLogger("run_basic_scenario")


def configure_logging() -> None:
    """配置控制台日志。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def create_run_log_handler(
    run_session: RunSession,
) -> logging.FileHandler:
    """创建并挂载当前 run 专属的 UTF-8 文件日志。"""
    log_path = run_session.run_directory / "run.log"
    try:
        handler = logging.FileHandler(
            log_path,
            mode="x",
            encoding="utf-8",
        )
    except OSError as exc:
        raise RunSessionError(
            f"创建运行日志失败，path={log_path}，原因: {exc}"
        ) from exc

    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.getLogger().addHandler(handler)
    LOGGER.info("运行文件日志已启用: %s", log_path)
    return handler


def close_run_log_handler(handler: logging.FileHandler) -> bool:
    """从根 Logger 移除并关闭运行文件日志。"""
    LOGGER.info("正在关闭运行文件日志。")
    logging.getLogger().removeHandler(handler)
    try:
        handler.flush()
        handler.close()
    except OSError as exc:
        LOGGER.error("关闭运行文件日志失败: %s", exc)
        return False
    return True


def load_carla_module() -> Optional[ModuleType]:
    """导入 CARLA Python API；失败时记录清晰错误。"""
    LOGGER.info("正在检查 CARLA Python API...")

    try:
        import carla
    except ModuleNotFoundError:
        LOGGER.error(
            "CARLA Python API 不可导入。请使用项目 .venv，并确认已安装 "
            "requirements.txt 中指定的版本。"
        )
        return None
    except ImportError as exc:
        LOGGER.error("CARLA Python API 导入失败: %s", exc)
        return None

    LOGGER.info("CARLA Python API 导入成功。")
    return carla


def format_transform(transform: Any) -> str:
    """将 CARLA Transform 格式化为日志文本。"""
    location = transform.location
    rotation = transform.rotation
    return (
        f"location=({location.x:.2f}, {location.y:.2f}, {location.z:.2f}), "
        f"rotation=(pitch={rotation.pitch:.2f}, yaw={rotation.yaw:.2f}, "
        f"roll={rotation.roll:.2f})"
    )


def calculate_distance(start_location: Any, end_location: Any) -> float:
    """计算两个 CARLA Location 之间的三维欧氏距离。"""
    delta_x = end_location.x - start_location.x
    delta_y = end_location.y - start_location.y
    delta_z = end_location.z - start_location.z
    return math.sqrt(delta_x**2 + delta_y**2 + delta_z**2)


def calculate_speed_kmh(velocity: Any) -> float:
    """根据 CARLA 速度向量计算 km/h。"""
    speed_mps = math.sqrt(
        velocity.x**2 + velocity.y**2 + velocity.z**2
    )
    return speed_mps * 3.6


def calculate_yaw_difference_degrees(
    first_yaw: float,
    second_yaw: float,
) -> float:
    """计算两个朝向之间的最小夹角。"""
    return abs((first_yaw - second_yaw + 180.0) % 360.0 - 180.0)


def select_npc_spawn_point(
    spawn_points: list[Any],
    ego_spawn_index: int,
) -> tuple[int, Any]:
    """选择靠近自车且朝向相似的 NPC 出生点。"""
    ego_transform = spawn_points[ego_spawn_index]
    preferred_candidates: list[tuple[float, float, int, Any]] = []
    fallback_candidates: list[tuple[float, int, Any]] = []

    for spawn_index, spawn_transform in enumerate(spawn_points):
        if spawn_index == ego_spawn_index:
            continue

        distance_meters = calculate_distance(
            ego_transform.location,
            spawn_transform.location,
        )
        if distance_meters < MINIMUM_NPC_SPAWN_DISTANCE_METERS:
            continue

        fallback_candidates.append(
            (distance_meters, spawn_index, spawn_transform)
        )
        yaw_difference = calculate_yaw_difference_degrees(
            ego_transform.rotation.yaw,
            spawn_transform.rotation.yaw,
        )
        if (
            distance_meters <= PREFERRED_NPC_SPAWN_DISTANCE_METERS
            and yaw_difference
            <= MAXIMUM_PREFERRED_YAW_DIFFERENCE_DEGREES
        ):
            preferred_candidates.append(
                (
                    distance_meters,
                    yaw_difference,
                    spawn_index,
                    spawn_transform,
                )
            )

    if preferred_candidates:
        preferred_candidates.sort(key=lambda item: (item[0], item[1]))
        distance_meters, yaw_difference, spawn_index, spawn_transform = (
            preferred_candidates[0]
        )
        LOGGER.info(
            "已选择邻近同向 NPC 出生点: index=%d, distance=%.2fm, "
            "yaw_difference=%.2f°。",
            spawn_index,
            distance_meters,
            yaw_difference,
        )
        return spawn_index, spawn_transform

    if fallback_candidates:
        fallback_candidates.sort(key=lambda item: item[0])
        distance_meters, spawn_index, spawn_transform = fallback_candidates[0]
        LOGGER.warning(
            "未找到优选的邻近同向出生点，使用最近安全候选点: "
            "index=%d, distance=%.2fm。",
            spawn_index,
            distance_meters,
        )
        return spawn_index, spawn_transform

    raise RuntimeError(
        "无法为 NPC 找到与自车保持安全距离的可用出生点。"
    )


def position_spectator(
    carla_module: ModuleType,
    world: Any,
    ego_transform: Any,
    npc_transform: Any,
) -> None:
    """将 spectator 放在两辆车中心点后上方。"""
    ego_location = ego_transform.location
    npc_location = npc_transform.location
    forward_vector = ego_transform.get_forward_vector()
    center_x = (ego_location.x + npc_location.x) / 2.0
    center_y = (ego_location.y + npc_location.y) / 2.0
    center_z = max(ego_location.z, npc_location.z)

    spectator_transform = carla_module.Transform(
        carla_module.Location(
            x=center_x
            - forward_vector.x * SPECTATOR_DISTANCE_BEHIND_METERS,
            y=center_y
            - forward_vector.y * SPECTATOR_DISTANCE_BEHIND_METERS,
            z=center_z + SPECTATOR_HEIGHT_METERS,
        ),
        carla_module.Rotation(
            pitch=SPECTATOR_PITCH_DEGREES,
            yaw=ego_transform.rotation.yaw,
            roll=0.0,
        ),
    )
    world.get_spectator().set_transform(spectator_transform)


def run_basic_scenario(
    carla_module: ModuleType,
    run_session: RunSession,
    config: ScenarioConfig,
) -> bool:
    """运行自车加单 NPC 场景，并在退出时清理全部资源。"""
    actor_registry = ActorRegistry(
        traffic_manager_port=config.traffic_manager_port,
        logger=LOGGER,
    )
    world: Optional[Any] = None
    connection: Optional[CarlaConnection] = None
    simulation_context: Optional[SimulationContext] = None
    trajectory_recorder: Optional[TrajectoryRecorder] = None
    event_recorder = EventRecorder(
        run_session.run_directory / "events.json"
    )
    scenario_succeeded = False
    trajectory_close_succeeded = True
    cleanup_succeeded = True
    restore_succeeded = True
    active_exception = False
    spawn_duration_ms: Optional[float] = None
    simulation_wall_time_s: Optional[float] = None

    try:
        trajectory_recorder = TrajectoryRecorder(
            run_session.run_directory / "trajectory.csv",
            logger=LOGGER,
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
        LOGGER.info(
            "SimulationContext 已启用: traffic_manager_port=%d。",
            config.traffic_manager_port,
        )

        spawn_started = time.perf_counter()
        blueprint_library = world.get_blueprint_library()
        try:
            ego_blueprint = blueprint_library.find(
                config.ego_blueprint_id
            )
            npc_blueprint = blueprint_library.find(
                config.npc_blueprint_id
            )
        except IndexError as exc:
            LOGGER.error(
                "车辆 Blueprint 查找失败，请检查 CARLA 版本和资源: %s",
                exc,
            )
            return False

        if ego_blueprint.has_attribute("role_name"):
            ego_blueprint.set_attribute("role_name", "ego_vehicle")
        if npc_blueprint.has_attribute("role_name"):
            npc_blueprint.set_attribute("role_name", "npc_vehicle")

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            LOGGER.error("地图 %s 没有可用出生点。", config.map_name)
            return False
        if config.ego_spawn_point_index >= len(spawn_points):
            LOGGER.error(
                "自车出生点索引 %d 超出范围，地图仅有 %d 个出生点。",
                config.ego_spawn_point_index,
                len(spawn_points),
            )
            return False

        ego_spawn_transform = spawn_points[config.ego_spawn_point_index]
        npc_spawn_index, npc_spawn_transform = select_npc_spawn_point(
            spawn_points,
            config.ego_spawn_point_index,
        )

        LOGGER.info(
            "正在生成自车: blueprint=%s, spawn_point_index=%d, %s",
            config.ego_blueprint_id,
            config.ego_spawn_point_index,
            format_transform(ego_spawn_transform),
        )
        ego_vehicle = world.try_spawn_actor(
            ego_blueprint,
            ego_spawn_transform,
        )
        if ego_vehicle is None:
            LOGGER.error(
                "自车生成失败：出生点 %d 可能被占用。",
                config.ego_spawn_point_index,
            )
            return False
        actor_registry.register("自车", ego_vehicle)
        LOGGER.info(
            "自车生成成功: id=%d, type_id=%s。",
            ego_vehicle.id,
            ego_vehicle.type_id,
        )

        LOGGER.info(
            "正在生成 NPC: blueprint=%s, spawn_point_index=%d, %s",
            config.npc_blueprint_id,
            npc_spawn_index,
            format_transform(npc_spawn_transform),
        )
        npc_vehicle = world.try_spawn_actor(
            npc_blueprint,
            npc_spawn_transform,
        )
        if npc_vehicle is None:
            LOGGER.error(
                "NPC 生成失败：出生点 %d 可能被占用。",
                npc_spawn_index,
            )
            return False
        actor_registry.register("NPC", npc_vehicle)
        spawn_duration_ms = (
            time.perf_counter() - spawn_started
        ) * 1000.0
        LOGGER.info(
            "NPC 生成成功: id=%d, type_id=%s。",
            npc_vehicle.id,
            npc_vehicle.type_id,
        )

        collision_sensor = world.spawn_actor(
            blueprint_library.find("sensor.other.collision"),
            carla_module.Transform(),
            attach_to=ego_vehicle,
        )
        actor_registry.register(
            "碰撞传感器",
            collision_sensor,
            stop_before_destroy=True,
        )
        collision_sensor.listen(event_recorder.record_collision)
        lane_sensor = world.spawn_actor(
            blueprint_library.find("sensor.other.lane_invasion"),
            carla_module.Transform(),
            attach_to=ego_vehicle,
        )
        actor_registry.register(
            "车道侵入传感器",
            lane_sensor,
            stop_before_destroy=True,
        )
        lane_sensor.listen(event_recorder.record_lane_invasion)
        LOGGER.info("碰撞与车道侵入传感器已启动。")

        position_spectator(
            carla_module,
            world,
            ego_spawn_transform,
            npc_spawn_transform,
        )

        ego_vehicle.set_autopilot(True, config.traffic_manager_port)
        actor_registry.mark_autopilot_enabled(ego_vehicle)
        npc_vehicle.set_autopilot(True, config.traffic_manager_port)
        actor_registry.mark_autopilot_enabled(npc_vehicle)
        LOGGER.info(
            "自车与 NPC autopilot 已启用，将运行 %d 个同步 tick。",
            config.tick_count,
        )

        initial_locations = {
            "自车": ego_spawn_transform.location,
            "NPC": npc_spawn_transform.location,
        }
        initial_snapshot = world.get_snapshot()
        initial_simulation_time = initial_snapshot.timestamp.elapsed_seconds
        final_frame = initial_snapshot.frame
        movement_meters = {"自车": 0.0, "NPC": 0.0}

        simulation_started = time.perf_counter()
        for tick_number in range(1, config.tick_count + 1):
            final_frame = world.tick(OPERATION_TIMEOUT_SECONDS)
            ego_transform = ego_vehicle.get_transform()
            npc_transform = npc_vehicle.get_transform()
            snapshot = world.get_snapshot()
            simulation_elapsed_seconds = (
                snapshot.timestamp.elapsed_seconds
                - initial_simulation_time
            )
            ego_velocity = ego_vehicle.get_velocity()
            ego_acceleration = ego_vehicle.get_acceleration()
            trajectory_recorder.record(
                {
                    "frame": final_frame,
                    "simulation_time_s": simulation_elapsed_seconds,
                    "x_m": ego_transform.location.x,
                    "y_m": ego_transform.location.y,
                    "z_m": ego_transform.location.z,
                    "yaw_deg": ego_transform.rotation.yaw,
                    "velocity_x_mps": ego_velocity.x,
                    "velocity_y_mps": ego_velocity.y,
                    "velocity_z_mps": ego_velocity.z,
                    "speed_kmh": calculate_speed_kmh(ego_velocity),
                    "acceleration_x_mps2": ego_acceleration.x,
                    "acceleration_y_mps2": ego_acceleration.y,
                    "acceleration_z_mps2": ego_acceleration.z,
                }
            )
            position_spectator(
                carla_module,
                world,
                ego_transform,
                npc_transform,
            )
            movement_meters["自车"] = calculate_distance(
                initial_locations["自车"],
                ego_transform.location,
            )
            movement_meters["NPC"] = calculate_distance(
                initial_locations["NPC"],
                npc_transform.location,
            )

            if (
                tick_number == 1
                or tick_number % PROGRESS_LOG_INTERVAL_TICKS == 0
            ):
                LOGGER.info(
                    "同步进度: tick=%d/%d, frame=%d, sim_time=%.2fs, "
                    "ego_speed=%.2fkm/h, ego_movement=%.2fm, "
                    "npc_speed=%.2fkm/h, npc_movement=%.2fm。",
                    tick_number,
                    config.tick_count,
                    final_frame,
                    simulation_elapsed_seconds,
                    calculate_speed_kmh(ego_velocity),
                    movement_meters["自车"],
                    calculate_speed_kmh(npc_vehicle.get_velocity()),
                    movement_meters["NPC"],
                )

        simulation_wall_time_s = time.perf_counter() - simulation_started
        final_snapshot = world.get_snapshot()
        final_simulation_time = (
            final_snapshot.timestamp.elapsed_seconds
            - initial_simulation_time
        )
        ego_final_transform = ego_vehicle.get_transform()
        npc_final_transform = npc_vehicle.get_transform()
        movement_meters["自车"] = calculate_distance(
            initial_locations["自车"],
            ego_final_transform.location,
        )
        movement_meters["NPC"] = calculate_distance(
            initial_locations["NPC"],
            npc_final_transform.location,
        )

        LOGGER.info(
            "同步运行结束: ticks=%d, final_frame=%d, sim_time=%.2fs, "
            "ego_movement=%.2fm, npc_movement=%.2fm。",
            config.tick_count,
            final_frame,
            final_simulation_time,
            movement_meters["自车"],
            movement_meters["NPC"],
        )

        expected_simulation_time = (
            config.tick_count * config.fixed_delta_seconds
        )
        time_error_seconds = abs(
            final_simulation_time - expected_simulation_time
        )
        if time_error_seconds > config.fixed_delta_seconds:
            LOGGER.error(
                "仿真时间误差过大: expected=%.2fs, actual=%.2fs。",
                expected_simulation_time,
                final_simulation_time,
            )
            return False

        for actor_name, movement in movement_meters.items():
            if movement < MINIMUM_EXPECTED_MOVEMENT_METERS:
                LOGGER.error(
                    "%s位移 %.2f 米，小于验收阈值 %.2f 米。",
                    actor_name,
                    movement,
                    MINIMUM_EXPECTED_MOVEMENT_METERS,
                )
                return False

        LOGGER.info("同步 tick、仿真时间和两辆车位移验收通过。")
        scenario_succeeded = True
    except Exception:
        active_exception = True
        raise
    finally:
        result_write_started = time.perf_counter()
        if trajectory_recorder is not None:
            try:
                trajectory_recorder.close()
            except TrajectoryRecorderError as exc:
                LOGGER.error("轨迹文件关闭失败: %s", exc)
                trajectory_close_succeeded = False
            if not update_run_metadata(
                run_session,
                trajectory_path=str(trajectory_recorder.output_path),
                trajectory_rows=trajectory_recorder.row_count,
            ):
                trajectory_close_succeeded = False
        result_write_duration_ms = (
            time.perf_counter() - result_write_started
        ) * 1000.0
        if not update_run_metadata(
            run_session,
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
            simulation_wall_time_s=simulation_wall_time_s,
            result_write_duration_ms=result_write_duration_ms,
        ):
            trajectory_close_succeeded = False
        cleanup_succeeded = actor_registry.cleanup()
        try:
            event_count = event_recorder.write()
        except EventRecorderError as exc:
            LOGGER.error("事件文件写入失败: %s", exc)
            cleanup_succeeded = False
        else:
            if not update_run_metadata(
                run_session,
                events_path=str(event_recorder.output_path),
                event_count=event_count,
            ):
                cleanup_succeeded = False
        if simulation_context is not None:
            restore_succeeded = simulation_context.restore()
        if (
            not active_exception
            and (
                not trajectory_close_succeeded
                or not cleanup_succeeded
                or not restore_succeeded
            )
        ):
            raise RuntimeError(
                "场景主体运行结束，但轨迹关闭、Actor 清理或设置恢复失败。"
            )

    return (
        scenario_succeeded
        and trajectory_close_succeeded
        and cleanup_succeeded
        and restore_succeeded
    )


def update_run_metadata(
    run_session: RunSession,
    **fields: Any,
) -> bool:
    """更新运行 metadata；失败时记录错误并返回 False。"""
    try:
        run_session.update_metadata(**fields)
    except RunSessionError as exc:
        LOGGER.error(
            "更新运行 metadata 失败，run_id=%s，原因: %s",
            run_session.run_id,
            exc,
        )
        return False
    return True


def parse_arguments() -> argparse.Namespace:
    """解析场景配置命令行参数。"""
    parser = argparse.ArgumentParser(
        description="运行 CARLA 同步基础双车场景。",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="场景 JSON 配置路径。",
    )
    return parser.parse_args()


def main() -> int:
    """运行基础双车场景，并返回命令行退出码。"""
    configure_logging()
    LOGGER.info("开始执行同步基础双车场景。")

    arguments = parse_arguments()
    config_path = arguments.config.resolve()
    try:
        config = ScenarioConfig.from_json(config_path)
    except ScenarioConfigError as exc:
        LOGGER.error("场景配置校验失败: %s", exc)
        return 1
    if config.npc_count != 1:
        LOGGER.error(
            "当前基础双车场景要求 npc_count=1，实际值=%d。",
            config.npc_count,
        )
        return 1

    carla_module = load_carla_module()
    if carla_module is None:
        return 1

    try:
        run_session = RunSession.create(
            output_root=RUN_OUTPUT_ROOT,
            scenario_name=SCENARIO_NAME,
            initial_metadata={
                "carla_host": CARLA_HOST,
                "carla_port": CARLA_PORT,
                "config_path": str(config_path),
                "target_map": config.map_name,
                "traffic_manager_port": config.traffic_manager_port,
                "fixed_delta_seconds": config.fixed_delta_seconds,
                "simulation_duration_seconds": config.duration_seconds,
                "simulation_tick_count": config.tick_count,
                "random_seed": config.random_seed,
                "ego_blueprint_id": config.ego_blueprint_id,
                "npc_blueprint_id": config.npc_blueprint_id,
                "npc_count": config.npc_count,
            },
        )
    except (RunSessionError, ValueError) as exc:
        LOGGER.error("创建运行会话失败: %s", exc)
        return 1

    copied_config_path = run_session.run_directory / "scenario_config.json"
    try:
        shutil.copyfile(config_path, copied_config_path)
    except OSError as exc:
        LOGGER.error("复制原始场景配置失败: %s", exc)
        update_run_metadata(
            run_session,
            status="failed",
            exit_code=1,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        return 1

    try:
        run_log_handler = create_run_log_handler(run_session)
    except RunSessionError as exc:
        LOGGER.error("%s", exc)
        update_run_metadata(
            run_session,
            status="failed",
            exit_code=1,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        return 1

    LOGGER.info(
        "运行会话已创建: run_id=%s, path=%s",
        run_session.run_id,
        run_session.run_directory,
    )
    if not update_run_metadata(
        run_session,
        status="running",
        output_directory=str(run_session.run_directory),
        run_log_path=str(run_session.run_directory / "run.log"),
        copied_config_path=str(copied_config_path),
    ):
        close_run_log_handler(run_log_handler)
        return 1

    try:
        succeeded = run_basic_scenario(
            carla_module,
            run_session,
            config,
        )
    except KeyboardInterrupt:
        LOGGER.warning("检测到用户中断，已执行资源清理并正在退出。")
        update_run_metadata(
            run_session,
            status="interrupted",
            exit_code=130,
            error_type="KeyboardInterrupt",
            error_message="用户中断运行。",
        )
        close_run_log_handler(run_log_handler)
        return 130
    except (RuntimeError, OSError, TimeoutError) as exc:
        LOGGER.error(
            "CARLA 场景运行失败。请确认 Server 已启动且端口可用。原因: %s",
            exc,
        )
        update_run_metadata(
            run_session,
            status="failed",
            exit_code=1,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        close_run_log_handler(run_log_handler)
        return 1
    except Exception as exc:  # CARLA 不同版本可能抛出不同的 API 异常类型。
        LOGGER.error("同步基础双车场景出现未预期错误: %s", exc)
        update_run_metadata(
            run_session,
            status="failed",
            exit_code=1,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        close_run_log_handler(run_log_handler)
        return 1

    if not succeeded:
        LOGGER.error("同步基础双车场景失败。")
        update_run_metadata(
            run_session,
            status="failed",
            exit_code=1,
            error_type="ScenarioValidationError",
            error_message="场景运行或验收返回失败。",
        )
        close_run_log_handler(run_log_handler)
        return 1

    if not update_run_metadata(
        run_session,
        status="succeeded",
        exit_code=0,
        actor_cleanup_verified=True,
        simulation_settings_restored=True,
    ):
        close_run_log_handler(run_log_handler)
        return 1

    LOGGER.info("同步基础双车场景完成。")
    LOGGER.info(
        "运行 metadata 已保存: %s",
        run_session.metadata_path,
    )
    if not close_run_log_handler(run_log_handler):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
