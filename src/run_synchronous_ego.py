"""使用同步模式和固定时间步运行单自车 CARLA 仿真。"""

from __future__ import annotations

import logging
import math
import sys
from types import ModuleType
from typing import Any, Optional

from core.actor_registry import ActorRegistry
from core.carla_connection import CarlaConnection
from core.simulation_context import SimulationContext


CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000
TRAFFIC_MANAGER_PORT = 8000

CONNECTION_TIMEOUT_SECONDS = 5.0
OPERATION_TIMEOUT_SECONDS = 60.0

TARGET_MAP = "Town01"
EGO_BLUEPRINT_ID = "vehicle.tesla.model3"
SPAWN_POINT_INDEX = 0

FIXED_DELTA_SECONDS = 0.05
SIMULATION_DURATION_SECONDS = 20.0
SIMULATION_TICK_COUNT = int(
    SIMULATION_DURATION_SECONDS / FIXED_DELTA_SECONDS
)
RANDOM_SEED = 42
PROGRESS_LOG_INTERVAL_TICKS = 100
MINIMUM_EXPECTED_MOVEMENT_METERS = 1.0

SPECTATOR_DISTANCE_BEHIND_METERS = 8.0
SPECTATOR_HEIGHT_METERS = 4.0
SPECTATOR_PITCH_DEGREES = -15.0

LOGGER = logging.getLogger("run_synchronous_ego")


def configure_logging() -> None:
    """配置控制台日志。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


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


def position_spectator(
    carla_module: ModuleType,
    world: Any,
    target_transform: Any,
) -> None:
    """将 spectator 移动到目标车辆后上方。"""
    target_location = target_transform.location
    target_rotation = target_transform.rotation
    forward_vector = target_transform.get_forward_vector()

    spectator_transform = carla_module.Transform(
        carla_module.Location(
            x=target_location.x
            - forward_vector.x * SPECTATOR_DISTANCE_BEHIND_METERS,
            y=target_location.y
            - forward_vector.y * SPECTATOR_DISTANCE_BEHIND_METERS,
            z=target_location.z + SPECTATOR_HEIGHT_METERS,
        ),
        carla_module.Rotation(
            pitch=SPECTATOR_PITCH_DEGREES,
            yaw=target_rotation.yaw,
            roll=0.0,
        ),
    )
    world.get_spectator().set_transform(spectator_transform)


def run_synchronous_task(carla_module: ModuleType) -> bool:
    """运行固定时间步单自车仿真，并在 finally 中恢复全部资源。"""
    actor_registry = ActorRegistry(
        traffic_manager_port=TRAFFIC_MANAGER_PORT,
        logger=LOGGER,
    )
    world: Optional[Any] = None
    simulation_context: Optional[SimulationContext] = None
    scenario_succeeded = False
    cleanup_succeeded = True
    restore_succeeded = True
    active_exception = False

    try:
        connection = CarlaConnection(
            carla_module=carla_module,
            host=CARLA_HOST,
            port=CARLA_PORT,
            connection_timeout_seconds=CONNECTION_TIMEOUT_SECONDS,
            operation_timeout_seconds=OPERATION_TIMEOUT_SECONDS,
            logger=LOGGER,
        )
        world = connection.connect(target_map=TARGET_MAP)
        traffic_manager = connection.client.get_trafficmanager(
            TRAFFIC_MANAGER_PORT
        )
        simulation_context = SimulationContext(
            world=world,
            traffic_manager=traffic_manager,
            fixed_delta_seconds=FIXED_DELTA_SECONDS,
            random_seed=RANDOM_SEED,
            logger=LOGGER,
        )
        simulation_context.enable()
        LOGGER.info(
            "SimulationContext 已启用: traffic_manager_port=%d。",
            TRAFFIC_MANAGER_PORT,
        )

        blueprint_library = world.get_blueprint_library()
        try:
            ego_blueprint = blueprint_library.find(EGO_BLUEPRINT_ID)
        except IndexError:
            LOGGER.error("未找到自车 Blueprint: %s", EGO_BLUEPRINT_ID)
            return False

        if ego_blueprint.has_attribute("role_name"):
            ego_blueprint.set_attribute("role_name", "ego_vehicle")

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            LOGGER.error("地图 %s 没有可用出生点。", TARGET_MAP)
            return False
        if SPAWN_POINT_INDEX >= len(spawn_points):
            LOGGER.error(
                "出生点索引 %d 超出范围，地图仅有 %d 个出生点。",
                SPAWN_POINT_INDEX,
                len(spawn_points),
            )
            return False

        spawn_transform = spawn_points[SPAWN_POINT_INDEX]
        LOGGER.info(
            "正在生成自车: blueprint=%s, spawn_point_index=%d, %s",
            EGO_BLUEPRINT_ID,
            SPAWN_POINT_INDEX,
            format_transform(spawn_transform),
        )
        ego_vehicle = world.try_spawn_actor(ego_blueprint, spawn_transform)

        if ego_vehicle is None:
            LOGGER.error(
                "自车生成失败：出生点 %d 可能被占用。",
                SPAWN_POINT_INDEX,
            )
            return False

        actor_registry.register("自车", ego_vehicle)
        LOGGER.info(
            "自车生成成功: id=%d, type_id=%s。",
            ego_vehicle.id,
            ego_vehicle.type_id,
        )
        position_spectator(carla_module, world, spawn_transform)

        ego_vehicle.set_autopilot(True, TRAFFIC_MANAGER_PORT)
        actor_registry.mark_autopilot_enabled(ego_vehicle)
        LOGGER.info(
            "自车 autopilot 已启用，将运行 %d 个同步 tick。",
            SIMULATION_TICK_COUNT,
        )

        initial_location = spawn_transform.location
        initial_snapshot = world.get_snapshot()
        initial_simulation_time = initial_snapshot.timestamp.elapsed_seconds
        final_distance_meters = 0.0
        final_frame = initial_snapshot.frame

        for tick_number in range(1, SIMULATION_TICK_COUNT + 1):
            final_frame = world.tick(OPERATION_TIMEOUT_SECONDS)
            vehicle_transform = ego_vehicle.get_transform()
            position_spectator(carla_module, world, vehicle_transform)
            final_distance_meters = calculate_distance(
                initial_location,
                vehicle_transform.location,
            )

            if (
                tick_number == 1
                or tick_number % PROGRESS_LOG_INTERVAL_TICKS == 0
            ):
                snapshot = world.get_snapshot()
                simulation_elapsed_seconds = (
                    snapshot.timestamp.elapsed_seconds
                    - initial_simulation_time
                )
                speed_kmh = calculate_speed_kmh(
                    ego_vehicle.get_velocity()
                )
                LOGGER.info(
                    "同步进度: tick=%d/%d, frame=%d, sim_time=%.2fs, "
                    "speed=%.2fkm/h, distance=%.2fm。",
                    tick_number,
                    SIMULATION_TICK_COUNT,
                    final_frame,
                    simulation_elapsed_seconds,
                    speed_kmh,
                    final_distance_meters,
                )

        final_snapshot = world.get_snapshot()
        final_simulation_time = (
            final_snapshot.timestamp.elapsed_seconds
            - initial_simulation_time
        )
        final_transform = ego_vehicle.get_transform()
        final_distance_meters = calculate_distance(
            initial_location,
            final_transform.location,
        )
        final_speed_kmh = calculate_speed_kmh(ego_vehicle.get_velocity())

        LOGGER.info(
            "同步运行结束: ticks=%d, final_frame=%d, sim_time=%.2fs, "
            "final_speed=%.2fkm/h, movement=%.2fm。",
            SIMULATION_TICK_COUNT,
            final_frame,
            final_simulation_time,
            final_speed_kmh,
            final_distance_meters,
        )

        expected_simulation_time = (
            SIMULATION_TICK_COUNT * FIXED_DELTA_SECONDS
        )
        time_error_seconds = abs(
            final_simulation_time - expected_simulation_time
        )
        if time_error_seconds > FIXED_DELTA_SECONDS:
            LOGGER.error(
                "仿真时间误差过大: expected=%.2fs, actual=%.2fs。",
                expected_simulation_time,
                final_simulation_time,
            )
            return False

        if final_distance_meters < MINIMUM_EXPECTED_MOVEMENT_METERS:
            LOGGER.error(
                "自车位移 %.2f 米，小于验收阈值 %.2f 米。",
                final_distance_meters,
                MINIMUM_EXPECTED_MOVEMENT_METERS,
            )
            return False

        LOGGER.info("同步 tick、仿真时间和自车位移验收通过。")
        scenario_succeeded = True
    except Exception:
        active_exception = True
        raise
    finally:
        cleanup_succeeded = actor_registry.cleanup()
        if simulation_context is not None:
            restore_succeeded = simulation_context.restore()
        if (
            not active_exception
            and (not cleanup_succeeded or not restore_succeeded)
        ):
            raise RuntimeError(
                "同步单车主体运行结束，但 Actor 清理或设置恢复失败。"
            )

    return scenario_succeeded and cleanup_succeeded and restore_succeeded


def main() -> int:
    """运行同步单自车任务，并返回命令行退出码。"""
    configure_logging()
    LOGGER.info("开始执行同步单自车任务。")

    carla_module = load_carla_module()
    if carla_module is None:
        return 1

    try:
        succeeded = run_synchronous_task(carla_module)
    except KeyboardInterrupt:
        LOGGER.warning("检测到用户中断，正在退出并恢复仿真设置。")
        return 130
    except (RuntimeError, OSError, TimeoutError) as exc:
        LOGGER.error(
            "CARLA 操作失败。请确认 Server 已启动且端口可用。原因: %s",
            exc,
        )
        return 1
    except Exception as exc:  # CARLA 不同版本可能抛出不同的 API 异常类型。
        LOGGER.error("同步单自车任务出现未预期错误: %s", exc)
        return 1

    if not succeeded:
        LOGGER.error("同步单自车任务失败。")
        return 1

    LOGGER.info("同步单自车任务完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
