"""在 CARLA Town01 中运行单自车 Traffic Manager autopilot。"""

from __future__ import annotations

import logging
import math
import sys
import time
from types import ModuleType
from typing import Any, Optional

from core.actor_registry import ActorRegistry
from core.carla_connection import CarlaConnection


CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000
TRAFFIC_MANAGER_PORT = 8000

CONNECTION_TIMEOUT_SECONDS = 5.0
OPERATION_TIMEOUT_SECONDS = 60.0
RUN_DURATION_SECONDS = 20.0
FOLLOW_INTERVAL_SECONDS = 0.1
PROGRESS_LOG_INTERVAL_SECONDS = 5.0
MINIMUM_EXPECTED_MOVEMENT_METERS = 1.0

TARGET_MAP = "Town01"
EGO_BLUEPRINT_ID = "vehicle.tesla.model3"
SPAWN_POINT_INDEX = 0

SPECTATOR_DISTANCE_BEHIND_METERS = 8.0
SPECTATOR_HEIGHT_METERS = 4.0
SPECTATOR_PITCH_DEGREES = -15.0

LOGGER = logging.getLogger("run_ego_autopilot")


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
) -> Any:
    """将 spectator 放置到目标车辆后上方，并返回相机 Transform。"""
    target_location = target_transform.location
    target_rotation = target_transform.rotation
    forward_vector = target_transform.get_forward_vector()

    spectator_location = carla_module.Location(
        x=target_location.x
        - forward_vector.x * SPECTATOR_DISTANCE_BEHIND_METERS,
        y=target_location.y
        - forward_vector.y * SPECTATOR_DISTANCE_BEHIND_METERS,
        z=target_location.z + SPECTATOR_HEIGHT_METERS,
    )
    spectator_rotation = carla_module.Rotation(
        pitch=SPECTATOR_PITCH_DEGREES,
        yaw=target_rotation.yaw,
        roll=0.0,
    )
    spectator_transform = carla_module.Transform(
        spectator_location,
        spectator_rotation,
    )
    world.get_spectator().set_transform(spectator_transform)
    return spectator_transform


def run_autopilot_task(carla_module: ModuleType) -> bool:
    """运行单自车异步 autopilot，并保证关闭控制和销毁 Actor。"""
    actor_registry = ActorRegistry(
        traffic_manager_port=TRAFFIC_MANAGER_PORT,
        logger=LOGGER,
    )
    scenario_succeeded = False
    cleanup_succeeded = True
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

        if world.get_settings().synchronous_mode:
            LOGGER.error(
                "当前 CARLA World 已处于同步模式。本阶段不会修改 World "
                "Settings，请重启 Server 或先恢复异步模式。"
            )
            return False

        connection.client.get_trafficmanager(TRAFFIC_MANAGER_PORT)
        LOGGER.info(
            "Traffic Manager 已连接，端口=%d。本阶段不修改其同步模式。",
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
        initial_spectator_transform = position_spectator(
            carla_module,
            world,
            spawn_transform,
        )
        LOGGER.info(
            "spectator 初始位置: %s",
            format_transform(initial_spectator_transform),
        )

        ego_vehicle.set_autopilot(True, TRAFFIC_MANAGER_PORT)
        actor_registry.mark_autopilot_enabled(ego_vehicle)
        LOGGER.info(
            "自车 autopilot 已启用，将在异步模式下运行 %.1f 秒。",
            RUN_DURATION_SECONDS,
        )

        initial_location = spawn_transform.location
        started_at = time.monotonic()
        next_progress_log_at = 0.0
        final_distance_meters = 0.0

        while True:
            elapsed_seconds = time.monotonic() - started_at
            if elapsed_seconds >= RUN_DURATION_SECONDS:
                break
            if not ego_vehicle.is_alive:
                LOGGER.error("自车 Actor 在运行期间意外失效。")
                return False

            vehicle_transform = ego_vehicle.get_transform()
            position_spectator(carla_module, world, vehicle_transform)
            final_distance_meters = calculate_distance(
                initial_location,
                vehicle_transform.location,
            )

            if elapsed_seconds >= next_progress_log_at:
                speed_kmh = calculate_speed_kmh(ego_vehicle.get_velocity())
                LOGGER.info(
                    "运行进度: elapsed=%.1fs, speed=%.2fkm/h, "
                    "distance=%.2fm。",
                    elapsed_seconds,
                    speed_kmh,
                    final_distance_meters,
                )
                next_progress_log_at += PROGRESS_LOG_INTERVAL_SECONDS

            time.sleep(FOLLOW_INTERVAL_SECONDS)

        final_transform = ego_vehicle.get_transform()
        final_distance_meters = calculate_distance(
            initial_location,
            final_transform.location,
        )
        final_speed_kmh = calculate_speed_kmh(ego_vehicle.get_velocity())
        LOGGER.info(
            "自动驾驶运行结束: duration=%.1fs, final_speed=%.2fkm/h, "
            "movement=%.2fm。",
            RUN_DURATION_SECONDS,
            final_speed_kmh,
            final_distance_meters,
        )

        if final_distance_meters < MINIMUM_EXPECTED_MOVEMENT_METERS:
            LOGGER.error(
                "自车位移 %.2f 米，小于验收阈值 %.2f 米。",
                final_distance_meters,
                MINIMUM_EXPECTED_MOVEMENT_METERS,
            )
            return False

        LOGGER.info("自车位移验收通过。")
        scenario_succeeded = True
    except Exception:
        active_exception = True
        raise
    finally:
        cleanup_succeeded = actor_registry.cleanup()
        if not active_exception and not cleanup_succeeded:
            raise RuntimeError(
                "异步单车主体运行结束，但 Actor 清理失败。"
            )

    return scenario_succeeded and cleanup_succeeded


def main() -> int:
    """运行单自车 autopilot 任务，并返回命令行退出码。"""
    configure_logging()
    LOGGER.info("开始执行单自车 autopilot 任务。")

    carla_module = load_carla_module()
    if carla_module is None:
        return 1

    try:
        succeeded = run_autopilot_task(carla_module)
    except KeyboardInterrupt:
        LOGGER.warning("检测到用户中断，正在退出。")
        return 130
    except (RuntimeError, OSError, TimeoutError) as exc:
        LOGGER.error(
            "CARLA 操作失败。请确认 Server 已启动且端口可用。原因: %s",
            exc,
        )
        return 1
    except Exception as exc:  # CARLA 不同版本可能抛出不同的 API 异常类型。
        LOGGER.error("单自车 autopilot 任务出现未预期错误: %s", exc)
        return 1

    if not succeeded:
        LOGGER.error("单自车 autopilot 任务失败。")
        return 1

    LOGGER.info("单自车 autopilot 任务完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
