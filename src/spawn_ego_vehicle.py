"""在 CARLA Town01 中生成一辆自车，并在退出时可靠销毁。"""

from __future__ import annotations

import logging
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

TARGET_MAP = "Town01"
EGO_BLUEPRINT_ID = "vehicle.tesla.model3"
SPAWN_POINT_INDEX = 0
NON_INTERACTIVE_HOLD_SECONDS = 15.0

SPECTATOR_DISTANCE_BEHIND_METERS = 8.0
SPECTATOR_HEIGHT_METERS = 4.0
SPECTATOR_PITCH_DEGREES = -15.0

LOGGER = logging.getLogger("spawn_ego_vehicle")


def configure_logging() -> None:
    """配置场景脚本的控制台日志。"""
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
    """将 CARLA Transform 格式化为便于检查的日志文本。"""
    location = transform.location
    rotation = transform.rotation
    return (
        f"location=({location.x:.2f}, {location.y:.2f}, {location.z:.2f}), "
        f"rotation=(pitch={rotation.pitch:.2f}, yaw={rotation.yaw:.2f}, "
        f"roll={rotation.roll:.2f})"
    )


def position_spectator(
    carla_module: ModuleType,
    world: Any,
    target_transform: Any,
) -> None:
    """将 spectator 移动到目标车辆后上方，便于人工观察。"""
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
    LOGGER.info(
        "spectator 已移动到自车后上方: %s",
        format_transform(spectator_transform),
    )


def wait_for_observation() -> None:
    """保持车辆显示，直到用户按 Enter；非交互环境使用有限等待。"""
    LOGGER.info("自车将持续显示，观察完成后请回到此终端按 Enter。")

    try:
        input("按 Enter 销毁自车并结束任务...\n")
    except EOFError:
        LOGGER.warning(
            "当前终端不支持交互输入，将保持自车 %.1f 秒后自动清理。",
            NON_INTERACTIVE_HOLD_SECONDS,
        )
        time.sleep(NON_INTERACTIVE_HOLD_SECONDS)


def run_spawn_task(carla_module: ModuleType) -> bool:
    """连接 CARLA、加载 Town01、生成自车并在 finally 中清理。"""
    actor_registry = ActorRegistry(
        traffic_manager_port=TRAFFIC_MANAGER_PORT,
        logger=LOGGER,
    )
    task_succeeded = False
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
        position_spectator(
            carla_module,
            world,
            spawn_transform,
        )
        LOGGER.info("本任务不启用 autopilot，也不修改同步模式。")
        wait_for_observation()
        LOGGER.info("观察结束。")
        task_succeeded = True
    except Exception:
        active_exception = True
        raise
    finally:
        cleanup_succeeded = actor_registry.cleanup()
        if not active_exception and not cleanup_succeeded:
            raise RuntimeError(
                "单自车生成任务主体结束，但 Actor 清理失败。"
            )

    return task_succeeded and cleanup_succeeded


def main() -> int:
    """运行最小自车生成任务，并返回命令行退出码。"""
    configure_logging()
    LOGGER.info("开始执行单自车生成任务。")

    carla_module = load_carla_module()
    if carla_module is None:
        return 1

    try:
        succeeded = run_spawn_task(carla_module)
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
        LOGGER.error("单自车生成任务出现未预期错误: %s", exc)
        return 1

    if not succeeded:
        LOGGER.error("单自车生成任务失败。")
        return 1

    LOGGER.info("单自车生成任务完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
