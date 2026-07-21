"""检查本机 Python 环境和 CARLA Server 连接状态。"""

from __future__ import annotations

import logging
import platform
import sys
from types import ModuleType
from typing import Optional

from core.carla_connection import (
    CarlaConnection,
    CarlaConnectionError,
)


CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000
CONNECTION_TIMEOUT_SECONDS = 5.0
OPERATION_TIMEOUT_SECONDS = 5.0

LOGGER = logging.getLogger("check_environment")


def configure_logging() -> None:
    """配置环境检查脚本的控制台日志。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def log_local_environment() -> None:
    """记录无需 CARLA Server 即可获得的本机环境信息。"""
    LOGGER.info("Python 版本: %s", sys.version.replace("\n", " "))
    LOGGER.info("操作系统: %s", platform.platform())


def load_carla_module() -> Optional[ModuleType]:
    """导入 CARLA Python API；失败时记录清晰错误并返回 None。"""
    LOGGER.info("正在检查 CARLA Python API...")

    try:
        import carla
    except ModuleNotFoundError:
        LOGGER.error(
            "CARLA Python API 不可导入。请安装与 CARLA Server 版本匹配的 "
            "CARLA Python 包，或将对应 egg/whl 加入 Python 环境。"
        )
        return None
    except ImportError as exc:
        LOGGER.error("CARLA Python API 导入失败: %s", exc)
        return None

    LOGGER.info("CARLA Python API 导入成功。")
    return carla


def check_carla_connection(carla_module: ModuleType) -> bool:
    """检查 CARLA Client 版本、Server 连接状态及当前地图。"""
    try:
        connection = CarlaConnection(
            carla_module=carla_module,
            host=CARLA_HOST,
            port=CARLA_PORT,
            connection_timeout_seconds=CONNECTION_TIMEOUT_SECONDS,
            operation_timeout_seconds=OPERATION_TIMEOUT_SECONDS,
            logger=LOGGER,
        )
        world = connection.connect()
        map_name = world.get_map().name
    except CarlaConnectionError as exc:
        LOGGER.error("%s", exc)
        return False
    except Exception as exc:  # CARLA 不同版本可能抛出不同的 API 异常类型。
        LOGGER.error("CARLA 环境检查失败: %s", exc)
        return False

    LOGGER.info("当前地图: %s", map_name)
    return True


def main() -> int:
    """运行环境检查，并返回适合命令行使用的退出码。"""
    configure_logging()
    LOGGER.info("开始检查开发环境。")
    log_local_environment()

    carla_module = load_carla_module()
    if carla_module is None:
        LOGGER.error("环境检查未通过：CARLA Python API 当前不可用。")
        return 1

    if not check_carla_connection(carla_module):
        LOGGER.error("环境检查未通过：CARLA Server 当前不可连接。")
        return 1

    LOGGER.info("环境检查通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
