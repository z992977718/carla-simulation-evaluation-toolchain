"""D12 最小标准库 HTTP JSON 服务。"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
from typing import Any

from core.run_service import RunService, ServiceRequestError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger("service_api")


def create_handler(service: RunService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> Any:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ServiceRequestError(400, f"请求体不是有效 UTF-8 JSON: {exc}") from exc

        def _dispatch(self) -> None:
            if self.command == "GET" and self.path == "/health":
                self._json(200, service.health())
                return
            if self.command == "POST" and self.path == "/runs":
                self._json(202, service.submit(self._body()))
                return
            match = re.fullmatch(r"/runs/([A-Za-z0-9_.-]+)(/metrics|/cancel)?", self.path)
            if match:
                run_id, suffix = match.groups()
                if self.command == "GET" and suffix is None:
                    self._json(200, service.get_job(run_id))
                    return
                if self.command == "GET" and suffix == "/metrics":
                    self._json(200, service.metrics(run_id))
                    return
                if self.command == "POST" and suffix == "/cancel":
                    self._json(202, service.cancel(run_id))
                    return
            raise ServiceRequestError(404, f"接口不存在: {self.command} {self.path}")

        def do_GET(self) -> None:  # noqa: N802
            self._safe_dispatch()

        def do_POST(self) -> None:  # noqa: N802
            self._safe_dispatch()

        def _safe_dispatch(self) -> None:
            try:
                self._dispatch()
            except ServiceRequestError as exc:
                LOGGER.warning("请求失败: method=%s, path=%s, reason=%s", self.command, self.path, exc)
                self._json(exc.status_code, {"error": str(exc)})
            except Exception as exc:
                LOGGER.exception("服务内部错误: method=%s, path=%s", self.command, self.path)
                self._json(500, {"error": f"服务内部错误: {exc}"})

        def log_message(self, format: str, *args: object) -> None:
            LOGGER.info("HTTP %s - %s", self.address_string(), format % args)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="启动 D12 最小仿真任务服务。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    log_path = PROJECT_ROOT / "results" / "service" / "service.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
    )
    try:
        service = RunService(PROJECT_ROOT, LOGGER)
        server = ThreadingHTTPServer((args.host, args.port), create_handler(service))
    except (OSError, ServiceRequestError) as exc:
        LOGGER.error("服务启动失败: %s", exc)
        return 1
    LOGGER.info("仿真任务服务启动: http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("收到用户中断，HTTP 服务正在退出。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
