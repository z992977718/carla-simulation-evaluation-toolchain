"""HTTP 路由的最小集成测试。"""

from __future__ import annotations

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
import unittest

from service_api import create_handler


class FakeService:
    def health(self) -> dict[str, object]:
        return {"service": "ok", "carla_server_available": False}

    def get_job(self, run_id: str) -> dict[str, str]:
        return {"run_id": run_id, "status": "succeeded"}


class ServiceApiTest(unittest.TestCase):
    def test_health_and_run_status_routes(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(FakeService()))  # type: ignore[arg-type]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            connection.request("GET", "/health")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["service"], "ok")
            connection.request("GET", "/runs/run-1")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["run_id"], "run-1")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
