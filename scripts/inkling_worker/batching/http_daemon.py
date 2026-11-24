"""Resident loopback HTTP JSON-RPC 2.0 + `/rpc` daemon (`--http-port <PORT>`, e.g. `:18880`)
dispatching to `handle_inkling_worker_request` under a thread-safe worker lock (`D4`)."""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import signal
import sys
import threading
from typing import Any

DEFAULT_INKLING_HTTP_PORT: int = 18880


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _dispatch_jsonrpc_or_worker_payload(
    engine: Any,
    lock: threading.Lock,
    handler_fn: Any,
    payload: Any,
) -> tuple[int, Any]:
    """Dispatch either a JSON-RPC 2.0 envelope/batch or a direct dumb-tensor `{op: ...}` object."""
    if isinstance(payload, list):
        if not payload:
            return int(HTTPStatus.BAD_REQUEST), {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Empty JSON-RPC batch"},
            }
        batch_out = []
        for entry in payload:
            _, item_resp = _dispatch_jsonrpc_or_worker_payload(engine, lock, handler_fn, entry)
            if item_resp is not None:
                batch_out.append(item_resp)
        return int(HTTPStatus.OK), batch_out

    if not isinstance(payload, dict):
        return int(HTTPStatus.BAD_REQUEST), {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Request body must be a JSON object"},
        }

    is_jsonrpc = ("jsonrpc" in payload) or ("method" in payload and "op" not in payload)
    if is_jsonrpc:
        req_id = payload.get("id")
        method = str(payload.get("method", "")).strip()
        if not method:
            return int(HTTPStatus.OK), {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Missing JSON-RPC 'method'"},
            }
        raw_params = payload.get("params")
        if raw_params is None:
            worker_req: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            worker_req = dict(raw_params)
        else:
            return int(HTTPStatus.OK), {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "JSON-RPC 'params' must be an object"},
            }
        if "op" not in worker_req and method not in ("rpc", "worker.rpc", "inkling.rpc"):
            worker_req["op"] = method

        try:
            with lock:
                result = handler_fn(engine, worker_req)
        except Exception as exc:  # noqa: BLE001
            return int(HTTPStatus.OK), {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }
        if "id" not in payload:
            return int(HTTPStatus.NO_CONTENT), None
        return int(HTTPStatus.OK), {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": result,
        }

    try:
        with lock:
            resp = handler_fn(engine, payload)
    except Exception as exc:  # noqa: BLE001
        resp = {"status": "error", "message": str(exc)}
    return int(HTTPStatus.OK), resp


class InklingHttpDaemon:
    """Thread-safe stdlib `ThreadingHTTPServer` wrapper around `LiveInkling2LoopEngine`."""

    def __init__(
        self,
        engine: Any,
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_INKLING_HTTP_PORT,
    ) -> None:
        from ..engine import handle_inkling_worker_request

        self.engine = engine
        self.host = str(host)
        self.requested_port = int(port)
        self.lock = threading.Lock()
        self._handler_fn = handle_inkling_worker_request
        daemon_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status_code: int, body_obj: Any) -> None:
                if body_obj is None:
                    self.send_response(status_code)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                encoded = (json.dumps(body_obj) + "\n").encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/health", "/rpc"):
                    with daemon_ref.lock:
                        avail = sorted(
                            b for b in getattr(daemon_ref.engine, "available_banks", []) if b != "Base"
                        )
                        prov = dict(getattr(daemon_ref.engine, "runtime_provenance", {}))
                    self._send_json(
                        int(HTTPStatus.OK),
                        {
                            "status": "ok",
                            "provenance": prov,
                            "available_banks": avail,
                        },
                    )
                    return
                self._send_json(
                    int(HTTPStatus.NOT_FOUND),
                    {"status": "error", "message": f"Unknown endpoint {path!r}"},
                )

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path not in ("/", "/rpc", "/jsonrpc"):
                    self._send_json(
                        int(HTTPStatus.NOT_FOUND),
                        {"status": "error", "message": f"Unknown endpoint {path!r}"},
                    )
                    return
                raw_len = self.headers.get("Content-Length")
                try:
                    n_bytes = int(raw_len) if raw_len is not None else 0
                except ValueError:
                    self._send_json(
                        int(HTTPStatus.BAD_REQUEST),
                        {"status": "error", "message": "Invalid Content-Length"},
                    )
                    return
                raw_body = self.rfile.read(max(0, n_bytes))
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                except Exception as exc:  # noqa: BLE001
                    self._send_json(
                        int(HTTPStatus.BAD_REQUEST),
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        },
                    )
                    return

                code, resp_obj = _dispatch_jsonrpc_or_worker_payload(
                    daemon_ref.engine,
                    daemon_ref.lock,
                    daemon_ref._handler_fn,
                    parsed,
                )
                self._send_json(code, resp_obj)

        self._server = _ReusableThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_port)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/rpc"

    def start_background(self) -> InklingHttpDaemon:
        if self._thread is not None and self._thread.is_alive():
            return self
        t = threading.Thread(target=self._server.serve_forever, name="inkling-http-daemon", daemon=True)
        t.start()
        self._thread = t
        return self

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None


def run_inkling_http_daemon(
    engine: Any,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_INKLING_HTTP_PORT,
) -> int:
    """Run blocking `:18880` resident HTTP JSON-RPC daemon until `SIGINT`/`SIGTERM`."""
    daemon = InklingHttpDaemon(engine, host=host, port=port)
    banner = {
        "status": "http_daemon_listening",
        "host": daemon.host,
        "port": daemon.port,
        "url": daemon.url,
    }
    sys.stderr.write(json.dumps(banner) + "\n")
    sys.stderr.flush()

    stop_once = threading.Event()

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        if not stop_once.is_set():
            stop_once.set()
            threading.Thread(target=daemon._server.shutdown, daemon=True).start()

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _request_shutdown)
    signal.signal(signal.SIGTERM, _request_shutdown)
    try:
        daemon.serve_forever()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        daemon.close()
        engine.close()
    return 0
