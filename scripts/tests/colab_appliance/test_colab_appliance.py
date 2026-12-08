"""Offline unit tests for scripts/colab_appliance (MCP client, dual-session HTTP bridge, and CLI)."""
from __future__ import annotations

import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from colab_appliance.cli import (
    bootstrap_remote_scripts,
    build_pure_python_bundle_bytes,
    down_runtimes,
    resolve_target_runtime,
    run_remote_branch_xray,
    run_remote_repl,
    stop_remote_qwen_worker,
)
from colab_appliance.http_bridge import (
    ColabHttpBridgeServer,
    classify_bridge_lane,
)
from colab_appliance.mcp_client import (
    ColabMcpClient,
    ColabMcpError,
    parse_mcp_response_bytes,
)


class _FakeHttpResponse:
    def __init__(self, body: bytes, content_type: str = "application/json") -> None:
        self._body = body
        self.headers = {"Content-Type": content_type}
        self.status = 200

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


class InProcessKernelMcpClient(ColabMcpClient):
    """Executes MCP `execute_code` snippets in isolated per-session globals with real per-session locks."""

    def __init__(self) -> None:
        super().__init__(quota_project_id="test-proj", token_provider=lambda: "tok-offline")
        self._exec_guard = threading.Lock()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.runtimes: list[dict[str, Any]] = [{"name": "runtimes/test-rt"}]
        self.connection_info: dict[str, Any] | None = None
        self.get_runtime_calls: int = 0
        self.exec_calls: list[tuple[str, int]] = []

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_secs: float | None = None,
    ) -> dict[str, Any]:
        args = arguments or {}
        if tool_name == "get_runtime":
            self.get_runtime_calls += 1
            out: dict[str, Any] = {"name": str(args.get("name") or "")}
            if self.connection_info is not None:
                out["connectionInfo"] = dict(self.connection_info)
            return out
        if tool_name == "create_session":
            name = f"{args['parent']}/sessions/{args['sessionId']}"
            self.sessions.setdefault(name, {"__builtins__": __builtins__})
            return {"name": name}
        if tool_name == "list_runtimes":
            return {"runtimes": list(self.runtimes)}
        if tool_name == "delete_runtime":
            self.runtimes = [r for r in self.runtimes if r.get("name") != args.get("name")]
            return {}
        if tool_name == "execute_code":
            sess = str(args["session"])
            code = str(args["code"])
            with self._exec_guard:
                self.exec_calls.append((sess, len(code)))
                ns = self.sessions.setdefault(sess, {"__builtins__": __builtins__})
            # Each session already holds its dedicated `ColabMcpClient._session_lock(sess)`,
            # but `redirect_stdout` mutates process-global `sys.stdout`; capture via explicit buffer
            # by overriding `print` inside `ns` so concurrent `ctrl` and `rpc` threads never race!
            out_buf = io.StringIO()
            err_buf = io.StringIO()

            def _local_print(*values: Any, sep: str = " ", end: str = "\n", file: Any = None, flush: bool = False) -> None:
                target = out_buf if file is None else file
                target.write(sep.join(str(v) for v in values) + end)

            local_ns = dict(ns)
            local_ns["print"] = _local_print
            try:
                exec(compile(code, "<mcp_exec>", "exec"), local_ns)
            except Exception as exc:
                return {
                    "session": sess,
                    "stdout": out_buf.getvalue(),
                    "stderr": err_buf.getvalue(),
                    "executionError": {"name": type(exc).__name__, "value": str(exc), "traceback": []},
                }
            with self._exec_guard:
                for k, v in local_ns.items():
                    if k != "print":
                        ns[k] = v
            return {
                "session": sess,
                "stdout": out_buf.getvalue(),
                "stderr": err_buf.getvalue(),
            }
        raise AssertionError(f"unexpected tool {tool_name}")


class McpClientUnitTests(unittest.TestCase):
    def test_sse_and_json_response_parsing(self) -> None:
        raw_json = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"structuredContent": {"ok": True}}}).encode()
        parsed_json = parse_mcp_response_bytes(raw_json, "application/json; charset=utf-8", request_id=7)
        self.assertEqual(parsed_json["result"]["structuredContent"], {"ok": True})

        sse_stream = (
            ": keepalive comment\n\n"
            "event: message\n"
            'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"step":1}}\n\n'
            "event: message\n"
            'data: {"jsonrpc":"2.0","id":42,\n'
            'data: "result":{"structuredContent":{"stdout":"hello\\n","stderr":""}}}\n\n'
        ).encode("utf-8")
        parsed_sse = parse_mcp_response_bytes(sse_stream, "text/event-stream", request_id=42)
        self.assertEqual(parsed_sse["result"]["structuredContent"]["stdout"], "hello\n")

    def test_auth_refresh_on_401_and_strict_secret_redaction(self) -> None:
        tokens = iter(["ya29.secret_expired_token_111", "ya29.secret_fresh_token_222"])
        seen_headers: list[dict[str, str]] = []

        def fake_opener(req: urllib.request.Request, context: Any = None, timeout: float = 0) -> Any:
            hdrs = {k.lower(): v for k, v in req.header_items()}
            seen_headers.append(hdrs)
            if len(seen_headers) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    401,
                    "Unauthorized",
                    hdrs={},  # type: ignore[arg-type]
                    fp=io.BytesIO(b"expired token ya29.secret_expired_token_111"),
                )
            if len(seen_headers) == 2:
                payload = {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"runtimes": []}}}
                return _FakeHttpResponse(json.dumps(payload).encode())
            raise urllib.error.HTTPError(
                req.full_url,
                403,
                "Forbidden",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b"PERMISSION_DENIED for Bearer ya29.secret_fresh_token_222"),
            )

        with TemporaryDirectory() as tmp:
            adc_file = Path(tmp) / "adc.json"
            adc_file.write_text(json.dumps({"quota_project_id": "adc-quota-proj"}), encoding="utf-8")
            client = ColabMcpClient(
                adc_path=adc_file,
                token_provider=lambda: next(tokens),
                opener=fake_opener,
            )
            self.assertEqual(client.quota_project_id, "adc-quota-proj")
            self.assertEqual(client.list_runtimes(), [])
            self.assertEqual(len(seen_headers), 2)
            self.assertEqual(seen_headers[0]["x-goog-user-project"], "adc-quota-proj")
            self.assertIn("ya29.secret_fresh_token_222", seen_headers[1]["authorization"])

            with self.assertRaises(ColabMcpError) as ctx:
                client.list_runtimes()
            self.assertIsNone(ctx.exception.__cause__)
            self.assertEqual(ctx.exception.status, "PERMISSION_DENIED")
            self.assertNotIn("ya29.", str(ctx.exception))
            self.assertNotIn("secret_fresh_token_222", str(ctx.exception))

    def test_create_runtime_reuse_deadline_idempotency_fallback_and_resource_exhausted(self) -> None:
        calls: list[tuple[str, dict[str, Any]]] = []

        class StubClient(ColabMcpClient):
            def __init__(self) -> None:
                super().__init__(quota_project_id="p", token_provider=lambda: "tok", sleep_fn=lambda _: None)
                self.existing: list[dict[str, Any]] = [{"name": "runtimes/already-up"}]
                self.fail_resource_exhausted = False
                self.g4_deadline_once = True

            def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
                args = json.loads(json.dumps(arguments or {}))
                calls.append((tool_name, args))
                if tool_name == "list_runtimes":
                    return {"runtimes": list(self.existing)}
                if tool_name == "list_runtime_specs":
                    return {
                        "runtimeSpecs": [
                            {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": acc, "shape": "SHAPE_STANDARD"}}
                            for acc in ("L4", "G4", "A100")
                        ]
                    }
                if tool_name == "create_runtime":
                    if self.fail_resource_exhausted:
                        raise ColabMcpError("rate limit", status="RESOURCE_EXHAUSTED")
                    acc = args["runtime"]["runtimeSpec"]["accelerator"]
                    if acc == "L4":
                        raise ColabMcpError("no L4 capacity", status="FAILED_PRECONDITION")
                    if acc == "G4" and self.g4_deadline_once:
                        self.g4_deadline_once = False
                        raise ColabMcpError("still provisioning", status="DEADLINE_EXCEEDED")
                    return {"name": f"runtimes/{args.get('runtimeId', 'gen')}", "runtimeSpec": args["runtime"]["runtimeSpec"]}
                raise AssertionError(tool_name)

        client = StubClient()
        # 1. Existing runtime reused without calling create_runtime.
        reused = client.create_runtime("already-up")
        self.assertEqual(reused["name"], "runtimes/already-up")
        self.assertEqual([c[0] for c in calls], ["list_runtimes"])

        # 2. L4 FAILED_PRECONDITION -> G4 DEADLINE_EXCEEDED retried with identical UUID4 -> G4 succeeds.
        calls.clear()
        client.existing = []
        created = client.create_runtime("wave3-gpu", accelerators=("L4", "G4", "A100"))
        self.assertEqual(created["runtimeSpec"]["accelerator"], "G4")
        create_calls = [args for name, args in calls if name == "create_runtime"]
        self.assertEqual(len(create_calls), 3)
        self.assertEqual(create_calls[0]["runtime"]["runtimeSpec"]["accelerator"], "L4")
        self.assertEqual(create_calls[1]["runtime"]["runtimeSpec"]["accelerator"], "G4")
        self.assertEqual(create_calls[2]["runtime"]["runtimeSpec"]["accelerator"], "G4")
        self.assertEqual(create_calls[1]["requestId"], create_calls[2]["requestId"])
        self.assertNotEqual(create_calls[0]["requestId"], create_calls[1]["requestId"])

        # 3. RESOURCE_EXHAUSTED fails fast on first accelerator without trying G4/A100.
        calls.clear()
        client.fail_resource_exhausted = True
        with self.assertRaises(ColabMcpError) as ctx:
            client.create_runtime("quota-hit", accelerators=("L4", "G4", "A100"))
        self.assertEqual(ctx.exception.status, "RESOURCE_EXHAUSTED")
        self.assertEqual(sum(1 for name, _ in calls if name == "create_runtime"), 1)

    def test_create_runtime_tries_alternate_shapes_on_preferred_accelerator_before_lower_tier(self) -> None:
        create_attempts: list[tuple[str, str]] = []

        class ShapeFallbackClient(ColabMcpClient):
            def __init__(self) -> None:
                super().__init__(quota_project_id="p", token_provider=lambda: "tok", sleep_fn=lambda _: None)

            def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
                args = json.loads(json.dumps(arguments or {}))
                if tool_name == "list_runtimes":
                    return {"runtimes": []}
                if tool_name == "list_runtime_specs":
                    return {
                        "runtimeSpecs": [
                            {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}},
                            {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}},
                            {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
                        ]
                    }
                if tool_name == "create_runtime":
                    spec = args["runtime"]["runtimeSpec"]
                    acc, shp = spec["accelerator"], spec["shape"]
                    create_attempts.append((acc, shp))
                    if (acc, shp) == ("A100", "SHAPE_HIGHMEM"):
                        raise ColabMcpError("A100 HIGHMEM out of capacity", status="FAILED_PRECONDITION")
                    return {"name": f"runtimes/{args.get('runtimeId', 'gen')}", "runtimeSpec": spec}
                raise AssertionError(tool_name)

        client = ShapeFallbackClient()
        created = client.create_runtime("a100-fallback", accelerators=("A100", "L4"), shape="SHAPE_HIGHMEM")
        self.assertEqual(created["runtimeSpec"]["accelerator"], "A100")
        self.assertEqual(created["runtimeSpec"]["shape"], "SHAPE_STANDARD")
        self.assertEqual(create_attempts, [("A100", "SHAPE_HIGHMEM"), ("A100", "SHAPE_STANDARD")])

    def test_execute_code_retries_resource_exhausted_with_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        attempts = 0

        class RateLimitedExecClient(ColabMcpClient):
            def __init__(self) -> None:
                super().__init__(quota_project_id="p", token_provider=lambda: "tok", sleep_fn=sleeps.append)

            def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
                nonlocal attempts
                if tool_name != "execute_code":
                    raise AssertionError(f"unexpected tool_name: {tool_name}")
                attempts += 1
                if attempts <= 2:
                    raise ColabMcpError("HTTP 429 Execute Code requests per minute", status="RESOURCE_EXHAUSTED", http_status=429)
                return {"stdout": "ok\n", "stderr": ""}

        client = RateLimitedExecClient()
        res = client.execute_code("print('ok')", session_name="runtimes/r1/sessions/rpc")
        self.assertEqual(res["stdout"], "ok\n")
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [2.0, 4.0])


class HttpBridgeAndCliUnitTests(unittest.TestCase):
    def test_route_lane_classification(self) -> None:
        for method, path in (
            ("GET", "/"),
            ("GET", "/health"),
            ("GET", "/v1/health"),
            ("POST", "/lease/heartbeat"),
            ("POST", "/v1/lease/heartbeat"),
            ("POST", "/cancel-slots"),
            ("POST", "/v1/cancel-slots"),
            ("POST", "/cancel/ep42/slot_0"),
        ):
            self.assertEqual(classify_bridge_lane(method, path), "ctrl", f"{method} {path}")
        for method, path in (
            ("GET", "/rpc"),
            ("POST", "/rpc"),
            ("POST", "/v1/rpc"),
            ("POST", "/lab/hippocratic"),
            ("POST", "/lab/capture"),
            ("HEAD", "/blobs/" + "a" * 64),
            ("GET", "/blobs/" + "a" * 64),
            ("PUT", "/blobs/" + "a" * 64),
            ("DELETE", "/blobs/" + "a" * 64),
        ):
            self.assertEqual(classify_bridge_lane(method, path), "rpc", f"{method} {path}")
        self.assertIsNone(classify_bridge_lane("GET", "/unknown"))

    def test_dual_session_concurrency_headers_and_chunked_blobs_roundtrip(self) -> None:
        blobs: dict[str, bytes] = {}
        blobs_lock = threading.Lock()

        class MockRemoteWorkerHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _read_body(self) -> bytes:
                cl = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(cl) if cl > 0 else b""

            def _send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict[str, str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path in ("/health", "/v1/health"):
                    self._send(200, json.dumps({"status": "ok", "pid": 4242}).encode())
                    return
                if self.path.startswith("/blobs/"):
                    sha = self.path.split("/blobs/", 1)[1]
                    with blobs_lock:
                        data = blobs.get(sha)
                    if data is None:
                        self._send(404, json.dumps({"status": "error"}).encode())
                    else:
                        self._send(200, data, "application/octet-stream", {"ETag": f'"{sha}"'})
                    return
                self._send(404, b"{}")

            def do_HEAD(self) -> None:
                sha = self.path.split("/blobs/", 1)[1]
                with blobs_lock:
                    data = blobs.get(sha)
                if data is None:
                    self._send(404, b"")
                else:
                    self._send(200, data, "application/octet-stream", {"ETag": f'"{sha}"'})

            def do_PUT(self) -> None:
                sha = self.path.split("/blobs/", 1)[1]
                body = self._read_body()
                if hashlib.sha256(body).hexdigest() != sha:
                    self._send(400, json.dumps({"status": "bad_sha"}).encode())
                    return
                with blobs_lock:
                    blobs[sha] = body
                self._send(200, json.dumps({"status": "ok", "size_bytes": len(body)}).encode())

            def do_POST(self) -> None:
                body = self._read_body()
                if self.path == "/cancel-slots":
                    req = json.loads(body.decode())
                    self._send(200, json.dumps({"status": "ok", "cancelled_slots": req["slot_ids"]}).encode())
                    return
                if self.path == "/rpc":
                    req = json.loads(body.decode())
                    if self.headers.get("X-Portia-Mount-Epoch") == "stale":
                        self._send(409, json.dumps({"status": "error", "message": "stale epoch"}).encode())
                        return
                    sleep_s = float(req.get("sleep", 0.0))
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    reply = {
                        "status": "ok",
                        "echo_op": req.get("op"),
                        "mount_epoch": self.headers.get("X-Portia-Mount-Epoch"),
                        "bank_release": self.headers.get("X-Portia-Bank-Release"),
                        "idempotency_key": self.headers.get("Idempotency-Key"),
                    }
                    self._send(
                        200,
                        json.dumps(reply).encode(),
                        extra={"X-Portia-Mount-Epoch": self.headers.get("X-Portia-Mount-Epoch", "1")},
                    )
                    return
                self._send(404, b"{}")

        remote_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockRemoteWorkerHandler)
        remote_port = remote_srv.server_address[1]
        remote_thread = threading.Thread(target=remote_srv.serve_forever, daemon=True)
        remote_thread.start()

        mcp = InProcessKernelMcpClient()
        ctrl_sess = mcp.create_session("runtimes/test-rt", "ctrl")["name"]
        rpc_sess = mcp.create_session("runtimes/test-rt", "rpc")["name"]
        # Use 64 KB threshold in unit test so a 260 KB blob exercises 5 multi-chunk PUT & GET slices fast.
        bridge = ColabHttpBridgeServer(
            ("127.0.0.1", 0),
            mcp_client=mcp,
            ctrl_session=ctrl_sess,
            rpc_session=rpc_sess,
            remote_port=remote_port,
            chunk_threshold_bytes=64 * 1024,
        )
        bridge_port = bridge.server_address[1]
        bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
        bridge_thread.start()
        base_url = f"http://127.0.0.1:{bridge_port}"

        try:
            # (a) Concurrent ctrl (/health + /cancel-slots) completes fast while /rpc sleeps 0.55s on rpc!
            rpc_result: dict[str, Any] = {}

            def slow_rpc() -> None:
                req = urllib.request.Request(
                    f"{base_url}/rpc",
                    data=json.dumps({"op": "generate_span", "sleep": 0.55}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Idempotency-Key": "idem-123",
                        "X-Portia-Mount-Epoch": "epoch-9",
                        "X-Portia-Bank-Release": "rel-4",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    rpc_result["status"] = resp.status
                    rpc_result["resp_epoch"] = resp.headers.get("X-Portia-Mount-Epoch")
                    rpc_result["body"] = json.loads(resp.read().decode())

            t_rpc = threading.Thread(target=slow_rpc)
            t_rpc.start()
            time.sleep(0.08)

            t0 = time.monotonic()
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as h_resp:
                self.assertEqual(h_resp.status, 200)
                self.assertEqual(json.loads(h_resp.read().decode())["pid"], 4242)
            cancel_req = urllib.request.Request(
                f"{base_url}/cancel-slots",
                data=json.dumps({"slot_ids": ["nursery.0.default"]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(cancel_req, timeout=2) as c_resp:
                self.assertEqual(json.loads(c_resp.read().decode())["cancelled_slots"], ["nursery.0.default"])
            ctrl_elapsed = time.monotonic() - t0
            self.assertLess(ctrl_elapsed, 0.35, "ctrl session must never block behind in-flight rpc")

            t_rpc.join(timeout=5)
            self.assertEqual(rpc_result["status"], 200)
            self.assertEqual(rpc_result["resp_epoch"], "epoch-9")
            self.assertEqual(rpc_result["body"]["idempotency_key"], "idem-123")
            self.assertEqual(rpc_result["body"]["bank_release"], "rel-4")

            # (b) Non-200 status codes (HTTP 409 stale mount epoch) preserved verbatim.
            stale_req = urllib.request.Request(
                f"{base_url}/rpc",
                data=json.dumps({"op": "sample_token"}).encode(),
                headers={"Content-Type": "application/json", "X-Portia-Mount-Epoch": "stale"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(stale_req, timeout=2)
            self.assertEqual(http_err.exception.code, 409)
            http_err.exception.close()

            # (c) Multi-chunk binary PUT + HEAD + GET /blobs/{sha256} bit-for-bit SHA-256 verification.
            blob_payload = (b"\x00\xffPortiaSafetensorsChunkTest\r\n" * 9300)[:260_000]
            blob_sha = hashlib.sha256(blob_payload).hexdigest()

            head_miss = urllib.request.Request(f"{base_url}/blobs/{blob_sha}", method="HEAD")
            with self.assertRaises(urllib.error.HTTPError) as miss_err:
                urllib.request.urlopen(head_miss, timeout=2)
            self.assertEqual(miss_err.exception.code, 404)
            miss_err.exception.close()

            put_req = urllib.request.Request(
                f"{base_url}/blobs/{blob_sha}",
                data=blob_payload,
                headers={"Content-Type": "application/octet-stream"},
                method="PUT",
            )
            with urllib.request.urlopen(put_req, timeout=5) as put_resp:
                self.assertEqual(put_resp.status, 200)
                self.assertEqual(json.loads(put_resp.read().decode())["size_bytes"], len(blob_payload))

            head_hit = urllib.request.Request(f"{base_url}/blobs/{blob_sha}", method="HEAD")
            with urllib.request.urlopen(head_hit, timeout=2) as head_resp:
                self.assertEqual(head_resp.status, 200)
                self.assertEqual(head_resp.headers.get("Content-Length"), str(len(blob_payload)))
                self.assertEqual(head_resp.read(), b"")

            with urllib.request.urlopen(f"{base_url}/blobs/{blob_sha}", timeout=5) as get_resp:
                downloaded = get_resp.read()
            self.assertEqual(hashlib.sha256(downloaded).hexdigest(), blob_sha)
            self.assertEqual(downloaded, blob_payload)
        finally:
            bridge.shutdown()
            bridge.server_close()
            remote_srv.shutdown()
            remote_srv.server_close()

    def test_pure_python_bundle_and_cli_helpers(self) -> None:
        bundle_bytes = build_pure_python_bundle_bytes(SCRIPTS)
        self.assertLess(len(bundle_bytes), 900 * 1024)
        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
            names = set(tf.getnames())
        self.assertIn("portia_qwen_http_worker.py", names)
        self.assertIn("portia_mech_interp_workbench.py", names)
        self.assertTrue(any(n.startswith("qwen_worker/") for n in names))
        self.assertTrue(any(n.startswith("mech_interp/") for n in names))
        self.assertFalse(any("__pycache__" in n or n.startswith("tests/") or "/test_" in n for n in names))

        mcp = InProcessKernelMcpClient()
        sess = mcp.create_session("runtimes/test-rt", "ctrl")["name"]
        with TemporaryDirectory() as tmp:
            remote_scripts = str(Path(tmp) / "remote_scripts")
            first_boot = bootstrap_remote_scripts(
                mcp,
                sess,
                scripts_dir=SCRIPTS,
                remote_scripts_dir=remote_scripts,
                install_wheels=False,
                chunk_bytes=128 * 1024,
            )
            self.assertTrue(first_boot["uploaded"])
            self.assertTrue((Path(remote_scripts) / "portia_qwen_http_worker.py").is_file())
            second_boot = bootstrap_remote_scripts(
                mcp,
                sess,
                scripts_dir=SCRIPTS,
                remote_scripts_dir=remote_scripts,
                install_wheels=False,
            )
            self.assertFalse(second_boot["uploaded"])

            # Fake workbench in remote_scripts to verify run_remote_branch_xray upload -> run -> download -> cleanup.
            fake_wb = Path(remote_scripts) / "portia_mech_interp_workbench.py"
            fake_wb.write_text(
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "(out / 'card1.png').write_bytes(b'PNGDATA' * 9000)\n"
                "(out / 'branch_xray_summary.json').write_text('{\"ok\": true}', encoding='utf-8')\n",
                encoding="utf-8",
            )
            local_eval = Path(tmp) / "eval.json"
            local_eval.write_text('{"episodes": []}', encoding="utf-8")
            local_out = Path(tmp) / "xray_out"
            remote_xray_in = Path(tmp) / "portia_xray_in"
            remote_xray_in.mkdir(parents=True, exist_ok=True)
            sibling_marker = remote_xray_in / "keep_sibling.txt"
            sibling_marker.write_text("do-not-delete", encoding="utf-8")
            with patch("shutil.which", return_value=None):
                xray_res = run_remote_branch_xray(
                    mcp,
                    sess,
                    eval_json_path=local_eval,
                    out_dir=local_out,
                    remote_scripts_dir=remote_scripts,
                    remote_in_root=str(remote_xray_in),
                    chunk_bytes=16 * 1024,
                )
                self.assertEqual(stop_remote_qwen_worker(mcp, sess, remote_port=19999)["killed_pids"], [])
            self.assertTrue(remote_xray_in.is_dir())
            self.assertEqual([p.name for p in remote_xray_in.iterdir()], ["keep_sibling.txt"])
            self.assertEqual(len(xray_res["downloaded_files"]), 2)
            self.assertEqual((local_out / "card1.png").read_bytes(), b"PNGDATA" * 9000)
            self.assertEqual(json.loads((local_out / "branch_xray_summary.json").read_text()), {"ok": True})

        down_res = down_runtimes(mcp)
        self.assertEqual(down_res["deleted"], ["runtimes/test-rt"])
        self.assertEqual(down_res["remaining_runtimes"], [])

    def test_persistent_repl_already_exists_idempotence_and_nodelay(self) -> None:
        import socket
        import subprocess

        repo_root = SCRIPTS.parent
        help_proc = subprocess.run(
            [sys.executable, "-m", "scripts.colab_appliance", "repl", "--help"],
            cwd=repo_root, capture_output=True, text=True, check=True,
        )
        self.assertIn("sessions/repl", help_proc.stdout)

        mcp = InProcessKernelMcpClient()
        self.assertEqual(resolve_target_runtime(mcp), "runtimes/test-rt")
        mcp.runtimes = [{"name": "runtimes/rt-a"}, {"name": "runtimes/rt-b"}]
        with self.assertRaisesRegex(ColabMcpError, "multiple active Colab runtimes"):
            resolve_target_runtime(mcp)
        mcp.runtimes = []
        with self.assertRaisesRegex(ColabMcpError, "no active Colab runtimes"):
            resolve_target_runtime(mcp)
        mcp.runtimes = [{"name": "runtimes/test-rt"}]

        # Simulate real Colab MCP returning ALREADY_EXISTS on second create_session("repl").
        orig_call_tool = mcp.call_tool
        seen_repl_creates = 0

        def already_exists_on_reattach(tool_name: str, arguments: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
            nonlocal seen_repl_creates
            if tool_name == "create_session" and (arguments or {}).get("sessionId") == "repl":
                seen_repl_creates += 1
                if seen_repl_creates > 1:
                    raise ColabMcpError("session already exists", status="ALREADY_EXISTS", http_status=409)
            return orig_call_tool(tool_name, arguments, **kw)

        with patch.object(mcp, "call_tool", side_effect=already_exists_on_reattach):
            out1, err1 = io.StringIO(), io.StringIO()
            rc1 = run_remote_repl(mcp, code="warm_state = 41\nprint('seeded', warm_state)", out_stream=out1, err_stream=err1)
            self.assertEqual(rc1, 0)
            self.assertEqual(out1.getvalue().strip(), "seeded 41")

            out2, err2 = io.StringIO(), io.StringIO()
            rc2 = run_remote_repl(mcp, code="print(warm_state + 1)", as_json=True, out_stream=out2, err_stream=err2)
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out2.getvalue())["stdout"].strip(), "42")

            class _FakeTty(io.StringIO):
                def isatty(self) -> bool:
                    return True

            tty_in = _FakeTty("def bump(x):\n    return x + warm_state\n\nprint(bump(8))\nexit()\n")
            tty_out, tty_err = io.StringIO(), io.StringIO()
            rc_tty = run_remote_repl(mcp, in_stream=tty_in, out_stream=tty_out, err_stream=tty_err)
            self.assertEqual(rc_tty, 0)
            self.assertIn("49", tty_out.getvalue())

            err_out, err_err = io.StringIO(), io.StringIO()
            rc_err = run_remote_repl(mcp, code="1 / 0", out_stream=err_out, err_stream=err_err)
            self.assertEqual(rc_err, 1)
            self.assertIn("ZeroDivisionError", err_err.getvalue())

        bridge = ColabHttpBridgeServer(
            ("127.0.0.1", 0), mcp_client=mcp,
            ctrl_session="runtimes/test-rt/sessions/ctrl", rpc_session="runtimes/test-rt/sessions/rpc",
        )
        try:
            self.assertNotEqual(bridge.socket.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 0)
        finally:
            bridge.server_close()


if __name__ == "__main__":
    unittest.main()
