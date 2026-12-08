"""Hardening and direct `:8080/_proxy/` fast-path unit tests for `scripts/colab_appliance`."""
from __future__ import annotations

import glob
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import ssl
import sys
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
    down_runtimes,
    run_remote_branch_xray,
    start_remote_qwen_worker,
    stop_remote_qwen_worker,
)
from colab_appliance.http_bridge import ColabHttpBridgeServer
from colab_appliance.mcp_client import ColabMcpClient, ColabMcpError, ExecutionFailureError
from colab_appliance.mcp_wire import KeepAliveHttpPool, build_ssl_context
from tests.colab_appliance.test_colab_appliance import InProcessKernelMcpClient


class _FakePoolResp:
    def __init__(self, status: int = 200, body: bytes = b"{}", will_close: bool = False) -> None:
        self.status = status
        self.reason = "OK"
        self._body = body
        self.will_close = will_close

    def getheaders(self) -> list[tuple[str, str]]:
        return [("Content-Type", "application/json")]

    def getheader(self, name: str, default: str = "") -> str:
        return "application/json" if name.lower() == "content-type" else default

    def read(self) -> bytes:
        return self._body


class _ScriptedConn:
    def __init__(self, action: Any) -> None:
        self._action = action
        self.timeout = 0.0
        self.closed = False
        self.requests: list[tuple[str, str]] = []

    def request(self, method: str, path: str, body: Any = None, headers: Any = None) -> None:
        self.requests.append((method, path))
        if isinstance(self._action, BaseException):
            raise self._action
        if callable(self._action):
            res = self._action()
            if isinstance(res, BaseException):
                raise res
            self._resp = res
        else:
            self._resp = self._action

    def getresponse(self) -> _FakePoolResp:
        return self._resp

    def close(self) -> None:
        self.closed = True


class ColabApplianceHardeningTests(unittest.TestCase):
    def test_ca_bundle_fallback_and_keepalive_pool_close_and_ssleof_retry(self) -> None:
        seen_cafiles: list[str | None] = []

        def fake_create_ctx(cafile: str | None = None) -> ssl.SSLContext:
            seen_cafiles.append(cafile)
            return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

        def only_ca_bundle(self_path: Path) -> bool:
            return str(self_path) == "/etc/ssl/certs/ca-bundle.crt"

        with patch.dict(os.environ, {"SSL_CERT_FILE": ""}, clear=False), \
                patch.object(Path, "is_file", only_ca_bundle), \
                patch("ssl.create_default_context", side_effect=fake_create_ctx):
            build_ssl_context()
        self.assertEqual(seen_cafiles, ["/etc/ssl/certs/ca-bundle.crt"])

        # KeepAliveHttpPool (`opener=None` path in ColabMcpClient):
        # 1) c1 succeeds & enters idle pool; 2) reused c1 raises SSLEOFError -> closed & retried once on c2;
        # 3) reused c2 raises SSLError -> closed & propagated; 4) c3 raises TimeoutError -> closed & propagated.
        rpc_ok = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"runtimes": []}}}).encode()
        rpc_ok2 = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"structuredContent": {"runtimes": [{"name": "runtimes/r"}]}}}).encode()
        call_count_c1 = 0

        def c1_behavior() -> Any:
            nonlocal call_count_c1
            call_count_c1 += 1
            if call_count_c1 == 1:
                return _FakePoolResp(200, rpc_ok, will_close=False)
            return ssl.SSLEOFError("EOF occurred in violation of protocol")

        c1 = _ScriptedConn(c1_behavior)
        c2_calls = 0

        def c2_behavior() -> Any:
            nonlocal c2_calls
            c2_calls += 1
            if c2_calls == 1:
                return _FakePoolResp(200, rpc_ok2, will_close=False)
            return ssl.SSLError("TLS alert bad record mac")

        c2 = _ScriptedConn(c2_behavior)
        c3 = _ScriptedConn(TimeoutError("socket read timed out"))
        conns = iter([c1, c2, c3])

        with patch("http.client.HTTPSConnection", side_effect=lambda *a, **kw: next(conns)):
            client = ColabMcpClient(quota_project_id="p", token_provider=lambda: "tok-pool", opener=None)
            try:
                self.assertEqual(client.list_runtimes(), [])
                self.assertFalse(c1.closed)
                # Second RPC pops idle c1, hits SSLEOFError, closes c1, retries once on c2, and succeeds!
                self.assertEqual(client.list_runtimes(), [{"name": "runtimes/r"}])
                self.assertTrue(c1.closed)
                self.assertFalse(c2.closed)
                # Non-EOF SSLError closes c2 and raises ColabMcpError without retry.
                with self.assertRaises(ColabMcpError):
                    client.call_tool("list_runtimes", {})
                self.assertTrue(c2.closed)
                # TimeoutError closes c3 and raises DEADLINE_EXCEEDED.
                with self.assertRaises(ColabMcpError) as t_ctx:
                    client.call_tool("list_runtimes", {})
                self.assertTrue(c3.closed)
                self.assertEqual(t_ctx.exception.status, "DEADLINE_EXCEEDED")
            finally:
                client.close()

    def test_spill_tempfile_cleanup_on_remote_midstream_abort_and_execute_code_error(self) -> None:
        tag = f"leaktest_{os.getpid()}_{int(time.time() * 1000)}"

        class TruncatingWorkerHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length") or 0)
                if cl > 0:
                    _ = self.rfile.read(cl)
                # Advertise 128 KB (> 8 KB threshold) so remote snippet spills to /tmp/portia_bridge_resp_*,
                # then sever the socket after 32 KB so _resp.read() / downstream verification fails mid-stream!
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(128 * 1024))
                self.end_headers()
                self.wfile.write(b"X" * (32 * 1024))
                self.wfile.flush()
                self.close_connection = True

        # Wait: Python's `HTTPResponse.read(amt)` returns b"" on clean EOF without raising IncompleteRead unless
        # chunked encoding is truncated! Use chunked Transfer-Encoding without terminating `0\r\n\r\n` so
        # `http.client.HTTPResponse.read(65536)` deterministically raises `IncompleteRead` AFTER spilling!
        class BrokenChunkedWorkerHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length") or 0)
                if cl > 0:
                    _ = self.rfile.read(cl)
                self.wfile.write(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/octet-stream\r\n\r\n"
                )
                chunk = b"Z" * (24 * 1024)
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                # Start a second chunk header claiming 32 KB, write 4 KB, and drop connection mid-chunk!
                self.wfile.write(f"{32768:x}\r\n".encode("ascii") + (b"Y" * 4096))
                self.wfile.flush()
                self.close_connection = True

        del TruncatingWorkerHandler
        before_files = set(glob.glob("/tmp/portia_bridge_*"))
        remote_srv = ThreadingHTTPServer(("127.0.0.1", 0), BrokenChunkedWorkerHandler)
        remote_thread = threading.Thread(target=remote_srv.serve_forever, daemon=True)
        remote_thread.start()

        class FailingDispatchMcpClient(InProcessKernelMcpClient):
            def __init__(self) -> None:
                super().__init__()
                self.fail_dispatch_mode: str | None = None

            def execute_code(self, code: str, *, session_name: str, **kw: Any) -> dict[str, Any]:
                if "_BRIDGE_MARKER" in code or "__PORTIA_BRIDGE_REPLY__:" in code:
                    if self.fail_dispatch_mode == "raise_before_exec":
                        raise ColabMcpError("MCP rate limit", status="RESOURCE_EXHAUSTED", http_status=429)
                    if self.fail_dispatch_mode == "truncate_after_spill":
                        # Write a dummy spilled response file then simulate Jupyter outputTruncated!
                        res = super().execute_code(
                            "import json, pathlib\n"
                            + code.splitlines()[1]
                            + "\npathlib.Path(_s['resp_path']).write_bytes(b'partial')\n",
                            session_name=session_name,
                            **kw,
                        )
                        res["outputTruncated"] = True
                        return res
                return super().execute_code(code, session_name=session_name, **kw)

        mcp = FailingDispatchMcpClient()
        ctrl_sess = mcp.create_session("runtimes/test-rt", "ctrl")["name"]
        rpc_sess = mcp.create_session("runtimes/test-rt", "rpc")["name"]
        bridge = ColabHttpBridgeServer(
            ("127.0.0.1", 0),
            mcp_client=mcp,
            ctrl_session=ctrl_sess,
            rpc_session=rpc_sess,
            remote_port=remote_srv.server_address[1],
            chunk_threshold_bytes=8 * 1024,
        )
        bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
        bridge_thread.start()
        base_url = f"http://127.0.0.1:{bridge.server_address[1]}"
        large_req_body = (tag.encode("utf-8") * 4000)[: 24 * 1024]

        try:
            # 1) Remote worker aborts mid-chunk AFTER spilling > 8 KB response + staging 24 KB request -> 502, 0 leaks!
            req1 = urllib.request.Request(f"{base_url}/rpc", data=large_req_body, method="POST")
            with self.assertRaises(urllib.error.HTTPError) as e1:
                urllib.request.urlopen(req1, timeout=4)
            self.assertEqual(e1.exception.code, 502)
            e1.exception.close()
            self.assertEqual(set(glob.glob("/tmp/portia_bridge_*")) - before_files, set())

            # 2) execute_code raises ColabMcpError AFTER host staged 24 KB request body -> 502, 0 leaks!
            mcp.fail_dispatch_mode = "raise_before_exec"
            req2 = urllib.request.Request(f"{base_url}/rpc", data=large_req_body, method="POST")
            with self.assertRaises(urllib.error.HTTPError) as e2:
                urllib.request.urlopen(req2, timeout=4)
            self.assertEqual(e2.exception.code, 502)
            e2.exception.close()
            self.assertEqual(set(glob.glob("/tmp/portia_bridge_*")) - before_files, set())

            # 3) _extract_marked_line raises on outputTruncated AFTER remote created staged_resp_candidate -> 0 leaks!
            mcp.fail_dispatch_mode = "truncate_after_spill"
            req3 = urllib.request.Request(f"{base_url}/rpc", data=large_req_body, method="POST")
            with self.assertRaises(urllib.error.HTTPError) as e3:
                urllib.request.urlopen(req3, timeout=4)
            self.assertEqual(e3.exception.code, 502)
            e3.exception.close()
            self.assertEqual(set(glob.glob("/tmp/portia_bridge_*")) - before_files, set())
        finally:
            bridge.shutdown()
            bridge.server_close()
            remote_srv.shutdown()
            remote_srv.server_close()
            mcp.close()

    def test_direct_port8080_proxy_fastpath_blobs_refresh_and_404_latch_fallback(self) -> None:
        blobs: dict[str, bytes] = {}
        proxy_State: dict[str, Any] = {
            "expected_token": "colab_proxy_tok_initial_111",
            "mode": "ok",
            "seen_auth_headers": [],
            "seen_tunnel_headers": [],
            "proxy_hits": 0,
        }

        class MockColab8080EdgeHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _dispatch(self) -> None:
                proxy_State["proxy_hits"] += 1
                if self.headers.get("Authorization"):
                    proxy_State["seen_auth_headers"].append(self.headers.get("Authorization"))
                proxy_State["seen_tunnel_headers"].append(self.headers.get("X-Colab-Tunnel"))
                cl = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(cl) if cl > 0 else b""

                if proxy_State["mode"] == "edge_404":
                    msg = b"<html>404 Not Found on Colab Edge</html>"
                    self.send_response(404)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(msg)
                    return

                tok = self.headers.get("X-Colab-Runtime-Proxy-Token")
                if tok != proxy_State["expected_token"]:
                    msg = b"Unauthorized proxy token"
                    self.send_response(401)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(msg)
                    return

                prefix = f"/_proxy/{remote_worker_port}"
                if not self.path.startswith(prefix):
                    self.send_response(404)
                    self.end_headers()
                    return
                subpath = self.path[len(prefix) :] or "/"

                if subpath == "/health":
                    out = json.dumps({"status": "ok", "via": "direct_8080"}).encode()
                    self._reply(200, out, "application/json")
                elif subpath == "/rpc":
                    if self.headers.get("X-Portia-Mount-Epoch") == "stale":
                        self._reply(409, json.dumps({"status": "error", "code": "stale"}).encode(), "application/json")
                    else:
                        req_j = json.loads(body.decode())
                        out = json.dumps({
                            "status": "ok",
                            "op": req_j.get("op"),
                            "idem": self.headers.get("Idempotency-Key"),
                            "epoch": self.headers.get("X-Portia-Mount-Epoch"),
                        }).encode()
                        self._reply(200, out, "application/json", {"X-Portia-Mount-Epoch": "epoch-77"})
                elif subpath.startswith("/blobs/"):
                    sha = subpath.split("/blobs/", 1)[1]
                    if self.command == "PUT":
                        blobs[sha] = body
                        self._reply(200, json.dumps({"status": "ok", "size_bytes": len(body)}).encode(), "application/json")
                    elif sha not in blobs:
                        self._reply(404, json.dumps({"status": "error", "message": "not found"}).encode(), "application/json")
                    else:
                        self._reply(200, blobs[sha], "application/octet-stream", {"ETag": f'"{sha}"'})
                else:
                    self._reply(404, b"not found", "text/plain")

            def _reply(self, code: int, data: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = _dispatch

        class FallbackWorkerHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                cl = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(cl) if cl > 0 else b""
                out = json.dumps({"status": "ok", "via": "execute_code_fallback", "echo_len": len(raw)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        edge_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockColab8080EdgeHandler)
        fallback_srv = ThreadingHTTPServer(("127.0.0.1", 0), FallbackWorkerHandler)
        remote_worker_port = fallback_srv.server_address[1]
        threading.Thread(target=edge_srv.serve_forever, daemon=True).start()
        threading.Thread(target=fallback_srv.serve_forever, daemon=True).start()

        now_clock = [1_700_000_000.0]
        tokens = iter([
            ("colab_proxy_tok_initial_111", "2023-11-14T23:13:20.123456789Z"),  # 1_700_003_600 (+3600s)
            ("colab_proxy_tok_refreshed_222", "2023-11-15T00:13:20Z"),          # +7200s (after 401)
            ("colab_proxy_tok_preexp_333", "2023-11-15T01:13:20Z"),             # +10800s (after ~120s margin)
            ("colab_proxy_tok_after404_444", "2023-11-15T02:13:20Z"),
        ])

        class ProxyMcpClient(InProcessKernelMcpClient):
            def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
                if tool_name == "get_runtime":
                    self.get_runtime_calls += 1
                    tok, exp = next(tokens)
                    return {
                        "name": "runtimes/test-rt",
                        "connectionInfo": {
                            "url": f"http://127.0.0.1:{edge_srv.server_address[1]}",
                            "token": tok,
                            "expireTime": exp,
                        },
                    }
                return super().call_tool(tool_name, arguments, **kw)

        mcp = ProxyMcpClient()
        ctrl_sess = mcp.create_session("runtimes/test-rt", "ctrl")["name"]
        rpc_sess = mcp.create_session("runtimes/test-rt", "rpc")["name"]
        bridge = ColabHttpBridgeServer(
            ("127.0.0.1", 0),
            mcp_client=mcp,
            ctrl_session=ctrl_sess,
            rpc_session=rpc_sess,
            remote_port=remote_worker_port,
            chunk_threshold_bytes=32 * 1024,
            clock_fn=lambda: now_clock[0],
        )
        threading.Thread(target=bridge.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{bridge.server_address[1]}"

        try:
            # 1) Direct /health + /rpc (200 + 409) + raw binary /blobs (HEAD 404 -> PUT 200 -> GET 200) with 0 execute_code!
            req_h = urllib.request.Request(f"{base_url}/health", headers={"Authorization": "Bearer ya29.should_be_stripped"})
            with urllib.request.urlopen(req_h, timeout=3) as r_h:
                self.assertEqual(json.loads(r_h.read().decode())["via"], "direct_8080")
            self.assertEqual(proxy_State["seen_auth_headers"], [])
            self.assertEqual(proxy_State["seen_tunnel_headers"], ["Google"])

            stale_rpc = urllib.request.Request(
                f"{base_url}/rpc",
                data=b'{"op":"step"}',
                headers={"Content-Type": "application/json", "X-Portia-Mount-Epoch": "stale"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as e409:
                urllib.request.urlopen(stale_rpc, timeout=3)
            self.assertEqual(e409.exception.code, 409)
            e409.exception.close()

            raw_blob = (b"\x89PNG\r\n\x1a\n\x00\xffSafetensorsRaw" * 3000)[:70_000]
            sha = hashlib.sha256(raw_blob).hexdigest()
            with self.assertRaises(urllib.error.HTTPError) as miss:
                urllib.request.urlopen(urllib.request.Request(f"{base_url}/blobs/{sha}", method="HEAD"), timeout=3)
            self.assertEqual(miss.exception.code, 404)
            miss.exception.close()
            self.assertTrue(bridge.direct_proxy_supported, "worker /blobs 404 must not disable direct proxy")

            put_r = urllib.request.Request(f"{base_url}/blobs/{sha}", data=raw_blob, method="PUT")
            with urllib.request.urlopen(put_r, timeout=3) as pr:
                self.assertEqual(json.loads(pr.read().decode())["size_bytes"], len(raw_blob))
            with urllib.request.urlopen(f"{base_url}/blobs/{sha}", timeout=3) as gr:
                self.assertEqual(gr.read(), raw_blob)
            self.assertEqual(mcp.exec_calls, [], "direct proxy fast-path must use 0 execute_code calls")
            self.assertEqual(mcp.get_runtime_calls, 1)

            # 2) Server rotates token -> HTTP 401 triggers 1-shot get_runtime refresh & succeeds!
            proxy_State["expected_token"] = "colab_proxy_tok_refreshed_222"
            rpc_ok = urllib.request.Request(
                f"{base_url}/rpc",
                data=b'{"op":"sample"}',
                headers={"Content-Type": "application/json", "Idempotency-Key": "k-1", "X-Portia-Mount-Epoch": "e-1"},
                method="POST",
            )
            with urllib.request.urlopen(rpc_ok, timeout=3) as rr:
                self.assertEqual(rr.headers.get("X-Portia-Mount-Epoch"), "epoch-77")
                self.assertEqual(json.loads(rr.read().decode())["idem"], "k-1")
            self.assertEqual(mcp.get_runtime_calls, 2)

            # 3) Advance clock within 120s of expireTime (1_700_007_200 - 90s) -> proactive refresh before HTTP call!
            now_clock[0] = 1_700_007_200.0 - 90.0
            proxy_State["expected_token"] = "colab_proxy_tok_preexp_333"
            hits_before = proxy_State["proxy_hits"]
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r_pre:
                self.assertEqual(r_pre.status, 200)
            self.assertEqual(mcp.get_runtime_calls, 3)
            self.assertEqual(proxy_State["proxy_hits"], hits_before + 1)

            # 4) Colab edge returns 404 on /_proxy/ even after 1 refresh -> latches direct_proxy_supported=False
            # and seamlessly completes the in-flight 40 KB POST via execute_code!
            proxy_State["mode"] = "edge_404"
            fallback_payload = b'{"data":"' + (b"A" * 40_000) + b'"}'
            fb_req = urllib.request.Request(
                f"{base_url}/rpc", data=fallback_payload, headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(fb_req, timeout=5) as fb_resp:
                fb_json = json.loads(fb_resp.read().decode())
            self.assertFalse(bridge.direct_proxy_supported)
            self.assertEqual(fb_json["via"], "execute_code_fallback")
            self.assertEqual(fb_json["echo_len"], len(fallback_payload))
            self.assertGreater(len(mcp.exec_calls), 0)
        finally:
            bridge.shutdown()
            bridge.server_close()
            edge_srv.shutdown()
            edge_srv.server_close()
            fallback_srv.shutdown()
            fallback_srv.server_close()
            mcp.close()

    def test_cli_pid_cmdline_guard_health_timeout_kill_xray_slots_and_down_normalize(self) -> None:
        mcp = InProcessKernelMcpClient()
        mcp.runtimes = [{"name": "runtimes/my-gpu-1"}, {"name": "runtimes/keep-2"}]
        sess = mcp.create_session("runtimes/my-gpu-1", "ctrl")["name"]

        try:
            with TemporaryDirectory() as tmp:
                proc_root = Path(tmp) / "fake_proc"
                proc_root.mkdir()
                # PID 101: recycled PID in pidfile running jupyter (must NOT be signalled!)
                (proc_root / "101").mkdir()
                (proc_root / "101" / "cmdline").write_bytes(b"python3\x00-m\x00ipykernel_launcher\x00--port\x0018882\x00")
                # PID 102: qwen_worker on port 188820 (substring decoy — must NOT be signalled!)
                (proc_root / "102").mkdir()
                (proc_root / "102" / "cmdline").write_bytes(
                    b"python3\x00/content/portia_qwen_http_worker.py\x00--http-port\x00188820\x00--blob-dir\x00/tmp/18882\x00"
                )
                # PID 103: genuine worker with `--http-port 18882`
                (proc_root / "103").mkdir()
                (proc_root / "103" / "cmdline").write_bytes(
                    b"python3\x00/content/portia_qwen_http_worker.py\x00--http-port\x0018882\x00"
                )
                # PID 104: genuine worker with `--port=18882`
                (proc_root / "104").mkdir()
                (proc_root / "104" / "cmdline").write_bytes(b"python3\x00-m\x00qwen_worker\x00--port=18882\x00")

                pid_file = Path(tmp) / "worker_18882.pid"
                pid_file.write_text("101\n", encoding="utf-8")
                signalled: list[tuple[int, int]] = []

                def fake_kill(pid: int, sig: int) -> None:
                    signalled.append((pid, int(sig)))
                    shutil.rmtree(proc_root / str(pid), ignore_errors=True)

                import shutil
                with patch("os.kill", side_effect=fake_kill), patch("shutil.which", return_value=None):
                    res = stop_remote_qwen_worker(
                        mcp, sess, remote_port=18882, proc_root=str(proc_root), pid_file_override=str(pid_file),
                    )
                self.assertEqual(res["killed_pids"], [103, 104])
                self.assertEqual([p for p, _ in signalled], [103, 104])
                self.assertFalse(pid_file.exists())

                # start_remote_qwen_worker: /health timeout terminates spawned worker so 0 orphaned PID remains!
                scripts_dir = Path(tmp) / "hang_scripts"
                scripts_dir.mkdir()
                marker_pid_file = Path(tmp) / "spawned_hang.pid"
                (scripts_dir / "portia_qwen_http_worker.py").write_text(
                    "import os, pathlib, time\n"
                    f"pathlib.Path({str(marker_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
                    "time.sleep(60)\n",
                    encoding="utf-8",
                )
                with patch("shutil.which", return_value=None):
                    with self.assertRaises(ExecutionFailureError) as start_err:
                        start_remote_qwen_worker(
                            mcp,
                            sess,
                            remote_port=19876,
                            remote_scripts_dir=str(scripts_dir),
                            startup_timeout_secs=0.7,
                        )
                self.assertEqual(start_err.exception.error_payload.get("name"), "TimeoutError")
                spawned_pid = int(marker_pid_file.read_text(encoding="utf-8").strip())
                with self.assertRaises(ProcessLookupError):
                    os.kill(spawned_pid, 0)
                self.assertFalse(Path("/tmp/portia_qwen_worker_19876.pid").exists())

                # run_remote_branch_xray: two identically named `cartridge.json` files do NOT clobber each other!
                dir_a, dir_b = Path(tmp) / "arm_a", Path(tmp) / "arm_b"
                dir_a.mkdir()
                dir_b.mkdir()
                (dir_a / "cartridge.json").write_text('{"arm": "primary"}', encoding="utf-8")
                (dir_b / "cartridge.json").write_text('{"arm": "counterfactual"}', encoding="utf-8")
                eval_f = Path(tmp) / "eval.json"
                eval_f.write_text('{"episodes": []}', encoding="utf-8")
                wb_scripts = Path(tmp) / "wb_scripts"
                wb_scripts.mkdir()
                (wb_scripts / "portia_mech_interp_workbench.py").write_text(
                    "import json, pathlib, sys\n"
                    "argv = sys.argv\n"
                    "c1 = json.loads(pathlib.Path(argv[argv.index('--cartridge') + 1]).read_text())\n"
                    "c2 = json.loads(pathlib.Path(argv[argv.index('--counterfactual-cartridge') + 1]).read_text())\n"
                    "out = pathlib.Path(argv[argv.index('--out-dir') + 1])\n"
                    "out.mkdir(parents=True, exist_ok=True)\n"
                    "(out / 'summary.json').write_text(json.dumps({'c1': c1['arm'], 'c2': c2['arm']}), encoding='utf-8')\n",
                    encoding="utf-8",
                )
                xray_root = Path(tmp) / "shared_xray_root"
                xray_root.mkdir()
                (xray_root / "other_active_run").mkdir()
                out_local = Path(tmp) / "xray_local_out"
                with patch("shutil.which", return_value=None):
                    run_remote_branch_xray(
                        mcp,
                        sess,
                        eval_json_path=eval_f,
                        out_dir=out_local,
                        cartridge_path=dir_a / "cartridge.json",
                        counterfactual_cartridge_path=dir_b / "cartridge.json",
                        remote_scripts_dir=str(wb_scripts),
                        remote_in_root=str(xray_root),
                    )
                self.assertEqual(
                    json.loads((out_local / "summary.json").read_text(encoding="utf-8")),
                    {"c1": "primary", "c2": "counterfactual"},
                )
                self.assertEqual([p.name for p in xray_root.iterdir()], ["other_active_run"])

            # down_runtimes: normalizes whitespace / slashes / missing `runtimes/` prefix!
            dn = down_runtimes(mcp, runtime_name="  /my-gpu-1/  ")
            self.assertEqual(dn["deleted"], ["runtimes/my-gpu-1"])
            self.assertEqual(dn["remaining_runtimes"], ["runtimes/keep-2"])
        finally:
            mcp.close()


if __name__ == "__main__":
    unittest.main()
