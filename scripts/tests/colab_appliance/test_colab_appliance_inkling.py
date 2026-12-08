"""Blinded offline unit tests for Inkling worker support in `scripts/colab_appliance`."""
from __future__ import annotations

import contextlib, hashlib, io, json, os, shutil, socket, subprocess, sys, tarfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch
import urllib.error, urllib.request

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS)) if str(SCRIPTS) not in sys.path else None

import colab_appliance
from colab_appliance.bundle import INKLING_PYTHON_BUNDLE_ITEMS, _OPTIONAL_WHEELS, bootstrap_remote_scripts, build_pure_python_bundle_bytes, normalize_worker_kind
from colab_appliance.cli import build_arg_parser, main as cli_main, resolve_worker_kind, start_remote_inkling_worker, start_remote_worker, stop_remote_qwen_worker, stop_remote_worker
from colab_appliance.direct_proxy import DirectRuntimeProxyClient, is_worker_blob_404
from colab_appliance.http_bridge import ColabHttpBridgeServer
from colab_appliance.mcp_client import ColabMcpClient, ColabMcpError, ExecutionFailureError
from colab_appliance.mcp_wire import KeepAliveHttpPool, build_ssl_context

_EXPECTED_INKLING_ENV: dict[str, str] = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PORTIA_LAZY_EXPERTS": "auto", "PORTIA_PIN_COMPRESSED_GPU": "1", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}


class _HeaderPairs(list):  # type: ignore[type-arg]
    def items(self) -> list[tuple[str, str]]: return list(self)
    def get(self, key: str, default: Any = None) -> Any: return next((v for k, v in self if k.lower() == key.lower()), default)


def _alloc_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0)); return int(sock.getsockname()[1])


class _InProcessKernelMcpClient(ColabMcpClient):
    def __init__(self) -> None:
        super().__init__(quota_project_id="test-proj", token_provider=lambda: "tok-offline")
        self._exec_guard, self.sessions, self.connection_info, self.exec_calls = threading.Lock(), {}, None, []

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
        args = arguments or {}
        if tool_name == "get_runtime":
            return {"name": str(args.get("name") or ""), **({"connectionInfo": dict(self.connection_info)} if self.connection_info else {})}
        if tool_name == "create_session":
            name = f"{args['parent']}/sessions/{args['sessionId']}"
            self.sessions.setdefault(name, {"__builtins__": __builtins__}); return {"name": name}
        assert tool_name == "execute_code", f"unexpected tool {tool_name}"
        sess, code = str(args["session"]), str(args["code"])
        with self._exec_guard:
            self.exec_calls.append((sess, len(code))); ns = self.sessions.setdefault(sess, {"__builtins__": __builtins__})
        out_buf, err_buf = io.StringIO(), io.StringIO()
        local_ns = dict(ns, print=lambda *v, sep=" ", end="\n", file=None, flush=False: (out_buf if file is None else file).write(sep.join(map(str, v)) + end))
        try:
            exec(compile(code, "<mcp_exec>", "exec"), local_ns)
        except Exception as exc:
            return {"session": sess, "stdout": out_buf.getvalue(), "stderr": err_buf.getvalue(), "executionError": {"name": type(exc).__name__, "value": str(exc), "traceback": []}}
        with self._exec_guard:
            ns.update({k: v for k, v in local_ns.items() if k != "print"})
        return {"session": sess, "stdout": out_buf.getvalue(), "stderr": err_buf.getvalue()}


class ColabApplianceInklingTests(unittest.TestCase):
    def test_bundle_items_normalize_and_bootstrap_wheels(self) -> None:
        self.assertIsInstance(INKLING_PYTHON_BUNDLE_ITEMS, tuple)
        self.assertIn(("fla", "fla-core"), _OPTIONAL_WHEELS)
        self.assertIn(("kernels", "kernels"), _OPTIONAL_WHEELS)
        for req_item in ("portia_inkling_stdio_worker.py", "inkling_worker", "worker_common"):
            self.assertIn(req_item, INKLING_PYTHON_BUNDLE_ITEMS)
        for raw, expected in (("qwen", "qwen"), ("qwen_http", "qwen"), (" QWEN_HTTP\n", "qwen"), ("inkling", "inkling"), ("inkling_http", "inkling"), (" Inkling_Http\t", "inkling")):
            self.assertEqual(normalize_worker_kind(raw), expected)
        for bad in ("", "   ", "auto", "AUTO", "llama"):
            with self.assertRaises(ValueError): normalize_worker_kind(bad)
            with self.assertRaises(ValueError): build_pure_python_bundle_bytes(SCRIPTS, worker_kind=bad)

        bundle_bytes = build_pure_python_bundle_bytes(SCRIPTS, worker_kind="inkling")
        self.assertLess(len(bundle_bytes), 900 * 1024)
        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf: names = set(tf.getnames())
        for item in INKLING_PYTHON_BUNDLE_ITEMS:
            self.assertTrue(item in names or any(n.startswith(f"{item.rstrip('/')}/") for n in names), item)
        self.assertFalse(any("__pycache__" in n or n.startswith("tests/") or "/test_" in n for n in names))

        mcp = _InProcessKernelMcpClient()
        sess = mcp.create_session("runtimes/test-rt", "ctrl")["name"]
        try:
            with TemporaryDirectory() as tmp:
                remote_dir = str(Path(tmp) / "remote_inkling")
                b1 = bootstrap_remote_scripts(mcp, sess, scripts_dir=SCRIPTS, remote_scripts_dir=remote_dir, install_wheels=False, chunk_bytes=128 * 1024, worker_kind="INKLING_HTTP")
                self.assertEqual((b1["worker_kind"], b1["uploaded"], (Path(remote_dir) / "portia_inkling_stdio_worker.py").is_file()), ("inkling", True, True))
                b2 = bootstrap_remote_scripts(mcp, sess, scripts_dir=SCRIPTS, remote_scripts_dir=remote_dir, install_wheels=False, worker_kind="inkling")
                self.assertEqual((b2["worker_kind"], b2["uploaded"]), ("inkling", False))

                mini = Path(tmp) / "mini"
                for item in INKLING_PYTHON_BUNDLE_ITEMS:
                    tgt = (mini / item / "__init__.py") if (SCRIPTS / item).is_dir() else (mini / item)
                    tgt.parent.mkdir(parents=True, exist_ok=True); tgt.write_text("# stub\n", encoding="utf-8")

                for idx, mode in enumerate(("raise_mnf", "return_none", "all_present")):
                    pip_cmds: list[list[str]] = []
                    def fake_spec(mod_name: str, _m: str = mode) -> Any:
                        if mod_name == "transformers.models.inkling2_loop" and _m == "raise_mnf": raise ModuleNotFoundError("No module named 'transformers'")
                        return None if (mod_name == "transformers.models.inkling2_loop" and _m == "return_none") else object()
                    def fake_run(cmd: Any, *a: Any, **kw: Any) -> subprocess.CompletedProcess[Any]:
                        pip_cmds.append([str(x) for x in cmd])
                        return subprocess.CompletedProcess(cmd, 0, stdout="" if (kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")) else b"", stderr="" if (kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")) else b"")
                    with patch("importlib.util.find_spec", side_effect=fake_spec), patch("subprocess.check_call", side_effect=lambda c, *a, **kw: (pip_cmds.append([str(x) for x in c]), 0)[1]), patch("subprocess.run", side_effect=fake_run):
                        res = bootstrap_remote_scripts(mcp, sess, scripts_dir=mini, remote_scripts_dir=str(Path(tmp) / f"w_{idx}"), install_wheels=True, worker_kind="inkling")
                    self.assertEqual(res["worker_kind"], "inkling")
                    flat_pip = [arg for cmd in pip_cmds for arg in cmd]
                    self.assertEqual(pip_cmds, []) if mode == "all_present" else self.assertIn("transformers>=5.24.0", flat_pip)
        finally:
            mcp.close()

    def test_resolve_kind_arg_parser_and_package_exports(self) -> None:
        for sym in ("resolve_worker_kind", "stop_remote_worker", "stop_remote_qwen_worker", "start_remote_worker", "start_remote_inkling_worker"):
            self.assertTrue(hasattr(colab_appliance, sym), sym)
        for wk_in, mp, exp in (
            (None, None, "qwen"), ("", "Qwen/Qwen3.5-4B", "qwen"), ("auto", "/models/qwen", "qwen"),
            (None, "thinkingmachines/Inkling-2-Mini", "inkling"), ("", "/content/INKLING_2_SMALL", "inkling"),
            (" AUTO ", "portia-inkling-guided", "inkling"), ("qwen", "thinkingmachines/Inkling-2-Mini", "qwen"),
            ("inkling_http", "Qwen/Qwen3.5-4B", "inkling"),
        ):
            self.assertEqual(resolve_worker_kind(wk_in, mp), exp)
        from colab_appliance.mcp_wire import detect_status
        self.assertEqual(detect_status("Precondition check failed."), "FAILED_PRECONDITION")
        self.assertEqual(detect_status("Deadline expired before operation could complete."), "DEADLINE_EXCEEDED")
        self.assertEqual(detect_status("Resource has been exhausted (e.g. check quota)."), "RESOURCE_EXHAUSTED")
        with self.assertRaises(ValueError):
            resolve_worker_kind("bogus", "inkling")

        parser = build_arg_parser()
        for subcmd, extra in (("up", ()), ("swap-model", ("--runtime-name", "rt-1"))):
            dflt = parser.parse_args([subcmd, *extra, "--model-path", "thinkingmachines/Inkling-2-Mini"])
            self.assertEqual((dflt.worker_kind, dflt.warmup_batches), ("auto", None))
            for wk in ("auto", "qwen", "inkling"):
                parsed = parser.parse_args([subcmd, *extra, "--model-path", "/m/ckpt", "--worker-kind", wk, "--warmup-batches", "1,2,4"])
                self.assertEqual((parsed.worker_kind, parsed.warmup_batches), (wk, "1,2,4"))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([subcmd, *extra, "--model-path", "/m/ckpt", "--worker-kind", "invalid_kind"])

    def test_stop_and_start_remote_inkling_worker_lifecycle(self) -> None:
        mcp = _InProcessKernelMcpClient()
        sess = mcp.create_session("runtimes/test-rt", "ctrl")["name"]
        guard_port, port_a, port_b, port_c = 19883, _alloc_free_port(), _alloc_free_port(), _alloc_free_port()
        inkling_pid_file = Path(f"/tmp/portia_inkling_worker_{guard_port}.pid")
        try:
            with TemporaryDirectory() as tmp:
                proc_root = Path(tmp) / "proc"
                for pid, cmdline in (
                    (201, b"python3\x00-m\x00ipykernel_launcher\x00--port\x0019883\x00"),
                    (202, b"python3\x00/c/portia_inkling_stdio_worker.py\x00--http-port\x00198830\x00--blob-dir\x00/tmp/19883\x00"),
                    (203, b"python3\x00/c/portia_qwen_http_worker.py\x00--http-port\x0019883\x00"),
                    (204, b"python3\x00/c/portia_inkling_stdio_worker.py\x00--http-port\x0019883\x00"),
                    (205, b"python3\x00-m\x00inkling_worker\x00--port=19883\x00"),
                ):
                    (proc_root / str(pid)).mkdir(parents=True)
                    (proc_root / str(pid) / "cmdline").write_bytes(cmdline)
                inkling_pid_file.write_text("201\n", encoding="utf-8")
                signalled: list[int] = []
                with patch("os.kill", side_effect=lambda p, s: (signalled.append(p), shutil.rmtree(proc_root / str(p), ignore_errors=True))), patch("shutil.which", return_value=None):
                    stopped = stop_remote_worker(mcp, sess, remote_port=guard_port, proc_root=str(proc_root))
                self.assertEqual((sorted(stopped["killed_pids"]), sorted(signalled), inkling_pid_file.exists()), ([203, 204, 205], [203, 204, 205], False))

                scripts_dir, model_dir, rec_dir = Path(tmp) / "scripts", Path(tmp) / "Inkling-2-Mini", Path(tmp) / "rec"
                for d in (scripts_dir, model_dir, rec_dir):
                    d.mkdir()
                (scripts_dir / "portia_inkling_stdio_worker.py").write_text(
                    "import argparse, http.server, json, os, pathlib, sys, time\n"
                    "p = argparse.ArgumentParser()\n"
                    "for f, t in (('--model-path', str), ('--http-host', str), ('--http-port', int), ('--blob-dir', str), ('--warmup-batches', int)): p.add_argument(f, type=t)\n"
                    "ns, _ = p.parse_known_args()\n"
                    f"keys = {tuple(_EXPECTED_INKLING_ENV)!r}\n"
                    f"(pathlib.Path({str(rec_dir)!r}) / f'rec_{{ns.http_port}}.json').write_text(json.dumps({{'pid': os.getpid(), 'argv': sys.argv[1:], 'parsed': vars(ns), 'env': {{k: os.environ.get(k) for k in keys}}, 'cache_mb': os.environ.get('PORTIA_EXPERT_GPU_CACHE_MB')}}), encoding='utf-8')\n"
                    "if 'hang_model' in str(ns.model_path): time.sleep(60)\n"
                    "class H(http.server.BaseHTTPRequestHandler):\n"
                    "    def log_message(self, *a): pass\n"
                    "    def do_GET(self):\n"
                    "        b = json.dumps({'status': 'ok', 'pid': os.getpid()}).encode()\n"
                    "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                    "http.server.ThreadingHTTPServer((ns.http_host, ns.http_port), H).serve_forever()\n",
                    encoding="utf-8",
                )
                clean_env = {k: v for k, v in os.environ.items() if k not in _EXPECTED_INKLING_ENV and k != "PORTIA_EXPERT_GPU_CACHE_MB"}
                with patch.dict(os.environ, clean_env, clear=True), patch("shutil.which", return_value=None):
                    res_a = start_remote_worker(mcp, sess, worker_kind="auto", model_path=str(model_dir), remote_port=port_a, remote_scripts_dir=str(scripts_dir), cartridge_json=None, model_family=None, attn_implementation=None, warmup_batches=3, startup_timeout_secs=5.0)
                    rec_a = json.loads((rec_dir / f"rec_{port_a}.json").read_text(encoding="utf-8"))
                    self.assertEqual((res_a["worker_kind"], res_a["port"], res_a["pid"], res_a["health"]["status"]), ("inkling", port_a, rec_a["pid"], "ok"))
                    self.assertEqual(rec_a["env"], _EXPECTED_INKLING_ENV)
                    self.assertIsNone(rec_a["cache_mb"])
                    self.assertEqual(rec_a["parsed"], {"model_path": str(model_dir), "http_host": "127.0.0.1", "http_port": port_a, "blob_dir": f"/tmp/portia_inkling_blobs_{port_a}", "warmup_batches": 3})
                    stop_remote_qwen_worker(mcp, sess, remote_port=port_a)
                    self.assertFalse(Path(f"/tmp/portia_inkling_worker_{port_a}.pid").exists())

                    res_b = start_remote_inkling_worker(mcp, sess, model_path=str(model_dir), remote_port=port_b, remote_scripts_dir=str(scripts_dir), startup_timeout_secs=5.0)
                    rec_b = json.loads((rec_dir / f"rec_{port_b}.json").read_text(encoding="utf-8"))
                    self.assertEqual((res_b["worker_kind"], rec_b["parsed"]["warmup_batches"]), ("inkling", None))
                    self.assertFalse(any(a.startswith("--warmup-batches") for a in rec_b["argv"]))
                    stop_remote_worker(mcp, sess, remote_port=port_b)

                    with self.assertRaises(ExecutionFailureError) as err_c:
                        start_remote_inkling_worker(mcp, sess, model_path=str(Path(tmp) / "hang_model_inkling"), remote_port=port_c, remote_scripts_dir=str(scripts_dir), startup_timeout_secs=0.7)
                    self.assertEqual(err_c.exception.error_payload.get("name"), "TimeoutError")
                    with self.assertRaises(ProcessLookupError):
                        os.kill(json.loads((rec_dir / f"rec_{port_c}.json").read_text(encoding="utf-8"))["pid"], 0)
                    self.assertFalse(Path(f"/tmp/portia_inkling_worker_{port_c}.pid").exists())
        finally:
            inkling_pid_file.unlink(missing_ok=True)
            for pt in (port_a, port_b, port_c):
                with patch("shutil.which", return_value=None), contextlib.suppress(Exception):
                    stop_remote_worker(mcp, sess, remote_port=pt)
                Path(f"/tmp/portia_inkling_worker_{pt}.pid").unlink(missing_ok=True)
                shutil.rmtree(f"/tmp/portia_inkling_blobs_{pt}", ignore_errors=True)
            mcp.close()

    def test_is_worker_blob_404_and_direct_proxy_uvicorn_head_miss(self) -> None:
        bp = "/blobs/" + ("a1b2c3d4" * 8)
        for meth, path, hdrs, body, expected in (
            ("HEAD", bp, [("Content-Type", "application/json")], b"", True),
            ("HEAD", bp, [("Server", "uvicorn")], b"", True),
            ("HEAD", bp, [("Content-Type", ""), ("Server", "uvicorn")], b"", True),
            ("HEAD", bp, [("Server", "ESF"), ("Content-Type", "text/html")], b"", False),
            ("HEAD", bp, [("Server", "ESF")], b"", False),
            ("GET", bp, [("Server", "ESF"), ("Content-Type", "text/html")], b"<html>404</html>", False),
            ("HEAD", "/rpc", [("Server", "uvicorn")], b"", False),
            ("HEAD", "/blobs/not64hex", [("Server", "uvicorn")], b"", False),
        ):
            self.assertIs(is_worker_blob_404(meth, path, _HeaderPairs(hdrs), body), expected, f"{meth} {path} {hdrs}")

        blobs: dict[str, bytes] = {}
        state = {"mode": "uvicorn", "token": "proxy-tok-1"}

        class MockEdge(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt: str, *args: Any) -> None: return
            def version_string(self) -> str: return "ESF" if state["mode"] == "edge_404" else "uvicorn"

            def _dispatch(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if state["mode"] == "edge_404":
                    msg = b"<html>404 Not Found</html>"
                    self.send_response(404); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(msg))); self.end_headers()
                    if self.command != "HEAD": self.wfile.write(msg)
                    return
                if self.headers.get("X-Colab-Runtime-Proxy-Token") != state["token"]:
                    self.send_response(401); self.send_header("Content-Length", "0"); self.end_headers(); return
                sha = (self.path.split(f"/_proxy/{worker_port}", 1)[1] or "/").split("/blobs/", 1)[1]
                if self.command == "PUT":
                    blobs[sha] = body
                    out = json.dumps({"status": "ok", "size_bytes": len(body)}).encode()
                    self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
                elif sha not in blobs:
                    self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
                else:
                    self.send_response(200); self.send_header("Content-Type", "application/octet-stream"); self.send_header("Content-Length", str(len(blobs[sha]))); self.end_headers()
                    if self.command != "HEAD": self.wfile.write(blobs[sha])

            do_GET = do_HEAD = do_PUT = _dispatch

        class Fallback(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt: str, *args: Any) -> None: return
            def do_HEAD(self) -> None: self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()

        edge_srv, fb_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockEdge), ThreadingHTTPServer(("127.0.0.1", 0), Fallback)
        worker_port = fb_srv.server_address[1]
        for s in (edge_srv, fb_srv):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        mcp = _InProcessKernelMcpClient()
        mcp.connection_info = {"url": f"http://127.0.0.1:{edge_srv.server_address[1]}", "token": state["token"], "expireTime": "2099-01-01T00:00:00Z"}
        bridge = ColabHttpBridgeServer(("127.0.0.1", 0), mcp_client=mcp, remote_port=worker_port, ctrl_session=mcp.create_session("runtimes/test-rt", "ctrl")["name"], rpc_session=mcp.create_session("runtimes/test-rt", "rpc")["name"])
        threading.Thread(target=bridge.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{bridge.server_address[1]}"
        try:
            self.assertTrue(any(isinstance(v, DirectRuntimeProxyClient) for v in vars(bridge).values()))
            payload = b"inkling-overlay-blob-bytes" * 100
            sha = hashlib.sha256(payload).hexdigest()
            with self.assertRaises(urllib.error.HTTPError) as miss:
                urllib.request.urlopen(urllib.request.Request(f"{base_url}/blobs/{sha}", method="HEAD"), timeout=3)
            self.assertEqual(miss.exception.code, 404)
            miss.exception.close()
            self.assertEqual((bridge.direct_proxy_supported, mcp.exec_calls), (True, []))

            with urllib.request.urlopen(urllib.request.Request(f"{base_url}/blobs/{sha}", data=payload, method="PUT"), timeout=3) as pr:
                self.assertEqual(pr.status, 200)
            with urllib.request.urlopen(f"{base_url}/blobs/{sha}", timeout=3) as gr:
                self.assertEqual(gr.read(), payload)
            self.assertEqual((bridge.direct_proxy_supported, mcp.exec_calls), (True, []))

            state["mode"] = "edge_404"
            with self.assertRaises(urllib.error.HTTPError) as edge_miss:
                urllib.request.urlopen(urllib.request.Request(f"{base_url}/blobs/{'f' * 64}", method="HEAD"), timeout=3)
            self.assertEqual(edge_miss.exception.code, 404)
            edge_miss.exception.close()
            self.assertFalse(bridge.direct_proxy_supported)
        finally:
            for srv in (bridge, edge_srv, fb_srv):
                srv.shutdown(); srv.server_close()
            mcp.close()

    def test_keepalive_pool_idle_expiry_and_socket_timeout_update(self) -> None:
        import time

        client_ports: list[int] = []

        class KeepAliveHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt: str, *args: Any) -> None: return
            def do_GET(self) -> None:
                client_ports.append(int(self.client_address[1]))
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        pool = KeepAliveHttpPool(
            f"http://127.0.0.1:{srv.server_address[1]}",
            build_ssl_context(),
            max_idle_secs=0.08,
        )
        try:
            st1, _, _, _ = pool.request("GET", "/ping", timeout=3.5)
            self.assertEqual(st1, 200)
            self.assertEqual(len(pool._idle), 1)
            reused_conn = pool._idle[0][0]
            assert reused_conn.sock is not None
            self.assertAlmostEqual(float(reused_conn.sock.gettimeout() or 0.0), 3.5, places=2)

            st2, _, _, _ = pool.request("GET", "/ping", timeout=1.25)
            self.assertEqual(st2, 200)
            self.assertEqual(client_ports[0], client_ports[1])
            assert reused_conn.sock is not None
            self.assertAlmostEqual(float(reused_conn.sock.gettimeout() or 0.0), 1.25, places=2)

            time.sleep(0.12)
            st3, _, _, _ = pool.request("GET", "/ping", timeout=2.0)
            self.assertEqual(st3, 200)
            self.assertNotEqual(client_ports[1], client_ports[2])
            self.assertIsNone(reused_conn.sock)
        finally:
            pool.close()
            srv.shutdown()
            srv.server_close()

    def test_direct_proxy_idempotent_slice_timeout_retry_and_non_idempotent_guard(self) -> None:
        mcp = _InProcessKernelMcpClient()
        mcp.connection_info = {
            "url": "http://127.0.0.1:19999",
            "token": "proxy-tok-slice",
            "expireTime": "2099-01-01T00:00:00Z",
        }
        proxy = DirectRuntimeProxyClient(
            mcp,
            runtime_name="runtimes/test-rt",
            remote_port=18882,
            hop_by_hop_headers=frozenset({"connection", "content-length"}),
        )
        timeouts_seen: list[float] = []
        calls = {"n": 0}

        def fake_request(
            method: str,
            path: str | None = None,
            *,
            body: bytes | None = None,
            headers: Any = (),
            timeout: float = 60.0,
        ) -> tuple[int, str, list[tuple[str, str]], bytes]:
            timeouts_seen.append(timeout)
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("simulated slice read timed out")
            return 200, "OK", [("Content-Type", "application/json")], b'{"status":"ok"}'

        try:
            _, _ = proxy._get_target()  # type: ignore[misc]
            assert proxy._pool is not None
            with patch.object(proxy._pool, "request", side_effect=fake_request):
                res = proxy.forward(
                    "POST",
                    "/rpc",
                    [("Idempotency-Key", "idem-retry-1"), ("Content-Type", "application/json")],
                    b'{"op":"runtime_metadata"}',
                    total_timeout_secs=10.0,
                    idempotent_slice_timeout_secs=0.25,
                )
            assert res is not None
            self.assertEqual(res["status"], 200)
            self.assertEqual(calls["n"], 2)
            self.assertAlmostEqual(timeouts_seen[0], 0.25, places=2)

            # Once verified, a non-idempotent POST without Idempotency-Key must NOT retry on TimeoutError:
            def always_timeout(*a: Any, **kw: Any) -> Any:
                raise TimeoutError("timed out without idempotency key")

            with patch.object(proxy._pool, "request", side_effect=always_timeout):
                with self.assertRaises(ColabMcpError) as ctx:
                    proxy.forward(
                        "POST",
                        "/rpc",
                        [("Content-Type", "application/json")],
                        b'{"op":"prefill"}',
                        total_timeout_secs=5.0,
                        idempotent_slice_timeout_secs=0.25,
                    )
            self.assertEqual(ctx.exception.status, "DEADLINE_EXCEEDED")
        finally:
            proxy.close()
            mcp.close()

    def test_cli_up_no_worker_skips_bootstrap_and_worker_launch(self) -> None:
        class _FakeUpClient(_InProcessKernelMcpClient):
            def create_runtime(self, runtime_id: str | None = None, **kw: Any) -> dict[str, Any]:
                return {"name": f"runtimes/{runtime_id or 'rt-noworker'}", "runtimeSpec": {"accelerators": ["L4"]}}

        fake_client = _FakeUpClient()
        out_buf = io.StringIO()
        with (
            patch("colab_appliance.cli.ColabMcpClient", return_value=fake_client),
            patch("colab_appliance.cli.bootstrap_remote_scripts", side_effect=AssertionError("must skip bootstrap")),
            patch("colab_appliance.cli.start_remote_worker", side_effect=AssertionError("must skip worker start")),
            patch.object(ColabHttpBridgeServer, "serve_forever", side_effect=KeyboardInterrupt),
            contextlib.redirect_stdout(out_buf),
        ):
            rc = cli_main(["up", "--no-worker", "--local-port", "0", "--runtime-id", "rt-nw"])
        self.assertEqual(rc, 0)
        self.assertEqual(fake_client.exec_calls, [])
        emitted = json.loads(out_buf.getvalue().strip())
        self.assertIsNone(emitted["bootstrap"])
        self.assertIsNone(emitted["worker"])
        self.assertEqual(emitted["runtime"], "runtimes/rt-nw")

    def test_http_bridge_quiet_broken_pipe_and_optional_debug_trace(self) -> None:
        import struct
        import time

        slow_ev = threading.Event()

        class SlowEdge(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt: str, *args: Any) -> None: return
            def do_GET(self) -> None:
                if "slow" in self.path:
                    slow_ev.wait(timeout=0.06)
                body = b'{"status":"ok"}' * 64
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        edge_srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowEdge)
        threading.Thread(target=edge_srv.serve_forever, daemon=True).start()
        mcp = _InProcessKernelMcpClient()
        mcp.connection_info = {
            "url": f"http://127.0.0.1:{edge_srv.server_address[1]}",
            "token": "tok-bp",
            "expireTime": "2099-01-01T00:00:00Z",
        }
        bridge_errors: list[Any] = []
        bridge = ColabHttpBridgeServer(
            ("127.0.0.1", 0),
            mcp_client=mcp,
            remote_port=18882,
            ctrl_session=mcp.create_session("runtimes/test-rt", "ctrl")["name"],
            rpc_session=mcp.create_session("runtimes/test-rt", "rpc")["name"],
        )
        bridge.handle_error = lambda req, addr: bridge_errors.append((req, addr))  # type: ignore[method-assign]
        threading.Thread(target=bridge.serve_forever, daemon=True).start()
        host, port = bridge.server_address[0], int(bridge.server_address[1])
        try:
            # 1. Silent by default, debug trace when PORTIA_BRIDGE_DEBUG=1:
            err_silent = io.StringIO()
            with patch.dict(os.environ, {"PORTIA_BRIDGE_DEBUG": "0"}), contextlib.redirect_stderr(err_silent):
                with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    _ = resp.read()
            self.assertEqual(err_silent.getvalue(), "")

            err_dbg = io.StringIO()
            with patch.dict(os.environ, {"PORTIA_BRIDGE_DEBUG": "1"}), contextlib.redirect_stderr(err_dbg):
                with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    raw = resp.read()
            self.assertIn(f"[bridge] GET /health -> 200 ({len(raw)} B)", err_dbg.getvalue())

            # 2. Abrupt client RST mid-poll emits 0 unhandled server errors or stderr tracebacks:
            err_rst = io.StringIO()
            with contextlib.redirect_stderr(err_rst):
                with socket.create_connection((host, port), timeout=2.0) as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    s.sendall(b"GET /health?slow=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                time.sleep(0.12)
            self.assertEqual(bridge_errors, [])
            self.assertNotIn("Traceback", err_rst.getvalue())

            # Direct unit-level verification of BrokenPipeError on _send_json_error & _handle_unary:
            from colab_appliance.http_bridge import _ColabBridgeRequestHandler

            class _BrokenWFile:
                def write(self, _b: bytes) -> int:
                    raise BrokenPipeError("client gone")
                def flush(self) -> None:
                    raise BrokenPipeError("client gone")

            dummy = _ColabBridgeRequestHandler.__new__(_ColabBridgeRequestHandler)
            dummy.server = bridge
            dummy.command = "GET"
            dummy.path = "/unsupported-route"
            dummy.requestline = "GET /unsupported-route HTTP/1.1"
            dummy.request_version = "HTTP/1.1"
            dummy.headers = _HeaderPairs([])  # type: ignore[assignment]
            dummy.wfile = _BrokenWFile()  # type: ignore[assignment]
            dummy.close_connection = False
            dummy._headers_buffer = []  # type: ignore[attr-defined]
            dummy._send_json_error(404, "not found")
            self.assertTrue(dummy.close_connection)
        finally:
            slow_ev.set()
            bridge.shutdown()
            bridge.server_close()
            edge_srv.shutdown()
            edge_srv.server_close()
            mcp.close()


if __name__ == "__main__":
    unittest.main()
