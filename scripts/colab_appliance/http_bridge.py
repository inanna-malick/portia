"""Dual-session (`ctrl` + `rpc`) + direct `:8080/_proxy/` localhost HTTP bridge to Colab :18882."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit
import uuid

if __package__ in (None, ""):
    _SCRIPTS_DIR = Path(__file__).resolve().parents[1]
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from colab_appliance.direct_proxy import DirectRuntimeProxyClient, PROXY_REFRESH_MARGIN_SECS
    from colab_appliance.mcp_client import ColabMcpClient, ColabMcpError
else:
    from .direct_proxy import DirectRuntimeProxyClient, PROXY_REFRESH_MARGIN_SECS
    from .mcp_client import ColabMcpClient, ColabMcpError

CHUNK_THRESHOLD_BYTES = 192 * 1024
_BRIDGE_MARKER = "__PORTIA_BRIDGE_REPLY__:"
_SLICE_MARKER = "__PORTIA_BRIDGE_SLICE__:"
_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset({
    "connection", "content-length", "expect", "host", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "te", "trailer", "trailers", "transfer-encoding", "upgrade",
})
_CTRL_GET_PATHS: frozenset[str] = frozenset({"/", "/health", "/v1/health"})
_CTRL_POST_PATHS: frozenset[str] = frozenset({
    "/lease/heartbeat", "/v1/lease/heartbeat", "/lease-heartbeat", "/cancel-slots", "/v1/cancel-slots",
})
_RPC_JSON_PATHS: frozenset[str] = frozenset({"/rpc", "/v1/rpc"})
_BLOB_METHODS: frozenset[str] = frozenset({"HEAD", "GET", "PUT", "DELETE"})


def classify_bridge_lane(method: str, raw_path: str) -> str | None:
    """Route control/heartbeat/cancel calls to `ctrl` and generation/blobs/lab calls to `rpc`."""
    verb = method.upper()
    clean_path = urlsplit(raw_path).path or "/"
    if verb == "GET" and clean_path in _CTRL_GET_PATHS:
        return "ctrl"
    if verb == "POST" and (clean_path in _CTRL_POST_PATHS or clean_path.startswith("/cancel/")):
        return "ctrl"
    if verb in ("GET", "POST") and clean_path in _RPC_JSON_PATHS:
        return "rpc"
    if verb == "POST" and clean_path.startswith("/lab/"):
        return "rpc"
    if verb in _BLOB_METHODS and clean_path.startswith("/blobs/"):
        return "rpc"
    return None


def _build_remote_dispatch_snippet(
    *,
    remote_port: int,
    method: str,
    path_with_query: str,
    headers: list[tuple[str, str]],
    inline_req_b64: str | None,
    staged_req_path: str | None,
    staged_resp_path: str,
    threshold_bytes: int,
) -> str:
    spec_json = json.dumps({
        "port": int(remote_port), "method": method, "path": path_with_query, "headers": headers,
        "inline_b64": inline_req_b64, "req_path": staged_req_path, "resp_path": staged_resp_path,
        "threshold": int(threshold_bytes), "marker": _BRIDGE_MARKER,
    })
    return (
        "import base64, http.client, json, os\n"
        f"_s = json.loads({spec_json!r})\n"
        "_req_f = _conn = _spilled = None\n"
        "_resp_ready = False\n"
        "try:\n"
        "    _hdrs = {k: v for k, v in _s['headers']}\n"
        "    if _s['req_path'] is not None:\n"
        "        _hdrs['Content-Length'] = str(os.path.getsize(_s['req_path']))\n"
        "        _req_f = open(_s['req_path'], 'rb')\n"
        "        _body = _req_f\n"
        "    elif _s['inline_b64']:\n"
        "        _body = base64.b64decode(_s['inline_b64'])\n"
        "        _hdrs['Content-Length'] = str(len(_body))\n"
        "    else:\n"
        "        _body = b''\n"
        "        if _s['method'] in ('POST', 'PUT'): _hdrs['Content-Length'] = '0'\n"
        "    _conn = http.client.HTTPConnection('127.0.0.1', _s['port'], timeout=620)\n"
        "    _conn.request(_s['method'], _s['path'], body=_body, headers=_hdrs)\n"
        "    _resp = _conn.getresponse()\n"
        "    _rhdrs = [[k, v] for k, v in _resp.getheaders()]\n"
        "    if _s['method'] == 'HEAD':\n"
        "        _resp.read()\n"
        "        _out = {'status': _resp.status, 'reason': _resp.reason, 'headers': _rhdrs, 'inline_b64': '', 'total_len': 0, 'staged_path': None}\n"
        "    else:\n"
        "        _buf, _total = bytearray(), 0\n"
        "        while True:\n"
        "            _chunk = _resp.read(65536)\n"
        "            if not _chunk: break\n"
        "            _total += len(_chunk)\n"
        "            if _spilled is not None:\n"
        "                _spilled.write(_chunk)\n"
        "            elif len(_buf) + len(_chunk) >= _s['threshold']:\n"
        "                _spilled = open(_s['resp_path'], 'wb')\n"
        "                if _buf: _spilled.write(_buf); _buf.clear()\n"
        "                _spilled.write(_chunk)\n"
        "            else:\n"
        "                _buf.extend(_chunk)\n"
        "        if _spilled is not None:\n"
        "            _spilled.close()\n"
        "            _spilled = None\n"
        "            _resp_ready = True\n"
        "            _out = {'status': _resp.status, 'reason': _resp.reason, 'headers': _rhdrs, 'inline_b64': None, 'total_len': _total, 'staged_path': _s['resp_path']}\n"
        "        else:\n"
        "            _out = {'status': _resp.status, 'reason': _resp.reason, 'headers': _rhdrs, 'inline_b64': base64.b64encode(bytes(_buf)).decode('ascii'), 'total_len': _total, 'staged_path': None}\n"
        "except Exception as _exc:\n"
        "    _out = {'transport_error': f'{type(_exc).__name__}: {_exc}'}\n"
        "finally:\n"
        "    if _spilled is not None:\n"
        "        try: _spilled.close()\n"
        "        except Exception: pass\n"
        "    if not _resp_ready:\n"
        "        try: os.unlink(_s['resp_path'])\n"
        "        except FileNotFoundError: pass\n"
        "    if _req_f is not None: _req_f.close()\n"
        "    if _conn is not None: _conn.close()\n"
        "    if _s['req_path'] is not None:\n"
        "        try: os.unlink(_s['req_path'])\n"
        "        except FileNotFoundError: pass\n"
        "print(_s['marker'] + json.dumps(_out))\n"
    )


def _extract_marked_line(res: dict[str, Any], marker: str) -> str:
    if isinstance(res.get("executionError"), dict):
        err = res["executionError"]
        raise ColabMcpError(f"remote bridge kernel exception: {err.get('name')}: {err.get('value')}")
    if res.get("outputTruncated"):
        raise ColabMcpError("remote bridge kernel stdout was truncated by Jupyter IOPub")
    for line in reversed(str(res.get("stdout") or "").splitlines()):
        idx = line.find(marker)
        if idx != -1:
            return line[idx + len(marker) :].strip()
    stderr = str(res.get("stderr") or "").strip()
    raise ColabMcpError(f"remote bridge helper produced no framed reply (stderr={stderr[:240]})")


class ColabHttpBridgeServer(ThreadingHTTPServer):
    """Multi-threaded local HTTP server forwarding unary routes via direct `:8080/_proxy/` or MCP `ctrl`/`rpc`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        mcp_client: ColabMcpClient,
        ctrl_session: str,
        rpc_session: str,
        remote_port: int = 18882,
        chunk_threshold_bytes: int = CHUNK_THRESHOLD_BYTES,
        runtime_name: str | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.mcp_client = mcp_client
        self.ctrl_session = ctrl_session
        self.rpc_session = rpc_session
        self.remote_port = int(remote_port)
        self.chunk_threshold_bytes = max(1024, int(chunk_threshold_bytes))
        self.runtime_name = (runtime_name or ctrl_session.split("/sessions/")[0]).strip()
        self._direct_proxy = DirectRuntimeProxyClient(
            mcp_client,
            runtime_name=self.runtime_name,
            remote_port=self.remote_port,
            hop_by_hop_headers=_HOP_BY_HOP_HEADERS,
            clock_fn=clock_fn,
        )
        super().__init__(server_address, _ColabBridgeRequestHandler)

    def server_bind(self) -> None:
        try:
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        super().server_bind()

    def get_request(self) -> tuple[socket.socket, Any]:
        conn, addr = super().get_request()
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        return conn, addr

    @property
    def direct_proxy_supported(self) -> bool:
        return self._direct_proxy.supported

    def server_close(self) -> None:
        self._direct_proxy.close()
        super().server_close()

    def try_direct_proxy(
        self,
        method: str,
        path_with_query: str,
        forwarded_headers: list[tuple[str, str]],
        raw_body: bytes,
    ) -> dict[str, Any] | None:
        return self._direct_proxy.forward(method, path_with_query, forwarded_headers, raw_body)

    def session_for_lane(self, lane: str) -> str:
        return self.ctrl_session if lane == "ctrl" else self.rpc_session

    def append_remote_chunk(self, session_name: str, remote_path: str, data: bytes, *, create: bool) -> None:
        mode = "wb" if create else "ab"
        b64 = base64.b64encode(data).decode("ascii")
        code = f"import base64\nwith open({remote_path!r}, {mode!r}) as _f:\n    _f.write(base64.b64decode({b64!r}))\n"
        self.mcp_client.execute_code(code, session_name=session_name, raise_on_error=True)

    def fetch_remote_slice(self, session_name: str, remote_path: str, offset: int, length: int) -> bytes:
        code = (
            "import base64\n"
            f"with open({remote_path!r}, 'rb') as _f:\n"
            f"    _f.seek({int(offset)}); _d = _f.read({int(length)})\n"
            f"print({_SLICE_MARKER!r} + base64.b64encode(_d).decode('ascii'))\n"
        )
        res = self.mcp_client.execute_code(code, session_name=session_name)
        return base64.b64decode(_extract_marked_line(res, _SLICE_MARKER))

    def unlink_remote_file(self, session_name: str, remote_path: str) -> None:
        code = f"import os\ntry:\n    os.unlink({remote_path!r})\nexcept FileNotFoundError:\n    pass\n"
        try:
            self.mcp_client.execute_code(code, session_name=session_name)
        except Exception:
            pass


def _emit_bridge_debug(method: str, path: str, status_code: int, num_bytes: int) -> None:
    if os.environ.get("PORTIA_BRIDGE_DEBUG", "").strip() == "1":
        sys.stderr.write(f"[bridge] {method} {path} -> {int(status_code)} ({int(num_bytes)} B)\n")
        sys.stderr.flush()


class _ColabBridgeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    wbufsize = -1
    server: ColabHttpBridgeServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def finish(self) -> None:
        try:
            super().finish()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            try:
                self.rfile.close()
            except OSError:
                pass

    def do_GET(self) -> None: self._handle_unary("GET")
    def do_HEAD(self) -> None: self._handle_unary("HEAD")
    def do_POST(self) -> None: self._handle_unary("POST")
    def do_PUT(self) -> None: self._handle_unary("PUT")
    def do_DELETE(self) -> None: self._handle_unary("DELETE")

    def _iter_chunked_request_body(self, chunk_size: int) -> Iterator[bytes]:
        buf = bytearray()
        while True:
            line = self.rfile.readline(65536)
            if not line:
                raise ValueError("unexpected EOF reading chunked request size")
            size = int(line.split(b";", 1)[0].strip(), 16)
            if size == 0:
                while True:
                    trailer = self.rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            rem = size
            while rem > 0:
                piece = self.rfile.read(min(rem, chunk_size))
                if not piece:
                    raise ValueError("unexpected EOF reading chunked request payload")
                rem -= len(piece)
                buf.extend(piece)
                while len(buf) >= chunk_size:
                    yield bytes(buf[:chunk_size])
                    del buf[:chunk_size]
            if self.rfile.read(2) not in (b"\r\n", b"\n"):
                raise ValueError("malformed CRLF after HTTP chunk")
        if buf:
            yield bytes(buf)

    def _maybe_send_100_continue(self) -> None:
        if "100-continue" in (self.headers.get("Expect") or "").lower():
            self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            self.wfile.flush()

    def _iter_request_chunks(self, chunk_size: int) -> Iterator[bytes]:
        self._maybe_send_100_continue()
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            yield from self._iter_chunked_request_body(chunk_size)
            return
        raw_cl = self.headers.get("Content-Length")
        rem = int(raw_cl) if raw_cl is not None else 0
        expected = rem
        while rem > 0:
            piece = self.rfile.read(min(chunk_size, rem))
            if not piece:
                raise ValueError(f"truncated request body: expected {expected} bytes, got {expected - rem}")
            rem -= len(piece)
            yield piece

    def _read_request_body_bytes(self) -> bytes:
        return b"".join(self._iter_request_chunks(self.server.chunk_threshold_bytes))

    def _stage_chunks(self, session_name: str, chunks: Iterator[bytes]) -> tuple[str | None, str | None]:
        threshold = self.server.chunk_threshold_bytes
        first_chunks: list[bytes] = []
        buffered = 0
        remote_req_path: str | None = None
        try:
            for piece in chunks:
                if remote_req_path is not None:
                    self.server.append_remote_chunk(session_name, remote_req_path, piece, create=False)
                elif buffered + len(piece) < threshold:
                    first_chunks.append(piece)
                    buffered += len(piece)
                else:
                    remote_req_path = f"/tmp/portia_bridge_req_{uuid.uuid4().hex}.bin"
                    seed = b"".join(first_chunks) + piece
                    first_chunks.clear()
                    for off in range(0, len(seed), threshold):
                        self.server.append_remote_chunk(
                            session_name, remote_req_path, seed[off : off + threshold], create=(off == 0),
                        )
        except Exception:
            if remote_req_path is not None:
                self.server.unlink_remote_file(session_name, remote_req_path)
            raise
        if remote_req_path is not None:
            return None, remote_req_path
        joined = b"".join(first_chunks)
        return (base64.b64encode(joined).decode("ascii") if joined else ""), None

    def _stage_buffered_body(self, session_name: str, body: bytes) -> tuple[str | None, str | None]:
        step = self.server.chunk_threshold_bytes
        return self._stage_chunks(session_name, (body[i : i + step] for i in range(0, len(body), step)))

    def _stage_or_read_request_body(self, session_name: str) -> tuple[str | None, str | None]:
        return self._stage_chunks(session_name, self._iter_request_chunks(self.server.chunk_threshold_bytes))

    def _send_json_error(self, status_code: int, message: str) -> None:
        payload = json.dumps({"status": "error", "message": message}).encode("utf-8")
        _emit_bridge_debug(self.command or "?", self.path, status_code, len(payload))
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return
        self.close_connection = True

    def _write_upstream_headers(self, method: str, headers: list[tuple[str, str]], body_len: int) -> None:
        upstream_cl: str | None = None
        for hk, hv in headers:
            low = str(hk).lower()
            if low == "content-length":
                upstream_cl = str(hv)
            elif low not in _HOP_BY_HOP_HEADERS and low not in ("server", "date"):
                self.send_header(str(hk), str(hv))
        self.send_header("Content-Length", (upstream_cl or "0") if method == "HEAD" else str(body_len))
        self.end_headers()

    def _handle_unary(self, method: str) -> None:
        lane = classify_bridge_lane(method, self.path)
        if lane is None:
            self._send_json_error(404, f"unsupported Colab HTTP bridge route: {method} {self.path}")
            return
        forwarded_headers = [(k, v) for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS]

        pre_read_body: bytes | None = None
        if self.server.direct_proxy_supported:
            try:
                pre_read_body = self._read_request_body_bytes()
                direct = self.server.try_direct_proxy(method, self.path, forwarded_headers, pre_read_body)
            except ValueError as exc:
                self._send_json_error(400, str(exc))
                return
            except ColabMcpError as exc:
                self._send_json_error(504 if exc.status == "DEADLINE_EXCEEDED" else 502, str(exc))
                return
            if direct is not None:
                raw_out: bytes = direct["raw_body"]
                d_status = int(direct["status"])
                _emit_bridge_debug(method, self.path, d_status, len(raw_out))
                try:
                    self.send_response(d_status, str(direct.get("reason") or "") or None)
                    self._write_upstream_headers(method, list(direct.get("headers") or ()), len(raw_out))
                    if method != "HEAD" and raw_out:
                        self.wfile.write(raw_out)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                    return
                return

        session_name = self.server.session_for_lane(lane)
        staged_req_path: str | None = None
        staged_resp_candidate = f"/tmp/portia_bridge_resp_{uuid.uuid4().hex}.bin"
        need_resp_cleanup = False

        def _cleanup_staged() -> None:
            nonlocal staged_req_path, need_resp_cleanup
            if staged_req_path is not None:
                req_p, staged_req_path = staged_req_path, None
                self.server.unlink_remote_file(session_name, req_p)
            if need_resp_cleanup:
                need_resp_cleanup = False
                self.server.unlink_remote_file(session_name, staged_resp_candidate)

        try:
            if pre_read_body is not None:
                inline_b64, staged_req_path = self._stage_buffered_body(session_name, pre_read_body)
            else:
                inline_b64, staged_req_path = self._stage_or_read_request_body(session_name)
            code = _build_remote_dispatch_snippet(
                remote_port=self.server.remote_port, method=method, path_with_query=self.path,
                headers=forwarded_headers, inline_req_b64=inline_b64, staged_req_path=staged_req_path,
                staged_resp_path=staged_resp_candidate, threshold_bytes=self.server.chunk_threshold_bytes,
            )
            need_resp_cleanup = True
            res = self.server.mcp_client.execute_code(code, session_name=session_name)
            reply = json.loads(_extract_marked_line(res, _BRIDGE_MARKER))
            staged_req_path = None
            need_resp_cleanup = False
        except ValueError as exc:
            _cleanup_staged()
            self._send_json_error(400, str(exc))
            return
        except ColabMcpError as exc:
            _cleanup_staged()
            self._send_json_error(504 if exc.status == "DEADLINE_EXCEEDED" else 502, str(exc))
            return
        except Exception as exc:
            _cleanup_staged()
            self._send_json_error(502, f"bridge execution error: {type(exc).__name__}: {exc}")
            return
        finally:
            _cleanup_staged()

        if "transport_error" in reply:
            if reply.get("staged_path"):
                self.server.unlink_remote_file(session_name, str(reply["staged_path"]))
            self._send_json_error(502, f"remote worker unreachable: {reply['transport_error']}")
            return

        status_code = int(reply["status"])
        reason = str(reply.get("reason") or "")
        total_len = int(reply.get("total_len") or 0)
        staged_resp_path = reply.get("staged_path")
        _emit_bridge_debug(method, self.path, status_code, total_len)

        try:
            self.send_response(status_code, reason or None)
            self._write_upstream_headers(method, list(reply.get("headers") or ()), total_len)
            if method == "HEAD":
                self.wfile.flush()
                return
            if staged_resp_path:
                step = self.server.chunk_threshold_bytes
                for offset in range(0, total_len, step):
                    want = min(step, total_len - offset)
                    piece = self.server.fetch_remote_slice(session_name, staged_resp_path, offset, want)
                    if len(piece) != want:
                        raise ColabMcpError(f"short slice read from {staged_resp_path}@{offset}: {len(piece)} != {want}")
                    self.wfile.write(piece)
            else:
                inline_resp = base64.b64decode(reply.get("inline_b64") or "")
                if inline_resp:
                    self.wfile.write(inline_resp)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return
        finally:
            if staged_resp_path:
                self.server.unlink_remote_file(session_name, staged_resp_path)


def start_http_bridge(
    mcp_client: ColabMcpClient,
    *,
    runtime_name: str,
    local_host: str = "127.0.0.1",
    local_port: int = 18882,
    remote_port: int = 18882,
    ctrl_session_id: str = "ctrl",
    rpc_session_id: str = "rpc",
    chunk_threshold_bytes: int = CHUNK_THRESHOLD_BYTES,
    background: bool = False,
) -> tuple[ColabHttpBridgeServer, threading.Thread | None]:
    """Open `ctrl` and `rpc` kernel sessions and bind the local HTTP bridge server."""
    ctrl_name = mcp_client.create_session(runtime_name, ctrl_session_id)["name"]
    rpc_name = mcp_client.create_session(runtime_name, rpc_session_id)["name"]
    server = ColabHttpBridgeServer(
        (local_host, int(local_port)), mcp_client=mcp_client, ctrl_session=ctrl_name,
        rpc_session=rpc_name, remote_port=remote_port, chunk_threshold_bytes=chunk_threshold_bytes,
    )
    if not background:
        return server, None
    thread = threading.Thread(target=server.serve_forever, name="colab-http-bridge", daemon=True)
    thread.start()
    return server, thread
