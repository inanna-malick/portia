"""JSON-RPC 2.0 / SSE response parser, error redaction, and ADC auth helpers for Colab MCP."""
from __future__ import annotations

from collections import deque
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import threading
import time
from typing import Any, Iterable
from urllib.parse import urlsplit

DEFAULT_COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_GPU_ACCELERATORS: tuple[str, ...] = ("L4", "G4", "A100")
DEFAULT_TOKEN_TTL_SECS = 3000.0

_STATUS_CODES: tuple[str, ...] = (
    "DEADLINE_EXCEEDED", "FAILED_PRECONDITION", "RESOURCE_EXHAUSTED", "ALREADY_EXISTS",
    "NOT_FOUND", "UNAVAILABLE", "ABORTED", "UNAUTHENTICATED", "PERMISSION_DENIED", "INVALID_ARGUMENT",
)
_HTTP_STATUS_MAP: dict[int, str] = {
    401: "UNAUTHENTICATED", 403: "PERMISSION_DENIED", 404: "NOT_FOUND",
    409: "ALREADY_EXISTS", 429: "RESOURCE_EXHAUSTED", 503: "UNAVAILABLE", 504: "DEADLINE_EXCEEDED",
}
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_OAUTH_TOKEN_RE = re.compile(r"\bya29\.[A-Za-z0-9._~+/=-]+")
_STALE_KEEPALIVE_ERRORS = (
    ssl.SSLEOFError,
    http.client.RemoteDisconnected,
    BrokenPipeError,
    ConnectionResetError,
)


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    cleaned = _OAUTH_TOKEN_RE.sub("[REDACTED_TOKEN]", _BEARER_RE.sub(r"\1[REDACTED]", text))
    for secret in secrets:
        tok = (secret or "").strip()
        if len(tok) >= 8:
            cleaned = cleaned.replace(tok, "[REDACTED]")
    return cleaned


_STATUS_PHRASES: tuple[tuple[str, str], ...] = (
    ("PRECONDITION CHECK FAILED", "FAILED_PRECONDITION"),
    ("FAILED PRECONDITION", "FAILED_PRECONDITION"),
    ("DEADLINE EXPIRED", "DEADLINE_EXCEEDED"),
    ("DEADLINE EXCEEDED", "DEADLINE_EXCEEDED"),
    ("RESOURCE HAS BEEN EXHAUSTED", "RESOURCE_EXHAUSTED"),
    ("QUOTA EXCEEDED", "RESOURCE_EXHAUSTED"),
    ("TOO MANY REQUESTS", "RESOURCE_EXHAUSTED"),
    ("ALREADY EXISTS", "ALREADY_EXISTS"),
    ("WAS NOT FOUND", "NOT_FOUND"),
    ("SERVICE IS CURRENTLY UNAVAILABLE", "UNAVAILABLE"),
    ("INSUFFICIENT AUTHENTICATION SCOPES", "UNAUTHENTICATED"),
    ("INVALID AUTHENTICATION CREDENTIALS", "UNAUTHENTICATED"),
    ("DOES NOT HAVE PERMISSION", "PERMISSION_DENIED"),
    ("INVALID ARGUMENT", "INVALID_ARGUMENT"),
)


def detect_status(text: str, http_status: int | None = None) -> str | None:
    upper = text.upper()
    for code in _STATUS_CODES:
        if code in upper:
            return code
    for phrase, code in _STATUS_PHRASES:
        if phrase in upper:
            return code
    return _HTTP_STATUS_MAP.get(http_status or 0)


def normalize_runtime_name(name: str) -> str:
    clean = name.strip().strip("/")
    if not clean:
        raise ValueError("runtime name must be non-empty")
    return clean if clean.startswith("runtimes/") else f"runtimes/{clean}"


class ColabMcpError(RuntimeError):
    """Redacted error raised on Colab MCP transport, HTTP, or tool failures."""

    def __init__(
        self,
        message: str,
        *,
        status: str | None = None,
        http_status: int | None = None,
        rpc_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.http_status = http_status
        self.rpc_code = rpc_code


class ExecutionFailureError(ColabMcpError):
    """Raised when remote Jupyter kernel execution reports executionError."""

    def __init__(self, message: str, *, error_payload: dict[str, Any]) -> None:
        super().__init__(message, status="EXECUTION_ERROR")
        self.error_payload = error_payload


def parse_mcp_response_bytes(
    raw: bytes,
    content_type: str = "",
    *,
    request_id: int | str | None = None,
) -> dict[str, Any]:
    """Parse an MCP JSON-RPC 2.0 response from either application/json or text/event-stream."""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        raise ColabMcpError("empty MCP response body")

    ctype = (content_type or "").lower()
    is_sse = "text/event-stream" in ctype or (
        not text.startswith("{") and ("data:" in text or "event:" in text)
    )
    if not is_sse:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ColabMcpError(f"invalid MCP JSON response: {exc.msg}") from None
        if not isinstance(parsed, dict):
            raise ColabMcpError("expected JSON object from MCP endpoint")
        return parsed

    frames: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def flush_event() -> None:
        if not data_lines:
            return
        joined = "\n".join(data_lines).strip()
        data_lines.clear()
        if not joined or joined == "[DONE]":
            return
        try:
            obj = json.loads(joined)
        except json.JSONDecodeError:
            return
        if isinstance(obj, dict):
            frames.append(obj)

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            flush_event()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    flush_event()

    if not frames:
        raise ColabMcpError("no JSON-RPC data frames found in MCP SSE stream")
    if request_id is not None:
        for frame in reversed(frames):
            if frame.get("id") == request_id and ("result" in frame or "error" in frame):
                return frame
    for frame in reversed(frames):
        if "result" in frame or "error" in frame:
            return frame
    return frames[-1]


def resolve_default_gcloud_bin() -> str:
    found = shutil.which("gcloud")
    if found:
        return found
    for candidate in ("/home/inanna/.nix-profile/bin/gcloud", "/run/current-system/sw/bin/gcloud"):
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise ColabMcpError("gcloud executable not found on PATH or /home/inanna/.nix-profile/bin/gcloud")


def resolve_quota_project_id(explicit: str | None = None, adc_path: Path | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_proj = os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT", "").strip()
    if env_proj:
        return env_proj
    env_adc = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    target_adc = adc_path or (
        Path(env_adc) if env_adc else Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    )
    if target_adc.is_file():
        try:
            payload = json.loads(target_adc.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if isinstance(payload, dict) and str(payload.get("quota_project_id") or "").strip():
            return str(payload["quota_project_id"]).strip()
    raise ColabMcpError("unable to resolve X-Goog-User-Project from GOOGLE_CLOUD_QUOTA_PROJECT or ADC JSON")


def build_ssl_context() -> ssl.SSLContext:
    candidates = (
        os.environ.get("SSL_CERT_FILE", "").strip(),
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/ssl/certs/ca-bundle.crt",
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


class KeepAliveHttpPool:
    """Thread-safe HTTP/HTTPS keep-alive connection pool eliminating per-RPC TLS handshakes."""

    def __init__(self, url: str, ssl_context: ssl.SSLContext, *, max_idle_secs: float = 8.0) -> None:
        self._parsed = urlsplit(url)
        self._ssl_context = ssl_context
        self._max_idle_secs = max(0.0, float(max_idle_secs))
        self._lock = threading.Lock()
        self._idle: deque[tuple[http.client.HTTPConnection, float]] = deque()

    def close(self) -> None:
        with self._lock:
            conns = [c for c, _ in self._idle]
            self._idle.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def request(
        self,
        method: str,
        path: str | None = None,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | Iterable[tuple[str, str]] = (),
        timeout: float = 60.0,
    ) -> tuple[int, str, list[tuple[str, str]], bytes]:
        verb = method.upper()
        if path is None:
            target_path = self._parsed.path or "/"
            if self._parsed.query:
                target_path = f"{target_path}?{self._parsed.query}"
        else:
            target_path = path
        host = self._parsed.hostname or "colaboratory.googleapis.com"
        port = self._parsed.port
        is_https = self._parsed.scheme.lower() != "http"
        items = headers.items() if isinstance(headers, dict) else headers
        req_headers = {
            k: v for k, v in items if k.lower() not in ("connection", "content-length", "host")
        }
        req_headers["Connection"] = "keep-alive"
        payload = body or b""
        if payload or verb in ("POST", "PUT", "PATCH"):
            req_headers["Content-Length"] = str(len(payload))
            send_body: bytes | None = payload
        else:
            send_body = None

        for attempt in range(2):
            conn: http.client.HTTPConnection | None = None
            reused = False
            stale_to_close: list[http.client.HTTPConnection] = []
            now_mono = time.monotonic()
            with self._lock:
                while self._idle:
                    cand, ts = self._idle.pop()
                    if (now_mono - ts) <= self._max_idle_secs:
                        conn = cand
                        reused = True
                        break
                    stale_to_close.append(cand)
            for stale_conn in stale_to_close:
                try:
                    stale_conn.close()
                except Exception:
                    pass
            if conn is None:
                conn = (
                    http.client.HTTPSConnection(host, port, context=self._ssl_context, timeout=timeout)
                    if is_https
                    else http.client.HTTPConnection(host, port, timeout=timeout)
                )
            else:
                conn.timeout = timeout
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    sock.settimeout(timeout)
            try:
                conn.request(verb, target_path, body=send_body, headers=req_headers)
                resp = conn.getresponse()
                resp_headers = list(resp.getheaders())
                raw = resp.read()
                status = resp.status
                reason = resp.reason or ""
                if not resp.will_close:
                    with self._lock:
                        self._idle.append((conn, time.monotonic()))
                else:
                    conn.close()
                return status, reason, resp_headers, raw
            except BaseException as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                if reused and attempt == 0 and isinstance(exc, _STALE_KEEPALIVE_ERRORS):
                    continue
                raise
        raise AssertionError("unreachable")

    def post(self, payload: bytes, headers: dict[str, str], timeout: float) -> tuple[int, str, bytes]:
        status, _reason, resp_headers, raw = self.request(
            "POST", None, body=payload, headers=headers, timeout=timeout,
        )
        ctype = next((v for k, v in resp_headers if k.lower() == "content-type"), "")
        return status, ctype, raw
