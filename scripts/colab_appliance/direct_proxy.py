"""Direct `https://8080-<host>/_proxy/{port}{path}` data-plane client with token caching and latch fallback."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit

if __package__ in (None, ""):
    _SCRIPTS_DIR = Path(__file__).resolve().parents[1]
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from colab_appliance.mcp_client import ColabMcpClient, ColabMcpError
    from colab_appliance.mcp_wire import KeepAliveHttpPool, build_ssl_context, redact_secrets
else:
    from .mcp_client import ColabMcpClient, ColabMcpError
    from .mcp_wire import KeepAliveHttpPool, build_ssl_context, redact_secrets

PROXY_REFRESH_MARGIN_SECS = 120.0
_FRAC_SECS_RE = re.compile(r"(\.\d{6})\d+")
_BLOB_SHA256_PATH_RE = re.compile(r"^/blobs/[0-9a-fA-F]{64}$")
_PROXY_ONLY_STRIP_HEADERS: frozenset[str] = frozenset({
    "authorization", "cookie", "x-colab-runtime-proxy-token", "x-colab-tunnel", "x-goog-user-project",
})


def parse_rfc3339_epoch(raw: str) -> float | None:
    txt = raw.strip()
    if not txt:
        return None
    if txt.endswith(("Z", "z")):
        txt = txt[:-1] + "+00:00"
    txt = _FRAC_SECS_RE.sub(r"\1", txt)
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def is_worker_blob_404(
    method: str,
    clean_path: str,
    resp_headers: list[tuple[str, str]],
    resp_body: bytes,
) -> bool:
    """Distinguish a worker `/blobs/{sha}` cache miss from a Colab `/_proxy/` edge 404."""
    verb = method.upper()
    if not clean_path.startswith("/blobs/") or verb not in ("GET", "HEAD"):
        return False
    ctype = next((v for k, v in resp_headers if k.lower() == "content-type"), "").strip().lower()
    if "application/json" in ctype:
        if verb == "HEAD":
            return True
        try:
            parsed = json.loads(resp_body.decode("utf-8"))
        except Exception:
            return False
        return isinstance(parsed, dict) and "status" in parsed
    if verb == "HEAD" and ctype == "" and _BLOB_SHA256_PATH_RE.match(clean_path) is not None:
        return any("uvicorn" in v.lower() for k, v in resp_headers if k.lower() == "server")
    return False


class DirectRuntimeProxyClient:
    """Thread-safe `connectionInfo` cache and keep-alive `/_proxy/{remote_port}` data-plane forwarder."""

    def __init__(
        self,
        mcp_client: ColabMcpClient,
        *,
        runtime_name: str,
        remote_port: int,
        hop_by_hop_headers: frozenset[str],
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._mcp_client = mcp_client
        self.runtime_name = runtime_name.strip()
        self.remote_port = int(remote_port)
        self._strip_headers = hop_by_hop_headers | _PROXY_ONLY_STRIP_HEADERS
        self._clock_fn = clock_fn
        self._lock = threading.Lock()
        self.supported = bool(self.runtime_name)
        self._verified = False
        self._url: str | None = None
        self._token: str | None = None
        self._expires_epoch = 0.0
        self._pool: KeepAliveHttpPool | None = None

    def disable(self) -> None:
        with self._lock:
            self.supported = False
            pool = self._pool
            self._pool = None
            self._token = None
        if pool is not None:
            pool.close()

    def close(self) -> None:
        self.disable()

    def _get_target(self, *, invalidate_token: str | None = None) -> tuple[KeepAliveHttpPool, str] | None:
        with self._lock:
            if not self.supported:
                return None
            if invalidate_token is not None and self._token == invalidate_token:
                self._token = None
                self._expires_epoch = 0.0
            now = self._clock_fn()
            if (
                self._pool is not None
                and self._token
                and (now + PROXY_REFRESH_MARGIN_SECS) < self._expires_epoch
            ):
                return self._pool, self._token
            try:
                rt = self._mcp_client.get_runtime(self.runtime_name)
            except Exception:
                if not self._verified:
                    self.supported = False
                return None
            info = rt.get("connectionInfo") if isinstance(rt, dict) else None
            url = str(info.get("url") or "").strip().rstrip("/") if isinstance(info, dict) else ""
            tok = str(info.get("token") or "").strip() if isinstance(info, dict) else ""
            if not url or not tok:
                self.supported = False
                return None
            exp_epoch = parse_rfc3339_epoch(str(info.get("expireTime") or "")) or (now + 3600.0)
            if self._pool is None or self._url != url:
                old_pool = self._pool
                ssl_ctx = getattr(self._mcp_client, "ssl_context", None) or build_ssl_context()
                self._pool = KeepAliveHttpPool(url, ssl_ctx)
                self._url = url
                if old_pool is not None:
                    old_pool.close()
            self._token = tok
            self._expires_epoch = exp_epoch
            return self._pool, tok

    def forward(
        self,
        method: str,
        path_with_query: str,
        forwarded_headers: list[tuple[str, str]],
        raw_body: bytes,
        *,
        total_timeout_secs: float = 620.0,
        idempotent_slice_timeout_secs: float = 45.0,
    ) -> dict[str, Any] | None:
        target = self._get_target()
        if target is None:
            return None
        clean_path = urlsplit(path_with_query).path or "/"
        rel_path = path_with_query if path_with_query.startswith("/") else f"/{path_with_query}"
        proxy_path = f"/_proxy/{self.remote_port}{rel_path}"
        has_idempotency_key = any(
            k.lower() in ("idempotency-key", "x-portia-request-id") and v.strip()
            for k, v in forwarded_headers
        ) or method.upper() in ("GET", "HEAD")
        deadline = time.monotonic() + max(1.0, float(total_timeout_secs))

        auth_refreshes = 0
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise ColabMcpError("direct runtime proxy deadline exceeded", status="DEADLINE_EXCEEDED")
            attempt_timeout = min(rem, float(idempotent_slice_timeout_secs)) if has_idempotency_key else rem
            pool, proxy_tok = target
            req_headers = [(k, v) for k, v in forwarded_headers if k.lower() not in self._strip_headers]
            req_headers.append(("X-Colab-Runtime-Proxy-Token", proxy_tok))
            req_headers.append(("X-Colab-Tunnel", "Google"))
            try:
                status, reason, resp_headers, resp_body = pool.request(
                    method, proxy_path, body=raw_body, headers=req_headers, timeout=attempt_timeout,
                )
            except Exception as exc:
                is_timeout = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
                if is_timeout and has_idempotency_key and (deadline - time.monotonic()) > 1.0:
                    refreshed = self._get_target()
                    if refreshed is not None:
                        target = refreshed
                        continue
                if not self._verified:
                    self.disable()
                    return None
                msg = redact_secrets(f"{type(exc).__name__}: {exc}", (proxy_tok,))
                err_status = "DEADLINE_EXCEEDED" if is_timeout else None
                raise ColabMcpError(f"direct runtime proxy transport failure: {msg}", status=err_status) from None

            if status in (401, 403):
                if auth_refreshes == 0:
                    auth_refreshes += 1
                    refreshed = self._get_target(invalidate_token=proxy_tok)
                    if refreshed is not None:
                        target = refreshed
                        continue
                self.disable()
                return None

            if status == 404:
                if is_worker_blob_404(method, clean_path, resp_headers, resp_body):
                    self._verified = True
                    return {"status": status, "reason": reason, "headers": resp_headers, "raw_body": resp_body}
                if auth_refreshes == 0:
                    auth_refreshes += 1
                    refreshed = self._get_target(invalidate_token=proxy_tok)
                    if refreshed is not None:
                        target = refreshed
                        continue
                self.disable()
                return None

            self._verified = True
            return {"status": status, "reason": reason, "headers": resp_headers, "raw_body": resp_body}
