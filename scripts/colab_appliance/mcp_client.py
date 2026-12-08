"""Stdlib-only JSON-RPC 2.0 + SSE HTTPS client for https://colaboratory.googleapis.com/mcp."""
from __future__ import annotations

import json
from pathlib import Path
import ssl
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request
import uuid

if __package__ in (None, ""):
    _SCRIPTS_DIR = Path(__file__).resolve().parents[1]
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from colab_appliance.mcp_wire import (
        DEFAULT_COLAB_MCP_URL,
        DEFAULT_GPU_ACCELERATORS,
        DEFAULT_TOKEN_TTL_SECS,
        ColabMcpError,
        ExecutionFailureError,
        KeepAliveHttpPool,
        build_ssl_context,
        detect_status,
        normalize_runtime_name,
        parse_mcp_response_bytes,
        redact_secrets,
        resolve_default_gcloud_bin,
        resolve_quota_project_id,
    )
else:
    from .mcp_wire import (
        DEFAULT_COLAB_MCP_URL,
        DEFAULT_GPU_ACCELERATORS,
        DEFAULT_TOKEN_TTL_SECS,
        ColabMcpError,
        ExecutionFailureError,
        KeepAliveHttpPool,
        build_ssl_context,
        detect_status,
        normalize_runtime_name,
        parse_mcp_response_bytes,
        redact_secrets,
        resolve_default_gcloud_bin,
        resolve_quota_project_id,
    )

__all__ = [
    "ColabMcpClient",
    "ColabMcpError",
    "DEFAULT_COLAB_MCP_URL",
    "DEFAULT_GPU_ACCELERATORS",
    "DEFAULT_TOKEN_TTL_SECS",
    "ExecutionFailureError",
    "parse_mcp_response_bytes",
]


class ColabMcpClient:
    """Thread-safe stateless HTTPS MCP client for Google Colab runtimes and kernel sessions."""

    def __init__(
        self,
        *,
        mcp_url: str = DEFAULT_COLAB_MCP_URL,
        quota_project_id: str | None = None,
        adc_path: Path | None = None,
        token_provider: Callable[[], str] | None = None,
        token_ttl_secs: float = DEFAULT_TOKEN_TTL_SECS,
        http_timeout_secs: float = 630.0,
        ssl_context: ssl.SSLContext | None = None,
        opener: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.mcp_url = mcp_url.strip()
        self.quota_project_id = resolve_quota_project_id(quota_project_id, adc_path)
        self._token_provider = token_provider
        self._token_ttl_secs = max(1.0, float(token_ttl_secs))
        self._http_timeout_secs = float(http_timeout_secs)
        self._ssl_context = ssl_context or build_ssl_context()
        self._opener = opener
        self._sleep = sleep_fn
        self._pool = KeepAliveHttpPool(self.mcp_url, self._ssl_context)

        self._auth_lock = threading.Lock()
        self._cached_token: str | None = None
        self._token_expires_monotonic: float = 0.0
        self._rpc_id_lock = threading.Lock()
        self._next_rpc_id = 1
        self._session_locks_guard = threading.Lock()
        self._session_locks: dict[str, threading.Lock] = {}

    def _fetch_fresh_token(self) -> str:
        if self._token_provider is not None:
            token = (self._token_provider() or "").strip()
        else:
            gcloud_bin = resolve_default_gcloud_bin()
            try:
                proc = subprocess.run(
                    [gcloud_bin, "auth", "application-default", "print-access-token"],
                    check=True, capture_output=True, text=True, timeout=20.0,
                )
            except subprocess.CalledProcessError as exc:
                err = redact_secrets((exc.stderr or exc.stdout or "gcloud auth failed").strip())
                raise ColabMcpError(f"failed fetching ADC access token: {err}") from None
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ColabMcpError(f"failed invoking gcloud for ADC token: {type(exc).__name__}") from None
            token = proc.stdout.strip()
        if not token:
            raise ColabMcpError("ADC access token provider returned an empty token")
        return token

    def _get_access_token(self, *, invalidate_token: str | None = None) -> str:
        now = time.monotonic()
        with self._auth_lock:
            if invalidate_token is not None and self._cached_token == invalidate_token:
                self._cached_token = None
                self._token_expires_monotonic = 0.0
            if self._cached_token and now < self._token_expires_monotonic:
                return self._cached_token
            token = self._fetch_fresh_token()
            self._cached_token = token
            self._token_expires_monotonic = time.monotonic() + self._token_ttl_secs
            return token

    def _session_lock(self, session_name: str) -> threading.Lock:
        with self._session_locks_guard:
            return self._session_locks.setdefault(session_name, threading.Lock())

    def close(self) -> None:
        self._pool.close()

    @property
    def ssl_context(self) -> ssl.SSLContext:
        return self._ssl_context

    def _alloc_rpc_id(self) -> int:
        with self._rpc_id_lock:
            rid = self._next_rpc_id
            self._next_rpc_id += 1
            return rid

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_secs: float | None = None,
    ) -> dict[str, Any]:
        rpc_id = self._alloc_rpc_id()
        payload = json.dumps({
            "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments or {}},
        }).encode("utf-8")
        eff_timeout = self._http_timeout_secs if timeout_secs is None else float(timeout_secs)

        token = self._get_access_token()
        for attempt in range(2):
            headers = {
                "Authorization": f"Bearer {token}",
                "X-Goog-User-Project": self.quota_project_id,
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            }
            try:
                if self._opener is not None:
                    req = urllib.request.Request(self.mcp_url, data=payload, headers=headers, method="POST")
                    with self._opener(req, context=self._ssl_context, timeout=eff_timeout) as resp:
                        ctype = resp.headers.get("Content-Type", "") if getattr(resp, "headers", None) else ""
                        raw = resp.read()
                else:
                    code, ctype, raw = self._pool.post(payload, headers, eff_timeout)
                    if code >= 400:
                        if code == 401 and attempt == 0:
                            token = self._get_access_token(invalidate_token=token)
                            continue
                        err_text = redact_secrets(raw.decode("utf-8", errors="replace").strip(), (token,))
                        status = detect_status(err_text, http_status=code)
                        raise ColabMcpError(
                            f"MCP {tool_name} HTTP {code} ({status or 'HTTP_ERROR'}): {err_text[:400]}",
                            status=status, http_status=code,
                        )
                envelope = parse_mcp_response_bytes(raw, ctype, request_id=rpc_id)
                return self._unwrap_envelope(tool_name, envelope, secrets=(token,))
            except urllib.error.HTTPError as exc:
                code = exc.code
                try:
                    err_bytes = exc.read()
                except Exception:
                    err_bytes = b""
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass
                if code == 401 and attempt == 0:
                    token = self._get_access_token(invalidate_token=token)
                    continue
                err_text = redact_secrets(err_bytes.decode("utf-8", errors="replace").strip(), (token,))
                status = detect_status(err_text, http_status=code)
                raise ColabMcpError(
                    f"MCP {tool_name} HTTP {code} ({status or 'HTTP_ERROR'}): {err_text[:400]}",
                    status=status, http_status=code,
                ) from None
            except ColabMcpError:
                raise
            except Exception as exc:
                msg = redact_secrets(f"{type(exc).__name__}: {exc}", (token,))
                status = "DEADLINE_EXCEEDED" if isinstance(exc, TimeoutError) else detect_status(msg)
                raise ColabMcpError(f"MCP {tool_name} transport failure: {msg}", status=status) from None
        raise ColabMcpError(f"MCP {tool_name} authentication failed after token refresh", status="UNAUTHENTICATED")

    def _unwrap_envelope(self, tool_name: str, envelope: dict[str, Any], *, secrets: Sequence[str] = ()) -> dict[str, Any]:
        if "error" in envelope and envelope["error"] is not None:
            err = envelope["error"]
            rpc_code = err.get("code") if isinstance(err, dict) else None
            clean_msg = redact_secrets(json.dumps(err) if isinstance(err, dict) else str(err), secrets)
            status = detect_status(clean_msg)
            raise ColabMcpError(
                f"MCP {tool_name} RPC error ({status or rpc_code}): {clean_msg}",
                status=status, rpc_code=rpc_code if isinstance(rpc_code, int) else None,
            )

        result = envelope.get("result")
        if not isinstance(result, dict):
            raise ColabMcpError(f"MCP {tool_name} missing result object")

        if result.get("isError"):
            parts = [
                item["text"] for item in (result.get("content") or ())
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ]
            if not parts and result.get("structuredContent"):
                parts.append(json.dumps(result["structuredContent"]))
            clean_msg = redact_secrets("\n".join(parts).strip() or "tool returned isError=true", secrets)
            status = detect_status(clean_msg)
            raise ColabMcpError(f"MCP {tool_name} failed ({status or 'TOOL_ERROR'}): {clean_msg}", status=status)

        if isinstance(result.get("structuredContent"), dict):
            return result["structuredContent"]

        for item in result.get("content") or ():
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                txt = item["text"].strip()
                if not txt:
                    return {}
                try:
                    parsed = json.loads(txt)
                except json.JSONDecodeError:
                    return {"text": txt}
                return parsed if isinstance(parsed, dict) else {"value": parsed}
        return {}

    def _call_idempotent(self, tool_name: str, arguments: dict[str, Any], *, retries: int = 4) -> dict[str, Any]:
        for attempt in range(max(1, retries + 1)):
            try:
                return self.call_tool(tool_name, arguments)
            except ColabMcpError as exc:
                if exc.status in ("UNAVAILABLE", "DEADLINE_EXCEEDED") and attempt < retries:
                    self._sleep(min(4.0, 0.5 * (2 ** attempt)))
                    continue
                raise
        raise AssertionError("unreachable")

    def list_runtime_specs(self) -> list[dict[str, Any]]:
        specs = self._call_idempotent("list_runtime_specs", {}).get("runtimeSpecs")
        return list(specs) if isinstance(specs, list) else []

    def list_runtimes(self) -> list[dict[str, Any]]:
        runtimes = self._call_idempotent("list_runtimes", {}).get("runtimes")
        return list(runtimes) if isinstance(runtimes, list) else []

    def get_runtime(self, name: str) -> dict[str, Any]:
        return self._call_idempotent("get_runtime", {"name": normalize_runtime_name(name)})

    def create_runtime(
        self,
        runtime_id: str | None = None,
        accelerators: Sequence[str] = DEFAULT_GPU_ACCELERATORS,
        variant: str = "VARIANT_GPU",
        shape: str = "SHAPE_STANDARD",
        *,
        deadline_retries: int = 6,
    ) -> dict[str, Any]:
        clean_id = runtime_id.strip() if runtime_id and runtime_id.strip() else None
        target_name = f"runtimes/{clean_id}" if clean_id else None
        if target_name is not None:
            for rt in self.list_runtimes():
                if rt.get("name") == target_name:
                    return rt

        req_accels = tuple(accelerators) if accelerators else (
            ("NONE",) if variant == "VARIANT_CPU" else DEFAULT_GPU_ACCELERATORS
        )
        if variant == "VARIANT_CPU" and req_accels == DEFAULT_GPU_ACCELERATORS:
            req_accels = ("NONE",)

        specs = self.list_runtime_specs()
        eligible: dict[str, list[str]] = {}
        for entry in specs:
            key = entry.get("key") if isinstance(entry, dict) and entry.get("eligible") else None
            if isinstance(key, dict) and key.get("variant") == variant:
                acc, shp = str(key.get("accelerator") or ""), str(key.get("shape") or "")
                if acc and shp:
                    eligible.setdefault(acc, []).append(shp)

        candidates: list[tuple[str, str]] = []
        for acc in req_accels:
            if not specs:
                candidates.append((acc, shape))
            elif acc in eligible:
                acc_shapes = eligible[acc]
                if shape in acc_shapes:
                    candidates.append((acc, shape))
                for alt_shape in acc_shapes:
                    if alt_shape != shape and (acc, alt_shape) not in candidates:
                        candidates.append((acc, alt_shape))

        if not candidates:
            raise ColabMcpError(
                f"no eligible Colab runtime specs for variant={variant} accelerators={list(req_accels)}",
                status="FAILED_PRECONDITION",
            )

        last_err: ColabMcpError | None = None
        for acc, eff_shape in candidates:
            args: dict[str, Any] = {
                "requestId": str(uuid.uuid4()),
                "runtime": {"runtimeSpec": {"variant": variant, "accelerator": acc, "shape": eff_shape}},
            }
            if clean_id is not None:
                args["runtimeId"] = clean_id
            for attempt in range(max(1, deadline_retries + 1)):
                try:
                    return self.call_tool("create_runtime", args)
                except ColabMcpError as exc:
                    if exc.status == "RESOURCE_EXHAUSTED":
                        raise
                    if exc.status == "ALREADY_EXISTS" and target_name is not None:
                        return self.get_runtime(target_name)
                    if exc.status == "DEADLINE_EXCEEDED" and attempt < deadline_retries:
                        continue
                    if exc.status == "FAILED_PRECONDITION":
                        last_err = exc
                        break
                    raise
        assert last_err is not None
        raise last_err

    def create_session(self, runtime_name: str, session_id: str) -> dict[str, Any]:
        clean_sid = session_id.strip()
        if not clean_sid:
            raise ValueError("session_id must be non-empty")
        parent = normalize_runtime_name(runtime_name)
        try:
            return self._call_idempotent(
                "create_session",
                {"parent": parent, "sessionId": clean_sid},
            )
        except ColabMcpError as exc:
            if exc.status == "ALREADY_EXISTS":
                return {"name": f"{parent}/sessions/{clean_sid}"}
            raise

    def delete_session(self, session_name: str) -> dict[str, Any]:
        return self._call_idempotent("delete_session", {"name": session_name.strip()})

    def execute_code(
        self,
        code: str,
        *,
        session_name: str,
        execution_id: str | None = None,
        deadline_retries: int = 3,
        rate_limit_retries: int = 8,
        raise_on_error: bool = False,
    ) -> dict[str, Any]:
        clean_session = session_name.strip()
        if not clean_session:
            raise ValueError("session_name must be non-empty")
        exec_uuid = (execution_id or "").strip() or str(uuid.uuid4())
        args = {"code": code, "session": clean_session, "executionId": exec_uuid}

        with self._session_lock(clean_session):
            dl_attempts = 0
            rl_attempts = 0
            while True:
                try:
                    res = self.call_tool("execute_code", args)
                    break
                except ColabMcpError as exc:
                    if exc.status == "RESOURCE_EXHAUSTED" and rl_attempts < rate_limit_retries:
                        # Colab MCP enforces a per-minute sliding window on `Execute Code requests`;
                        # per Google's tool contract, `RESOURCE_EXHAUSTED` means the code did not run.
                        delay = min(20.0, 2.0 * (2 ** rl_attempts))
                        rl_attempts += 1
                        self._sleep(delay)
                        continue
                    if exc.status in ("DEADLINE_EXCEEDED", "UNAVAILABLE") and dl_attempts < deadline_retries:
                        dl_attempts += 1
                        self._sleep(min(1.0, 0.2 * dl_attempts))
                        continue
                    raise

        if raise_on_error and isinstance(res.get("executionError"), dict):
            err_obj = res["executionError"]
            tb = "\n".join(err_obj.get("traceback") or ())
            detail = f"{err_obj.get('name', 'ExecutionError')}: {err_obj.get('value', '')}\n{tb}".strip()
            raise ExecutionFailureError(detail, error_payload=err_obj)
        return res

    def delete_runtime(self, name: str, allow_missing: bool = True) -> dict[str, Any]:
        norm = normalize_runtime_name(name)
        res = self._call_idempotent("delete_runtime", {"name": norm, "allowMissing": bool(allow_missing)})
        prefix = f"{norm}/sessions/"
        with self._session_locks_guard:
            for key in [k for k in self._session_locks if k.startswith(prefix)]:
                self._session_locks.pop(key, None)
        return res
