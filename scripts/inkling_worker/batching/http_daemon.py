"""Resident `FastAPI` + `uvicorn` HTTP JSON-RPC 2.0, content-addressable `/blobs/{sha256}` CAS,
`Idempotency-Key` in-flight coalescing, `/cancel/{slot_prefix}` mid-decode abort, `/lab/*` GPU routes,
cross-episode `[B, 1, D]` continuous batching, and dead-man idle/wall watchdog."""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Generator
from concurrent.futures import Future as ThreadFuture
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from http import HTTPStatus
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any

from cachetools import TTLCache
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

from worker_common.banks import _normalize_kv_slot_id

from .blob_store import BlobDigestMismatchError, BlobNotFoundError, BlobStore, validate_sha256_hex
from .lab_routes import mount_lab_routes
from .step_batcher import BatchStepCursor, BatchStepResult

DEFAULT_INKLING_HTTP_PORT: int = 18880
MAX_HTTP_BODY_BYTES: int = 16 * 1024 * 1024
IDEMPOTENCY_TTL_SECS: float = 600.0
IDEMPOTENCY_CACHE_MAXSIZE: int = 2048


class DaemonBusyError(RuntimeError):
    """Raised when an exclusive mutation (`reload_cartridge_bundle` or `/lab/*`) collides with active work."""


class _OwnerTrackingLock:
    """Thin wrapper around `threading.Lock` tracking current owner thread for safe inter-chunk yields."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner_ident: int | None = None

    def acquire(self, blocking: bool = True, timeout: float = -1.0) -> bool:
        ok = self._lock.acquire(blocking, timeout) if timeout >= 0.0 else self._lock.acquire(blocking)
        if ok:
            self._owner_ident = threading.get_ident()
        return ok

    def release(self) -> None:
        self._owner_ident = None
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def is_owned_by_current_thread(self) -> bool:
        return self._owner_ident == threading.get_ident()

    def __enter__(self) -> _OwnerTrackingLock:
        self.acquire()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


class _NoSignalUvicornServer(uvicorn.Server):
    """`uvicorn.Server` subclass leaving process signal handlers to caller / `tini`."""

    def install_signal_handlers(self) -> None:
        return


@dataclass(slots=True)
class _QueuedSpanRequest:
    req: dict[str, Any]
    slot_id: str
    future: ThreadFuture[dict[str, Any]]


@dataclass(slots=True)
class _ActiveSpanCoroutine:
    item: _QueuedSpanRequest
    coro: Generator[BatchStepCursor, BatchStepResult, dict[str, Any]]
    demand: BatchStepCursor


def _resolve_deflated_siblings_slot(req: dict[str, Any]) -> str:
    inner = req["request"] if isinstance(req.get("request"), dict) else req
    base_turn = inner.get("base_turn") if isinstance(inner.get("base_turn"), dict) else {}
    raw_slot = (
        base_turn.get("kv_slot")
        if base_turn.get("kv_slot") is not None
        else (inner.get("kv_slot") if inner.get("kv_slot") is not None else req.get("kv_slot"))
    )
    return _normalize_kv_slot_id(raw_slot)


def _touched_slots_for_non_span_op(req: dict[str, Any]) -> set[str]:
    op = req.get("op")
    if op == "runtime_metadata":
        return set()
    if op == "generate_deflated_siblings":
        return {_resolve_deflated_siblings_slot(req)}
    if op == "clone_kv_slot":
        slots = {_normalize_kv_slot_id(req.get("src_kv_slot"))}
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is not None and str(raw_dst).strip():
            slots.add(_normalize_kv_slot_id(raw_dst))
        return slots
    if op == "probe_patchscopes_passes":
        raw_slot = req.get("kv_slot")
        if raw_slot is not None and str(raw_slot).strip():
            return {_normalize_kv_slot_id(raw_slot)}
        return set()
    if op in (
        "reset_session",
        "reset_task_state",
        "begin_task",
        "prefill",
        "sample_token",
        "consume_token",
        "replay_from_snapshot",
        "splice_kv_slot",
        "capture_visit48_sidecar",
        "drop_kv_slot",
    ):
        return {_normalize_kv_slot_id(req.get("kv_slot"))}
    return set()


def _is_error_worker_reply(status_code: int, resp_obj: Any) -> bool:
    if not (200 <= status_code < 300):
        return True
    if isinstance(resp_obj, dict):
        if resp_obj.get("status") == "error":
            return True
        if "error" in resp_obj and resp_obj.get("jsonrpc") == "2.0":
            return True
    return False


def _dispatch_jsonrpc_or_worker_payload(
    engine: Any,
    lock: Any,
    handler_fn: Any,
    payload: Any,
    *,
    daemon: InklingHttpDaemon | None = None,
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
            _, item_resp = _dispatch_jsonrpc_or_worker_payload(
                engine, lock, handler_fn, entry, daemon=daemon
            )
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
            if daemon is not None:
                result = daemon.execute_worker_request(worker_req)
            else:
                with lock:
                    result = handler_fn(engine, worker_req)
        except DaemonBusyError as exc:
            return int(HTTPStatus.OK), {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32009, "message": str(exc)},
            }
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
        if daemon is not None:
            resp = daemon.execute_worker_request(payload)
        else:
            with lock:
                resp = handler_fn(engine, payload)
    except DaemonBusyError as exc:
        return int(HTTPStatus.CONFLICT), {"status": "error", "message": str(exc)}
    except BlobNotFoundError as exc:
        return int(HTTPStatus.NOT_FOUND), {"status": "error", "message": str(exc)}
    except Exception as exc:  # noqa: BLE001
        resp = {"status": "error", "message": str(exc)}
    return int(HTTPStatus.OK), resp


class InklingHttpDaemon:
    """Async `FastAPI` + `uvicorn` HTTP wrapper around `LiveInkling2LoopEngine` with CAS `/blobs`,
    `Idempotency-Key` coalescing, `/cancel/{slot_prefix}`, `/lab/*` routes, and `[B, 1, D]` batching."""

    def __init__(
        self,
        engine: Any,
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_INKLING_HTTP_PORT,
        coalesce_window_s: float = 0.008,
        coalesce_target_batch: int = 8,
        blob_store: BlobStore | None = None,
        blob_dir: Path | str | None = None,
        idle_shutdown_secs: float = 0.0,
        max_wall_secs: float = 0.0,
    ) -> None:
        from ..engine import handle_inkling_worker_request

        self.engine = engine
        self.host = str(host)
        self.requested_port = int(port)
        self.lock = _OwnerTrackingLock()
        self._handler_fn = handle_inkling_worker_request
        self.coalesce_window_s = max(0.0, float(coalesce_window_s))
        self.coalesce_target_batch = max(1, int(coalesce_target_batch))
        self.idle_shutdown_secs = max(0.0, float(idle_shutdown_secs))
        self.max_wall_secs = max(0.0, float(max_wall_secs))

        if blob_store is not None:
            self.blob_store = blob_store
        elif blob_dir is not None:
            self.blob_store = BlobStore(blob_dir)
        elif isinstance(getattr(engine, "blob_store", None), BlobStore):
            self.blob_store = engine.blob_store
        else:
            self.blob_store = BlobStore()
        self.engine.blob_store = self.blob_store

        self._sched_cond = threading.Condition()
        self._pending_spans: deque[_QueuedSpanRequest] = deque()
        self._active_slot_ids: set[str] = set()
        self._cancelled_slot_ids: set[str] = set()
        self._cancelled_prefixes: set[str] = set()
        self._lab_active: bool = False
        self._stop_scheduler = False
        self._closed = False
        self._max_scheduler_batch_size = 0
        self._active_decode_coro_count: int = 0
        self._decode_tick_epoch: int = 0
        self._prefill_yield_waiters: int = 0
        self.interleaved_prefill_yields: int = 0

        self._completed_replies: TTLCache[str, tuple[int, Any]] = TTLCache(
            maxsize=IDEMPOTENCY_CACHE_MAXSIZE,
            ttl=IDEMPOTENCY_TTL_SECS,
        )
        self._inflight_requests: dict[str, asyncio.Future[tuple[int, Any]]] = {}
        self._http_inflight_count: int = 0

        now_mono = time.monotonic()
        self._boot_monotonic: float = now_mono
        self._last_activity_monotonic: float = now_mono
        self.draining: bool = False
        self.watchdog_triggered_reason: str | None = None

        self._sched_thread: threading.Thread | None = None
        self.engine._slot_cancel_checker = self.is_slot_cancelled
        self.engine._inter_chunk_yield_hook = self._yield_between_prefill_chunks

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        with suppress(OSError):
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            self._sock.bind((self.host, self.requested_port))
            self._sock.listen(2048)
            self._sock.setblocking(False)
            self._bound_port = int(self._sock.getsockname()[1])
        except BaseException:
            self._sock.close()
            raise

        self.app = self._build_fastapi_app()
        uv_cfg = uvicorn.Config(
            self.app,
            host=self.host,
            port=self._bound_port,
            log_level="error",
            access_log=False,
            lifespan="on",
            timeout_keep_alive=65,
        )
        self._uvicorn_server = _NoSignalUvicornServer(uv_cfg)
        self._thread: threading.Thread | None = None
        self._sched_thread = threading.Thread(
            target=self._scheduler_loop,
            name="inkling-http-continuous-batcher",
            daemon=True,
        )
        self._sched_thread.start()

    @property
    def port(self) -> int:
        return int(self._bound_port)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/rpc"

    @property
    def max_observed_batch_size(self) -> int:
        sb_max = int(getattr(getattr(self.engine, "step_batcher", None), "max_observed_batch_size", 0))
        return max(self._max_scheduler_batch_size, sb_max)

    def touch_activity(self) -> None:
        self._last_activity_monotonic = time.monotonic()

    def touch_heartbeat(self) -> dict[str, Any]:
        """Refresh active lease timestamp (`POST /lease/heartbeat`) and clear idle-only soft-drain."""
        now = time.monotonic()
        self._last_activity_monotonic = now
        wall_expired = self.max_wall_secs > 0.0 and (now - self._boot_monotonic) >= self.max_wall_secs
        if self.draining and not wall_expired:
            self.draining = False
        return {
            "status": "ok",
            "draining": bool(self.draining),
            "uptime_secs": round(now - self._boot_monotonic, 3),
            "idle_secs": 0.0,
            "idle_shutdown_secs": float(self.idle_shutdown_secs),
            "max_wall_secs": float(self.max_wall_secs),
            "non_empty_kv_slots": len(self._non_empty_kv_slot_ids()),
        }

    def _non_empty_kv_slot_ids(self) -> list[str]:
        """Return slot IDs currently holding non-empty episode KV/token state."""
        raw_slots = getattr(self.engine, "_kv_slots", {})
        if not isinstance(raw_slots, dict):
            return []
        non_empty: list[str] = []
        for sid, st in list(raw_slots.items()):
            has_tokens = bool(getattr(st, "session_token_ids", ()))
            cache_obj = getattr(st, "cache", None)
            has_kv = False
            if cache_obj is not None and hasattr(cache_obj, "get_seq_length"):
                with suppress(Exception):
                    has_kv = int(cache_obj.get_seq_length()) > 0
            if has_tokens or has_kv:
                non_empty.append(str(sid))
        return non_empty

    def _has_non_empty_kv_slots(self) -> bool:
        return bool(self._non_empty_kv_slot_ids())

    def is_slot_cancelled(self, slot_id: str) -> bool:
        with self._sched_cond:
            if slot_id in self._cancelled_slot_ids:
                return True
            return any(slot_id.startswith(pfx) for pfx in self._cancelled_prefixes)

    def try_acquire_lab_exclusive(self, *, allow_warm_kv_slots: bool = False) -> bool:
        with self._sched_cond:
            if self._active_slot_ids or self._pending_spans or self._lab_active:
                return False
            if not allow_warm_kv_slots and self._has_non_empty_kv_slots():
                return False
            self._lab_active = True
            return True

    def release_lab_exclusive(self) -> None:
        with self._sched_cond:
            self._lab_active = False
            self._sched_cond.notify_all()

    def _yield_between_prefill_chunks(self, _slot_id: str) -> None:
        """Yield `self.lock` between `512`-token prefill chunks when admissible `StepBatcher` decode
        work is queued or active on other slots, keeping `_slot_id` protected in `_active_slot_ids`."""
        if not self.lock.is_owned_by_current_thread():
            return
        if self._sched_thread is not None and threading.get_ident() == self._sched_thread.ident:
            return
        with self._sched_cond:
            has_admissible_decode = self._active_decode_coro_count > 0 or any(
                q.slot_id not in self._active_slot_ids for q in self._pending_spans
            )
            if self._stop_scheduler or self._lab_active or not has_admissible_decode:
                return
            prev_epoch = self._decode_tick_epoch
            self.interleaved_prefill_yields += 1
            self._prefill_yield_waiters += 1
            self._sched_cond.notify_all()

        self.lock.release()
        try:
            with self._sched_cond:
                self._sched_cond.notify_all()
                self._sched_cond.wait_for(
                    lambda: (
                        self._decode_tick_epoch > prev_epoch
                        or self._stop_scheduler
                        or self._lab_active
                        or (
                            self._active_decode_coro_count == 0
                            and not any(q.slot_id not in self._active_slot_ids for q in self._pending_spans)
                        )
                    ),
                    timeout=0.05,
                )
        finally:
            with self._sched_cond:
                self._prefill_yield_waiters = max(0, self._prefill_yield_waiters - 1)
            self.lock.acquire()

    def _is_busy(self) -> bool:
        if self._http_inflight_count > 0 or bool(self._inflight_requests):
            return True
        with self._sched_cond:
            return bool(self._active_slot_ids or self._pending_spans or self._lab_active)

    def _trigger_runpod_self_terminate_if_configured(self) -> None:
        if os.environ.get("PORTIA_SELF_TERMINATE_RUNPOD", "").strip() != "1":
            return
        pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
        if not pod_id or shutil.which("runpodctl") is None:
            return
        with suppress(Exception):
            subprocess.run(["runpodctl", "pod", "remove", pod_id], check=False, timeout=15.0)

    async def _watchdog_loop(self) -> None:
        positive = [t for t in (self.idle_shutdown_secs, self.max_wall_secs) if t > 0.0]
        if not positive:
            return
        poll_interval = max(0.05, min(1.0, min(positive) / 4.0))
        logged_draining_reason: str | None = None
        while not self._uvicorn_server.should_exit and not self._closed:
            await asyncio.sleep(poll_interval)
            now = time.monotonic()
            busy = self._is_busy()
            if busy:
                self._last_activity_monotonic = now
            wall_expired = self.max_wall_secs > 0.0 and (now - self._boot_monotonic) >= self.max_wall_secs
            idle_expired = (
                self.idle_shutdown_secs > 0.0
                and not busy
                and (now - self._last_activity_monotonic) >= self.idle_shutdown_secs
            )
            if not (wall_expired or idle_expired):
                if self.draining and not wall_expired:
                    self.draining = False
                    logged_draining_reason = None
                continue

            reason = "max_wall_secs" if wall_expired else "idle_shutdown_secs"
            self.draining = True
            has_warm_slots = self._has_non_empty_kv_slots()
            if busy or has_warm_slots:
                if logged_draining_reason != reason:
                    logged_draining_reason = reason
                    drain_msg = {
                        "status": "watchdog_draining",
                        "draining": True,
                        "reason": reason,
                        "uptime_secs": round(now - self._boot_monotonic, 3),
                        "idle_secs": round(now - self._last_activity_monotonic, 3),
                        "non_empty_kv_slots": len(self._non_empty_kv_slot_ids()),
                    }
                    sys.stderr.write(json.dumps(drain_msg) + "\n")
                    sys.stderr.flush()
                continue

            self.watchdog_triggered_reason = reason
            msg = {
                "status": "watchdog_shutdown",
                "draining": True,
                "reason": reason,
                "uptime_secs": round(now - self._boot_monotonic, 3),
                "idle_secs": round(now - self._last_activity_monotonic, 3),
            }
            sys.stderr.write(json.dumps(msg) + "\n")
            sys.stderr.flush()
            await asyncio.to_thread(self._trigger_runpod_self_terminate_if_configured)
            self._uvicorn_server.should_exit = True
            return

    def _build_health_payload(self) -> dict[str, Any]:
        with self._sched_cond:
            in_sched = len(self._active_slot_ids) + len(self._pending_spans)
        with self.lock:
            avail = sorted(b for b in getattr(self.engine, "available_banks", []) if b != "Base")
            prov = dict(getattr(self.engine, "runtime_provenance", {}))
            raw_slots = getattr(self.engine, "_kv_slots", {})
            active_kv_slots = sum(
                1
                for sid, st in raw_slots.items()
                if getattr(st, "cache", None) is not None or bool(getattr(st, "session_token_ids", ())) or sid != "default"
            )
            non_empty_kv_slots = len(self._non_empty_kv_slot_ids())
        inflight = max(len(self._inflight_requests), self._http_inflight_count, in_sched)
        return {
            "status": "ok",
            "draining": bool(self.draining),
            "provenance": prov,
            "available_banks": avail,
            "active_slots": int(active_kv_slots),
            "active_kv_slots": int(active_kv_slots),
            "non_empty_kv_slots": int(non_empty_kv_slots),
            "inflight_requests": int(inflight),
            "blob_bytes": int(self.blob_store.total_bytes),
            "blob_store_bytes": int(self.blob_store.total_bytes),
        }

    def _cancel_prefix_sync(self, slot_prefix: str) -> list[str]:
        pfx = slot_prefix.strip()
        if not pfx:
            raise ValueError("slot_prefix must be non-empty")

        aborted: set[str] = set()
        with self._sched_cond:
            kept: deque[_QueuedSpanRequest] = deque()
            while self._pending_spans:
                q_item = self._pending_spans.popleft()
                if q_item.slot_id.startswith(pfx):
                    if not q_item.future.done():
                        q_item.future.set_exception(RuntimeError(f"Cancelled kv_slot {q_item.slot_id}"))
                    aborted.add(q_item.slot_id)
                else:
                    kept.append(q_item)
            self._pending_spans = kept

            matching_active = {sid for sid in self._active_slot_ids if sid.startswith(pfx)}
            if matching_active:
                self._cancelled_slot_ids.update(matching_active)
                self._cancelled_prefixes.add(pfx)
                aborted.update(matching_active)
                self._sched_cond.notify_all()

                deadline = time.monotonic() + 10.0
                while (
                    any(sid.startswith(pfx) for sid in self._active_slot_ids)
                    and not self._stop_scheduler
                ):
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._sched_cond.wait(timeout=min(0.05, rem))

        dropped: list[str] = []
        with self.lock:
            if hasattr(self.engine, "drop_kv_slots_prefix"):
                dropped = list(self.engine.drop_kv_slots_prefix(pfx))

        with self._sched_cond:
            self._cancelled_prefixes.discard(pfx)
            for sid in list(self._cancelled_slot_ids):
                if sid.startswith(pfx):
                    self._cancelled_slot_ids.discard(sid)
            self._sched_cond.notify_all()

        return sorted((aborted | set(dropped)) - {"default"} if pfx != "default" else (aborted | set(dropped)))

    def _build_fastapi_app(self) -> FastAPI:
        daemon_ref = self

        @asynccontextmanager
        async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
            wd_task = asyncio.create_task(daemon_ref._watchdog_loop())
            try:
                yield
            finally:
                wd_task.cancel()
                with suppress(asyncio.CancelledError):
                    await wd_task

        app = FastAPI(title="portia-inkling-worker", lifespan=_lifespan, docs_url=None, redoc_url=None)

        @app.get("/")
        @app.get("/health")
        @app.get("/v1/health")
        @app.get("/rpc")
        @app.get("/v1/rpc")
        async def get_health() -> JSONResponse:
            payload = await asyncio.to_thread(daemon_ref._build_health_payload)
            return JSONResponse(payload, status_code=int(HTTPStatus.OK))

        @app.post("/lease/heartbeat")
        @app.post("/v1/lease/heartbeat")
        async def post_lease_heartbeat() -> JSONResponse:
            payload = await asyncio.to_thread(daemon_ref.touch_heartbeat)
            return JSONResponse(payload, status_code=int(HTTPStatus.OK))

        @app.head("/blobs/{sha256}")
        async def head_blob(sha256: str) -> Response:
            daemon_ref.touch_activity()
            try:
                hit = daemon_ref.blob_store.head(sha256)
            except ValueError as exc:
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            if hit is None:
                return Response(status_code=int(HTTPStatus.NOT_FOUND))
            _, size_bytes = hit
            return Response(
                status_code=int(HTTPStatus.OK),
                headers={"Content-Length": str(size_bytes), "ETag": f'"{sha256}"'},
            )

        @app.put("/blobs/{sha256}")
        async def put_blob(sha256: str, request: Request) -> JSONResponse:
            daemon_ref.touch_activity()
            try:
                validate_sha256_hex(sha256)
                size_bytes = await daemon_ref.blob_store.put_stream(sha256, request.stream())
            except (ValueError, BlobDigestMismatchError) as exc:
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            daemon_ref.touch_activity()
            return JSONResponse(
                {"status": "ok", "sha256": sha256, "size_bytes": size_bytes},
                status_code=int(HTTPStatus.OK),
            )

        @app.get("/blobs/{sha256}")
        async def get_blob(sha256: str) -> Response:
            daemon_ref.touch_activity()
            try:
                path = daemon_ref.blob_store.require_path(sha256)
            except ValueError as exc:
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            except BlobNotFoundError as exc:
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.NOT_FOUND),
                )
            return FileResponse(
                path,
                media_type="application/octet-stream",
                headers={"ETag": f'"{sha256}"'},
            )

        @app.delete("/blobs/{sha256}")
        async def delete_blob(sha256: str) -> JSONResponse:
            daemon_ref.touch_activity()
            try:
                deleted = daemon_ref.blob_store.delete(sha256)
            except ValueError as exc:
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            return JSONResponse(
                {
                    "status": "ok",
                    "deleted": deleted,
                    "sha256": sha256,
                },
                status_code=int(HTTPStatus.OK),
            )

        @app.post("/cancel/{slot_prefix:path}")
        async def post_cancel_slot_prefix(slot_prefix: str) -> JSONResponse:
            daemon_ref.touch_activity()
            if not slot_prefix.strip():
                return JSONResponse(
                    {"status": "error", "message": "slot_prefix must be non-empty"},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            cancelled_slots = await asyncio.to_thread(daemon_ref._cancel_prefix_sync, slot_prefix)
            daemon_ref.touch_activity()
            return JSONResponse(
                {
                    "status": "ok",
                    "cancelled_prefix": slot_prefix,
                    "cancelled_slots": cancelled_slots,
                },
                status_code=int(HTTPStatus.OK),
            )

        @app.post("/")
        @app.post("/rpc")
        @app.post("/v1/rpc")
        @app.post("/jsonrpc")
        async def post_rpc(request: Request) -> Response:
            daemon_ref.touch_activity()
            raw_cl = request.headers.get("content-length")
            if raw_cl is not None:
                try:
                    cl_val = int(raw_cl)
                except ValueError:
                    return JSONResponse(
                        {"status": "error", "message": "Invalid Content-Length"},
                        status_code=int(HTTPStatus.BAD_REQUEST),
                        headers={"Connection": "close"},
                    )
                if cl_val < 0:
                    return JSONResponse(
                        {"status": "error", "message": "Negative Content-Length"},
                        status_code=int(HTTPStatus.BAD_REQUEST),
                        headers={"Connection": "close"},
                    )
                if cl_val > MAX_HTTP_BODY_BYTES:
                    return JSONResponse(
                        {
                            "status": "error",
                            "message": (
                                f"Request body ({cl_val} bytes) exceeds 16 MiB limit ({MAX_HTTP_BODY_BYTES} bytes)"
                            ),
                        },
                        status_code=int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
                        headers={"Connection": "close"},
                    )

            chunks: list[bytes] = []
            read_total = 0
            async for chunk in request.stream():
                if not chunk:
                    continue
                read_total += len(chunk)
                if read_total > MAX_HTTP_BODY_BYTES:
                    return JSONResponse(
                        {
                            "status": "error",
                            "message": (
                                f"Request body ({read_total} bytes) exceeds 16 MiB limit ({MAX_HTTP_BODY_BYTES} bytes)"
                            ),
                        },
                        status_code=int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
                        headers={"Connection": "close"},
                    )
                chunks.append(bytes(chunk))
            raw_body = b"".join(chunks)

            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    },
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )

            req_key = (
                request.headers.get("Idempotency-Key")
                or request.headers.get("X-Portia-Request-Id")
                or ""
            ).strip()

            if req_key and req_key in daemon_ref._completed_replies:
                cached_code, cached_obj = daemon_ref._completed_replies[req_key]
                if cached_obj is None:
                    return Response(status_code=cached_code)
                return JSONResponse(cached_obj, status_code=cached_code)

            if req_key and req_key in daemon_ref._inflight_requests:
                inflight_fut = daemon_ref._inflight_requests[req_key]
                code, resp_obj = await asyncio.shield(inflight_fut)
                if resp_obj is None:
                    return Response(status_code=code)
                return JSONResponse(resp_obj, status_code=code)

            loop = asyncio.get_running_loop()
            own_fut: asyncio.Future[tuple[int, Any]] | None = None
            if req_key:
                own_fut = loop.create_future()
                daemon_ref._inflight_requests[req_key] = own_fut

            daemon_ref._http_inflight_count += 1
            try:
                code, resp_obj = await asyncio.to_thread(
                    _dispatch_jsonrpc_or_worker_payload,
                    daemon_ref.engine,
                    daemon_ref.lock,
                    daemon_ref._handler_fn,
                    parsed,
                    daemon=daemon_ref,
                )
                if req_key and not _is_error_worker_reply(code, resp_obj):
                    daemon_ref._completed_replies[req_key] = (code, resp_obj)
                if own_fut is not None and not own_fut.done():
                    own_fut.set_result((code, resp_obj))
            except BaseException as exc:
                if own_fut is not None and not own_fut.done():
                    own_fut.set_exception(exc)
                raise
            finally:
                daemon_ref._http_inflight_count = max(0, daemon_ref._http_inflight_count - 1)
                if req_key:
                    daemon_ref._inflight_requests.pop(req_key, None)
                daemon_ref.touch_activity()

            if resp_obj is None:
                return Response(status_code=code)
            return JSONResponse(resp_obj, status_code=code)

        mount_lab_routes(app, self)
        return app

    def _can_schedule_continuously(self) -> bool:
        sb = getattr(self.engine, "step_batcher", None)
        return (
            sb is not None
            and hasattr(sb, "_drive_option_c_turn_coroutine")
            and hasattr(sb, "step_decode_batch")
        )

    def _enqueue_span(self, req: dict[str, Any], *, default_slot: str = "default") -> ThreadFuture[dict[str, Any]]:
        raw_s = req.get("kv_slot")
        slot_id = _normalize_kv_slot_id(raw_s if raw_s is not None else default_slot)
        fut: ThreadFuture[dict[str, Any]] = ThreadFuture()
        with self._sched_cond:
            if self._stop_scheduler:
                raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
            if self._lab_active:
                raise DaemonBusyError("Cannot execute worker RPC while an exclusive /lab/* GPU job is active")
            if slot_id in self._cancelled_slot_ids or any(
                slot_id.startswith(pfx) for pfx in self._cancelled_prefixes
            ):
                raise RuntimeError(f"Cancelled kv_slot {slot_id}")
            self._pending_spans.append(_QueuedSpanRequest(req=dict(req), slot_id=slot_id, future=fut))
            self._sched_cond.notify_all()
        return fut

    def execute_worker_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute a worker `{op: ...}` payload, co-batching concurrent `generate_span` / `generate_span_batch`
        requests across `[B, 1, D]` decode ticks while interleaving `512`-token prefill chunks."""
        op = req.get("op")
        with self._sched_cond:
            if self._lab_active:
                raise DaemonBusyError(
                    f"Cannot execute worker op {op!r} while an exclusive /lab/* GPU job is active"
                )
            if op == "reload_cartridge_bundle":
                if self._active_slot_ids or self._pending_spans:
                    raise DaemonBusyError(
                        "Cannot reload_cartridge_bundle while active decode spans or non-empty episode KV slots exist; "
                        "drop episode KV slots first or pass per-slot cartridge_blob_sha256 overlay"
                    )
                self._lab_active = True

        if op == "reload_cartridge_bundle":
            try:
                with self.lock:
                    if self._has_non_empty_kv_slots():
                        raise DaemonBusyError(
                            "Cannot reload_cartridge_bundle while active decode spans or non-empty episode KV slots exist; "
                            "drop episode KV slots first or pass per-slot cartridge_blob_sha256 overlay"
                        )
                    return self._handler_fn(self.engine, req)
            finally:
                with self._sched_cond:
                    self._lab_active = False
                    self._sched_cond.notify_all()

        if op == "generate_span" and self._can_schedule_continuously():
            return self._enqueue_span(req).result()

        if op == "generate_span_batch" and self._can_schedule_continuously():
            specs = req.get("specs")
            default_slot = _normalize_kv_slot_id(req.get("kv_slot"))
            if not isinstance(specs, list):
                raise ValueError("generate_span_batch requires a list of ExoIsaTurnRequestSpec objects")
            if not specs:
                return {"status": "generated_span_batch", "outputs": []}
            seen_slots: set[str] = set()
            q_items: list[_QueuedSpanRequest] = []
            for idx, spec in enumerate(specs):
                if not isinstance(spec, dict):
                    raise ValueError(f"generate_span_batch specs[{idx}] must be a JSON object")
                raw_s = spec.get("kv_slot")
                sid = _normalize_kv_slot_id(raw_s if raw_s is not None else default_slot)
                if sid in seen_slots:
                    raise ValueError(
                        f"generate_span_batch requires distinct kv_slot IDs across specs; duplicate {sid!r}"
                    )
                seen_slots.add(sid)
                q_items.append(_QueuedSpanRequest(req=dict(spec), slot_id=sid, future=ThreadFuture()))
            with self._sched_cond:
                if self._stop_scheduler:
                    raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
                if self._lab_active:
                    raise DaemonBusyError(
                        "Cannot execute generate_span_batch while an exclusive /lab/* GPU job is active"
                    )
                self._pending_spans.extend(q_items)
                self._sched_cond.notify_all()
            outputs: list[dict[str, Any]] = []
            for qi in q_items:
                res = qi.future.result()
                outputs.append({k: v for k, v in res.items() if k != "status"})
            return {"status": "generated_span_batch", "outputs": outputs}

        if op == "generate_deflated_siblings":
            sib_slot_id = _resolve_deflated_siblings_slot(req)
            with self._sched_cond:
                while sib_slot_id in self._active_slot_ids and not self._stop_scheduler:
                    self._sched_cond.wait(timeout=0.05)
                if self._lab_active:
                    raise DaemonBusyError(
                        "Cannot execute generate_deflated_siblings while an exclusive /lab/* GPU job is active"
                    )
                if sib_slot_id in self._cancelled_slot_ids or any(
                    sib_slot_id.startswith(pfx) for pfx in self._cancelled_prefixes
                ):
                    raise RuntimeError(f"Cancelled kv_slot {sib_slot_id}")
                self._active_slot_ids.add(sib_slot_id)
            try:
                with self.lock:
                    return self._handler_fn(self.engine, req)
            finally:
                self._release_slots([sib_slot_id])

        touched = _touched_slots_for_non_span_op(req)
        effective_req = req
        with self._sched_cond:
            if op == "drop_kv_slots_prefix":
                raw_pfx = str(req.get("prefix") or "").strip()
                if raw_pfx:
                    while (
                        any(sid != "default" and sid.startswith(raw_pfx) for sid in self._active_slot_ids)
                        and not self._stop_scheduler
                    ):
                        self._sched_cond.wait(timeout=0.05)
            while touched and (touched & self._active_slot_ids) and not self._stop_scheduler:
                self._sched_cond.wait(timeout=0.05)
            if self._lab_active:
                raise DaemonBusyError(
                    f"Cannot execute worker op {op!r} while an exclusive /lab/* GPU job is active"
                )
            for t_sid in touched:
                if t_sid in self._cancelled_slot_ids or any(
                    t_sid.startswith(pfx) for pfx in self._cancelled_prefixes
                ):
                    raise RuntimeError(f"Cancelled kv_slot {t_sid}")
            if touched:
                self._active_slot_ids.update(touched)
            if op == "page_inactive_slots" and self._active_slot_ids:
                other_active = sorted(self._active_slot_ids - touched)
                if other_active:
                    effective_req = dict(req)
                    effective_req["protected_kv_slots"] = other_active

        try:
            with self.lock:
                return self._handler_fn(self.engine, effective_req)
        finally:
            if touched:
                self._release_slots(sorted(touched))

    def _pop_admissible_pending_locked(self) -> list[_QueuedSpanRequest]:
        admitted: list[_QueuedSpanRequest] = []
        deferred: deque[_QueuedSpanRequest] = deque()
        while self._pending_spans:
            item = self._pending_spans.popleft()
            if item.slot_id in self._cancelled_slot_ids or any(
                item.slot_id.startswith(pfx) for pfx in self._cancelled_prefixes
            ):
                if not item.future.done():
                    item.future.set_exception(RuntimeError(f"Cancelled kv_slot {item.slot_id}"))
                continue
            if item.slot_id in self._active_slot_ids:
                deferred.append(item)
            else:
                self._active_slot_ids.add(item.slot_id)
                admitted.append(item)
        self._pending_spans = deferred
        return admitted

    def _release_slots(self, slot_ids: list[str]) -> None:
        if not slot_ids:
            return
        with self._sched_cond:
            for sid in slot_ids:
                self._active_slot_ids.discard(sid)
            self._sched_cond.notify_all()

    def _abort_cancelled_coros(
        self,
        active_coros: list[_ActiveSpanCoroutine],
    ) -> list[_ActiveSpanCoroutine]:
        surviving: list[_ActiveSpanCoroutine] = []
        cancelled_slots: list[str] = []
        for ac in active_coros:
            sid = ac.item.slot_id
            if self.is_slot_cancelled(sid):
                with suppress(Exception):
                    ac.coro.close()
                if not ac.item.future.done():
                    ac.item.future.set_exception(RuntimeError(f"Cancelled kv_slot {sid}"))
                cancelled_slots.append(sid)
            else:
                surviving.append(ac)
        if cancelled_slots:
            self._release_slots(cancelled_slots)
        return surviving

    def _scheduler_loop(self) -> None:
        active_coros: list[_ActiveSpanCoroutine] = []
        while True:
            with self._sched_cond:
                self._active_decode_coro_count = len(active_coros)
                while (
                    (not active_coros and (not self._pending_spans or self._lab_active))
                    and not self._stop_scheduler
                ):
                    self._sched_cond.wait()
                if self._stop_scheduler and not active_coros and not self._pending_spans:
                    self._active_decode_coro_count = 0
                    break
                if (
                    not active_coros
                    and self._prefill_yield_waiters == 0
                    and self.coalesce_window_s > 0.0
                    and 0 < len(self._pending_spans) < self.coalesce_target_batch
                    and not self._stop_scheduler
                ):
                    deadline = time.monotonic() + self.coalesce_window_s
                    while (
                        len(self._pending_spans) < self.coalesce_target_batch
                        and self._prefill_yield_waiters == 0
                        and not self._stop_scheduler
                    ):
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._sched_cond.wait(timeout=rem)
                newly_admitted = self._pop_admissible_pending_locked()

            if newly_admitted:
                early_released: list[str] = []
                with self.lock:
                    sb = self.engine.step_batcher
                    for item in newly_admitted:
                        if self.is_slot_cancelled(item.slot_id):
                            if not item.future.done():
                                item.future.set_exception(RuntimeError(f"Cancelled kv_slot {item.slot_id}"))
                            early_released.append(item.slot_id)
                            continue
                        try:
                            coro = sb._drive_option_c_turn_coroutine(item.req, item.slot_id)
                            first_demand = next(coro)
                            active_coros.append(
                                _ActiveSpanCoroutine(item=item, coro=coro, demand=first_demand)
                            )
                        except StopIteration as stop:
                            item.future.set_result({"status": "generated_span", **stop.value})
                            early_released.append(item.slot_id)
                        except Exception as exc:  # noqa: BLE001
                            item.future.set_exception(exc)
                            early_released.append(item.slot_id)
                self._release_slots(early_released)

            active_coros = self._abort_cancelled_coros(active_coros)
            with self._sched_cond:
                self._active_decode_coro_count = len(active_coros)
                if not active_coros:
                    self._decode_tick_epoch += 1
                    self._sched_cond.notify_all()
                    continue

            b_cur = len(active_coros)
            if b_cur > self._max_scheduler_batch_size:
                self._max_scheduler_batch_size = b_cur

            finished_slots: list[str] = []
            next_active: list[_ActiveSpanCoroutine] = []
            with self.lock:
                sb = self.engine.step_batcher
                demands = [ac.demand for ac in active_coros]
                try:
                    step_results = sb.step_decode_batch(demands)
                except Exception as exc:  # noqa: BLE001
                    for ac in active_coros:
                        with suppress(Exception):
                            ac.coro.close()
                        if not ac.item.future.done():
                            ac.item.future.set_exception(exc)
                        finished_slots.append(ac.item.slot_id)
                    active_coros = []
                    with self._sched_cond:
                        self._active_decode_coro_count = 0
                        self._decode_tick_epoch += 1
                        self._sched_cond.notify_all()
                    self._release_slots(finished_slots)
                    continue

                for ac, step_res in zip(active_coros, step_results):
                    if self.is_slot_cancelled(ac.item.slot_id):
                        with suppress(Exception):
                            ac.coro.close()
                        if not ac.item.future.done():
                            ac.item.future.set_exception(
                                RuntimeError(f"Cancelled kv_slot {ac.item.slot_id}")
                            )
                        finished_slots.append(ac.item.slot_id)
                        continue
                    try:
                        next_demand = ac.coro.send(step_res)
                        ac.demand = next_demand
                        next_active.append(ac)
                    except StopIteration as stop:
                        ac.item.future.set_result({"status": "generated_span", **stop.value})
                        finished_slots.append(ac.item.slot_id)
                    except Exception as exc:  # noqa: BLE001
                        ac.item.future.set_exception(exc)
                        finished_slots.append(ac.item.slot_id)
            active_coros = next_active
            with self._sched_cond:
                self._active_decode_coro_count = len(active_coros)
                self._decode_tick_epoch += 1
                self._sched_cond.notify_all()
            self._release_slots(finished_slots)

    def _run_uvicorn(self) -> None:
        self._uvicorn_server.run(sockets=[self._sock])

    def start(self) -> InklingHttpDaemon:
        """Start `uvicorn` in a background daemon thread and wait until ready to accept sockets."""
        if self._thread is not None and self._thread.is_alive():
            return self
        t = threading.Thread(target=self._run_uvicorn, name="inkling-http-daemon", daemon=True)
        t.start()
        self._thread = t
        deadline = time.monotonic() + 10.0
        while not self._uvicorn_server.started and t.is_alive() and time.monotonic() < deadline:
            time.sleep(0.005)
        return self

    def start_background(self) -> InklingHttpDaemon:
        return self.start()

    def serve_forever(self) -> None:
        self._run_uvicorn()

    def request_shutdown(self) -> None:
        self._uvicorn_server.should_exit = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._uvicorn_server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None
        with suppress(OSError):
            self._sock.close()
        if getattr(self.engine, "_slot_cancel_checker", None) == self.is_slot_cancelled:
            self.engine._slot_cancel_checker = None
        if getattr(self.engine, "_inter_chunk_yield_hook", None) == self._yield_between_prefill_chunks:
            self.engine._inter_chunk_yield_hook = None
        with self._sched_cond:
            self._stop_scheduler = True
            while self._pending_spans:
                abandoned = self._pending_spans.popleft()
                if not abandoned.future.done():
                    abandoned.future.set_exception(RuntimeError("InklingHttpDaemon closed"))
            self._sched_cond.notify_all()
        if self._sched_thread.is_alive():
            self._sched_thread.join(timeout=5.0)

    def shutdown(self) -> None:
        self.close()


def run_inkling_http_daemon(
    engine: Any,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_INKLING_HTTP_PORT,
    blob_dir: Path | str | None = None,
    idle_shutdown_secs: float = 0.0,
    max_wall_secs: float = 0.0,
) -> int:
    """Run blocking `:18880` resident `FastAPI` + `uvicorn` daemon until `SIGINT`/`SIGTERM` or watchdog exit."""
    daemon = InklingHttpDaemon(
        engine,
        host=host,
        port=port,
        blob_dir=blob_dir,
        idle_shutdown_secs=idle_shutdown_secs,
        max_wall_secs=max_wall_secs,
    )
    banner = {
        "status": "http_daemon_listening",
        "host": daemon.host,
        "port": daemon.port,
        "url": daemon.url,
        "blob_dir": str(daemon.blob_store.blob_dir),
    }
    sys.stderr.write(json.dumps(banner) + "\n")
    sys.stderr.flush()

    stop_once = threading.Event()

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        if not stop_once.is_set():
            stop_once.set()
            daemon.request_shutdown()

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


__all__ = [
    "DEFAULT_INKLING_HTTP_PORT",
    "DaemonBusyError",
    "IDEMPOTENCY_CACHE_MAXSIZE",
    "IDEMPOTENCY_TTL_SECS",
    "InklingHttpDaemon",
    "MAX_HTTP_BODY_BYTES",
    "run_inkling_http_daemon",
]
