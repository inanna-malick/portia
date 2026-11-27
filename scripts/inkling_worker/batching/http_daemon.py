"""Resident `FastAPI` + `uvicorn` HTTP worker RPC, content-addressable `/blobs/{sha256}` CAS,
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
from .slot_leases import SlotLeaseTable, slot_matches_prefix
from .step_batcher import BatchStepCursor, BatchStepResult

DEFAULT_INKLING_HTTP_PORT: int = 18880
DEFAULT_CANCEL_WAIT_TIMEOUT_S: float = 10.0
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


def _resolve_deflated_siblings_slots(req: dict[str, Any]) -> list[str]:
    inner = req["request"] if isinstance(req.get("request"), dict) else req
    base_turn = inner.get("base_turn") if isinstance(inner.get("base_turn"), dict) else {}
    raw_slot = (
        base_turn.get("kv_slot")
        if base_turn.get("kv_slot") is not None
        else (inner.get("kv_slot") if inner.get("kv_slot") is not None else req.get("kv_slot"))
    )
    slots = [_normalize_kv_slot_id(raw_slot)]
    for raw_tgt in inner.get("target_kv_slots") or ():
        if raw_tgt is not None and str(raw_tgt).strip():
            norm_tgt = _normalize_kv_slot_id(raw_tgt)
            if norm_tgt not in slots:
                slots.append(norm_tgt)
    return slots


def _resolve_deflated_siblings_slot(req: dict[str, Any]) -> str:
    return _resolve_deflated_siblings_slots(req)[0]


def _touched_slots_for_non_span_op(req: dict[str, Any]) -> set[str]:
    op = req.get("op")
    if op == "runtime_metadata":
        return set()
    if op == "generate_deflated_siblings":
        return set(_resolve_deflated_siblings_slots(req))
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
        "replay_deflated_turn",
        "splice_kv_slot",
        "capture_visit48_sidecar",
        "drop_kv_slot",
    ):
        return {_normalize_kv_slot_id(req.get("kv_slot"))}
    return set()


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

        self.lease_table = SlotLeaseTable()
        self._sched_cond = self.lease_table.cond
        self.cancel_wait_timeout_s: float = DEFAULT_CANCEL_WAIT_TIMEOUT_S
        self._closed = False
        self._max_scheduler_batch_size = 0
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
    def _pending_spans(self) -> deque[_QueuedSpanRequest]:
        return self.lease_table.pending_spans

    @property
    def _active_slot_ids(self) -> set[str]:
        return self.lease_table.active_slot_ids

    @property
    def _cancelled_slot_ids(self) -> set[str]:
        return self.lease_table.cancelled_slot_ids

    @property
    def _cancelled_prefixes(self) -> set[str]:
        return self.lease_table.cancelled_prefixes

    @property
    def _tombstoned_prefixes(self) -> dict[str, Any]:
        return self.lease_table.tombstoned_prefixes

    @property
    def _lab_active(self) -> bool:
        return self.lease_table.lab_active

    @_lab_active.setter
    def _lab_active(self, val: bool) -> None:
        self.lease_table.lab_active = bool(val)

    @property
    def _paging_barrier(self) -> bool:
        return self.lease_table.paging_barriers_active > 0

    @property
    def _paging_barriers_active(self) -> int:
        return self.lease_table.paging_barriers_active

    @_paging_barriers_active.setter
    def _paging_barriers_active(self, val: int) -> None:
        self.lease_table.paging_barriers_active = max(0, int(val))

    @property
    def _stop_scheduler(self) -> bool:
        return self.lease_table.stop_scheduler

    @_stop_scheduler.setter
    def _stop_scheduler(self, val: bool) -> None:
        self.lease_table.stop_scheduler = bool(val)

    @property
    def _active_decode_coro_count(self) -> int:
        return self.lease_table.active_decode_coro_count

    @_active_decode_coro_count.setter
    def _active_decode_coro_count(self, val: int) -> None:
        self.lease_table.active_decode_coro_count = max(0, int(val))

    @property
    def _decode_tick_epoch(self) -> int:
        return self.lease_table.decode_tick_epoch

    @_decode_tick_epoch.setter
    def _decode_tick_epoch(self, val: int) -> None:
        self.lease_table.decode_tick_epoch = int(val)

    @property
    def _prefill_yield_waiters(self) -> int:
        return self.lease_table.prefill_yield_waiters

    @_prefill_yield_waiters.setter
    def _prefill_yield_waiters(self, val: int) -> None:
        self.lease_table.prefill_yield_waiters = max(0, int(val))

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

    def _non_empty_kv_slot_ids_unlocked(self) -> list[str]:
        """Inspect `engine._kv_slots` while the caller holds `self.lock`."""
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

    def _non_empty_kv_slot_ids(self) -> list[str]:
        """Return slot IDs currently holding non-empty episode KV/token state under `self.lock`."""
        if self.lock.is_owned_by_current_thread():
            return self._non_empty_kv_slot_ids_unlocked()
        with self.lock:
            return self._non_empty_kv_slot_ids_unlocked()

    def _has_non_empty_kv_slots(self) -> bool:
        return bool(self._non_empty_kv_slot_ids())

    def is_slot_cancelled(self, slot_id: str) -> bool:
        if self.lock.is_owned_by_current_thread():
            return self.lease_table.is_slot_blocked_fast(slot_id)
        with self._sched_cond:
            return self.lease_table.is_slot_blocked_locked(slot_id)

    def try_acquire_lab_exclusive(self, *, allow_warm_kv_slots: bool = False) -> bool:
        with self._sched_cond:
            if (
                self._active_slot_ids
                or self._pending_spans
                or self._lab_active
                or self._paging_barriers_active > 0
                or self._tombstoned_prefixes
            ):
                return False
            self._lab_active = True
            self.lease_table.refresh_snapshots_locked()
        if not allow_warm_kv_slots:
            try:
                if self._has_non_empty_kv_slots():
                    with self._sched_cond:
                        self._lab_active = False
                        self.lease_table.refresh_snapshots_locked()
                        self._sched_cond.notify_all()
                    return False
            except BaseException:
                with self._sched_cond:
                    self._lab_active = False
                    self.lease_table.refresh_snapshots_locked()
                    self._sched_cond.notify_all()
                raise
        return True

    def release_lab_exclusive(self) -> None:
        with self._sched_cond:
            self._lab_active = False
            self.lease_table.refresh_snapshots_locked()
            self._sched_cond.notify_all()

    def _yield_between_prefill_chunks(self, _slot_id: str) -> None:
        """Yield `self.lock` between `512`-token prefill chunks when admissible `StepBatcher` decode
        work is queued or active on other slots, keeping `_slot_id` protected in `_active_slot_ids`.

        Releases `self.lock` BEFORE acquiring `_sched_cond` to preserve strict `_sched_cond -> self.lock`
        lock hierarchy.
        """
        if not self.lock.is_owned_by_current_thread():
            return
        if self._sched_thread is not None and threading.get_ident() == self._sched_thread.ident:
            return
        if (
            self.lease_table.stop_scheduler
            or self.lease_table.lab_active
            or not self.lease_table._admissible_decode_hint
        ):
            return

        self.lock.release()
        try:
            with self._sched_cond:
                if not self.lease_table.has_admissible_decode_locked():
                    return
                prev_epoch = self._decode_tick_epoch
                self.interleaved_prefill_yields += 1
                self._prefill_yield_waiters += 1
                self._sched_cond.notify_all()
                self._sched_cond.wait_for(
                    lambda: (
                        self._decode_tick_epoch > prev_epoch
                        or self._stop_scheduler
                        or self._lab_active
                        or not self.lease_table.has_admissible_decode_locked()
                    ),
                    timeout=0.05,
                )
                self._prefill_yield_waiters = max(0, self._prefill_yield_waiters - 1)
        finally:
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
            non_empty_ids = await asyncio.to_thread(self._non_empty_kv_slot_ids)
            has_warm_slots = bool(non_empty_ids)
            if busy or has_warm_slots:
                if logged_draining_reason != reason:
                    logged_draining_reason = reason
                    drain_msg = {
                        "status": "watchdog_draining",
                        "draining": True,
                        "reason": reason,
                        "uptime_secs": round(now - self._boot_monotonic, 3),
                        "idle_secs": round(now - self._last_activity_monotonic, 3),
                        "non_empty_kv_slots": len(non_empty_ids),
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

    def _execute_prefix_tombstone_drop(
        self,
        prefix: str,
        *,
        include_default: bool,
        check_lab_busy: bool,
    ) -> tuple[set[str], list[str]]:
        """Atomically register a `PrefixTombstone` under `_sched_cond`, drain matching `_pending_spans`
        and wait for `0` matching `_active_slot_ids`, then drop slots under `self.lock`.

        If an active kernel is still stuck in `_active_slot_ids` after `self.cancel_wait_timeout_s`,
        fails closed with `TimeoutError` while keeping the stuck slot marked for poison/drop on release
        (never mutating `slot.cache` from another thread while the slot is leased).
        """
        pfx = prefix.strip()
        if not pfx:
            raise ValueError("slot_prefix must be non-empty")

        with self._sched_cond:
            if check_lab_busy and self._lab_active:
                raise DaemonBusyError(
                    "Cannot execute worker op 'drop_kv_slots_prefix' while an exclusive /lab/* GPU job is active"
                )
            aborted, stuck_active = self.lease_table.begin_prefix_tombstone_locked(
                pfx,
                include_default=include_default,
                timeout_s=self.cancel_wait_timeout_s,
            )
            if stuck_active:
                self.lease_table.finish_prefix_tombstone_locked(pfx, include_default=include_default)
                raise TimeoutError(
                    f"Timed out after {self.cancel_wait_timeout_s:.3f}s waiting for active kv_slots "
                    f"{sorted(stuck_active)} matching prefix {pfx!r} to drain; slots marked for poison/drop on release"
                )

        dropped: list[str] = []
        try:
            with self.lock:
                if include_default and pfx == "default" and hasattr(self.engine, "drop_kv_slot"):
                    if self.engine.drop_kv_slot("default"):
                        dropped.append("default")
                if hasattr(self.engine, "drop_kv_slots_prefix"):
                    for sid in self.engine.drop_kv_slots_prefix(pfx):
                        if sid not in dropped:
                            dropped.append(sid)
        finally:
            with self._sched_cond:
                self.lease_table.finish_prefix_tombstone_locked(pfx, include_default=include_default)

        return aborted, dropped

    def _cancel_exact_slots_sync(self, raw_slots: list[str]) -> list[str]:
        norm_slots = []
        for s in raw_slots:
            if isinstance(s, str) and s.strip():
                ns = _normalize_kv_slot_id(s.strip())
                if ns not in norm_slots:
                    norm_slots.append(ns)
        if not norm_slots:
            raise ValueError("slot_ids must contain at least one non-empty slot_id")
        with self._sched_cond:
            aborted, stuck_active = self.lease_table.begin_exact_slots_tombstone_locked(
                norm_slots,
                timeout_s=self.cancel_wait_timeout_s,
            )
            if stuck_active:
                self.lease_table.finish_exact_slots_tombstone_locked(norm_slots)
                raise TimeoutError(
                    f"Timed out after {self.cancel_wait_timeout_s:.3f}s waiting for active kv_slots "
                    f"{sorted(stuck_active)} to drain; slots marked for poison/drop on release"
                )
        dropped: list[str] = []
        try:
            with self.lock:
                poison_by_id = getattr(self.engine, "_poison_slot_by_id", None)
                drop_one = getattr(self.engine, "drop_kv_slot", None)
                for sid in norm_slots:
                    if sid in aborted and callable(poison_by_id):
                        poison_by_id(sid, f"Cancelled kv_slot {sid}")
                    if callable(drop_one) and drop_one(sid):
                        dropped.append(sid)
        finally:
            with self._sched_cond:
                self.lease_table.finish_exact_slots_tombstone_locked(norm_slots)
        return sorted(aborted | set(dropped))

    def _cancel_prefix_sync(self, slot_prefix: str) -> list[str]:
        pfx = slot_prefix.strip()
        if not pfx:
            raise ValueError("slot_prefix must be non-empty")
        inc_default = pfx == "default"
        aborted, dropped = self._execute_prefix_tombstone_drop(
            pfx,
            include_default=inc_default,
            check_lab_busy=False,
        )
        merged = aborted | set(dropped)
        return sorted(merged if inc_default else (merged - {"default"}))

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

        @app.post("/cancel-slots")
        @app.post("/v1/cancel-slots")
        async def post_cancel_exact_slots(request: Request) -> JSONResponse:
            daemon_ref.touch_activity()
            try:
                body = await request.json()
            except Exception as exc:  # noqa: BLE001
                return JSONResponse(
                    {"status": "error", "message": f"Invalid JSON body: {exc}"},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            raw_slots = body.get("slot_ids") if isinstance(body, dict) else None
            if not isinstance(raw_slots, list) or not any(isinstance(s, str) and s.strip() for s in raw_slots):
                return JSONResponse(
                    {"status": "error", "message": "slot_ids must be a non-empty list of slot strings"},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            try:
                cancelled_slots = await asyncio.to_thread(daemon_ref._cancel_exact_slots_sync, raw_slots)
            except ValueError as exc:
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.BAD_REQUEST),
                )
            except TimeoutError as exc:
                daemon_ref.touch_activity()
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.GATEWAY_TIMEOUT),
                )
            daemon_ref.touch_activity()
            return JSONResponse(
                {
                    "status": "ok",
                    "cancelled_slots": cancelled_slots,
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
            try:
                cancelled_slots = await asyncio.to_thread(daemon_ref._cancel_prefix_sync, slot_prefix)
            except TimeoutError as exc:
                daemon_ref.touch_activity()
                return JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(HTTPStatus.GATEWAY_TIMEOUT),
                )
            daemon_ref.touch_activity()
            return JSONResponse(
                {
                    "status": "ok",
                    "cancelled_prefix": slot_prefix,
                    "cancelled_slots": cancelled_slots,
                },
                status_code=int(HTTPStatus.OK),
            )

        @app.post("/rpc")
        @app.post("/v1/rpc")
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
                parsed = json.loads(raw_body)
            except ValueError as exc:
                return JSONResponse(
                    {"status": "error", "message": f"Invalid worker JSON: {exc}"},
                    status_code=HTTPStatus.BAD_REQUEST,
                )
            if not isinstance(parsed, dict) or not isinstance(parsed.get("op"), str) or not parsed["op"]:
                return JSONResponse(
                    {"status": "error", "message": "Expected a worker object with a non-empty op string"},
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            req_key = (
                request.headers.get("Idempotency-Key")
                or request.headers.get("X-Portia-Request-Id")
                or ""
            ).strip()

            if req_key and req_key in daemon_ref._completed_replies:
                cached_code, cached_obj = daemon_ref._completed_replies[req_key]
                return JSONResponse(cached_obj, status_code=cached_code)

            if req_key and req_key in daemon_ref._inflight_requests:
                inflight_fut = daemon_ref._inflight_requests[req_key]
                code, resp_obj = await asyncio.shield(inflight_fut)
                return JSONResponse(resp_obj, status_code=code)

            loop = asyncio.get_running_loop()
            own_fut: asyncio.Future[tuple[int, Any]] | None = None
            if req_key:
                own_fut = loop.create_future()
                daemon_ref._inflight_requests[req_key] = own_fut

            daemon_ref._http_inflight_count += 1
            try:
                code, resp_obj = await asyncio.to_thread(daemon_ref._dispatch_worker_http, parsed)
                if req_key and code == HTTPStatus.OK and resp_obj.get("status") != "error":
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

            return JSONResponse(resp_obj, status_code=code)

        mount_lab_routes(app, self)
        return app

    def _dispatch_worker_http(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            return HTTPStatus.OK, self.execute_worker_request(payload)
        except DaemonBusyError as exc:
            return HTTPStatus.CONFLICT, {"status": "error", "message": str(exc)}
        except BlobNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"status": "error", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return HTTPStatus.OK, {"status": "error", "message": str(exc)}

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
            if self.lease_table.is_slot_blocked_locked(slot_id):
                raise RuntimeError(f"Cancelled kv_slot {slot_id}")
            self._pending_spans.append(_QueuedSpanRequest(req=dict(req), slot_id=slot_id, future=fut))
            self.lease_table.refresh_snapshots_locked()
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
                if (
                    self._active_slot_ids
                    or self._pending_spans
                    or self._paging_barriers_active > 0
                    or self._tombstoned_prefixes
                ):
                    raise DaemonBusyError(
                        "Cannot reload_cartridge_bundle while active decode spans or non-empty episode KV slots exist; "
                        "drop episode KV slots first or pass per-slot cartridge_blob_sha256 overlay"
                    )
                self._lab_active = True
                self.lease_table.refresh_snapshots_locked()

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
                    self.lease_table.refresh_snapshots_locked()
                    self._sched_cond.notify_all()

        if op == "drop_kv_slots_prefix":
            raw_pfx = req.get("prefix")
            if not isinstance(raw_pfx, str) or not raw_pfx.strip():
                raise ValueError("drop_kv_slots_prefix requires a non-empty string 'prefix'")
            _, dropped = self._execute_prefix_tombstone_drop(
                raw_pfx.strip(),
                include_default=False,
                check_lab_busy=True,
            )
            return {"status": "dropped_kv_slots", "dropped_slots": dropped}

        if op == "page_inactive_slots":
            raw_active = req.get("active_kv_slots") or []
            if not isinstance(raw_active, list):
                raise ValueError("page_inactive_slots requires a list of active_kv_slots")
            req_active = {_normalize_kv_slot_id(s) for s in raw_active if str(s).strip()}
            raw_protected = req.get("protected_kv_slots") or ()
            req_protected = {_normalize_kv_slot_id(s) for s in raw_protected if str(s).strip()}
            with self._sched_cond:
                while self._paging_barriers_active > 0 and not self._stop_scheduler:
                    self._sched_cond.wait(timeout=0.05)
                if self._stop_scheduler:
                    raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
                if self._lab_active:
                    raise DaemonBusyError(
                        "Cannot execute worker op 'page_inactive_slots' while an exclusive /lab/* GPU job is active"
                    )
                for act_sid in sorted(req_active):
                    if self.lease_table.is_slot_blocked_locked(act_sid):
                        raise RuntimeError(f"Cancelled kv_slot {act_sid}")
                self._paging_barriers_active += 1
                self.lease_table.refresh_snapshots_locked()
                effective_req = dict(req)
                protected_union = sorted(req_protected | set(self._active_slot_ids))
                if protected_union:
                    effective_req["protected_kv_slots"] = protected_union
            try:
                with self.lock:
                    return self._handler_fn(self.engine, effective_req)
            finally:
                with self._sched_cond:
                    self._paging_barriers_active = max(0, self._paging_barriers_active - 1)
                    self.lease_table.refresh_snapshots_locked()
                    self._sched_cond.notify_all()

        if op == "generate_span" and self._can_schedule_continuously():
            return self._enqueue_span(req).result()

        if op == "generate_span_batch" and self._can_schedule_continuously():
            specs = req.get("specs") if req.get("specs") is not None else req.get("branches")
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
                for qi in q_items:
                    if self.lease_table.is_slot_blocked_locked(qi.slot_id):
                        raise RuntimeError(f"Cancelled kv_slot {qi.slot_id}")
                self._pending_spans.extend(q_items)
                self.lease_table.refresh_snapshots_locked()
                self._sched_cond.notify_all()
            outputs: list[dict[str, Any]] = []
            outcomes: list[dict[str, Any]] = []
            any_failed = False
            for qi in q_items:
                try:
                    res = qi.future.result()
                    clean_out = {k: v for k, v in res.items() if k != "status"}
                    outputs.append(clean_out)
                    outcomes.append(
                        {
                            "outcome": "committed",
                            "slot_id": qi.slot_id,
                            "output": clean_out,
                        }
                    )
                except BaseException as exc:  # noqa: BLE001
                    any_failed = True
                    outcomes.append(
                        {
                            "outcome": "failed",
                            "slot_id": qi.slot_id,
                            "error": str(exc) if str(exc) else type(exc).__name__,
                        }
                    )
            if any_failed:
                return {"status": "generated_span_batch_partial", "outcomes": outcomes}
            return {"status": "generated_span_batch", "outputs": outputs}

        if op == "generate_deflated_siblings":
            sib_slots = _resolve_deflated_siblings_slots(req)
            sib_set = set(sib_slots)
            with self._sched_cond:
                for sid in sib_slots:
                    if self.lease_table.is_slot_blocked_locked(sid):
                        raise RuntimeError(f"Cancelled kv_slot {sid}")
                while (
                    (bool(sib_set & self._active_slot_ids) or self._paging_barriers_active > 0)
                    and not self._stop_scheduler
                ):
                    self._sched_cond.wait(timeout=0.05)
                    for sid in sib_slots:
                        if self.lease_table.is_slot_blocked_locked(sid):
                            raise RuntimeError(f"Cancelled kv_slot {sid}")
                if self._stop_scheduler:
                    raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
                if self._lab_active:
                    raise DaemonBusyError(
                        "Cannot execute generate_deflated_siblings while an exclusive /lab/* GPU job is active"
                    )
                for sid in sib_slots:
                    if self.lease_table.is_slot_blocked_locked(sid):
                        raise RuntimeError(f"Cancelled kv_slot {sid}")
                self._active_slot_ids.update(sib_set)
                self.lease_table.refresh_snapshots_locked()
            try:
                with self.lock:
                    return self._handler_fn(self.engine, req)
            finally:
                self._release_slots(sib_slots)

        touched = _touched_slots_for_non_span_op(req)
        with self._sched_cond:
            for t_sid in sorted(touched):
                if self.lease_table.is_slot_blocked_locked(t_sid):
                    raise RuntimeError(f"Cancelled kv_slot {t_sid}")
            while (
                touched
                and ((touched & self._active_slot_ids) or self._paging_barriers_active > 0)
                and not self._stop_scheduler
            ):
                self._sched_cond.wait(timeout=0.05)
                for t_sid in sorted(touched):
                    if self.lease_table.is_slot_blocked_locked(t_sid):
                        raise RuntimeError(f"Cancelled kv_slot {t_sid}")
            if self._stop_scheduler:
                raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
            if self._lab_active:
                raise DaemonBusyError(
                    f"Cannot execute worker op {op!r} while an exclusive /lab/* GPU job is active"
                )
            for t_sid in sorted(touched):
                if self.lease_table.is_slot_blocked_locked(t_sid):
                    raise RuntimeError(f"Cancelled kv_slot {t_sid}")
            if touched:
                self._active_slot_ids.update(touched)
                self.lease_table.refresh_snapshots_locked()

        try:
            with self.lock:
                return self._handler_fn(self.engine, req)
        finally:
            if touched:
                self._release_slots(sorted(touched))

    def _pop_admissible_pending_locked(self) -> list[_QueuedSpanRequest]:
        admitted: list[_QueuedSpanRequest] = []
        deferred: list[_QueuedSpanRequest] = []
        allow_new = self._paging_barriers_active == 0 and not self._lab_active
        while self._pending_spans:
            item = self._pending_spans.popleft()
            if self.lease_table.is_slot_blocked_locked(item.slot_id):
                if not item.future.done():
                    item.future.set_exception(RuntimeError(f"Cancelled kv_slot {item.slot_id}"))
                continue
            if not allow_new or item.slot_id in self._active_slot_ids:
                deferred.append(item)
            else:
                self._active_slot_ids.add(item.slot_id)
                admitted.append(item)
        self._pending_spans.extend(deferred)
        self.lease_table.refresh_snapshots_locked()
        return admitted

    def _release_slots(
        self,
        slot_ids: list[str],
        *,
        tick_decode: bool = False,
        active_coros_len: int | None = None,
    ) -> None:
        """Release active slot leases under `_sched_cond` (MUST NOT be called while holding `self.lock`),
        poisoning and dropping any timed-out `deferred_drop_slot_ids` safely in lock order."""
        if not slot_ids and not tick_decode and active_coros_len is None:
            return
        deferred_to_drop: list[str] = []
        with self._sched_cond:
            if active_coros_len is not None:
                self._active_decode_coro_count = active_coros_len
            if tick_decode:
                self._decode_tick_epoch += 1
            for sid in slot_ids:
                if sid in self.lease_table.deferred_drop_slot_ids:
                    self.lease_table.deferred_drop_slot_ids.discard(sid)
                    deferred_to_drop.append(sid)
                else:
                    self._active_slot_ids.discard(sid)
                    if not any(
                        tomb.matches(sid) for tomb in self._tombstoned_prefixes.values()
                    ) and not any(
                        slot_matches_prefix(sid, pfx, include_default=(pfx == "default"))
                        for pfx in self._cancelled_prefixes
                    ):
                        self._cancelled_slot_ids.discard(sid)
            self.lease_table.refresh_snapshots_locked()
            self._sched_cond.notify_all()

        if deferred_to_drop:
            try:
                with self.lock:
                    for sid in deferred_to_drop:
                        if hasattr(self.engine, "_poison_slot_by_id"):
                            self.engine._poison_slot_by_id(sid, "Timed-out prefix cancel/drop")
                        if hasattr(self.engine, "drop_kv_slot"):
                            self.engine.drop_kv_slot(sid)
            finally:
                with self._sched_cond:
                    for sid in deferred_to_drop:
                        self._active_slot_ids.discard(sid)
                        self._cancelled_slot_ids.discard(sid)
                    self.lease_table.refresh_snapshots_locked()
                    self._sched_cond.notify_all()

    def _abort_cancelled_coros_locked(
        self,
        active_coros: list[_ActiveSpanCoroutine],
    ) -> tuple[list[_ActiveSpanCoroutine], list[str]]:
        """Close and poison mid-turn cancelled coroutines while the caller holds `self.lock`."""
        surviving: list[_ActiveSpanCoroutine] = []
        cancelled_slots: list[str] = []
        poison_by_id = getattr(self.engine, "_poison_slot_by_id", None)
        for ac in active_coros:
            sid = ac.item.slot_id
            if self.is_slot_cancelled(sid):
                if callable(poison_by_id):
                    poison_by_id(sid, f"Cancelled kv_slot {sid}")
                with suppress(Exception):
                    ac.coro.close()
                if not ac.item.future.done():
                    ac.item.future.set_exception(RuntimeError(f"Cancelled kv_slot {sid}"))
                cancelled_slots.append(sid)
            else:
                surviving.append(ac)
        return surviving, cancelled_slots

    def _scheduler_loop(self) -> None:
        active_coros: list[_ActiveSpanCoroutine] = []
        while True:
            with self._sched_cond:
                self._active_decode_coro_count = len(active_coros)
                self.lease_table.refresh_snapshots_locked()
                while (
                    not active_coros
                    and not self.lease_table.has_scheduler_work_locked()
                    and not self._stop_scheduler
                ):
                    self._sched_cond.wait()
                if self._stop_scheduler and not active_coros and not self._pending_spans:
                    self._active_decode_coro_count = 0
                    self.lease_table.refresh_snapshots_locked()
                    break
                if (
                    not active_coros
                    and self._prefill_yield_waiters == 0
                    and self._paging_barriers_active == 0
                    and self.coalesce_window_s > 0.0
                    and 0 < len(self._pending_spans) < self.coalesce_target_batch
                    and not self._stop_scheduler
                ):
                    deadline = time.monotonic() + self.coalesce_window_s
                    while (
                        len(self._pending_spans) < self.coalesce_target_batch
                        and self._prefill_yield_waiters == 0
                        and self._paging_barriers_active == 0
                        and not self._stop_scheduler
                    ):
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._sched_cond.wait(timeout=rem)
                newly_admitted = self._pop_admissible_pending_locked()

            pre_step_released: list[str] = []
            with self.lock:
                sb = self.engine.step_batcher
                for item in newly_admitted:
                    if self.is_slot_cancelled(item.slot_id):
                        if not item.future.done():
                            item.future.set_exception(RuntimeError(f"Cancelled kv_slot {item.slot_id}"))
                        pre_step_released.append(item.slot_id)
                        continue
                    try:
                        coro = sb._drive_option_c_turn_coroutine(item.req, item.slot_id)
                        first_demand = next(coro)
                        active_coros.append(
                            _ActiveSpanCoroutine(item=item, coro=coro, demand=first_demand)
                        )
                    except StopIteration as stop:
                        item.future.set_result({"status": "generated_span", **stop.value})
                        pre_step_released.append(item.slot_id)
                    except Exception as exc:  # noqa: BLE001
                        item.future.set_exception(exc)
                        pre_step_released.append(item.slot_id)

                if active_coros:
                    active_coros, aborted_before_step = self._abort_cancelled_coros_locked(active_coros)
                    pre_step_released.extend(aborted_before_step)

            if not active_coros:
                self._release_slots(
                    pre_step_released,
                    tick_decode=True,
                    active_coros_len=0,
                )
                continue

            if pre_step_released:
                self._release_slots(pre_step_released, active_coros_len=len(active_coros))
            else:
                with self._sched_cond:
                    self._active_decode_coro_count = len(active_coros)
                    self.lease_table.refresh_snapshots_locked()

            b_cur = len(active_coros)
            if b_cur > self._max_scheduler_batch_size:
                self._max_scheduler_batch_size = b_cur

            finished_slots: list[str] = []
            next_active: list[_ActiveSpanCoroutine] = []
            batch_failed = False
            with self.lock:
                sb = self.engine.step_batcher
                poison_by_id = getattr(self.engine, "_poison_slot_by_id", None)
                active_coros, aborted_at_lock = self._abort_cancelled_coros_locked(active_coros)
                finished_slots.extend(aborted_at_lock)
                if active_coros:
                    demands = [ac.demand for ac in active_coros]
                    try:
                        step_results = sb.step_decode_batch(demands)
                    except Exception as exc:  # noqa: BLE001
                        batch_failed = True
                        reason = f"step_decode_batch failed: {exc}"
                        for ac in active_coros:
                            if callable(poison_by_id):
                                poison_by_id(ac.item.slot_id, reason)
                            with suppress(Exception):
                                ac.coro.close()
                            if not ac.item.future.done():
                                ac.item.future.set_exception(exc)
                            finished_slots.append(ac.item.slot_id)
                        active_coros = []
                    else:
                        for ac, step_res in zip(active_coros, step_results):
                            if self.is_slot_cancelled(ac.item.slot_id):
                                if callable(poison_by_id):
                                    poison_by_id(ac.item.slot_id, f"Cancelled kv_slot {ac.item.slot_id}")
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
                                if callable(poison_by_id):
                                    poison_by_id(ac.item.slot_id, f"generate_span failed: {exc}")
                                with suppress(Exception):
                                    ac.coro.close()
                                ac.item.future.set_exception(exc)
                                finished_slots.append(ac.item.slot_id)

            if not batch_failed:
                active_coros = next_active
            self._release_slots(
                finished_slots,
                tick_decode=True,
                active_coros_len=len(active_coros),
            )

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
            self.lease_table.refresh_snapshots_locked()
            self._sched_cond.notify_all()
        if self._sched_thread is not None and self._sched_thread.is_alive():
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
