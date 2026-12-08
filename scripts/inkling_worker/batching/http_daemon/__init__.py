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

from ..blob_store import BlobDigestMismatchError, BlobNotFoundError, BlobStore, validate_sha256_hex
from ..lab_routes import mount_lab_routes
from ..slot_leases import SlotLeaseTable, slot_matches_prefix
from ..step_batcher import BatchStepCursor, BatchStepResult

DEFAULT_INKLING_HTTP_PORT: int = 18880
DEFAULT_CANCEL_WAIT_TIMEOUT_S: float = 10.0
MAX_HTTP_BODY_BYTES: int = 16 * 1024 * 1024
IDEMPOTENCY_TTL_SECS: float = 600.0
IDEMPOTENCY_CACHE_MAXSIZE: int = 2048

from .requests import (
    DaemonBusyError,
    _ActiveSpanCoroutine,
    _NoSignalUvicornServer,
    _OwnerTrackingLock,
    _QueuedSpanRequest,
    _resolve_deflated_siblings_slot,
    _resolve_deflated_siblings_slots,
    _touched_slots_for_non_span_op,
)
from .routes import _HttpRoutes
from .dispatch import _RequestDispatch
from .scheduler import _SpanScheduler

class InklingHttpDaemon(_HttpRoutes, _RequestDispatch, _SpanScheduler):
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
        from ...engine import handle_inkling_worker_request

        self.engine = engine
        self.host = str(host)
        self.requested_port = int(port)
        self.lock = _OwnerTrackingLock(on_release=self._refresh_health_snapshot_unlocked)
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
        self._health_snapshot: tuple[tuple[str, ...], dict[str, Any], int, int] = ((), {}, 0, 0)
        self._refresh_health_snapshot_unlocked()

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
            "non_empty_kv_slots": self._read_health_snapshot()[3],
        }

    def _refresh_health_snapshot_unlocked(self) -> tuple[tuple[str, ...], dict[str, Any], int, int]:
        """Capture immutable health/KV-slot counts while the caller owns `self.lock`."""
        avail = tuple(sorted(b for b in getattr(self.engine, "available_banks", []) if b != "Base"))
        prov = dict(getattr(self.engine, "runtime_provenance", {}))
        raw_slots = getattr(self.engine, "_kv_slots", {})
        items = list(raw_slots.items()) if isinstance(raw_slots, dict) else []
        active_kv_slots = sum(
            1
            for sid, st in items
            if getattr(st, "cache", None) is not None or bool(getattr(st, "session_token_ids", ())) or sid != "default"
        )
        non_empty_kv_slots = len(self._non_empty_kv_slot_ids_unlocked())
        snap = (avail, prov, int(active_kv_slots), int(non_empty_kv_slots))
        self._health_snapshot = snap
        return snap

    def _read_health_snapshot(self) -> tuple[list[str], dict[str, Any], int, int]:
        """Return exact live counts when `self.lock` is free, or the last cached snapshot when busy."""
        if self.lock.is_owned_by_current_thread():
            avail, prov, act_kv, non_empty_kv = self._refresh_health_snapshot_unlocked()
            return list(avail), dict(prov), act_kv, non_empty_kv
        if self.lock.acquire(blocking=False):
            try:
                avail, prov, act_kv, non_empty_kv = self._refresh_health_snapshot_unlocked()
            finally:
                self.lock.release(refresh=False)
            return list(avail), dict(prov), act_kv, non_empty_kv
        avail, prov, act_kv, non_empty_kv = self._health_snapshot
        return list(avail), dict(prov), act_kv, non_empty_kv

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
            non_empty_count = (
                self._read_health_snapshot()[3]
                if busy
                else len(await asyncio.to_thread(self._non_empty_kv_slot_ids))
            )
            has_warm_slots = non_empty_count > 0
            if busy or has_warm_slots:
                if logged_draining_reason != reason:
                    logged_draining_reason = reason
                    drain_msg = {
                        "status": "watchdog_draining",
                        "draining": True,
                        "reason": reason,
                        "uptime_secs": round(now - self._boot_monotonic, 3),
                        "idle_secs": round(now - self._last_activity_monotonic, 3),
                        "non_empty_kv_slots": non_empty_count,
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
        in_sched = len(self._active_slot_ids) + len(self._pending_spans)
        avail, prov, active_kv_slots, non_empty_kv_slots = self._read_health_snapshot()
        inflight = max(len(self._inflight_requests), self._http_inflight_count, in_sched)
        blob_total = int(self.blob_store.total_bytes)
        return {
            "status": "ok",
            "draining": bool(self.draining),
            "provenance": prov,
            "available_banks": avail,
            "active_slots": int(active_kv_slots),
            "active_kv_slots": int(active_kv_slots),
            "non_empty_kv_slots": int(non_empty_kv_slots),
            "inflight_requests": int(inflight),
            "blob_bytes": blob_total,
            "blob_store_bytes": blob_total,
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

from .server import __all__, run_inkling_http_daemon
