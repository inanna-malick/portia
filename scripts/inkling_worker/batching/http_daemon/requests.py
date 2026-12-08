from __future__ import annotations

from .. import http_daemon as _pkg
from . import (
    Any,
    BatchStepCursor,
    BatchStepResult,
    Generator,
    ThreadFuture,
    dataclass,
    threading,
    uvicorn,
)


class DaemonBusyError(RuntimeError):
    """Raised when an exclusive mutation (`reload_cartridge_bundle` or `/lab/*`) collides with active work."""


class _OwnerTrackingLock:
    """Thin wrapper around `threading.Lock` tracking current owner thread for safe inter-chunk yields."""

    def __init__(self, on_release: Any = None) -> None:
        self._lock = threading.Lock()
        self._owner_ident: int | None = None
        self._on_release = on_release

    def acquire(self, blocking: bool = True, timeout: float = -1.0) -> bool:
        ok = self._lock.acquire(blocking, timeout) if timeout >= 0.0 else self._lock.acquire(blocking)
        if ok:
            self._owner_ident = threading.get_ident()
        return ok

    def release(self, *, refresh: bool = True) -> None:
        if refresh and self._on_release is not None:
            with _pkg.suppress(Exception):
                self._on_release()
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
    slots = [_pkg._normalize_kv_slot_id(raw_slot)]
    for raw_tgt in inner.get("target_kv_slots") or ():
        if raw_tgt is not None and str(raw_tgt).strip():
            norm_tgt = _pkg._normalize_kv_slot_id(raw_tgt)
            if norm_tgt not in slots:
                slots.append(norm_tgt)
    return slots


def _resolve_deflated_siblings_slot(req: dict[str, Any]) -> str:
    return _pkg._resolve_deflated_siblings_slots(req)[0]


def _touched_slots_for_non_span_op(req: dict[str, Any]) -> set[str]:
    op = req.get("op")
    if op == "runtime_metadata":
        return set()
    if op == "generate_deflated_siblings":
        return set(_pkg._resolve_deflated_siblings_slots(req))
    if op == "clone_kv_slot":
        slots = {_pkg._normalize_kv_slot_id(req.get("src_kv_slot"))}
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is not None and str(raw_dst).strip():
            slots.add(_pkg._normalize_kv_slot_id(raw_dst))
        return slots
    if op == "probe_patchscopes_passes":
        raw_slot = req.get("kv_slot")
        if raw_slot is not None and str(raw_slot).strip():
            return {_pkg._normalize_kv_slot_id(raw_slot)}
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
        return {_pkg._normalize_kv_slot_id(req.get("kv_slot"))}
    return set()
