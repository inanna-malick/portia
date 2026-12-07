"""Serialize device operations while admitting cancellation and guarded retries concurrently."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
import secrets
import threading

from worker_common.http_common.blob_store import BlobNotFoundError
from ..kv_slot import PoisonedKvSlotError, _normalize_kv_slot_id
from ..protocol import handle_worker_request
from .replies import ReplyExpiredError, RetryCapacityError, RetryReplies

MAX_PENDING_RPC = 64
MAX_PENDING_CANCELLATIONS = 8


class StaleMountEpoch(RuntimeError):
    pass


class DaemonBusyError(RuntimeError):
    pass


_RELOAD = {"reload_cartridge", "reload_cartridge_bundle"}
_METADATA = {"runtime_metadata", "hello", "effective_tokenizer_chunk"}
_FRONTIER = {"frontier_slot_batch", "generate_raw_tokens_slots_batch"}


@dataclass(eq=False)
class SlotLease:
    slots: tuple[str, ...]
    cancelled: set[str] = field(default_factory=set)


def frontier_lane_slots(row):
    slots = {_normalize_kv_slot_id(row.get("kv_slot"))}
    if row.get("prefix_slot_id"):
        slots.add(_normalize_kv_slot_id(row["prefix_slot_id"]))
    return slots


def slots_for(row):
    if row.get("op") in _FRONTIER:
        return sorted({s for lane in row["requests"] for s in frontier_lane_slots(lane)})
    op = row.get("op")
    if op in _METADATA | _RELOAD or op == "drop_kv_slots_prefix":
        return []
    if op == "clone_kv_slot":
        return sorted({_normalize_kv_slot_id(row.get(k)) for k in ("src_kv_slot", "dst_kv_slot")})
    slot = row.get("kv_slot")
    extra_slots = set()
    if op == "generate_deflated_siblings":
        qt = row.get("qwen_turn") if isinstance(row.get("qwen_turn"), dict) else {}
        slot = qt.get("kv_slot", slot)
        if qt.get("prefix_kv_slot"):
            extra_slots.add(_normalize_kv_slot_id(qt["prefix_kv_slot"]))
        for dst in (qt.get("persist_lane_kv_slots") or ()):
            if dst is not None and str(dst).strip():
                extra_slots.add(_normalize_kv_slot_id(dst))
    if op == "generate_raw_tokens" and row.get("slot_id") is not None and str(row["slot_id"]).strip():
        slot = row["slot_id"]
    slots = {_normalize_kv_slot_id(slot)} | extra_slots
    if row.get("prefix_slot_id"):
        slots.add(_normalize_kv_slot_id(row["prefix_slot_id"]))
    return sorted(slots)


def poisoned(slot):
    return {"status": "error", "error_kind": "slot_poisoned", "kv_slot": slot,
            "message": str(PoisonedKvSlotError(slot, "cancelled"))}


def _merge_cancelled(req, result, cancelled, *, survivor_only=False):
    if not cancelled or result.get("error_kind") == "worker_poisoned":
        return result
    if req.get("op") not in _FRONTIER:
        return poisoned(sorted(cancelled)[0])
    outcomes = result.get("outcomes")
    if not isinstance(outcomes, list):
        return result
    it = iter(outcomes)
    merged = []
    for row in req["requests"]:
        targets = cancelled.intersection(frontier_lane_slots(row))
        if survivor_only and targets:
            merged.append({"kv_slot": _normalize_kv_slot_id(row.get("kv_slot")),
                           "response": poisoned(sorted(targets)[0])})
        else:
            outcome = dict(next(it))
            if targets:
                outcome["response"] = poisoned(sorted(targets)[0])
            merged.append(outcome)
    return dict(result, outcomes=merged)


class SlotLeaseTable:
    """One physical engine, with atomic multi-slot reservations and cancellation tombstones."""

    def __init__(self):
        self.lock = threading.Lock()
        self.leases = set()
        self.tombstones = set()
        self.switching = False


class Dispatch:
    def __init__(self, engine, store):
        self.engine = engine
        self.store = store
        self.table = SlotLeaseTable()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-device")
        # A restarted daemon can serve the same URL and stock release as its predecessor.
        self.mount_epoch = 1 + secrets.randbits(63)
        self.last_transition = None
        self.completed = RetryReplies()
        self.pending = {}
        self.warm = set()
        self.metadata = self.read_metadata()
        self.refresh_slots()

    def read_metadata(self):
        return dict(handle_worker_request(self.engine, {"op": "runtime_metadata"}), worker_pid=os.getpid(),
                    mount_epoch=self.mount_epoch)

    def refresh_slots(self, touched=None):
        slots = getattr(self.engine, "_kv_slots", {})
        self.active_count = len(slots)
        if touched is None:
            self.warm.clear()
            touched = slots
        for name in touched:
            slot = slots.get(name)
            if slot is not None and (slot.session_token_ids or slot.past_key_values is not None):
                self.warm.add(name)
            else:
                self.warm.discard(name)

    def check_guard(self, release, epoch):
        bank = (self.metadata.get("provenance") or {}).get("bank_release")
        expected_release = bank["replay_sha256"] if bank else "unreleased"
        if epoch != str(self.mount_epoch) or release != expected_release:
            raise StaleMountEpoch("worker mount epoch or bank release differs from client handshake")

    def error(self, exc):
        if isinstance(exc, StaleMountEpoch):
            return 409, {"status": "error", "error_kind": "stale_mount_epoch", "message": str(exc)}
        if isinstance(exc, ReplyExpiredError):
            return 409, {"status": "error", "error_kind": "reply_evicted", "message": str(exc)}
        if isinstance(exc, RetryCapacityError):
            return 503, {"status": "error", "error_kind": "DaemonBusyError", "message": str(exc)}
        if isinstance(exc, DaemonBusyError):
            return 409, {"status": "error", "error_kind": "DaemonBusyError", "message": str(exc)}
        if isinstance(exc, BlobNotFoundError):
            return 404, {"status": "error", "message": str(exc)}
        if getattr(self.engine, "_worker_poisoned", False):
            return 200, {"status": "error", "error_kind": "worker_poisoned", "message": str(exc)}
        if isinstance(exc, PoisonedKvSlotError):
            return 200, {"status": "error", "error_kind": "slot_poisoned",
                         "kv_slot": exc.slot_id, "message": str(exc)}
        return 200, {"status": "error", "error_kind": "request_error", "message": str(exc)}

    def submit(self, req, key, release, epoch, *, draining=False):
        """Guard and reserve at HTTP admission, before queueing on the sole device thread."""
        table = self.table
        op = req["op"]
        switch = op in _RELOAD
        if op in _METADATA:
            key = None
        fingerprint = hashlib.sha256(json.dumps([req, release, epoch], sort_keys=True).encode()).digest() if key else None
        with table.lock:
            if switch and key and self.last_transition and not table.switching:
                prior_key, prior_fingerprint, reply = self.last_transition
                if key == prior_key and fingerprint == prior_fingerprint:
                    return reply
            if op not in _METADATA:
                self.check_guard(release, epoch)
                if getattr(self.engine, "_worker_poisoned", False):
                    raise RuntimeError(f"worker_poisoned: {self.engine._worker_poison_reason}")
            record = self.pending.get(key)
            if table.switching and record is None:
                raise DaemonBusyError("resident worker is switching cartridges")
            if record:
                previous, future = record
                if previous != fingerprint:
                    raise ValueError("Idempotency key already bound to a different request")
                return future
            if key:
                cached = self.completed.lookup(key, fingerprint)
                if cached is not None:
                    return cached
            if draining and op not in _METADATA and op not in {"drop_kv_slot", "drop_kv_slots_prefix"}:
                raise DaemonBusyError("resident worker is draining")
            if switch and (table.leases or table.tombstones or self.warm - {"default"}):
                raise DaemonBusyError("resident worker has an in-flight request or warm non-default slot")
            if len(table.leases) >= MAX_PENDING_RPC:
                raise RetryCapacityError("resident worker queue is full")
            if key:
                self.completed.reserve(len(self.pending))
            lease = SlotLease(tuple(slots_for(req)))
            for matches in table.tombstones:
                lease.cancelled.update(s for s in lease.slots if matches(s))
            table.leases.add(lease)
            table.switching = switch
            future = self.executor.submit(self._dispatch, req, lease, key, fingerprint)
            if key:
                self.pending[key] = fingerprint, future
            return future

    def _dispatch(self, req, lease, key, fingerprint):
        op = req["op"]
        switch = op in _RELOAD
        table = self.table
        try:
            result = self.execute(req, lease)
        except Exception as exc:
            code, result = self.error(exc)
        else:
            code = 200
        with table.lock:
            switched = False
            try:
                result = _merge_cancelled(req, result, lease.cancelled)
                implicit_slots = op in {"drop_kv_slots_prefix", "generate_deflated_siblings",
                                        "verify_causal_fork_swap", "inspect_bf16_forward"}
                self.refresh_slots(None if switch or implicit_slots else lease.slots)
                switched = switch and result.get("status") == "runtime_metadata"
                if switched:
                    next_epoch = self.mount_epoch + 1
                    if next_epoch >= (1 << 64):
                        raise RuntimeError("mount_epoch exhausted u64")
                    result = dict(result, mount_epoch=next_epoch)
                    self.mount_epoch = next_epoch
                    self.metadata = result
                    self.completed.clear()
                    self.last_transition = (key, fingerprint, self.pending[key][1]) if key else None
                wire = self.completed.encode(code, result)
                if key:
                    self.completed.record(key, fingerprint, code, result, wire=wire)
            except Exception as exc:
                if switched:
                    self.engine._worker_poisoned = True
                    self.engine._worker_poison_reason = f"cannot serialize committed cartridge metadata: {exc}"
                code, result = self.error(exc)
                if key:
                    self.completed.record(key, fingerprint, code, result)
            finally:
                if key:
                    self.pending.pop(key, None)
                table.leases.remove(lease)
                if switch:
                    table.switching = False
        return code, result

    def execute(self, req, lease):
        op = req["op"]
        if op in _RELOAD:
            field = "cartridge_blob_sha256" if op == "reload_cartridge_bundle" else "cartridge_path"
            if field not in req:
                raise ValueError(f"{op} requires {field} (null to unmount)")
            if op == "reload_cartridge_bundle":
                sha = req[field]
                path = self.store.require_path(sha) if sha is not None else None
            else:
                path = req[field]
                sha = req.get("expected_sha256")
            self.engine.reload_cartridge(path, expected_sha256=sha, reset_slots=True,
                                         expected_recurrent_shutter_sha256=req.get("expected_recurrent_shutter_sha256"))
            try:
                return self.read_metadata()
            except Exception as exc:
                self.engine._worker_poisoned = True
                self.engine._worker_poison_reason = f"cannot attest committed cartridge: {exc}"
                raise
        with self.table.lock:
            cancelled = lease.cancelled.copy()
        if cancelled:
            if op not in _FRONTIER:
                return poisoned(sorted(cancelled)[0])
            survivors = [row for row in req["requests"] if not cancelled.intersection(frontier_lane_slots(row))]
            result = (handle_worker_request(self.engine, dict(req, requests=survivors)) if survivors else
                      {"status": "frontier_slot_batch", "outcomes": [], "actual_max_batch_size": 0,
                       "actual_max_batch_size_by_operation": dict.fromkeys(("prefill", "raw", "constrained"), 0)})
            return _merge_cancelled(req, result, cancelled, survivor_only=True)
        response = handle_worker_request(self.engine, req)
        if op in ("runtime_metadata", "hello"):
            response.update(worker_pid=os.getpid(), mount_epoch=self.mount_epoch)
        return response

    def cancel(self, matches, release, epoch):
        table = self.table
        with table.lock:
            self.check_guard(release, epoch)
            if table.switching:
                raise DaemonBusyError("resident worker is switching cartridges")
            if len(table.tombstones) >= MAX_PENDING_CANCELLATIONS:
                raise RetryCapacityError("resident worker cancellation queue is full")
            table.tombstones.add(matches)
            targeted = set()
            for lease in table.leases:
                hit = {s for s in lease.slots if matches(s)}
                lease.cancelled.update(hit)
                targeted.update(hit)
            return self.executor.submit(self._drop_cancelled, matches, targeted)

    def _drop_cancelled(self, matches, targeted):
        table = self.table
        try:
            for name in list(getattr(self.engine, "_kv_slots", {})):
                if matches(name) and self.engine.drop_kv_slot(name):
                    targeted.add(name)
            return sorted(targeted)
        finally:
            with table.lock:
                self.refresh_slots(targeted)
                table.tombstones.remove(matches)
