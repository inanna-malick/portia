"""Transactional KV slot phase state machine (`IDLE_COMMITTED | LEASED | POISONED`),
single-lock `SlotLeaseTable`, `PrefixTombstone` reservations, and paging barriers (`[R2-07]`, `[R2-20]`).

Lock Hierarchy Invariant:
    `SlotLeaseTable.cond` (`_sched_cond`, outer lease/reservation lock)
        -> `InklingHttpDaemon.lock` (`self.lock`, inner GPU/engine execution lock)
Never acquire `SlotLeaseTable.cond` while holding `InklingHttpDaemon.lock`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
import threading
import time
from typing import Any


class SlotPhase(StrEnum):
    """Lifecycle phase of a worker KV slot (`[R2-07]`)."""

    IDLE_COMMITTED = "idle_committed"
    LEASED = "leased"
    POISONED = "poisoned"


def format_poisoned_slot_error(slot_id: str, poison_reason: str | None) -> str:
    """Format the canonical fail-closed error message for operations on a poisoned `kv_slot`."""
    reason = (
        str(poison_reason).strip()
        if poison_reason is not None and str(poison_reason).strip()
        else "failed or cancelled operation"
    )
    return (
        f"kv_slot '{slot_id}' is poisoned after failed/cancelled operation ({reason}); "
        f"call reset_session or replay from clean snapshot"
    )


def slot_matches_prefix(slot_id: str, prefix: str, *, include_default: bool = False) -> bool:
    """Return True if `slot_id` falls under `prefix` (sparing `'default'` unless explicitly targeted)."""
    if slot_id == "default" and not (include_default and prefix == "default"):
        return False
    return slot_id.startswith(prefix)


@dataclass(slots=True)
class PrefixTombstone:
    """Active prefix reservation blocking new slot admissions while a prefix cancel/drop drains."""

    prefix: str
    refcount: int = 1
    include_default: bool = False

    def matches(self, slot_id: str) -> bool:
        return slot_matches_prefix(slot_id, self.prefix, include_default=self.include_default)


class SlotLeaseTable:
    """Outer lease, prefix-tombstone, cancellation, and paging-barrier table guarded by `self.cond`."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.pending_spans: deque[Any] = deque()
        self.active_slot_ids: set[str] = set()
        self.cancelled_slot_ids: set[str] = set()
        self.cancelled_prefixes: set[str] = set()
        self.tombstoned_prefixes: dict[str, PrefixTombstone] = {}
        self.tombstoned_slots: dict[str, int] = {}
        self.deferred_drop_slot_ids: set[str] = set()

        self.lab_active: bool = False
        self.paging_barriers_active: int = 0
        self.stop_scheduler: bool = False
        self.active_decode_coro_count: int = 0
        self.decode_tick_epoch: int = 0
        self.prefill_yield_waiters: int = 0

        # Immutable snapshots read lock-free when the caller already holds the inner `engine_lock`:
        self._cancel_snapshot: tuple[frozenset[str], tuple[tuple[str, bool], ...]] = (frozenset(), ())
        self._admissible_decode_hint: bool = False

    def refresh_snapshots_locked(self) -> None:
        """Publish immutable cancellation and decode-waiter snapshots; caller must hold `self.cond`."""
        prefix_rules: dict[str, bool] = {pfx: (pfx == "default") for pfx in self.cancelled_prefixes}
        for pfx, tomb in self.tombstoned_prefixes.items():
            prefix_rules[pfx] = bool(prefix_rules.get(pfx, False) or tomb.include_default)
        self._cancel_snapshot = (
            frozenset(self.cancelled_slot_ids | set(self.tombstoned_slots.keys())),
            tuple(prefix_rules.items()),
        )
        self._admissible_decode_hint = self.has_admissible_decode_locked()

    def is_slot_blocked_locked(self, slot_id: str) -> bool:
        """Return True if `slot_id` is cancelled or covered by an active prefix tombstone (`self.cond` held)."""
        if slot_id in self.cancelled_slot_ids or slot_id in self.tombstoned_slots:
            return True
        for pfx, tomb in self.tombstoned_prefixes.items():
            if tomb.matches(slot_id):
                return True
            if slot_matches_prefix(slot_id, pfx, include_default=tomb.include_default):
                return True
        for pfx in self.cancelled_prefixes:
            if slot_matches_prefix(slot_id, pfx, include_default=(pfx == "default")):
                return True
        return False

    def is_slot_blocked_fast(self, slot_id: str) -> bool:
        """Lock-free check against the immutable cancellation/tombstone snapshot (safe under `engine_lock`)."""
        c_ids, pfx_rules = self._cancel_snapshot
        if slot_id in c_ids:
            return True
        for pfx, inc_default in pfx_rules:
            if slot_matches_prefix(slot_id, pfx, include_default=inc_default):
                return True
        return False

    def has_admissible_decode_locked(self) -> bool:
        """Return True when decode ticks can advance or admit pending spans (`self.cond` held)."""
        if self.stop_scheduler or self.lab_active:
            return False
        if self.active_decode_coro_count > 0:
            return True
        if self.paging_barriers_active > 0:
            return False
        return any(q.slot_id not in self.active_slot_ids for q in self.pending_spans)

    def has_scheduler_work_locked(self) -> bool:
        """Return True when `_scheduler_loop` has pending spans to admit or cancel (`self.cond` held)."""
        if self.lab_active:
            return False
        for q in self.pending_spans:
            if self.is_slot_blocked_locked(q.slot_id):
                return True
            if self.paging_barriers_active == 0 and q.slot_id not in self.active_slot_ids:
                return True
        return False

    def begin_prefix_tombstone_locked(
        self,
        prefix: str,
        *,
        include_default: bool,
        timeout_s: float,
    ) -> tuple[set[str], set[str]]:
        """Register a `PrefixTombstone`, abort matching `_pending_spans`, signal active slots, and wait
        up to `timeout_s` for all matching `_active_slot_ids` to drain (`self.cond` held).

        Returns `(aborted_slot_ids, stuck_active_slot_ids)`. If `stuck_active_slot_ids` is non-empty,
        those slots are recorded in `deferred_drop_slot_ids` so they are poisoned and dropped upon release
        without ever mutating `slot.cache` concurrently from another thread.
        """
        existing = self.tombstoned_prefixes.get(prefix)
        if existing is None:
            self.tombstoned_prefixes[prefix] = PrefixTombstone(
                prefix=prefix,
                refcount=1,
                include_default=include_default,
            )
        else:
            existing.refcount += 1
            existing.include_default = bool(existing.include_default or include_default)
        if include_default or prefix != "default":
            self.cancelled_prefixes.add(prefix)

        aborted: set[str] = set()
        kept: list[Any] = []
        while self.pending_spans:
            q_item = self.pending_spans.popleft()
            if slot_matches_prefix(q_item.slot_id, prefix, include_default=include_default):
                if not q_item.future.done():
                    q_item.future.set_exception(RuntimeError(f"Cancelled kv_slot {q_item.slot_id}"))
                aborted.add(q_item.slot_id)
            else:
                kept.append(q_item)
        self.pending_spans.extend(kept)

        matching_active = {
            sid
            for sid in self.active_slot_ids
            if slot_matches_prefix(sid, prefix, include_default=include_default)
        }
        if matching_active:
            self.cancelled_slot_ids.update(matching_active)
            aborted.update(matching_active)

        self.refresh_snapshots_locked()
        self.cond.notify_all()

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while (
            any(
                slot_matches_prefix(sid, prefix, include_default=include_default)
                for sid in self.active_slot_ids
            )
            and not self.stop_scheduler
        ):
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            self.cond.wait(timeout=min(0.05, rem))

        stuck_active = {
            sid
            for sid in self.active_slot_ids
            if slot_matches_prefix(sid, prefix, include_default=include_default)
        }
        if stuck_active:
            self.deferred_drop_slot_ids.update(stuck_active)
            self.cancelled_slot_ids.update(stuck_active)
            self.refresh_snapshots_locked()

        return aborted, stuck_active

    def finish_prefix_tombstone_locked(self, prefix: str, *, include_default: bool) -> None:
        """Release one `PrefixTombstone` hold on `prefix` and wake blocked waiters (`self.cond` held)."""
        tomb = self.tombstoned_prefixes.get(prefix)
        if tomb is not None:
            tomb.refcount -= 1
            if tomb.refcount <= 0:
                self.tombstoned_prefixes.pop(prefix, None)
        if prefix not in self.tombstoned_prefixes:
            self.cancelled_prefixes.discard(prefix)
            for sid in list(self.cancelled_slot_ids):
                if (
                    sid not in self.deferred_drop_slot_ids
                    and sid not in self.active_slot_ids
                    and slot_matches_prefix(sid, prefix, include_default=include_default)
                ):
                    self.cancelled_slot_ids.discard(sid)
        self.refresh_snapshots_locked()
        self.cond.notify_all()

    def begin_exact_slots_tombstone_locked(
        self,
        slot_ids: list[str] | set[str],
        *,
        timeout_s: float,
    ) -> tuple[set[str], set[str]]:
        """Block and cancel an exact set of `slot_ids` (`0` prefix matching, `B6`)."""
        targets = {s.strip() for s in slot_ids if s and s.strip()}
        if not targets:
            return set(), set()
        for sid in targets:
            self.tombstoned_slots[sid] = self.tombstoned_slots.get(sid, 0) + 1

        aborted: set[str] = set()
        kept: list[Any] = []
        while self.pending_spans:
            q_item = self.pending_spans.popleft()
            if q_item.slot_id in targets:
                if not q_item.future.done():
                    q_item.future.set_exception(RuntimeError(f"Cancelled kv_slot {q_item.slot_id}"))
                aborted.add(q_item.slot_id)
            else:
                kept.append(q_item)
        self.pending_spans.extend(kept)

        matching_active = targets & self.active_slot_ids
        if matching_active:
            self.cancelled_slot_ids.update(matching_active)
            aborted.update(matching_active)

        self.refresh_snapshots_locked()
        self.cond.notify_all()

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while (targets & self.active_slot_ids) and not self.stop_scheduler:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            self.cond.wait(timeout=min(0.05, rem))

        stuck_active = targets & self.active_slot_ids
        if stuck_active:
            self.deferred_drop_slot_ids.update(stuck_active)
            self.cancelled_slot_ids.update(stuck_active)
            self.refresh_snapshots_locked()
        return aborted, stuck_active

    def finish_exact_slots_tombstone_locked(self, slot_ids: list[str] | set[str]) -> None:
        """Release exact-slot tombstone holds after request cancellation completes (`self.cond` held)."""
        targets = {s.strip() for s in slot_ids if s and s.strip()}
        for sid in targets:
            rc = self.tombstoned_slots.get(sid, 0) - 1
            if rc <= 0:
                self.tombstoned_slots.pop(sid, None)
            else:
                self.tombstoned_slots[sid] = rc
            if (
                sid not in self.tombstoned_slots
                and sid not in self.deferred_drop_slot_ids
                and sid not in self.active_slot_ids
                and not any(tomb.matches(sid) for tomb in self.tombstoned_prefixes.values())
            ):
                self.cancelled_slot_ids.discard(sid)
        self.refresh_snapshots_locked()
        self.cond.notify_all()


__all__ = [
    "PrefixTombstone",
    "SlotLeaseTable",
    "SlotPhase",
    "format_poisoned_slot_error",
    "slot_matches_prefix",
]
