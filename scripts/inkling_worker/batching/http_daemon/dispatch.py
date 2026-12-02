from __future__ import annotations

from ..step_batcher import ThinkingBudgetAborted

from .. import http_daemon as _pkg
from . import Any, ThreadFuture, _QueuedSpanRequest


class _RequestDispatch:
    def _verify_bank_release(self, req):
        if req.get("op") in ("runtime_metadata", "hello", "reload_cartridge_bundle"):
            return
        release = getattr(getattr(self.engine, "sidecar_bank", None), "verified_release", None)
        expected = req.get("_expected_bank_release")
        if release is not None and expected != release.replay_sha256:
            raise ValueError("Worker bank release differs from the client handshake")
        if release is None and expected not in (None, "unreleased"):
            raise ValueError("Worker no longer has the requested bank release")

    def _can_schedule_continuously(self) -> bool:
        sb = getattr(self.engine, "step_batcher", None)
        return (
            sb is not None
            and hasattr(sb, "_drive_option_c_turn_coroutine")
            and hasattr(sb, "step_decode_batch")
        )

    def _enqueue_span(self, req: dict[str, Any], *, default_slot: str = "default") -> ThreadFuture[dict[str, Any]]:
        raw_s = req.get("kv_slot")
        slot_id = _pkg._normalize_kv_slot_id(raw_s if raw_s is not None else default_slot)
        fut: ThreadFuture[dict[str, Any]] = _pkg.ThreadFuture()
        with self._sched_cond:
            if self._stop_scheduler:
                raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
            if self._lab_active:
                raise _pkg.DaemonBusyError("Cannot execute worker RPC while an exclusive /lab/* GPU job is active")
            if self.lease_table.is_slot_blocked_locked(slot_id):
                raise RuntimeError(f"Cancelled kv_slot {slot_id}")
            self._verify_bank_release(req)
            self._pending_spans.append(_pkg._QueuedSpanRequest(req=dict(req), slot_id=slot_id, future=fut))
            self.lease_table.refresh_snapshots_locked()
            self._sched_cond.notify_all()
        return fut

    def execute_worker_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute a worker `{op: ...}` payload, co-batching concurrent `generate_span` / `generate_span_batch`
        requests across `[B, 1, D]` decode ticks while interleaving `512`-token prefill chunks."""
        op = req.get("op")
        with self._sched_cond:
            if self._lab_active:
                raise _pkg.DaemonBusyError(
                    f"Cannot execute worker op {op!r} while an exclusive /lab/* GPU job is active"
                )
            if op == "reload_cartridge_bundle":
                if (
                    self._active_slot_ids
                    or self._pending_spans
                    or self._paging_barriers_active > 0
                    or self._tombstoned_prefixes
                ):
                    raise _pkg.DaemonBusyError(
                        "Cannot reload_cartridge_bundle while active decode spans or non-empty episode KV slots exist; "
                        "drop episode KV slots first or pass per-slot cartridge_blob_sha256 overlay"
                    )
                self._lab_active = True
                self.lease_table.refresh_snapshots_locked()

        if op == "reload_cartridge_bundle":
            try:
                with self.lock:
                    if self._has_non_empty_kv_slots():
                        raise _pkg.DaemonBusyError(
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
            req_active = {_pkg._normalize_kv_slot_id(s) for s in raw_active if str(s).strip()}
            raw_protected = req.get("protected_kv_slots") or ()
            req_protected = {_pkg._normalize_kv_slot_id(s) for s in raw_protected if str(s).strip()}
            with self._sched_cond:
                while self._paging_barriers_active > 0 and not self._stop_scheduler:
                    self._sched_cond.wait(timeout=0.05)
                if self._stop_scheduler:
                    raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
                if self._lab_active:
                    raise _pkg.DaemonBusyError(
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
                    self._verify_bank_release(req)
                    return self._handler_fn(self.engine, effective_req)
            finally:
                with self._sched_cond:
                    self._paging_barriers_active = max(0, self._paging_barriers_active - 1)
                    self.lease_table.refresh_snapshots_locked()
                    self._sched_cond.notify_all()

        if op == "generate_span" and self._can_schedule_continuously():
            try:
                return self._enqueue_span(req).result()
            except ThinkingBudgetAborted as aborted:
                return aborted.wire("status")

        if op == "generate_span_batch" and self._can_schedule_continuously():
            specs = req.get("specs") if req.get("specs") is not None else req.get("branches")
            default_slot = _pkg._normalize_kv_slot_id(req.get("kv_slot"))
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
                sid = _pkg._normalize_kv_slot_id(raw_s if raw_s is not None else default_slot)
                if sid in seen_slots:
                    raise ValueError(
                        f"generate_span_batch requires distinct kv_slot IDs across specs; duplicate {sid!r}"
                    )
                seen_slots.add(sid)
                q_items.append(_pkg._QueuedSpanRequest(req=dict(spec), slot_id=sid, future=_pkg.ThreadFuture()))
            with self._sched_cond:
                if self._stop_scheduler:
                    raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
                if self._lab_active:
                    raise _pkg.DaemonBusyError(
                        "Cannot execute generate_span_batch while an exclusive /lab/* GPU job is active"
                    )
                for qi in q_items:
                    if self.lease_table.is_slot_blocked_locked(qi.slot_id):
                        raise RuntimeError(f"Cancelled kv_slot {qi.slot_id}")
                self._verify_bank_release(req)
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
                except ThinkingBudgetAborted as aborted:
                    any_failed = True
                    outcomes.append(aborted.wire("outcome"))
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
            sib_slots = _pkg._resolve_deflated_siblings_slots(req)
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
                    raise _pkg.DaemonBusyError(
                        "Cannot execute generate_deflated_siblings while an exclusive /lab/* GPU job is active"
                    )
                for sid in sib_slots:
                    if self.lease_table.is_slot_blocked_locked(sid):
                        raise RuntimeError(f"Cancelled kv_slot {sid}")
                self._active_slot_ids.update(sib_set)
                self.lease_table.refresh_snapshots_locked()
            try:
                with self.lock:
                    self._verify_bank_release(req)
                    return self._handler_fn(self.engine, req)
            finally:
                self._release_slots(sib_slots)

        touched = _pkg._touched_slots_for_non_span_op(req)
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
                raise _pkg.DaemonBusyError(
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
                self._verify_bank_release(req)
                return self._handler_fn(self.engine, req)
        finally:
            if touched:
                self._release_slots(sorted(touched))
