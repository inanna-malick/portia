from __future__ import annotations

from .. import http_daemon as _pkg
from ..step_batcher import ThinkingBudgetAborted
from . import _ActiveSpanCoroutine, _QueuedSpanRequest, time


class _SpanScheduler:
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
                        _pkg.slot_matches_prefix(sid, pfx, include_default=(pfx == "default"))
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
                with _pkg.suppress(Exception):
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
                            _pkg._ActiveSpanCoroutine(item=item, coro=coro, demand=first_demand)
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
                            with _pkg.suppress(Exception):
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
                                with _pkg.suppress(Exception):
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
                            except ThinkingBudgetAborted as aborted:
                                ac.item.future.set_exception(aborted)
                                finished_slots.append(ac.item.slot_id)
                            except Exception as exc:  # noqa: BLE001
                                if callable(poison_by_id):
                                    poison_by_id(ac.item.slot_id, f"generate_span failed: {exc}")
                                with _pkg.suppress(Exception):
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
