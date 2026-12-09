"""Cartridge reload, KV slot lifetime, paging and cloning."""
from __future__ import annotations

from .. import engine as _pkg

from collections.abc import Iterable
from typing import Any

from ..batching.step_batcher import BatchStepCursor
from ..kv_snapshots import TurnBoundarySnapshot
from .wire import _InklingKvSlotState


class _SlotOperations:
    def warmup_cuda_step_batcher(
        self,
        batch_sizes: list[int] | tuple[int, ...] = (1, 2, 4),
    ) -> list[int]:
        """Run 1-step dummy `StepBatcher` passes across `batch_sizes` to warm Triton/Inductor caches."""
        warmed: list[int] = []
        valid_sizes = [int(b) for b in batch_sizes if int(b) >= 1]
        if not valid_sizes or getattr(self, "step_batcher", None) is None:
            return warmed
        pfx = "__warmup_slot_"
        try:
            for b_sz in valid_sizes:
                cursors: list[BatchStepCursor] = []
                for idx in range(b_sz):
                    sid = f"{pfx}{idx}"
                    self._kv_slots[sid] = self._new_slot_state()
                    cursors.append(
                        _pkg.BatchStepCursor(
                            slot=self._kv_slots[sid],
                            token_id=_pkg.TOK_MESSAGE_MODEL,
                            resolved_bank=_pkg.BASE_BANK,
                            record_token=False,
                        )
                    )
                _ = self.step_batcher.step_decode_batch(cursors)
                self.drop_kv_slots_prefix(pfx)
                warmed.append(b_sz)
        finally:
            try:
                self.drop_kv_slots_prefix(pfx)
            except Exception:  # noqa: BLE001
                pass
            self.step_batcher.max_observed_batch_size = 0
            self.step_batcher.total_batched_steps = 0
            if getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
                self.torch.cuda.empty_cache()
        return warmed

    @property
    def available_banks(self) -> list[str]:
        return self.sidecar_bank.available_banks

    def _new_slot_state(self) -> _InklingKvSlotState:
        max_b = max(1, int(getattr(getattr(self, "bitmask_buffer", None), "max_slots", 32)))
        b_idx = int(getattr(self, "_next_bitmask_slot_idx", 0)) % max_b
        self._next_bitmask_slot_idx = (b_idx + 1) % max_b
        return _pkg._InklingKvSlotState(
            snapshots=_pkg.TurnBoundarySnapshotStore(
                max_snapshots=4,
                topology=self.topology,
                target_device=self.device,
                pin_memory=False,
            ),
            auto_snapshots=_pkg.TurnBoundarySnapshotStore(
                max_snapshots=2,
                topology=self.topology,
                target_device=self.device,
                pin_memory=False,
            ),
            bitmask_slot_idx=b_idx,
        )

    def _ensure_slot_resident(self, slot: _InklingKvSlotState) -> None:
        if not slot.is_paged_to_cpu:
            return
        _pkg.move_cache_to_device(slot.cache, self.device)
        if slot.last_logits is not None:
            slot.last_logits = slot.last_logits.to(device=self.device)
        slot.snapshots.target_device = self.device
        slot.auto_snapshots.target_device = self.device
        slot.is_paged_to_cpu = False

    def _page_slot_to_cpu(self, slot: _InklingKvSlotState) -> None:
        _pkg.move_cache_to_device(slot.cache, "cpu")
        if slot.last_logits is not None:
            slot.last_logits = slot.last_logits.to(device="cpu")
        slot.snapshots.move_to_device("cpu")
        slot.auto_snapshots.move_to_device("cpu")
        slot.is_paged_to_cpu = True

    def _auto_page_excess_prefix_slots(self, src_id: str, dst_id: str, *, max_resident: int = 2) -> list[str]:
        if str(getattr(self.device, "type", self.device)) != "cuda":
            return []
        job_prefix = self._infer_job_slot_prefix({dst_id}) or self._infer_job_slot_prefix({src_id})
        if job_prefix is None:
            return []
        protected = {src_id, dst_id, self._active_kv_slot_id}
        resident_same_pfx = [
            (sid, st) for sid, st in self._kv_slots.items()
            if sid.startswith(job_prefix) and st.phase != _pkg.SlotPhase.POISONED and st.cache is not None and not st.is_paged_to_cpu
        ]
        excess = len(resident_same_pfx) - max_resident
        if excess <= 0:
            return []
        paged: list[str] = []
        for sid, st in resident_same_pfx:
            if excess <= 0:
                break
            if sid in protected or st.phase != _pkg.SlotPhase.IDLE_COMMITTED:
                continue
            self._page_slot_to_cpu(st)
            paged.append(sid)
            excess -= 1
        return paged

    def _save_auto_boundary_snapshot(self, slot: _InklingKvSlotState) -> None:
        if slot.cache is None:
            return
        seq_len = int(slot.cache.get_seq_length())
        if seq_len > 0:
            slot.auto_snapshots.save_snapshot(f"__auto_len_{seq_len}", slot)

    def _find_best_prefix_snapshot(
        self, slot: _InklingKvSlotState, target_seq_len: int
    ) -> TurnBoundarySnapshot | None:
        cands: list[TurnBoundarySnapshot] = []
        for store in (slot.snapshots, slot.auto_snapshots):
            for snap in store._snapshots.values():
                if snap.seq_len <= target_seq_len and store.can_restore_in_place(snap, slot):
                    cands.append(snap)
        if not cands:
            return None
        return max(cands, key=lambda s: s.seq_len)

    def _resolve_slot_and_id(
        self,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> tuple[str, _InklingKvSlotState]:
        """Resolve `(slot_id, slot)` without mutating `self._active_kv_slot_id` (`S2-2E`)."""
        eff_id = (
            _pkg._normalize_kv_slot_id(slot_id)
            if slot_id is not None
            else self._active_kv_slot_id
        )
        if slot is None:
            slot = self._kv_slots.get(eff_id)
            if slot is None:
                slot = self._new_slot_state()
                self._kv_slots[eff_id] = slot
        self._ensure_slot_resident(slot)
        return eff_id, slot

    def _current_slot(self) -> _InklingKvSlotState:
        slot = self._kv_slots.get(self._active_kv_slot_id)
        if slot is None:
            slot = self._new_slot_state()
            self._kv_slots[self._active_kv_slot_id] = slot
        self._ensure_slot_resident(slot)
        return slot

    def select_kv_slot(self, raw_slot: Any = None) -> str:
        slot_id = _pkg._normalize_kv_slot_id(raw_slot)
        if slot_id not in self._kv_slots:
            self._kv_slots[slot_id] = self._new_slot_state()
        self._active_kv_slot_id = slot_id
        self._ensure_slot_resident(self._kv_slots[slot_id])
        return slot_id

    def _resolve_slot_role_bank(self, slot: _InklingKvSlotState | None) -> str:
        if slot is None:
            return "Base"
        eff_sb = self._effective_sidecar_bank_for_slot(slot)
        if slot.role_bank and slot.role_bank != "Base":
            return eff_sb.resolve_bank_key(slot.role_bank)
        for b_name in reversed(slot.session_token_banks):
            norm_b = _pkg.canonical_manifest_bank(b_name)
            if norm_b.startswith("ExoRole:"):
                return eff_sb.resolve_bank_key(norm_b)
        return "Base"

    def clone_kv_slot_with_role(
        self,
        src_slot: Any,
        dst_slot: Any,
        *,
        dst_role_bank: Any = None,
        reprefill_spans: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Clone `src_slot` into `dst_slot`, executing fast `O(1)` tensor clone when role banks match
        and fresh coalesced batch-prefill (`reprefilled=True`) when switching mounted `ExoRole:*` banks (`D3`)."""
        src_id = _pkg._normalize_kv_slot_id(src_slot)
        dst_id = _pkg._normalize_kv_slot_id(dst_slot)
        self._check_slot_cancelled(src_id)
        self._check_slot_cancelled(dst_id)
        src = self._kv_slots.get(src_id)
        prev_dst = self._kv_slots.get(dst_id)
        if src is not None:
            self._assert_slot_not_poisoned(src, slot_id=src_id)
        if prev_dst is not None:
            self._assert_slot_not_poisoned(prev_dst, slot_id=dst_id)
        eff_sb = self._effective_sidecar_bank_for_slot(src)
        resolved_src = self._resolve_slot_role_bank(src)
        resolved_dst = (
            resolved_src
            if dst_role_bank is None
            else eff_sb.resolve_bank_key(dst_role_bank)
        )

        reprefill_flat_ids: list[int] | None = None
        if reprefill_spans:
            reprefill_flat_ids = [
                int(tid)
                for sp in reprefill_spans
                for tid in (
                    (sp.get("token_ids") if isinstance(sp, dict) else getattr(sp, "token_ids", ()))
                    or ()
                )
            ]

        same_effective_weights = (
            dst_role_bank is None
            or resolved_dst == resolved_src
            or eff_sb.banks_have_identical_weights(resolved_src, resolved_dst)
        )
        can_fast_clone = same_effective_weights and (
            not reprefill_spans
            or (src is not None and reprefill_flat_ids == src.session_token_ids)
        )

        prev_dst_override = prev_dst.sidecar_override if (prev_dst is not None and src_id != dst_id) else None

        release = getattr(eff_sb, "verified_release", None)
        if release is not None and src is not None and src.session_token_ids and src.compiled_overlay_sha != release.replay_sha256:
            raise ValueError("snapshot_prefix_sha256_mismatch: bank release changed")

        def _slot_prefix_sha(tids: list[int], banks: list[str], n_len: int) -> str:
            eff_b = banks if len(banks) == len(tids) else [_pkg.BASE_BANK] * len(tids)
            return _pkg.compute_token_pair_prefix_sha256(list(zip(eff_b[:n_len], tids[:n_len])), release)

        # S4-1: Check missing `src` slot BEFORE mutating or wiping `dst`!
        if src is None and not reprefill_spans:
            return {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": False,
                "reprefilled": False,
                "seq_len": 0,
            }

        if can_fast_clone:
            if src_id == dst_id:
                existed = src is not None
                seq_len = int(src.cache.get_seq_length()) if (src is not None and src.cache is not None) else 0
                if src is not None and dst_role_bank is not None:
                    src.role_bank = resolved_dst
                out_self: dict[str, Any] = {
                    "status": "kv_slot_cloned",
                    "src_kv_slot": src_id,
                    "dst_kv_slot": dst_id,
                    "existed": existed,
                    "reprefilled": False,
                    "seq_len": seq_len,
                }
                if existed and src is not None:
                    out_self["prefix_sha256"] = _slot_prefix_sha(
                        src.session_token_ids, src.session_token_banks, seq_len
                    )
                return out_self
            assert src is not None
            self._ensure_slot_resident(src)
            cloned_cache = _pkg.copy.deepcopy(src.cache) if src.cache is not None else None
            if cloned_cache is not None:
                _pkg.enforce_no_record_past(cloned_cache)
            seq_len = int(cloned_cache.get_seq_length()) if cloned_cache is not None else 0
            if resolved_dst == resolved_src:
                cloned_banks = list(src.session_token_banks)
            else:
                cloned_banks = [
                    resolved_dst
                    if (
                        _pkg.canonical_manifest_bank(old_b).startswith("ExoRole:")
                        or (resolved_src != _pkg.BASE_BANK and old_b == resolved_src)
                    )
                    else old_b
                    for old_b in src.session_token_banks
                ]
            eff_override = (
                src.sidecar_override
                if src.sidecar_override is not None
                else (self._stock_sidecar_bank if src.use_stock_overlay else None)
            )
            fresh_child = self._new_slot_state()
            cloned_token_ids = list(src.session_token_ids)
            if resolved_dst == resolved_src:
                child_ids_tup = tuple(cloned_token_ids)
                child_banks_tup = tuple(cloned_banks)
                for src_store, dst_store in (
                    (src.snapshots, fresh_child.snapshots),
                    (src.auto_snapshots, fresh_child.auto_snapshots),
                ):
                    cloned_store = src_store.clone_store()
                    dst_store.target_device = self.device
                    for sid, snap in cloned_store._snapshots.items():
                        if (
                            snap.seq_len <= len(cloned_token_ids)
                            and (
                                not snap.session_token_ids
                                or snap.session_token_ids[: snap.seq_len]
                                == child_ids_tup[: snap.seq_len]
                            )
                            and (
                                not snap.session_token_banks
                                or snap.session_token_banks[: snap.seq_len]
                                == child_banks_tup[: snap.seq_len]
                            )
                        ):
                            dst_store._snapshots[sid] = snap
            cloned_dst = _pkg._InklingKvSlotState(
                cache=cloned_cache,
                last_logits=src.last_logits.detach().clone() if src.last_logits is not None else None,
                session_token_ids=cloned_token_ids,
                session_token_banks=cloned_banks,
                role_bank=resolved_dst,
                visit41_turn_history=[v.detach().clone() for v in src.visit41_turn_history],
                visit41_pin_basis_cpu=(
                    src.visit41_pin_basis_cpu.detach().clone()
                    if src.visit41_pin_basis_cpu is not None
                    else None
                ),
                visit41_prompt_rows_cpu=(
                    src.visit41_prompt_rows_cpu.detach().clone()
                    if src.visit41_prompt_rows_cpu is not None
                    else None
                ),
                last_step_token_ids=list(src.last_step_token_ids),
                last_captured_sites=_pkg.copy.deepcopy(src.last_captured_sites),
                last_captured_layers=_pkg.copy.deepcopy(src.last_captured_layers),
                active_ll_matcher=src.active_ll_matcher.deep_copy() if src.active_ll_matcher is not None else None,
                active_grammar_span_key=src.active_grammar_span_key,
                utf8_decoder=src.utf8_decoder.clone(),
                snapshots=fresh_child.snapshots,
                auto_snapshots=fresh_child.auto_snapshots,
                is_paged_to_cpu=False,
                bitmask_slot_idx=fresh_child.bitmask_slot_idx,
                overlay_key=src.overlay_key,
                sidecar_override=eff_override,
                use_stock_overlay=src.use_stock_overlay,
                compiled_overlay_sha=src.compiled_overlay_sha if seq_len > 0 else None,
                phase=_pkg.SlotPhase.LEASED,
            )
            self._commit_slot_lease(cloned_dst, dst_id)
            self._kv_slots.pop(dst_id, None)
            self._kv_slots[dst_id] = cloned_dst
            self._unbind_unreferenced_overlay(prev_dst_override)
            self._sync_slot_overlay_pins()
            self._auto_page_excess_prefix_slots(src_id, dst_id)
            return {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": True,
                "reprefilled": False,
                "seq_len": seq_len,
                "prefix_sha256": _slot_prefix_sha(cloned_token_ids, cloned_banks, seq_len),
            }

        # Cross-role switch with distinct weights: rebuild `dst_slot.cache` under `resolved_dst`!
        pairs: list[tuple[str, int]] = []
        if reprefill_spans:
            for sp in reprefill_spans:
                raw_b = sp.get("bank", "Base") if isinstance(sp, dict) else getattr(sp, "bank", "Base")
                raw_tids = sp.get("token_ids") if isinstance(sp, dict) else getattr(sp, "token_ids", ())
                norm_b = _pkg.canonical_manifest_bank(raw_b)
                eff_b = (
                    resolved_dst
                    if norm_b.startswith("ExoRole:")
                    else eff_sb.resolve_bank_key(norm_b)
                )
                for tid in raw_tids or ():
                    pairs.append((eff_b, int(tid)))
        elif src is not None and src.session_token_ids:
            old_len = len(src.session_token_ids)
            old_banks = (
                list(src.session_token_banks)
                if len(src.session_token_banks) == old_len
                else [resolved_src] * old_len
            )
            for old_b, tid in zip(old_banks, src.session_token_ids):
                norm_b = _pkg.canonical_manifest_bank(old_b)
                eff_b = (
                    resolved_dst
                    if (norm_b.startswith("ExoRole:") or (resolved_src != "Base" and old_b == resolved_src))
                    else eff_sb.resolve_bank_key(norm_b)
                )
                pairs.append((eff_b, int(tid)))

        saved_v41_hist = [v.detach().clone() for v in src.visit41_turn_history] if src is not None else []
        saved_v41_pin = (
            src.visit41_pin_basis_cpu.detach().clone()
            if (src is not None and src.visit41_pin_basis_cpu is not None)
            else None
        )
        saved_v41_prompt = (
            src.visit41_prompt_rows_cpu.detach().clone()
            if (src is not None and src.visit41_prompt_rows_cpu is not None)
            else None
        )
        existed = (src is not None) or bool(reprefill_spans)
        dst = self._new_slot_state()
        dst.role_bank = resolved_dst
        dst.visit41_turn_history = saved_v41_hist
        dst.visit41_pin_basis_cpu = saved_v41_pin
        dst.visit41_prompt_rows_cpu = saved_v41_prompt
        if src is not None:
            dst.overlay_key = src.overlay_key
            dst.sidecar_override = (
                src.sidecar_override
                if src.sidecar_override is not None
                else (self._stock_sidecar_bank if src.use_stock_overlay else None)
            )
            dst.use_stock_overlay = src.use_stock_overlay
        if not pairs:
            self._kv_slots[dst_id] = dst
            self._unbind_unreferenced_overlay(prev_dst_override)
            self._sync_slot_overlay_pins()
            out_empty: dict[str, Any] = {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": existed,
                "reprefilled": False,
                "seq_len": 0,
            }
            if existed:
                out_empty["prefix_sha256"] = _pkg.compute_token_pair_prefix_sha256([], release)
            return out_empty

        dst.cache = _pkg.create_inkling_loop_cache(self.text_config, device=self.device)
        self._begin_slot_lease(dst, dst_id)
        try:
            for bank_key, chunk_ids in _pkg.coalesce_bank_token_pairs(pairs):
                self._forward_tokens(bank_key, chunk_ids, slot=dst, slot_id=dst_id, sidecar_bank=eff_sb)
            dst.role_bank = resolved_dst
            self._save_auto_boundary_snapshot(dst)
            self._commit_slot_lease(dst, dst_id)
        except BaseException as exc:
            dst_ov = dst.sidecar_override
            dst.overlay_key = None
            dst.sidecar_override = None
            dst.use_stock_overlay = False
            dst.compiled_overlay_sha = None
            self._poison_slot(dst, f"clone_kv_slot_with_role failed: {exc}")
            self._unbind_unreferenced_overlay(dst_ov)
            raise

        self._kv_slots.pop(dst_id, None)
        self._kv_slots[dst_id] = dst
        self._unbind_unreferenced_overlay(prev_dst_override)
        self._sync_slot_overlay_pins()
        self._auto_page_excess_prefix_slots(src_id, dst_id)
        seq_len = int(dst.cache.get_seq_length())
        out_reprefill: dict[str, Any] = {
            "status": "kv_slot_cloned",
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": existed,
            "reprefilled": True,
            "seq_len": seq_len,
        }
        if existed:
            out_reprefill["prefix_sha256"] = _slot_prefix_sha(
                dst.session_token_ids, dst.session_token_banks, seq_len
            )
        return out_reprefill

    def clone_kv_slot(
        self,
        src_slot: Any,
        dst_slot: Any,
        *,
        dst_role_bank: Any = None,
        reprefill_spans: list[dict[str, Any]] | None = None,
    ) -> Any:
        outcome = self.clone_kv_slot_with_role(
            src_slot,
            dst_slot,
            dst_role_bank=dst_role_bank,
            reprefill_spans=reprefill_spans,
        )
        if dst_role_bank is None and reprefill_spans is None:
            return bool(outcome["existed"])
        return outcome

    def drop_kv_slot(self, raw_slot: Any) -> bool:
        slot_id = _pkg._normalize_kv_slot_id(raw_slot)
        removed = self._kv_slots.pop(slot_id, None)
        if self._active_kv_slot_id == slot_id:
            self._active_kv_slot_id = "default"
        if removed is not None:
            had_gpu_cache = removed.cache is not None and not removed.is_paged_to_cpu
            old_override = removed.sidecar_override
            removed.cache = None
            removed.last_logits = None
            removed.active_ll_matcher = None
            removed.overlay_key = None
            removed.sidecar_override = None
            removed.use_stock_overlay = False
            removed.compiled_overlay_sha = None
            removed.snapshots.clear()
            removed.auto_snapshots.clear()
            removed.session_token_ids.clear()
            removed.session_token_banks.clear()
            removed.visit41_turn_history.clear()
            removed.visit41_pin_basis_cpu = None
            removed.visit41_prompt_rows_cpu = None
            self._unbind_unreferenced_overlay(old_override)
            self._sync_slot_overlay_pins()
            if (had_gpu_cache or not self._kv_slots) and getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
            return True
        return False

    def drop_kv_slots_prefix(self, prefix: str) -> list[str]:
        """Drop all `kv_slot` entries (except `'default'`) matching `prefix` and clear their snapshots."""
        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError("drop_kv_slots_prefix requires a non-empty prefix")
        pfx = prefix.strip()
        matching = sorted(
            sid for sid in list(self._kv_slots.keys()) if sid != "default" and sid.startswith(pfx)
        )
        dropped: list[str] = []
        for sid in matching:
            if self.drop_kv_slot(sid):
                dropped.append(sid)
        self._sync_slot_overlay_pins()
        if dropped and getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        return dropped

    @staticmethod
    def _infer_job_slot_prefix(active_set: set[str]) -> str | None:
        if not active_set or "default" in active_set:
            return None
        prefixes: set[str] = set()
        for sid in active_set:
            if "/" in sid:
                prefixes.add(sid[: sid.index("/") + 1])
            elif "_" in sid:
                prefixes.add(sid[: sid.index("_") + 1])
            else:
                return None
        if len(prefixes) == 1:
            only = next(iter(prefixes))
            return only if len(only) > 1 else None
        return None

    def page_inactive_slots(
        self,
        active_kv_slots: list[Any] | tuple[Any, ...],
        *,
        protected_kv_slots: Iterable[Any] = (),
    ) -> dict[str, Any]:
        """Page inactive actor `48`-visit `DynamicCache` + `conv_states` to CPU RAM (`ADR-02`, `ADR-09`),
        scoping eviction to the caller's `<job_prefix>_` / `<job_prefix>/` namespace under `--jobs > 1`."""
        active_set = {_pkg._normalize_kv_slot_id(s) for s in active_kv_slots if str(s).strip()}
        protected_set = {_pkg._normalize_kv_slot_id(s) for s in protected_kv_slots if str(s).strip()}
        job_prefix = self._infer_job_slot_prefix(active_set)
        paged_to_cpu: list[str] = []
        resident_gpu: list[str] = []

        for slot_id in sorted(self._kv_slots):
            slot = self._kv_slots[slot_id]
            if slot.phase == _pkg.SlotPhase.POISONED:
                continue
            if slot_id in active_set:
                self._ensure_slot_resident(slot)
                resident_gpu.append(slot_id)
                continue
            if slot_id in protected_set or (job_prefix is not None and not slot_id.startswith(job_prefix)):
                if not slot.is_paged_to_cpu:
                    resident_gpu.append(slot_id)
                continue
            self._page_slot_to_cpu(slot)
            paged_to_cpu.append(slot_id)

        return {
            "status": "inactive_slots_paged",
            "paged_to_cpu_slots": paged_to_cpu,
            "resident_gpu_slots": resident_gpu,
        }

    def reset_task_execution_state(
        self,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> None:
        eff_id, eff_slot = self._resolve_slot_and_id(slot, slot_id)
        self._assert_slot_not_poisoned(eff_slot, slot_id=eff_id)
        eff_slot.last_step_token_ids.clear()
        eff_slot.utf8_decoder.reset()
        eff_slot.active_ll_matcher = None
        eff_slot.active_grammar_span_key = None

    def reset_session(
        self,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> None:
        eff_id, eff_slot = self._resolve_slot_and_id(slot, slot_id)
        eff_slot.cache = None
        eff_slot.last_logits = None
        eff_slot.session_token_ids.clear()
        eff_slot.session_token_banks.clear()
        eff_slot.role_bank = _pkg.BASE_BANK
        eff_slot.visit41_turn_history.clear()
        eff_slot.visit41_pin_basis_cpu = None
        eff_slot.visit41_prompt_rows_cpu = None
        eff_slot.last_captured_sites.clear()
        eff_slot.last_captured_layers.clear()
        eff_slot.snapshots.clear()
        eff_slot.auto_snapshots.clear()
        eff_slot.is_paged_to_cpu = False
        eff_slot.phase = _pkg.SlotPhase.IDLE_COMMITTED
        eff_slot.poison_reason = None
        old_override = eff_slot.sidecar_override
        eff_slot.overlay_key = None
        eff_slot.sidecar_override = None
        eff_slot.use_stock_overlay = False
        eff_slot.compiled_overlay_sha = None
        self._unbind_unreferenced_overlay(old_override)
        self._sync_slot_overlay_pins()
        self.reset_task_execution_state(slot=eff_slot, slot_id=eff_id)
        self.active_bank = _pkg.BASE_BANK

    def close(self) -> None:
        _pkg.flush_turn_anchor_states_safetensors()
        self.sidecar_bank.unbind_model()
        self._stock_sidecar_bank.unbind_model()
        for ov_bank in self._overlay_banks_by_sha.values():
            ov_bank.unbind_model()
        self._overlay_banks_by_sha.clear()
        for slot in self._kv_slots.values():
            slot.cache = None
            slot.last_logits = None
            slot.active_ll_matcher = None
            slot.overlay_key = None
            slot.sidecar_override = None
            slot.use_stock_overlay = False
            slot.compiled_overlay_sha = None
            slot.snapshots.clear()
            slot.auto_snapshots.clear()
        self._kv_slots.clear()
        _pkg.gc.collect()
        if getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
