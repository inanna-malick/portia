from __future__ import annotations

from .. import engine as _pkg
from ..kv_slot import PoisonedKvSlotError
from . import Any, _KvSlotState, copy, gc


class _KvSlotLifecycle:
    def _ensure_kv_slot_table(self) -> tuple[dict[str, _KvSlotState], str]:
        slots = self.__dict__.get("_kv_slots")
        if slots is None:
            slots = {"default": _pkg._KvSlotState()}
            self.__dict__["_kv_slots"] = slots
        active_id = self.__dict__.get("_active_kv_slot_id")
        if not isinstance(active_id, str) or not active_id:
            active_id = "default"
            self.__dict__["_active_kv_slot_id"] = active_id
        return slots, active_id

    def _current_slot(self) -> _KvSlotState:
        slots, active_id = self._ensure_kv_slot_table()
        slot = slots.get(active_id)
        if slot is None:
            slot = _pkg._KvSlotState()
            slots[active_id] = slot
        return slot

    def _assert_slot_not_poisoned(self, slot: _KvSlotState, slot_id: str) -> None:
        if getattr(slot, "phase", _pkg._QWEN_PHASE_IDLE) == _pkg._QWEN_PHASE_POISONED:
            reason = getattr(slot, "poison_reason", None) or "failed or cancelled operation"
            raise PoisonedKvSlotError(slot_id, reason)

    def _poison_slot(self, slot: _KvSlotState, operation: str, exc: BaseException) -> BaseException:
        if getattr(slot, "phase", _pkg._QWEN_PHASE_IDLE) != _pkg._QWEN_PHASE_POISONED or not getattr(
            slot, "poison_reason", None
        ):
            slot.poison_reason = f"{operation} failed: {exc}"
        slot.phase = _pkg._QWEN_PHASE_POISONED  # type: ignore[attr-defined]
        slot.past_key_values = None
        slot.last_logits = None
        slot.active_ll_matcher = None
        slot.active_grammar_span_key = None
        slot.rope_deltas = None
        if getattr(slot, "utf8_decoder", None) is not None and hasattr(slot.utf8_decoder, "reset"):
            slot.utf8_decoder.reset()
        self._write_model_rope_deltas(None)
        if isinstance(exc, Exception) and not isinstance(exc, PoisonedKvSlotError):
            _, slot_id = self._ensure_kv_slot_table()
            return PoisonedKvSlotError(slot_id, slot.poison_reason)
        return exc

    @staticmethod
    def _record_forwarded_tokens(slot: _KvSlotState, ids: list[int], bank_key: str = "Base") -> None:
        if isinstance(slot, _pkg._KvSlotState):
            slot.record_tokens(ids, bank_key)
            return
        slot.session_token_ids.extend(ids)
        if hasattr(slot, "session_token_banks"):
            slot.session_token_banks.extend([bank_key] * len(ids))

    def _read_model_rope_deltas(self) -> tuple[Any, ...] | None:
        mdl = getattr(self, "model", None)
        inner = getattr(mdl, "model", None)
        lm = _pkg._unwrap_language_model(mdl)
        if lm is mdl or lm is inner:
            lm = None
        has_outer = mdl is not None and hasattr(mdl, "rope_deltas")
        has_inner = inner is not None and hasattr(inner, "rope_deltas")
        has_lm = lm is not None and hasattr(lm, "rope_deltas")
        if not has_outer and not has_inner and not has_lm:
            return None
        return (
            getattr(mdl, "rope_deltas", None) if has_outer else None,
            getattr(inner, "rope_deltas", None) if has_inner else None,
            getattr(lm, "rope_deltas", None) if has_lm else None,
        )

    def _write_model_rope_deltas(self, triple: tuple[Any, ...] | None) -> None:
        mdl = getattr(self, "model", None)
        inner = getattr(mdl, "model", None)
        lm = _pkg._unwrap_language_model(mdl)
        if lm is mdl or lm is inner:
            lm = None
        if triple is None:
            outer_val, inner_val, lm_val = None, None, None
        elif len(triple) == 2:
            outer_val, inner_val, lm_val = triple[0], triple[1], None
        else:
            outer_val, inner_val, lm_val = triple[0], triple[1], triple[2]
        if mdl is not None and hasattr(mdl, "rope_deltas"):
            mdl.rope_deltas = outer_val
        if inner is not None and hasattr(inner, "rope_deltas"):
            inner.rope_deltas = inner_val
        if lm is not None and hasattr(lm, "rope_deltas"):
            lm.rope_deltas = lm_val

    def select_kv_slot(self, raw_slot: Any = None) -> str:
        slots, active_id = self._ensure_kv_slot_table()
        if (cur := slots.get(active_id)) is not None:
            cur.rope_deltas = self._read_model_rope_deltas()
        slot_id = _pkg._normalize_kv_slot_id(raw_slot)
        if slot_id not in slots:
            slots[slot_id] = _pkg._KvSlotState()
        self.__dict__["_active_kv_slot_id"] = slot_id
        self._write_model_rope_deltas(slots[slot_id].rope_deltas)
        return slot_id

    def clone_kv_slot_with_role(
        self,
        src_slot: Any,
        dst_slot: Any,
        *,
        dst_role_bank: Any = None,
        reprefill_spans: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        slots, active_id = self._ensure_kv_slot_table()
        if (cur := slots.get(active_id)) is not None:
            cur.rope_deltas = self._read_model_rope_deltas()
        src_id = _pkg._normalize_kv_slot_id(src_slot)
        dst_id = _pkg._normalize_kv_slot_id(dst_slot)
        src = slots.get(src_id)
        old_dst = slots.get(dst_id)
        if src_id == dst_id and dst_role_bank is None and not reprefill_spans:
            # A same-slot, unmodified clone is a read-only residency probe. A
            # locally poisoned tip must miss so the caller can reset and replay.
            usable = src is not None and src.phase != _pkg._QWEN_PHASE_POISONED
            return {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": usable,
                "reprefilled": False,
                "seq_len": len(src.session_token_ids) if usable else 0,
                "prefix_sha256": src.resident_prefix_sha256(getattr(self, "_mounted_banks_sha256", None), getattr(self, "_verified_release", None)) if usable else None,
            }
        if src is not None:
            self._assert_slot_not_poisoned(src, src_id)
        if old_dst is not None:
            self._assert_slot_not_poisoned(old_dst, dst_id)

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

        resolved_src = getattr(src, "role_bank", "Base") if src is not None else "Base"
        resolved_dst = (
            resolved_src
            if dst_role_bank is None
            else _pkg.resolve_fallback_bank_key(dst_role_bank, getattr(self, "cartridges", {}), getattr(self, "_verified_release", None))
        )

        carts = getattr(self, "cartridges", {})
        reprefill_flat_ids: list[int] | None = None
        reprefill_flat_banks: list[str] | None = None
        reprefill_pairs: list[tuple[str, int]] = []
        if reprefill_spans:
            reprefill_flat_ids = []
            reprefill_flat_banks = []
            for sp in reprefill_spans:
                raw_b = sp.get("bank") if isinstance(sp, dict) else getattr(sp, "bank", None)
                raw_tids = sp.get("token_ids") if isinstance(sp, dict) else getattr(sp, "token_ids", ())
                if raw_b is None or not str(raw_b).strip():
                    eff_b = resolved_dst
                else:
                    norm_b = _pkg.canonical_manifest_bank(raw_b)
                    eff_b = (
                        resolved_dst
                        if norm_b.startswith("ExoRole:")
                        else _pkg.resolve_fallback_bank_key(norm_b, carts, getattr(self, "_verified_release", None))
                    )
                for tid in raw_tids or ():
                    tid_i = int(tid)
                    reprefill_flat_ids.append(tid_i)
                    reprefill_flat_banks.append(eff_b)
                    reprefill_pairs.append((eff_b, tid_i))

        same_effective_weights = dst_role_bank is None or resolved_dst == resolved_src
        expected_last_bank = reprefill_flat_banks[-1] if reprefill_flat_banks else resolved_dst
        can_fast_clone = same_effective_weights and (
            not reprefill_spans
            or (
                src is not None
                and src.past_key_values is not None
                and src.last_logits is not None
                and getattr(src, "mux_spec_sha256", None) is None
                and reprefill_flat_ids == src.session_token_ids
                and reprefill_flat_banks == list(getattr(src, "session_token_banks", ()))
                and getattr(src, "last_logits_bank", resolved_src) == expected_last_bank
            )
        )

        if can_fast_clone:
            assert src is not None
            if src_id == dst_id:
                if dst_role_bank is not None:
                    src.role_bank = resolved_dst
                return {
                    "status": "kv_slot_cloned",
                    "src_kv_slot": src_id,
                    "dst_kv_slot": dst_id,
                    "existed": True,
                    "reprefilled": False,
                    "seq_len": len(src.session_token_ids),
                }
            # Stage all cloned tensors/decoders/matchers BEFORE mutating `old_dst` or `slots[dst_id]` (`R2-19` atomicity):
            cloned_pkv = _pkg._clone_past_key_values(src.past_key_values)
            if (
                src.last_logits is not None
                and callable(getattr(src.last_logits, "detach", None))
                and callable(getattr(src.last_logits, "clone", None))
            ):
                cloned_logits: Any = src.last_logits.detach().clone()
            elif hasattr(src.last_logits, "clone") and callable(src.last_logits.clone):
                cloned_logits = src.last_logits.clone()
            else:
                cloned_logits = copy.deepcopy(src.last_logits)
            src_dec = getattr(src, "utf8_decoder", None)
            if isinstance(src_dec, _pkg.IncrementalUtf8Decoder):
                decoder = src_dec.clone()
            else:
                decoder = _pkg._new_utf8_decoder()
                if src_dec is not None and hasattr(src_dec, "getstate"):
                    decoder.setstate(src_dec.getstate())
            # ColdSeam4: grammar matchers NEVER leak into cloned branches (each span installs its own `.lark` matcher).
            cloned_rope = _pkg._clone_past_key_values(src.rope_deltas)
            cloned_captured = copy.deepcopy(src.last_captured_layers)
            cloned_toks = list(src.session_token_ids)
            cloned_banks = (
                list(src.session_token_banks)
                if len(getattr(src, "session_token_banks", ())) == len(cloned_toks)
                else [resolved_dst] * len(cloned_toks)
            )
            staged_dst = _pkg._KvSlotState(
                past_key_values=cloned_pkv,
                last_logits=cloned_logits,
                session_token_ids=cloned_toks,
                session_token_banks=cloned_banks,
                last_step_token_ids=list(src.last_step_token_ids),
                last_captured_layers=cloned_captured,
                active_ll_matcher=None,
                active_grammar_span_key=None,
                utf8_decoder=decoder,
                rope_deltas=cloned_rope,
                last_logits_bank=getattr(src, "last_logits_bank", "Base"),
                role_bank=resolved_dst,
                mux_state=getattr(src, "mux_state", None),
                mux_spec_sha256=getattr(src, "mux_spec_sha256", None),
                kv_banks_sha256=getattr(src, "kv_banks_sha256", None),
            )
            if isinstance(src, _pkg._KvSlotState) and len(src.session_token_ids) == len(src.session_token_banks):
                staged_dst._prefix_hash = src._prefix_hash.copy()
                staged_dst._hashed_tokens = src._hashed_tokens
            if old_dst is not None:
                old_dst.past_key_values, old_dst.last_logits, old_dst.active_ll_matcher = None, None, None
                old_dst.rope_deltas = None
            slots[dst_id] = staged_dst
            if active_id == dst_id:
                self._write_model_rope_deltas(cloned_rope)
            return {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": True,
                "reprefilled": False,
                "seq_len": len(cloned_toks),
            }

        # Cross-role switch or explicit `reprefill_spans` rebuild staged atomically BEFORE touching `slots[dst_id]`:
        pairs: list[tuple[str, int]] = []
        if reprefill_spans:
            pairs = list(reprefill_pairs)
        elif src is not None and src.session_token_ids:
            old_len = len(src.session_token_ids)
            old_banks = (
                list(src.session_token_banks)
                if len(getattr(src, "session_token_banks", ())) == old_len
                else [resolved_src] * old_len
            )
            for old_b, tid in zip(old_banks, src.session_token_ids):
                norm_b = _pkg.canonical_manifest_bank(old_b)
                eff_b = (
                    resolved_dst
                    if (norm_b.startswith("ExoRole:") or (resolved_src != "Base" and old_b == resolved_src))
                    else _pkg.resolve_fallback_bank_key(norm_b, carts, getattr(self, "_verified_release", None))
                )
                pairs.append((eff_b, int(tid)))

        staged_reprefill = _pkg._KvSlotState(role_bank=resolved_dst)
        if pairs:
            coalesced: list[tuple[str, list[int]]] = []
            for b_key, tid in pairs:
                if coalesced and coalesced[-1][0] == b_key:
                    coalesced[-1][1].append(tid)
                else:
                    coalesced.append((b_key, [tid]))
            saved_active_rope = self._read_model_rope_deltas()
            try:
                self._write_model_rope_deltas(None)
                pkv_acc: Any = None
                logits_acc: Any = None
                last_b = "Base"
                for b_key, chunk_ids in coalesced:
                    self._mount_bank(b_key)
                    with self.torch.no_grad():
                        out = self.model(
                            input_ids=self.torch.tensor([chunk_ids], dtype=self.torch.long, device=self.device),
                            cache=pkv_acc,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    pkv_acc = out.cache
                    logits_acc = out.logits[0, -1, :]
                    last_b = self.active_bank
                    staged_reprefill.record_tokens(chunk_ids, b_key)
                staged_reprefill.past_key_values = pkv_acc
                staged_reprefill.last_logits = logits_acc
                staged_reprefill.last_logits_bank = last_b
                staged_reprefill.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
                staged_reprefill.rope_deltas = self._read_model_rope_deltas()
            finally:
                self._write_model_rope_deltas(saved_active_rope)

        if old_dst is not None:
            old_dst.past_key_values, old_dst.last_logits, old_dst.active_ll_matcher = None, None, None
            old_dst.rope_deltas = None
        slots[dst_id] = staged_reprefill
        if active_id == dst_id:
            self._write_model_rope_deltas(staged_reprefill.rope_deltas)
        return {
            "status": "kv_slot_cloned",
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": (src is not None) or bool(reprefill_spans),
            "reprefilled": bool(pairs),
            "seq_len": len(staged_reprefill.session_token_ids),
        }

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
        slots, active_id = self._ensure_kv_slot_table()
        slot_id = _pkg._normalize_kv_slot_id(raw_slot)
        removed = slots.pop(slot_id, None)
        if active_id == slot_id:
            self.__dict__["_active_kv_slot_id"] = "default"
            def_rope = slots["default"].rope_deltas if "default" in slots else None
            self._write_model_rope_deltas(def_rope)
        if removed is not None:
            removed.past_key_values, removed.last_logits, removed.active_ll_matcher = None, None, None
            removed.rope_deltas = None
            removed.session_token_ids.clear()
            if hasattr(removed, "session_token_banks"):
                removed.session_token_banks.clear()
            removed.last_step_token_ids.clear()
            removed.last_captured_layers.clear()
            if isinstance(getattr(removed, "_pin_subspace_cache", None), dict):
                removed._pin_subspace_cache.clear()
            return True
        return False

    def drop_kv_slots_prefix(self, raw_prefix: str) -> list[str]:
        if not isinstance(raw_prefix, str) or not (prefix := raw_prefix.strip()):
            raise ValueError("drop_kv_slots_prefix requires a non-empty prefix")
        slots, _ = self._ensure_kv_slot_table()
        return [key for key in sorted(slots) if key.startswith(prefix) and self.drop_kv_slot(key)]

    def _reset_cartridge_kv(self, reset_slots: bool) -> None:
        self._write_model_rope_deltas(None)
        if isinstance(g_cache := self.__dict__.get("grammar_cache"), _pkg.GrammarCache) and reset_slots:
            g_cache.clear()
        if reset_slots:
            self._kv_slots = {"default": _KvSlotState()}
            self._active_kv_slot_id = "default"
            _pkg.trim_process_heap()
            return
        # The stdio diagnostics can explicitly replay their histories in a new bank epoch.
        slots, _ = self._ensure_kv_slot_table()
        for slot in slots.values():
            slot.past_key_values = None
            slot.rope_deltas = None
            slot.last_logits = None
            slot.last_logits_bank = "Uninitialized"
            slot.mux_state = None
            slot.mux_spec_sha256 = None
            slot.kv_banks_sha256 = None
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = None
            if isinstance(getattr(slot, "_pin_subspace_cache", None), dict):
                slot._pin_subspace_cache.clear()

    def _release_accelerator_cache(self) -> None:
        _pkg.trim_process_heap()
        torch_mod = getattr(self, "torch", None)
        if torch_mod is None:
            return
        if getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        elif getattr(torch_mod, "mps", None) is not None and hasattr(torch_mod.mps, "empty_cache"):
            try:
                torch_mod.mps.empty_cache()
            except Exception:
                pass

    past_key_values = property(lambda self: self._current_slot().past_key_values, lambda self, v: setattr(self._current_slot(), "past_key_values", v))
    last_logits = property(lambda self: self._current_slot().last_logits, lambda self, v: setattr(self._current_slot(), "last_logits", v))
    session_token_ids = property(lambda self: self._current_slot().session_token_ids, lambda self, v: setattr(self._current_slot(), "session_token_ids", v))
    _last_step_token_ids = property(lambda self: self._current_slot().last_step_token_ids, lambda self, v: setattr(self._current_slot(), "last_step_token_ids", v))
    _last_captured_layers = property(lambda self: self._current_slot().last_captured_layers, lambda self, v: setattr(self._current_slot(), "last_captured_layers", v))
    active_ll_matcher = property(lambda self: self._current_slot().active_ll_matcher, lambda self, v: setattr(self._current_slot(), "active_ll_matcher", v))
    _active_grammar_span_key = property(lambda self: self._current_slot().active_grammar_span_key, lambda self, v: setattr(self._current_slot(), "active_grammar_span_key", v))
    _utf8_decoder = property(
        lambda self: self._current_slot().utf8_decoder,
        lambda self, v: setattr(self._current_slot(), "utf8_decoder", _pkg._new_utf8_decoder() if v is None else v),
    )
