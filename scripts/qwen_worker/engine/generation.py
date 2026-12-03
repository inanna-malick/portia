from __future__ import annotations

from functools import cached_property
import hashlib

from worker_common.sampling import QwenSamplingVocabulary

from .. import engine as _pkg
from . import Any, PinnedGpuBitmaskBuffer, _KvSlotState


class _TokenGeneration:
    @cached_property
    def _sampling_vocabulary(self) -> QwenSamplingVocabulary:
        return QwenSamplingVocabulary.from_tokenizer(self.tokenizer)

    def _coalesce_bank_token_runs(
        self,
        token_ids: list[int],
        raw_banks: list[str],
        *,
        default_bank: str,
    ) -> list[tuple[str, list[int]]]:
        if not token_ids:
            return []
        carts = getattr(self, "cartridges", {})
        eff_banks = (
            [_pkg.resolve_fallback_bank_key(b_raw, carts, getattr(self, "_verified_release", None)) for b_raw in raw_banks]
            if len(raw_banks) == len(token_ids)
            else [_pkg.resolve_fallback_bank_key(default_bank, carts, getattr(self, "_verified_release", None))] * len(token_ids)
        )
        coalesced: list[tuple[str, list[int]]] = []
        for eff_b, tid in zip(eff_banks, token_ids):
            if coalesced and coalesced[-1][0] == eff_b:
                coalesced[-1][1].append(int(tid))
            else:
                coalesced.append((eff_b, [int(tid)]))
        return coalesced

    def _replay_coalesced_bank_runs(
        self,
        runs: list[tuple[str, list[int]]],
        *,
        past_key_values: Any = None,
    ) -> tuple[Any, Any]:
        pkv_acc = past_key_values
        last_logits: Any = None
        for eff_b, chunk_ids in runs:
            if not chunk_ids:
                continue
            self._mount_bank(eff_b)
            with self.torch.no_grad():
                out = self.model(
                    input_ids=self.torch.tensor([chunk_ids], dtype=self.torch.long, device=self.device),
                    cache=pkv_acc,
                    use_cache=True,
                    logits_to_keep=1,
                )
            pkv_acc = out.cache
            last_logits = out.logits[0, -1, :]
        return pkv_acc, last_logits

    def _record_replayed_prefix(self, slot: _KvSlotState, runs: list[tuple[str, list[int]]]) -> None:
        # Replaying after a reload can resolve an old bank to Base. Hash the
        # physical forward passes again, including all tokens before the tip.
        slot.session_token_ids.clear()
        slot.session_token_banks.clear()
        for effective_bank, token_ids in runs:
            self._record_forwarded_tokens(slot, token_ids, effective_bank)

    def _forward_tokens(self, bank: Any, ids: list[int]) -> None:
        self._mount_bank(bank)
        target_bank = self.active_bank
        slot = self._current_slot()
        if not getattr(self, "_in_mux_scope", False):
            slot.mux_state = None
            slot.mux_spec_sha256 = None
        saved_prev_ids: list[int] | None = None
        saved_prev_banks: list[str] | None = None
        has_banks_attr = hasattr(slot, "session_token_banks")
        try:
            forward_ids = [int(t) for t in ids]
            pkv_base = slot.past_key_values
            replayed_prefix_runs: list[tuple[str, list[int]]] = []
            if pkv_base is None and slot.session_token_ids:
                prev_ids = [int(t) for t in slot.session_token_ids]
                raw_prev_banks = list(getattr(slot, "session_token_banks", []))
                saved_prev_ids = list(prev_ids)
                if has_banks_attr:
                    saved_prev_banks = list(raw_prev_banks)
                runs = self._coalesce_bank_token_runs(
                    prev_ids,
                    raw_prev_banks,
                    default_bank=target_bank,
                )
                slot.session_token_ids.clear()
                if has_banks_attr:
                    slot.session_token_banks.clear()
                self._clear_model_rope_on_reset(slot)
                if len(runs) == 1 and runs[0][0] == target_bank:
                    forward_ids = prev_ids + forward_ids
                else:
                    if runs and runs[-1][0] == target_bank:
                        replayed_prefix_runs = runs[:-1]
                        forward_ids = runs[-1][1] + forward_ids
                    else:
                        replayed_prefix_runs = runs
                    if replayed_prefix_runs:
                        pkv_base, last_pre_logits = self._replay_coalesced_bank_runs(replayed_prefix_runs)
                        if not forward_ids:
                            slot.past_key_values = pkv_base
                            slot.last_logits = last_pre_logits
                            slot.last_captured_layers.clear()
                            slot.last_logits_bank = self.active_bank
                            slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
                            slot.rope_deltas = self._read_model_rope_deltas()
                            for eff_b, chunk_ids in replayed_prefix_runs:
                                self._record_forwarded_tokens(slot, chunk_ids, eff_b)
                            self._mount_bank(target_bank)
                            return
                    self._mount_bank(target_bank)
            if not forward_ids:
                return
            with self.torch.no_grad():
                out = self.model(
                    input_ids=self.torch.tensor([forward_ids], dtype=self.torch.long, device=self.device),
                    cache=pkv_base,
                    use_cache=True,
                    logits_to_keep=1,
                )
            slot.past_key_values, slot.last_logits = out.cache, out.logits[0, -1, :]
            slot.last_captured_layers.clear()
            slot.last_logits_bank = self.active_bank
            slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
            slot.rope_deltas = self._read_model_rope_deltas()
            for eff_b, chunk_ids in replayed_prefix_runs:
                self._record_forwarded_tokens(slot, chunk_ids, eff_b)
            self._record_forwarded_tokens(slot, forward_ids, self.active_bank)
        except BaseException as exc:
            if saved_prev_ids is not None:
                slot.session_token_ids.clear()
                slot.session_token_ids.extend(saved_prev_ids)
                if saved_prev_banks is not None and has_banks_attr:
                    slot.session_token_banks.clear()
                    slot.session_token_banks.extend(saved_prev_banks)
            raise self._poison_slot(slot, "_forward_tokens", exc)

    def prefill(
        self,
        bank: Any,
        _pen: str = "HarnessPen",
        text: str = "",
        *,
        reset_kv: bool = False,
        token_batches: list[list[int]] | None = None,
    ) -> list[int]:
        del _pen
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        do_reset = bool(reset_kv)
        if not do_reset:
            self._assert_slot_not_poisoned(slot, active_id)
        batches = token_batches if token_batches is not None else [
            self.tokenizer.encode(text, add_special_tokens=False)
        ]
        self._mount_bank(bank)
        try:
            self._begin_prefill(slot, do_reset)
            forwarded: list[int] = []
            for batch in batches:
                ids = [int(t) for t in batch]
                if ids:
                    self._forward_tokens(bank, ids)
                    forwarded.extend(ids)
            slot.phase = _pkg._QWEN_PHASE_IDLE  # type: ignore[attr-defined]
            slot.poison_reason = None  # type: ignore[attr-defined]
            return forwarded
        except BaseException as exc:
            raise self._poison_slot(slot, "prefill", exc)

    def _begin_prefill(self, slot: _KvSlotState, reset_kv: bool) -> None:
        slot.phase = _pkg._QWEN_PHASE_LEASED
        slot.active_ll_matcher, slot.active_grammar_span_key = None, None
        slot.span_error = None
        self._utf8_incremental_decoder().reset()
        if reset_kv:
            slot.past_key_values, slot.last_logits = None, None
            slot.mux_state = None
            slot.mux_spec_sha256 = None
            slot.kv_banks_sha256 = None
            slot.poison_reason = None
            slot.session_token_ids.clear()
            if hasattr(slot, "session_token_banks"):
                slot.session_token_banks.clear()
            slot.last_step_token_ids.clear()
            slot.last_captured_layers.clear()
            self._clear_model_rope_on_reset(slot)

    def _clear_model_rope_on_reset(self, slot: _KvSlotState) -> None:
        self._write_model_rope_deltas(None)
        slot.rope_deltas = None

    def _ensure_bitmask_buffer(self, vocab_sz: int, dev: Any) -> PinnedGpuBitmaskBuffer:
        buf = self.__dict__.get("_bitmask_buffer")
        if (
            not isinstance(buf, _pkg.PinnedGpuBitmaskBuffer)
            or buf.vocab_size != int(vocab_sz)
            or buf.natural_vocab_limit != vocab_sz
        ):
            buf = _pkg.PinnedGpuBitmaskBuffer(
                vocab_size=int(vocab_sz),
                device=dev,
                natural_vocab_limit=vocab_sz,
            )
            self.__dict__["_bitmask_buffer"] = buf
        return buf

    def _get_ll_bitmask_buffers(self, vocab_sz: int, dev: Any) -> tuple[Any, Any | None]:
        buf = self._ensure_bitmask_buffer(int(vocab_sz), dev)
        cpu_mask, gpu_mask = buf._ensure_buffers(int(vocab_sz), dev)
        return cpu_mask[0:1], (gpu_mask[0:1] if gpu_mask is not None else None)

    def _check_ll_matcher(self, matcher: Any, operation: str) -> None:
        if matcher.is_error():
            raise self._current_slot().fail_span(f"llguidance matcher error during {operation}: {matcher.get_error()}")

    def _apply_ll_bitmask(self, matcher: Any, logits: Any, *, legal_stop_token_ids: tuple[int, ...] = ()) -> Any:
        if _pkg.llguidance is None:
            raise RuntimeError("llguidance is required when active_ll_matcher is mounted")
        self._check_ll_matcher(matcher, "bitmask")
        ll_tok = self._ensure_ll_tokenizer()
        vocab_sz = int(ll_tok.vocab_size)
        limit = min(vocab_sz, len(self.tokenizer))
        buf = self._ensure_bitmask_buffer(vocab_sz, logits.device)
        raw_logits = logits
        if raw_logits.device.type == "cuda":
            try:
                cuda_logits = raw_logits.detach().float().clone()
                masked = buf.apply_matcher_mask_inplace(
                    matcher, cuda_logits, legal_stop_token_ids=legal_stop_token_ids
                )
            except (NotImplementedError, RuntimeError):
                self._check_ll_matcher(matcher, "bitmask")
                cpu_logits = raw_logits.detach().to("cpu", dtype=self.torch.float32).clone()
                masked = buf.apply_matcher_mask_inplace(
                    matcher, cpu_logits, legal_stop_token_ids=legal_stop_token_ids
                )
        else:
            cpu_logits = raw_logits.detach().to("cpu", dtype=self.torch.float32).clone()
            masked = buf.apply_matcher_mask_inplace(
                matcher, cpu_logits, legal_stop_token_ids=legal_stop_token_ids
            )
        self._check_ll_matcher(matcher, "bitmask")
        special = set(getattr(self.tokenizer, "all_special_ids", ())) | {ll_tok.eos_token}
        blocked = [tid for tid in special.difference(legal_stop_token_ids) if 0 <= tid < masked.numel()]
        masked[blocked] = float("-inf")
        masked[limit:] = float("-inf")
        if not self.torch.isfinite(masked).any().item():
            raise self._current_slot().fail_span("llguidance bitmask has no finite legal token before span delimiter")
        return masked

    def refresh_slot_last_logits(
        self,
        bank: Any,
        *,
        effective_logits_bank: str | None = None,
        before_final_token_fn: Any = None,
    ) -> None:
        """Recompute `slot.last_logits` on `(kv_len - 1)` prefix + final token for the active slot."""
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        kv_len = len(slot.session_token_ids)
        if kv_len < 1:
            raise ValueError(f"Slot {active_id!r} has no session_token_ids to refresh last_logits")
        prefix_ids = list(slot.session_token_ids[:-1])
        final_tid = int(slot.session_token_ids[-1])
        pkv = slot.past_key_values
        can_crop_pure_gqa = (
            kv_len == 1
            or (
                pkv is not None
                and hasattr(pkv, "layers")
                and len(pkv.layers) > 0
                and all(
                    not hasattr(lyr, "conv_states")
                    and not hasattr(lyr, "recurrent_states")
                    and isinstance(getattr(lyr, "keys", None), self.torch.Tensor)
                    and isinstance(getattr(lyr, "values", None), self.torch.Tensor)
                    and lyr.keys.ndim == 4
                    and int(lyr.keys.shape[-2]) == kv_len
                    and int(lyr.values.shape[-2]) == kv_len
                    for lyr in pkv.layers
                )
            )
        )
        has_recorded_banks = len(getattr(slot, "session_token_banks", ())) == kv_len
        target_bank = _pkg.resolve_fallback_bank_key(bank, getattr(self, "cartridges", {}), getattr(self, "_verified_release", None))
        try:
            if (
                pkv is None
                and has_recorded_banks
                and before_final_token_fn is None
                and effective_logits_bank is None
            ):
                replay_banks = list(slot.session_token_banks[:-1]) + [target_bank]
                coalesced_all = self._coalesce_bank_token_runs(
                    list(slot.session_token_ids),
                    replay_banks,
                    default_bank=target_bank,
                )
                self._write_model_rope_deltas(None)
                pkv_full, last_logits = self._replay_coalesced_bank_runs(coalesced_all)
                slot.past_key_values = pkv_full
                slot.last_logits = last_logits
                slot.last_captured_layers.clear()
                slot.last_logits_bank = self.active_bank
                slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
                slot.rope_deltas = self._read_model_rope_deltas()
                self._record_replayed_prefix(slot, coalesced_all)
                return

            replayed_prefix = None
            if kv_len == 1:
                pkv_prefix: Any = None
                self._write_model_rope_deltas(None)
            elif can_crop_pure_gqa:
                pkv_prefix = _pkg._clone_past_key_values(pkv)
                for lyr in pkv_prefix.layers:
                    lyr.keys = lyr.keys[:, :, : kv_len - 1, :].contiguous()
                    lyr.values = lyr.values[:, :, : kv_len - 1, :].contiguous()
                if hasattr(pkv_prefix, "_seen_tokens"):
                    pkv_prefix._seen_tokens = kv_len - 1
                self._write_model_rope_deltas(slot.rope_deltas)
            else:
                raw_prefix_banks = list(slot.session_token_banks[:-1]) if has_recorded_banks else []
                coalesced = self._coalesce_bank_token_runs(
                    prefix_ids,
                    raw_prefix_banks,
                    default_bank="Base",
                )
                self._write_model_rope_deltas(None)
                pkv_prefix, _ = self._replay_coalesced_bank_runs(coalesced)
                replayed_prefix = coalesced

            self._mount_bank(bank)
            if callable(before_final_token_fn):
                before_final_token_fn()
            with self.torch.no_grad():
                out = self.model(
                    input_ids=self.torch.tensor([[final_tid]], dtype=self.torch.long, device=self.device),
                    cache=pkv_prefix,
                    use_cache=True,
                    logits_to_keep=1,
                )
            slot.past_key_values = out.cache
            slot.last_logits = out.logits[0, -1, :]
            slot.last_captured_layers.clear()
            eff_label = effective_logits_bank if effective_logits_bank is not None else self.active_bank
            slot.last_logits_bank = eff_label
            slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
            slot.rope_deltas = self._read_model_rope_deltas()
            if replayed_prefix is not None:
                self._record_replayed_prefix(slot, [*replayed_prefix, (eff_label, [final_tid])])
            elif has_recorded_banks:
                slot.session_token_banks[-1] = eff_label
        except BaseException as exc:
            raise self._poison_slot(slot, "refresh_slot_last_logits", exc)

    def sample_token(
        self,
        bank: Any,
        _pen: str = "PayloadPen",
        phase: str = "PayloadBody",
        allowed_token_ids: list[int] | None = None,
        grammar_spec: dict[str, Any] | str | None = None,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[int, str]:
        del _pen
        self._validate_sample_seed(seed)
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        resolved_bank = _pkg.resolve_fallback_bank_key(bank, getattr(self, "cartridges", {}), getattr(self, "_verified_release", None))
        self._check_sample_span(bank, phase, grammar_spec)
        if self._sample_needs_refresh(slot, resolved_bank, capture_layers, capture_residual):
            if capture_layers:
                self.capture_layers_during(
                    capture_layers, capture_residual, lambda: self.refresh_slot_last_logits(resolved_bank)
                )
            else:
                self.refresh_slot_last_logits(resolved_bank)
        self._begin_sample_span(bank, phase, grammar_spec)
        self._mount_bank(bank)
        logits = (
            slot.last_logits.detach().float().clone()
            if getattr(slot.last_logits.device, "type", "cpu") == "cuda"
            else slot.last_logits.detach().to("cpu", dtype=self.torch.float32).clone()
        )
        if slot.active_ll_matcher is not None:
            logits = self._apply_ll_bitmask(slot.active_ll_matcher, logits)
        return self._finish_sample_token(
            slot, phase, logits, allowed_token_ids, temperature=temperature, top_p=top_p, min_p=min_p, seed=seed
        )

    @staticmethod
    def _validate_sample_seed(seed: int | None) -> None:
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError("sample_token seed must be an unsigned 64-bit integer")

    def _check_sample_span(self, bank: Any, phase: str, grammar_spec: Any) -> tuple[str, str]:
        slot = self._current_slot()
        bank_key = _pkg.canonical_manifest_bank(bank)
        cur_span_key = (bank_key, str(phase))
        if cur_span_key == slot.active_grammar_span_key and grammar_spec is None and slot.span_error is not None:
            raise RuntimeError(slot.span_error)
        return cur_span_key

    @staticmethod
    def _sample_needs_refresh(
        slot: _KvSlotState, resolved_bank: str, capture_layers: list[int] | None, capture_residual: bool
    ) -> bool:
        return bool(slot.session_token_ids) and (
            slot.last_logits is None
            or getattr(slot, "last_logits_bank", "Base") != resolved_bank
            or any(
                str(layer) not in slot.last_captured_layers
                or (capture_residual and "residual" not in slot.last_captured_layers[str(layer)])
                for layer in capture_layers or ()
            )
        )

    def _begin_sample_span(self, bank: Any, phase: str, grammar_spec: Any) -> None:
        slot = self._current_slot()
        if slot.last_logits is None:
            raise RuntimeError("sample_token called before any prefill")
        cur_span_key = self._check_sample_span(bank, phase, grammar_spec)
        bank_key = cur_span_key[0]
        is_new_span = cur_span_key != slot.active_grammar_span_key
        slot.active_grammar_span_key = cur_span_key
        if is_new_span:
            slot.active_ll_matcher = None
            slot.span_error = None
        if grammar_spec is not None and not _pkg._is_unconstrained_grammar_spec(grammar_spec):
            self.mount_grammar_cartridge(grammar_spec)
        elif str(phase) == "PayloadBody" and is_new_span and (mg := self.resolve_manifest_grammar(bank_key)) is not None:
            self.mount_grammar_cartridge(mg)
        elif grammar_spec is not None:
            self.mount_grammar_cartridge(grammar_spec)

    def _finish_sample_token(
        self, slot: _KvSlotState, phase: str, logits: Any, allowed_token_ids: list[int] | None,
        *, temperature: float | None, top_p: float | None, min_p: float | None, seed: int | None,
    ) -> tuple[int, str]:
        matcher = slot.active_ll_matcher
        if matcher is None and allowed_token_ids is not None:
            if not (valid_tids := [int(t) for t in allowed_token_ids if 0 <= int(t) < int(logits.shape[-1])]):
                raise ValueError("Empty allowed token set after applying generation constraints")
            masked = logits.clone().fill_(float("-inf"))
            for t in valid_tids:
                masked[t] = logits[t]
            logits = masked

        # An explicitly seeded replicate follows its physical cursor through cloning and replay.
        generator = None
        if seed is not None and temperature is not None and float(temperature) > 0.0:
            digest = hashlib.sha256(seed.to_bytes(8, "little") + slot.prefix_digest()).digest()
            generator = self.torch.Generator(device=logits.device).manual_seed(int.from_bytes(digest[:8], "little"))
        next_tid = _pkg.sample_next_token(
            self._sampling_vocabulary.mask_logits(logits, phase, constrained=matcher is not None or allowed_token_ids is not None),
            empty_error="no finite legal token after Qwen vocabulary constraints",
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            generator=generator,
        )

        if matcher is not None:
            consumed = matcher.consume_token(next_tid)
            self._check_ll_matcher(matcher, "consume_token")
            if not consumed:
                raise slot.fail_span(
                    f"llguidance matcher rejected token {next_tid} ({self._decode_token_ids([next_tid])!r}): {matcher.get_error()}"
                )
        piece = self._decode_phase_token(phase, next_tid)
        slot.last_step_token_ids = [next_tid]
        return next_tid, piece

    def consume_token(self, bank: Any, token_id: int) -> None:
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        tid = int(token_id)
        self._mount_bank(bank)
        slot.phase = _pkg._QWEN_PHASE_LEASED  # type: ignore[attr-defined]
        try:
            self._forward_tokens(bank, [tid])
            slot.phase = _pkg._QWEN_PHASE_IDLE  # type: ignore[attr-defined]
            slot.poison_reason = None  # type: ignore[attr-defined]
        except BaseException as exc:
            raise self._poison_slot(slot, "consume_token", exc)
