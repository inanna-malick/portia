from __future__ import annotations

from .. import engine as _pkg
from . import Any, GrammarCache, IncrementalUtf8Decoder


class _EngineSession:
    @staticmethod
    def _resolve_model_path(model_path: str) -> str:
        stripped = model_path.strip()
        return str(_pkg.try_resolve_cached_snapshot_dir(stripped) or stripped)

    def _ensure_ll_tokenizer(self) -> Any:
        if getattr(self, "ll_tokenizer", None) is None:
            if _pkg.llguidance is None:
                raise RuntimeError("llguidance is required to mount grammar_spec")
            self.ll_tokenizer = (
                self.tokenizer.to_ll_tokenizer()
                if hasattr(self.tokenizer, "to_ll_tokenizer")
                else _pkg.llguidance.hf.from_tokenizer(self.tokenizer)
            )
        return self.ll_tokenizer

    def _ensure_grammar_cache(self) -> GrammarCache:
        g_cache = self.__dict__.get("grammar_cache")
        cur_tok = getattr(self, "tokenizer", None)
        cur_ll = getattr(self, "ll_tokenizer", None)
        if not isinstance(g_cache, _pkg.GrammarCache):
            vocab_lim = int(getattr(cur_ll, "vocab_size", len(cur_tok) if cur_tok is not None and hasattr(cur_tok, "__len__") else 262_144))
            g_cache = _pkg.GrammarCache(
                max_entries=_pkg.DEFAULT_GRAMMAR_CACHE_ENTRIES,
                ll_tokenizer=cur_ll,
                tokenizer=cur_tok,
                natural_vocab_limit=max(1, vocab_lim),
            )
            self.__dict__["grammar_cache"] = g_cache
        return g_cache

    def mount_grammar_cartridge(self, grammar_spec: dict[str, Any] | str | None) -> None:
        slot = self._current_slot()
        if _pkg._is_unconstrained_grammar_spec(grammar_spec):
            slot.active_ll_matcher = None
            slot.span_error = None
            return
        try:
            matcher = self._ensure_grammar_cache().acquire_matcher(
                grammar_spec,
                ll_tokenizer=self._ensure_ll_tokenizer(),
                tokenizer=getattr(self, "tokenizer", None),
            )
        except Exception as exc:
            slot.fail_span(f"llguidance grammar mount failed: {exc}")
            raise
        slot.active_ll_matcher = matcher
        slot.span_error = None

    def _utf8_incremental_decoder(self) -> IncrementalUtf8Decoder:
        dec = getattr(self, "_utf8_decoder", None)
        if dec is None:
            dec = _pkg._new_utf8_decoder()
            self._utf8_decoder = dec
        return dec

    def _decode_token_ids(self, tids: list[int]) -> str:
        try:
            return str(self.tokenizer.decode(tids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        except TypeError:
            return str(self.tokenizer.decode(tids, skip_special_tokens=False))

    def _raw_token_bytes(self, tid: int) -> bytes:
        idx, tok = int(tid), getattr(self, "tokenizer", None)
        if tok is not None:
            if isinstance(raw_map := getattr(tok, "_map", None), dict) and idx in raw_map:
                return bytes(m) if isinstance(m := raw_map[idx], (bytes, bytearray)) else str(m).encode("utf-8")
            if (
                isinstance(raw_tokens := getattr(tok, "tokens", None), (list, tuple))
                and 0 <= idx < len(raw_tokens)
                and isinstance(raw_tokens[idx], (bytes, bytearray))
            ):
                return bytes(raw_tokens[idx])
        ll_tok = getattr(self, "ll_tokenizer", None)
        if ll_tok is None and _pkg.llguidance is not None and tok is not None:
            try:
                ll_tok = self._ensure_ll_tokenizer()
            except Exception:
                ll_tok = None
        if ll_tok is not None and hasattr(ll_tok, "decode_bytes"):
            return bytes(ll_tok.decode_bytes([idx]))
        if tok is not None and hasattr(tok, "convert_ids_to_tokens") and (p := tok.convert_ids_to_tokens(idx)):
            if isinstance(p, (bytes, bytearray)):
                return bytes(p)
            if isinstance(p, str):
                if p in set(getattr(tok, "all_special_tokens", ()) or ()):
                    return p.encode("utf-8")
                if all(ch in _pkg._GPT2_UNICODE_TO_BYTE for ch in p):
                    return bytes(_pkg._GPT2_UNICODE_TO_BYTE[ch] for ch in p)
        return self._decode_token_ids([idx]).encode("utf-8")

    def _decode_incremental_utf8_step(self, next_tid: int) -> str:
        dec = self._utf8_incremental_decoder()
        raw_b = self._raw_token_bytes(int(next_tid))
        if hasattr(dec, "push_token_bytes"):
            return dec.push_token_bytes(raw_b, final=False)
        return dec.decode(raw_b, final=False)

    def _decode_phase_token(self, phase: str, tid: int) -> str:
        if phase == "ThinkingBody" and tid == self._sampling_vocabulary.think_close:
            self._utf8_incremental_decoder().reset()
        return self._decode_incremental_utf8_step(tid)

    def reset_task_execution_state(self) -> None:
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        self._last_step_token_ids.clear()
        self._utf8_incremental_decoder().reset()
        self.active_ll_matcher, self._active_grammar_span_key = None, None
        slot.span_error = None

    def _clear_model_transient_state(self) -> None:
        self._write_model_rope_deltas(None)
        slot = self._current_slot()
        slot.rope_deltas = None

    def reset_session(self) -> None:
        slot = self._current_slot()
        slot.past_key_values, slot.last_logits = None, None
        slot.mux_state, slot.mux_spec_sha256, slot.kv_banks_sha256 = None, None, None
        slot.phase = _pkg._QWEN_PHASE_IDLE  # type: ignore[attr-defined]
        slot.poison_reason = None  # type: ignore[attr-defined]
        slot.session_token_ids.clear()
        if hasattr(slot, "session_token_banks"):
            slot.session_token_banks.clear()
        slot.last_captured_layers.clear()
        if isinstance(getattr(slot, "_pin_subspace_cache", None), dict):
            slot._pin_subspace_cache.clear()
        self._clear_model_transient_state()
        self.reset_task_execution_state()
        self._mount_bank("Base")

    def close(self) -> None:
        if hasattr(self, "_close_recurrent_gates"):
            self._close_recurrent_gates()
        if (verifier := getattr(self, "_fingerprint_verifier", None)) is not None:
            verifier.close()
        slots, _ = self._ensure_kv_slot_table()
        for slot in slots.values():
            slot.past_key_values, slot.last_logits, slot.active_ll_matcher = None, None, None
            slot.session_token_ids.clear()
            if hasattr(slot, "session_token_banks"):
                slot.session_token_banks.clear()
            slot.last_step_token_ids.clear()
            slot.last_captured_layers.clear()
        slots.clear()
        self._cached_ll_bitmasks = None
        self._bitmask_buffer = None
        try:
            self.model.to("cpu")
        except Exception:
            pass
        self._release_accelerator_cache()

    def capture_layers_during(
        self, layers: list[int], capture_residual: bool, fn_call: Any
    ) -> tuple[Any, dict[str, dict[str, list[float]]]]:
        if (last_cap := getattr(self, "_last_captured_layers", None)) is not None:
            last_cap.clear()
        if not layers:
            return fn_call(), {}
        model_layers = getattr(_pkg._unwrap_language_model(self.model), "layers", None)
        if not model_layers:
            return fn_call(), {}
        captured: dict[str, dict[str, list[float]]] = {}
        handles: list[Any] = []

        def _last_vec(t: Any) -> list[float]:
            return [float(v) for v in t.reshape(-1, t.shape[-1])[-1].detach().to("cpu", dtype=self.torch.float32).tolist()]

        def _make_hook(lid: int) -> Any:
            def _hook(_mod: Any, inp: Any, *rest: Any) -> None:
                if len(rest) == 2:
                    kwargs, out = rest
                else:
                    kwargs, out = {}, rest[0]
                x_out = out[0] if isinstance(out, tuple) else out
                entry: dict[str, list[float]] = {"pre_mlp": _last_vec(x_out)}
                if capture_residual:
                    x_in = inp[0] if (isinstance(inp, tuple) and inp) else (
                        kwargs.get("hidden_states", kwargs.get("x")) if isinstance(kwargs, dict) else None
                    )
                    if x_in is None:
                        raise RuntimeError(
                            f"post_attention_layernorm hook at layer {lid} observed no pre-RMSNorm input tensor"
                        )
                    entry["residual"] = _last_vec(x_in)
                captured[str(lid)] = entry

            return _hook

        try:
            for lid in (int(r) for r in layers if 0 <= int(r) < len(model_layers)):
                norm_mod = getattr(model_layers[lid], "post_attention_layernorm", None)
                if norm_mod is not None and hasattr(norm_mod, "register_forward_hook"):
                    hook_fn = _make_hook(lid)
                    try:
                        handles.append(norm_mod.register_forward_hook(hook_fn, with_kwargs=True))
                    except TypeError:
                        handles.append(norm_mod.register_forward_hook(hook_fn))
            result = fn_call()
            self._last_captured_layers = dict(captured)
            return result, captured
        finally:
            for h in handles:
                h.remove()

    def top_competitor_token_ids(self, k: int = 2) -> list[int]:
        if (logits := getattr(self, "last_logits", None)) is None or int(k) <= 0:
            return []
        vocab_sz = int(logits.shape[-1])
        tok = getattr(self, "tokenizer", None)
        tok_len = len(tok) if tok is not None and hasattr(tok, "__len__") else vocab_sz
        limit = min(vocab_sz, tok_len) if tok_len > 0 else vocab_sz
        k_eff = min(int(k), limit)
        if k_eff <= 0:
            return []
        vec = logits[:limit].detach()
        vec = vec.float() if getattr(vec.device, "type", "cpu") == "cuda" else vec.to("cpu", dtype=self.torch.float32)
        return [int(t) for t in self.torch.topk(vec, k_eff).indices.cpu().tolist()]
