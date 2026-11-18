"""`LiveQwen35Engine` dumb-tensor PyTorch + `llguidance` execution engine."""
from __future__ import annotations

import codecs
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .cartridge import (
    _load_explicit_cartridge_file,
    cartridge_family,
    normalize_bank_key,
    validate_bundle_tensors,
)
from .checkpoint import (
    _load_checkpoint_local_first,
    _resolve_hf_hub_cache_root,
    _resolve_hf_repo_cache,
    _resolve_startup_load_dtype,
    _unwrap_language_model,
)
from .grammar import _grammar_to_lark, _is_unconstrained_grammar_spec, llguidance
from .kv_slot import (
    _GPT2_UNICODE_TO_BYTE,
    _KvSlotState,
    _clone_past_key_values,
    _new_utf8_decoder,
    _normalize_kv_slot_id,
)
from .mlp_banks import _MlpBankAndDeviceMixin


class LiveQwen35Engine(_MlpBankAndDeviceMixin):
    """Pure PyTorch + `llguidance` dumb-tensor & intra-layer SwiGLU weight-bank engine."""

    def __init__(
        self,
        model_path: str,
        cartridge_json: str | None = None,
        *,
        model_family: str | None = None,
        allow_cartridge_model_mismatch: bool = False,
    ) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.utils.hub import cached_file

        transformers.utils.logging.set_verbosity_error()
        self.torch = torch
        requested_model = model_path.strip()
        resolved = self._resolve_model_path(requested_model)
        cpath = _load_explicit_cartridge_file(cartridge_json)
        cartridge_bytes = cpath.read_bytes() if cpath is not None else None
        raw_bundle = json.loads(cartridge_bytes) if cartridge_bytes is not None else None
        artifact_family = cartridge_family(raw_bundle) if raw_bundle is not None else None

        env_dev = os.environ.get("PORTIA_DEVICE", "").strip().lower()
        use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available()) and env_dev not in ("cpu", "mps")
        use_mps = (env_dev == "mps" or (not use_cuda and env_dev != "cpu")) and bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        self.device = torch.device("cuda" if use_cuda else ("mps" if use_mps else "cpu"))
        self.load_dtype = _resolve_startup_load_dtype(torch)

        self.tokenizer, self.model, loaded_revision, resolved = _load_checkpoint_local_first(
            requested_model=requested_model,
            resolved_model=resolved,
            load_dtype=self.load_dtype,
            transformers_mod=transformers,
            cached_file_fn=cached_file,
            auto_config_cls=AutoConfig,
            auto_tokenizer_cls=AutoTokenizer,
            auto_model_cls=AutoModelForCausalLM,
        )
        decoder_layers = _unwrap_language_model(self.model).layers
        first_mlp = decoder_layers[0].mlp
        self.base_intermediate_size = int(first_mlp.gate_proj.weight.shape[0])
        self.d_model = int(first_mlp.gate_proj.weight.shape[1])
        self.reserved_slots, self.extended_intermediate_size = 128, self.base_intermediate_size
        self.modified_layers, self.cartridges, self.permanent_static_layers, self.manifest_mode_grammars = set(), {}, {}, {}
        self.active_bank = "Uninitialized"
        self._kv_slots: dict[str, _KvSlotState] = {"default": _KvSlotState()}
        self._active_kv_slot_id: str = "default"
        self._cached_ll_bitmasks = None
        self.ll_tokenizer: Any = llguidance.hf.from_tokenizer(self.tokenizer) if llguidance is not None else None
        self.runtime_provenance: dict[str, Any] = {}

        try:
            self.model.to(self.device).eval()
        except (NotImplementedError, RuntimeError, TypeError):
            if self.device.type != "mps":
                raise
            self._fallback_mps_to_cpu()
            self.model.eval()

        if raw_bundle is not None:
            validate_bundle_tensors(
                raw_bundle,
                d_model=self.d_model,
                base_m=self.base_intermediate_size,
                num_layers=len(decoder_layers),
            )
            self._load_and_widen_cartridge_bundle(raw_bundle)

        resolved_family = model_family or artifact_family or (
            requested_model if "/" in requested_model and not Path(requested_model).exists() else None
        )
        self.runtime_provenance = {
            "requested_model": requested_model,
            "resolved_model_family": resolved_family,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": hashlib.sha256(cartridge_bytes).hexdigest() if cartridge_bytes is not None else None,
            "cartridge_path": str(cpath.resolve()) if cpath else None,
            "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": bool(self.cartridges or self.permanent_static_layers),
            "actual_model_loaded": True,
            "checkpoint_revision": loaded_revision,
            "resolved_model_path": str(resolved),
            "device": str(self.device),
            "dtype": str(self.load_dtype),
        }

    def _ensure_kv_slot_table(self) -> tuple[dict[str, _KvSlotState], str]:
        slots = self.__dict__.get("_kv_slots")
        if slots is None:
            slots = {"default": _KvSlotState()}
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
            slot = _KvSlotState()
            slots[active_id] = slot
        return slot

    def _read_model_rope_deltas(self) -> tuple[Any, ...] | None:
        mdl = getattr(self, "model", None)
        inner = getattr(mdl, "model", None)
        lm = _unwrap_language_model(mdl)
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
        lm = _unwrap_language_model(mdl)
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
        slot_id = _normalize_kv_slot_id(raw_slot)
        if slot_id not in slots:
            slots[slot_id] = _KvSlotState()
        self.__dict__["_active_kv_slot_id"] = slot_id
        self._write_model_rope_deltas(slots[slot_id].rope_deltas)
        return slot_id

    def clone_kv_slot(self, src_slot: Any, dst_slot: Any) -> bool:
        slots, active_id = self._ensure_kv_slot_table()
        if (cur := slots.get(active_id)) is not None:
            cur.rope_deltas = self._read_model_rope_deltas()
        src_id = _normalize_kv_slot_id(src_slot)
        dst_id = _normalize_kv_slot_id(dst_slot)
        if src_id == dst_id:
            return src_id in slots
        old_dst = slots.get(dst_id)
        src = slots.get(src_id)
        if src is None:
            if old_dst is not None:
                old_dst.past_key_values, old_dst.last_logits, old_dst.active_ll_matcher = None, None, None
                old_dst.rope_deltas = None
            slots[dst_id] = _KvSlotState()
            if active_id == dst_id:
                self._write_model_rope_deltas(None)
            return False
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
        decoder = _new_utf8_decoder()
        if getattr(src, "utf8_decoder", None) is not None:
            decoder.setstate(src.utf8_decoder.getstate())
        if old_dst is not None:
            old_dst.past_key_values, old_dst.last_logits, old_dst.active_ll_matcher = None, None, None
            old_dst.rope_deltas = None
        cloned_rope = _clone_past_key_values(src.rope_deltas)
        slots[dst_id] = _KvSlotState(
            past_key_values=_clone_past_key_values(src.past_key_values),
            last_logits=cloned_logits,
            session_token_ids=list(src.session_token_ids),
            last_step_token_ids=list(src.last_step_token_ids),
            last_captured_layers=copy.deepcopy(src.last_captured_layers),
            active_ll_matcher=None,
            active_grammar_span_key=None,
            utf8_decoder=decoder,
            needs_kv_rebuild=bool(src.needs_kv_rebuild),
            rope_deltas=cloned_rope,
        )
        if active_id == dst_id:
            self._write_model_rope_deltas(cloned_rope)
        return True

    def drop_kv_slot(self, raw_slot: Any) -> bool:
        slots, active_id = self._ensure_kv_slot_table()
        slot_id = _normalize_kv_slot_id(raw_slot)
        removed = slots.pop(slot_id, None)
        if active_id == slot_id:
            self.__dict__["_active_kv_slot_id"] = "default"
            def_rope = slots["default"].rope_deltas if "default" in slots else None
            self._write_model_rope_deltas(def_rope)
        if removed is not None:
            removed.past_key_values, removed.last_logits, removed.active_ll_matcher = None, None, None
            removed.rope_deltas = None
            removed.session_token_ids.clear()
            removed.last_step_token_ids.clear()
            removed.last_captured_layers.clear()
            return True
        return False

    def _release_accelerator_cache(self) -> None:
        gc.collect()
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
        lambda self, v: setattr(self._current_slot(), "utf8_decoder", _new_utf8_decoder() if v is None else v),
    )

    @staticmethod
    def _resolve_model_path(model_path: str) -> str:
        stripped = model_path.strip()
        path = Path(stripped)
        if path.exists():
            if (path / "snapshots").is_dir() and (r := _resolve_hf_repo_cache(path)) is not None:
                return r
            if path.name == "snapshots" and path.is_dir() and (r := _resolve_hf_repo_cache(path.parent)) is not None:
                return r
            return str(path)
        hub = _resolve_hf_hub_cache_root()
        repo_dir = stripped if stripped.startswith("models--") else "models--" + stripped.replace("/", "--")
        return _resolve_hf_repo_cache(hub / repo_dir) or stripped

    def _ensure_ll_tokenizer(self) -> Any:
        if getattr(self, "ll_tokenizer", None) is None:
            if llguidance is None:
                raise RuntimeError("llguidance is required to mount grammar_spec")
            self.ll_tokenizer = (
                self.tokenizer.to_ll_tokenizer()
                if hasattr(self.tokenizer, "to_ll_tokenizer")
                else llguidance.hf.from_tokenizer(self.tokenizer)
            )
        return self.ll_tokenizer

    def mount_grammar_cartridge(self, grammar_spec: dict[str, Any] | str | None) -> None:
        lark = _grammar_to_lark(grammar_spec, getattr(self, "tokenizer", None))
        if lark is None:
            self.active_ll_matcher = None
            return
        matcher = llguidance.LLMatcher(self._ensure_ll_tokenizer(), lark, log_level=0)
        if matcher.is_error():
            self.active_ll_matcher = None
            raise ValueError(f"Invalid llguidance grammar: {matcher.get_error()}")
        self.active_ll_matcher = matcher

    def _utf8_incremental_decoder(self) -> codecs.IncrementalDecoder:
        if getattr(self, "_utf8_decoder", None) is None:
            self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        return self._utf8_decoder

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
        if ll_tok is None and llguidance is not None and tok is not None:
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
                if all(ch in _GPT2_UNICODE_TO_BYTE for ch in p):
                    return bytes(_GPT2_UNICODE_TO_BYTE[ch] for ch in p)
        return self._decode_token_ids([idx]).encode("utf-8")

    def _decode_incremental_utf8_step(self, next_tid: int) -> str:
        return self._utf8_incremental_decoder().decode(self._raw_token_bytes(int(next_tid)), final=False)

    def reset_task_execution_state(self) -> None:
        self._last_step_token_ids.clear()
        self._utf8_incremental_decoder().reset()
        self.active_ll_matcher, self._active_grammar_span_key = None, None

    def _clear_model_transient_state(self) -> None:
        self._write_model_rope_deltas(None)
        slot = self._current_slot()
        slot.rope_deltas = None

    def reset_session(self) -> None:
        slot = self._current_slot()
        slot.past_key_values, slot.last_logits, slot.needs_kv_rebuild = None, None, False
        slot.session_token_ids.clear()
        slot.last_captured_layers.clear()
        self._clear_model_transient_state()
        self.reset_task_execution_state()
        self._mount_bank("Base")

    def close(self) -> None:
        slots, _ = self._ensure_kv_slot_table()
        for slot in slots.values():
            slot.past_key_values, slot.last_logits, slot.active_ll_matcher, slot.needs_kv_rebuild = None, None, None, False
            slot.session_token_ids.clear()
            slot.last_step_token_ids.clear()
            slot.last_captured_layers.clear()
        slots.clear()
        self._cached_ll_bitmasks = None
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
        model_layers = getattr(_unwrap_language_model(self.model), "layers", None)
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

    def _forward_tokens(self, bank: Any, ids: list[int]) -> None:
        self._mount_bank(bank)
        slot = self._current_slot()
        step_ids = (
            list(slot.session_token_ids)
            if (slot.needs_kv_rebuild and slot.past_key_values is None and slot.session_token_ids)
            else list(ids)
        )
        with self.torch.no_grad():
            try:
                out = self.model(
                    input_ids=self.torch.tensor([step_ids], dtype=self.torch.long, device=self.device),
                    past_key_values=slot.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
            except (NotImplementedError, RuntimeError):
                if getattr(self.device, "type", "cpu") != "mps":
                    raise
                self._fallback_mps_to_cpu()
                self._mount_bank(bank)
                replay_ids = list(slot.session_token_ids) if slot.session_token_ids else list(ids)
                out = self.model(
                    input_ids=self.torch.tensor([replay_ids], dtype=self.torch.long, device=self.device),
                    past_key_values=None,
                    use_cache=True,
                    logits_to_keep=1,
                )
        slot.needs_kv_rebuild = False
        slot.past_key_values, slot.last_logits = out.past_key_values, out.logits[0, -1, :]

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
        self.active_ll_matcher, self._active_grammar_span_key = None, None
        self._utf8_incremental_decoder().reset()
        self._mount_bank(bank)
        if bool(reset_kv):
            slot = self._current_slot()
            slot.past_key_values, slot.last_logits, slot.needs_kv_rebuild = None, None, False
            slot.session_token_ids.clear()
            slot.last_step_token_ids.clear()
            slot.last_captured_layers.clear()
            self._clear_model_transient_state()
        batches = token_batches if token_batches is not None else [
            self.tokenizer.encode(text, add_special_tokens=False)
        ]
        forwarded = []
        for batch in batches:
            ids = [int(t) for t in batch]
            if ids:
                self.session_token_ids.extend(ids)
                self._forward_tokens(bank, ids)
                forwarded.extend(ids)
        return forwarded

    def _get_ll_bitmask_buffers(self, vocab_sz: int, dev: Any) -> tuple[Any, Any | None]:
        dev_type = getattr(dev, "type", "cpu")
        use_cuda = dev_type == "cuda" and bool(getattr(self.torch, "cuda", None) and self.torch.cuda.is_available())
        cache_key = (int(vocab_sz), str(dev) if use_cuda else "cpu")
        if (cached := getattr(self, "_cached_ll_bitmasks", None)) is not None and cached[:2] == cache_key:
            return cached[2], cached[3]
        cpu_mask = llguidance.torch.allocate_token_bitmask(1, int(vocab_sz))
        if use_cuda and hasattr(cpu_mask, "is_pinned") and not cpu_mask.is_pinned():
            try:
                cpu_mask = cpu_mask.pin_memory()
            except RuntimeError:
                pass
        gpu_mask = self.torch.empty_like(cpu_mask, device=dev) if use_cuda else None
        self._cached_ll_bitmasks = (*cache_key, cpu_mask, gpu_mask)
        return cpu_mask, gpu_mask

    def _apply_ll_bitmask(self, matcher: Any, logits: Any) -> Any:
        if llguidance is None:
            raise RuntimeError("llguidance is required when active_ll_matcher is mounted")
        ll_tok = self._ensure_ll_tokenizer()
        vocab_sz = int(getattr(ll_tok, "vocab_size", logits.shape[-1]))
        cpu_mask, gpu_mask = self._get_ll_bitmask_buffers(vocab_sz, logits.device)
        llguidance.torch.fill_next_token_bitmask(matcher, cpu_mask, 0)
        if gpu_mask is not None and getattr(logits.device, "type", "cpu") == "cuda":
            try:
                gpu_mask.copy_(cpu_mask, non_blocking=True)
                llguidance.torch.apply_token_bitmask_inplace(logits, gpu_mask)
                return logits
            except (NotImplementedError, RuntimeError):
                pass
        logits_cpu = logits.detach().to("cpu", dtype=self.torch.float32).clone()
        llguidance.torch.apply_token_bitmask_inplace(logits_cpu, cpu_mask)
        return logits_cpu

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
    ) -> tuple[int, str]:
        del _pen
        if self.last_logits is None:
            raise RuntimeError("sample_token called before any prefill")
        bank_key = normalize_bank_key(bank)
        is_new_span = (cur_span_key := (bank_key, str(phase))) != getattr(self, "_active_grammar_span_key", None)
        self._active_grammar_span_key = cur_span_key
        if is_new_span:
            self.active_ll_matcher = None
        if grammar_spec is not None and not _is_unconstrained_grammar_spec(grammar_spec):
            self.mount_grammar_cartridge(grammar_spec)
        elif str(phase) == "PayloadBody" and is_new_span and (mg := self.resolve_manifest_grammar(bank_key)) is not None:
            self.mount_grammar_cartridge(mg)
        elif grammar_spec is not None:
            self.mount_grammar_cartridge(grammar_spec)
        self._mount_bank(bank)
        logits = (
            self.last_logits.detach().float().clone()
            if getattr(self.last_logits.device, "type", "cpu") == "cuda"
            else self.last_logits.detach().to("cpu", dtype=self.torch.float32).clone()
        )
        if (matcher := getattr(self, "active_ll_matcher", None)) is not None:
            logits = self._apply_ll_bitmask(matcher, logits)
        elif allowed_token_ids is not None:
            if not (valid_tids := [int(t) for t in allowed_token_ids if 0 <= int(t) < int(logits.shape[-1])]):
                raise ValueError("Empty allowed token set after applying generation constraints")
            masked = logits.clone().fill_(float("-inf"))
            for t in valid_tids:
                masked[t] = logits[t]
            logits = masked

        if (temp := float(temperature) if temperature is not None else 0.0) > 0.0:
            scaled = logits.float() / temp
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_idx = self.torch.sort(scaled, descending=True)
                drop = self.torch.cumsum(self.torch.softmax(sorted_logits, dim=-1), dim=-1) > float(top_p)
                drop[..., 1:], drop[..., 0] = drop[..., :-1].clone(), False
                scaled = scaled.clone()
                scaled[sorted_idx[drop]] = float("-inf")
            next_tid = int(self.torch.multinomial(self.torch.softmax(scaled, dim=-1), num_samples=1).item())
        else:
            next_tid = int(self.torch.argmax(logits).item())

        if matcher is not None:
            if not matcher.consume_token(next_tid):
                err, self.active_ll_matcher = matcher.get_error(), None
                self._utf8_incremental_decoder().reset()
                raise RuntimeError(
                    f"llguidance matcher rejected token {next_tid} ({self._decode_token_ids([next_tid])!r}): {err}"
                )
            if matcher.is_stopped():
                self.active_ll_matcher = None
        piece = self._decode_incremental_utf8_step(next_tid)
        self._last_step_token_ids = [next_tid]
        return next_tid, piece

    def consume_token(self, bank: Any, token_id: int) -> None:
        tid = int(token_id)
        self._mount_bank(bank)
        self.session_token_ids.append(tid)
        self._forward_tokens(bank, [tid])


QwenStdioWorker = LiveQwen35Engine
