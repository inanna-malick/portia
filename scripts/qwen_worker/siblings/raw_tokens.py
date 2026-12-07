"""Unframed raw BPE token generation (`generate_raw_tokens_qwen`) with `register_mux` and `TorchTensorVm` support."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any
from uuid import uuid4

import torch

from worker_common.sampling import QwenSamplingVocabulary
from worker_common.banks import (
    _normalize_kv_slot_id,
    token_or_length_stop,
    resolve_fallback_bank_key,
)

from .common import _resolve_stop_ids, _sample_with_generator
from .mux_and_vm import (
    _acquire_tensor_vm,
    _apply_tensor_vm_to_logits,
    _build_mux,
    _mux_effective_bank_label,
    _prepare_tensor_vm_for_decode,
    _refresh_logits,
    _step_mux,
    _step_tensor_vm_token,
)


def _raw_sampling_parameters(req):
    max_new_tokens = int(req.get("max_new_tokens", 64))
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens ({max_new_tokens}) must be >= 0")
    temperature = float(req.get("temperature", 0.0))
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature ({temperature}) must be finite and >= 0.0")
    raw_top_p = req.get("top_p")
    top_p = None if raw_top_p is None else float(raw_top_p)
    if top_p is not None and (not math.isfinite(top_p) or not (0.0 < top_p <= 1.0)):
        raise ValueError(f"top_p ({top_p}) must be finite and in (0.0, 1.0]")
    raw_min_p = req.get("min_p")
    min_p = None if raw_min_p is None else float(raw_min_p)
    if min_p is not None and (not math.isfinite(min_p) or not (0.0 <= min_p <= 1.0)):
        raise ValueError(f"min_p ({min_p}) must be finite and in [0.0, 1.0]")

    raw_seed = req.get("seed", req.get("sampling_seed"))
    seed = int(raw_seed) if raw_seed is not None else 20261126
    return max_new_tokens, temperature, top_p, min_p, seed


def raw_vocab_bounds(req):
    bounds = req.get("allowed_vocab_bounds")
    if bounds is not None and (
        not isinstance(bounds, list) or len(bounds) != 2
        or any(type(x) is not int for x in bounds) or not 0 <= bounds[0] < bounds[1]
    ):
        raise ValueError("allowed_vocab_bounds must be a nonempty half-open token-ID range [start, end]")
    return bounds


def raw_span_batches(engine, span):
    if "token_ids" in span:
        return [span["token_ids"]]
    batches = span.get("token_batches")
    return batches if batches is not None else [engine.tokenizer.encode(span.get("text", ""), add_special_tokens=False)]


class _ThinkingBodyText:
    def __init__(self):
        self.pieces: list[str] = []
        self.tail = ""

    def push(self, engine: Any, vocabulary: QwenSamplingVocabulary, token_id: int) -> bool:
        # Decode exactly once, including BPEs that straddle the delimiter.
        return self.push_piece(engine._decode_phase_token("ThinkingBody", token_id), vocabulary, token_id)

    def push_piece(self, piece: str, vocabulary: QwenSamplingVocabulary, token_id: int) -> bool:
        self.pieces.append(piece)
        delimiter = "</think>"
        window = self.tail + piece
        self.tail = window[-(len(delimiter) - 1):]
        return token_id != vocabulary.think_close and delimiter in window


def generate_raw_tokens_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Unframed BPE generation from a fresh prompt or a named KV prefix, with optional mux or tensor VM."""
    raw_slot = req.get("slot_id")
    if raw_slot is None or not str(raw_slot).strip():
        raw_slot = req.get("kv_slot")
    slot_id = _normalize_kv_slot_id(raw_slot)
    if commits_raw_kv(req):
        return _generate_on_slot(engine, req, slot_id)

    # Scalar workers also support register muxes and tensor VMs. Run their
    # normal decode on a private branch and drop it on every exit.
    slots, previous = engine._ensure_kv_slot_table()
    target = slots.get(slot_id)
    scratch = f"raw-{uuid4().hex}"
    try:
        spans = req.get("prefill_spans") or []
        reuse_target = not req.get("reset_kv", True) or (spans and not spans[0].get("reset_kv"))
        if target is not None and not req.get("prefix_slot_id") and reuse_target:
            engine.clone_kv_slot(slot_id, scratch)
        reply = _generate_on_slot(engine, req, scratch)
        reply["seq_len_after"] = len(target.session_token_ids) if target is not None else 0
        return reply
    finally:
        engine.drop_kv_slot(scratch)
        engine.select_kv_slot(previous)


def commits_raw_kv(req: dict[str, Any]) -> bool:
    persistence = req.get("kv_persistence", "commit_slot")
    if persistence not in ("commit_slot", "discard_ephemeral"):
        raise ValueError(f"unsupported kv_persistence {persistence!r}")
    return persistence == "commit_slot"


def _generate_on_slot(engine: Any, req: dict[str, Any], slot_id: str) -> dict[str, Any]:
    phase = req.get("phase")
    if phase not in (None, "ThinkingBody"):
        raise ValueError(f"Unsupported raw Qwen relay phase {phase!r}")
    vocabulary = QwenSamplingVocabulary.from_tokenizer(engine.tokenizer)
    prefix_slot_raw = req.get("prefix_slot_id")
    has_prefix = prefix_slot_raw is not None and bool(str(prefix_slot_raw).strip())
    raw_prompt = req.get("prompt_token_ids")
    if raw_prompt is None and "prompt_text" in req:
        raw_prompt = engine.tokenizer.encode(str(req["prompt_text"]), add_special_tokens=False)
    has_prompt = isinstance(raw_prompt, list) and len(raw_prompt) > 0
    spans = req.get("prefill_spans") or []
    if has_prompt and has_prefix:
        raise ValueError("generate_raw_tokens cannot specify both prompt_token_ids and prefix_slot_id")
    if not has_prompt and not has_prefix and not spans:
        raise ValueError("generate_raw_tokens requires non-empty prompt_token_ids or prefix_slot_id")
    if spans and req.get("register_mux") is not None:
        raise ValueError("ordered prefill banks cannot be combined with register_mux")
    if spans and not (has_prefix or has_prompt or spans[0].get("reset_kv")):
        slots, _ = engine._ensure_kv_slot_table()
        if slot_id in slots:
            prefix_slot_raw, has_prefix = slot_id, True

    bank = req.get("bank", "Base")
    max_new_tokens, temperature, top_p, min_p, seed = _raw_sampling_parameters(req)
    bounds = raw_vocab_bounds(req)
    stop_ids = _resolve_stop_ids(engine, req.get("stop_token_ids"))
    stop_set = frozenset(stop_ids)
    raw_mux = req.get("register_mux")
    mux = _build_mux(engine, raw_mux) if raw_mux is not None else None
    mux_spec_sha = (
        hashlib.sha256(json.dumps(raw_mux, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if raw_mux is not None
        else None
    )
    raw_vm_dir = req.get("tensor_vm_bundle_dir")
    vm = _acquire_tensor_vm(engine, raw_vm_dir) if raw_vm_dir is not None else None
    vm_constraint_penalty = (
        float((vm.manifest.get("config") or {}).get("constraint_logit_penalty", 1e4))
        if vm is not None
        else 1e4
    )
    if has_prefix or not req.get("reset_kv", True):
        source_id = _normalize_kv_slot_id(prefix_slot_raw) if has_prefix else slot_id
        slots, _ = engine._ensure_kv_slot_table()
        source = slots.get(source_id)
        if source is not None:
            engine._assert_slot_not_poisoned(source, source_id)
    cur_banks_sha = getattr(engine, "_mounted_banks_sha256", None)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed & 0x7FFF_FFFF_FFFF_FFFF)
    emitted: list[int] = []
    raw_stop: int | None = None
    lexical_close = False
    thinking_text = _ThinkingBodyText()

    def sample(logits):
        if bounds is not None:
            logits = logits.clone()
            lo, hi = bounds
            logits[:lo] = logits[hi:] = float("-inf")
        return _sample_with_generator(logits, vocabulary=vocabulary, phase=phase, temperature=temperature,
                                      top_p=top_p, min_p=min_p, generator=gen)

    def reached_thinking_close(token_id: int) -> bool:
        return phase == "ThinkingBody" and thinking_text.push(engine, vocabulary, token_id)

    mux_ever_active = False
    vm_ever_active = False
    if mux is not None:
        mux_init_state = int(raw_mux.get("initial_state", 0)) if isinstance(raw_mux, dict) else 0
        non_base_cols = [bi for bi, bname in enumerate(mux.bank_names) if bname != "Base"]

        def _cur_mux_active() -> bool:
            st_i = int(mux.state.item())
            row_i = mux.state_bank_enable[mux.state]
            return st_i != mux_init_state or any(float(row_i[bi].item()) >= 0.5 for bi in non_base_cols)

        with engine.mux_scope(mux.bank_names, mux.flags_buf):
            if has_prefix:
                pfx_slot = _normalize_kv_slot_id(prefix_slot_raw)
                if pfx_slot != slot_id:
                    existed = engine.clone_kv_slot(pfx_slot, slot_id)
                    if not existed:
                        raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
                else:
                    slots = getattr(engine, "_kv_slots", None) or {}
                    if pfx_slot not in slots:
                        raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
                engine.select_kv_slot(slot_id)
                slot = engine._current_slot()
                append_ids = [int(t) for t in (req.get("append_token_ids") or [])]
                mux_matches = (
                    slot.past_key_values is not None
                    and getattr(slot, "mux_state", None) is not None
                    and getattr(slot, "mux_spec_sha256", None) == mux_spec_sha
                    and getattr(slot, "kv_banks_sha256", None) == cur_banks_sha
                )
                if mux_matches:
                    mux.state = torch.tensor(int(slot.mux_state), dtype=torch.long, device="cpu")
                    with torch.no_grad():
                        row0 = mux.state_bank_enable[mux.state].unsqueeze(0)
                        mux.flags_buf.resize_(row0.shape)
                        mux.flags_buf.copy_(row0)
                    if _cur_mux_active():
                        mux_ever_active = True
                    if append_ids:
                        if _step_mux(mux, append_ids, initial_state=mux_init_state):
                            mux_ever_active = True
                        engine.prefill("Base", "HarnessPen", "", reset_kv=False, token_batches=[append_ids])
                    else:
                        if not slot.session_token_ids:
                            raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                        eff_bank = _mux_effective_bank_label(mux)
                        if slot.last_logits is None or getattr(slot, "last_logits_bank", "Uninitialized") != eff_bank:
                            _refresh_logits(engine, slot, eff_bank, mux=mux)
                else:
                    full_ids = [int(t) for t in slot.session_token_ids] + append_ids
                    if not full_ids:
                        raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                    if _step_mux(mux, full_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[full_ids])
                slot.mux_state = int(mux.state.item())
                slot.mux_spec_sha256 = mux_spec_sha
                slot.kv_banks_sha256 = cur_banks_sha
                slot.last_logits_bank = _mux_effective_bank_label(mux)
            else:
                assert isinstance(raw_prompt, list)
                prompt_ids = [int(t) for t in raw_prompt]
                reset_kv = bool(req.get("reset_kv", True))
                engine.select_kv_slot(slot_id)
                slot = engine._current_slot()
                if (
                    not reset_kv
                    and slot.past_key_values is not None
                    and getattr(slot, "mux_state", None) is not None
                    and getattr(slot, "mux_spec_sha256", None) == mux_spec_sha
                    and getattr(slot, "kv_banks_sha256", None) == cur_banks_sha
                ):
                    mux.state = torch.tensor(int(slot.mux_state), dtype=torch.long, device="cpu")
                    if _cur_mux_active():
                        mux_ever_active = True
                    if _step_mux(mux, prompt_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=False, token_batches=[prompt_ids])
                elif not reset_kv and slot.session_token_ids:
                    full_ids = [int(t) for t in slot.session_token_ids] + prompt_ids
                    if _step_mux(mux, full_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[full_ids])
                else:
                    if _step_mux(mux, prompt_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[prompt_ids])
                slot = engine._current_slot()
                slot.mux_state = int(mux.state.item())
                slot.mux_spec_sha256 = mux_spec_sha
                slot.kv_banks_sha256 = cur_banks_sha
                slot.last_logits_bank = _mux_effective_bank_label(mux)

            slot = engine._current_slot()
            if vm is not None:
                cur_emit_act, cur_cmask, cur_emit_logit_delta = _prepare_tensor_vm_for_decode(
                    vm, slot.session_token_ids
                )
            for step_i in range(max_new_tokens):
                assert slot.last_logits is not None
                step_logits = slot.last_logits
                if vm is not None:
                    step_logits, did_act = _apply_tensor_vm_to_logits(
                        step_logits,
                        vm,
                        cur_emit_act,
                        cur_cmask,
                        cur_emit_logit_delta,
                        constraint_penalty=vm_constraint_penalty,
                    )
                    if did_act:
                        vm_ever_active = True
                nxt_tid = sample(step_logits)
                emitted.append(nxt_tid)
                if nxt_tid in stop_set:
                    raw_stop = nxt_tid
                    if bool(req.get("consume_stop_token", False)):
                        if vm is not None:
                            cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                        if _step_mux(mux, [nxt_tid], initial_state=mux_init_state):
                            mux_ever_active = True
                        engine.consume_token("Base", nxt_tid)
                        slot.mux_state = int(mux.state.item())
                        slot.mux_spec_sha256 = mux_spec_sha
                        slot.kv_banks_sha256 = cur_banks_sha
                        slot.last_logits_bank = _mux_effective_bank_label(mux)
                    break
                lexical_close = reached_thinking_close(nxt_tid)
                if lexical_close or step_i + 1 < max_new_tokens or bool(req.get("consume_final_token", True)):
                    if vm is not None:
                        cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                    if _step_mux(mux, [nxt_tid], initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.consume_token("Base", nxt_tid)
                    slot.mux_state = int(mux.state.item())
                    slot.mux_spec_sha256 = mux_spec_sha
                    slot.kv_banks_sha256 = cur_banks_sha
                    slot.last_logits_bank = _mux_effective_bank_label(mux)
                if lexical_close:
                    break
    else:
        if has_prefix:
            pfx_slot = _normalize_kv_slot_id(prefix_slot_raw)
            if pfx_slot != slot_id:
                existed = engine.clone_kv_slot(pfx_slot, slot_id)
                if not existed:
                    raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
            else:
                slots = getattr(engine, "_kv_slots", None) or {}
                if pfx_slot not in slots:
                    raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
            engine.select_kv_slot(slot_id)
            slot = engine._current_slot()
            append_ids = [int(t) for t in (req.get("append_token_ids") or [])]
            steered = engine._steered_bank_keys() if hasattr(engine, "_steered_bank_keys") else getattr(engine, "cartridges", {})
            target_bank = resolve_fallback_bank_key(bank, steered, getattr(engine, "_verified_release", None))
            if getattr(slot, "mux_spec_sha256", None) is not None:
                full_ids = [int(t) for t in slot.session_token_ids] + append_ids
                if not full_ids:
                    raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                engine.prefill(bank, "HarnessPen", "", reset_kv=True, token_batches=[full_ids])
                slot.mux_state = None
                slot.mux_spec_sha256 = None
                slot.kv_banks_sha256 = cur_banks_sha
            elif slot.past_key_values is None or getattr(slot, "kv_banks_sha256", None) != cur_banks_sha:
                slot.past_key_values = None
                slot.last_logits = None
                slot.rope_deltas = None
                if append_ids:
                    engine.prefill(bank, "HarnessPen", "", reset_kv=False, token_batches=[append_ids])
                elif not spans:
                    if not slot.session_token_ids:
                        raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                    engine.refresh_slot_last_logits(bank)
                slot.mux_state = None
                slot.mux_spec_sha256 = None
                slot.kv_banks_sha256 = cur_banks_sha
            elif append_ids:
                engine.prefill(bank, "HarnessPen", "", reset_kv=False, token_batches=[append_ids])
            elif not spans:
                if not slot.session_token_ids and slot.last_logits is None:
                    raise ValueError(f"Slot {slot_id!r} has no cached logits and append_token_ids is empty")
                if (
                    slot.last_logits is None
                    or getattr(slot, "last_logits_bank", "Uninitialized") != target_bank
                ) and slot.session_token_ids:
                    _refresh_logits(engine, slot, bank, mux=None)
        elif has_prompt:
            assert isinstance(raw_prompt, list)
            prompt_ids = [int(t) for t in raw_prompt]
            reset_kv = bool(req.get("reset_kv", True))
            engine.select_kv_slot(slot_id)
            slot = engine._current_slot()
            if not reset_kv and getattr(slot, "mux_spec_sha256", None) is not None and not getattr(slot, "poisoned", False):
                prompt_ids = list(slot.session_token_ids) + prompt_ids
                reset_kv = True
            engine.prefill(bank, "HarnessPen", "", reset_kv=reset_kv, token_batches=[prompt_ids])
            slot = engine._current_slot()
            slot.mux_state = None
            slot.mux_spec_sha256 = None
            slot.kv_banks_sha256 = cur_banks_sha

        if spans:
            engine.select_kv_slot(slot_id)
            for span in spans:
                engine.prefill(span.get("bank", "Base"), reset_kv=bool(span.get("reset_kv")),
                               token_batches=raw_span_batches(engine, span))
                if span.get("grammar_spec") is not None:
                    engine.mount_grammar_cartridge(span["grammar_spec"])
            slot = engine._current_slot()
            steered = engine._steered_bank_keys() if hasattr(engine, "_steered_bank_keys") else getattr(engine, "cartridges", {})
            target_bank = resolve_fallback_bank_key(bank, steered, getattr(engine, "_verified_release", None))
            if slot.last_logits is None or slot.last_logits_bank != target_bank:
                engine.refresh_slot_last_logits(bank)
        slot = engine._current_slot()
        engine._mount_bank(bank)
        if vm is not None:
            cur_emit_act, cur_cmask, cur_emit_logit_delta = _prepare_tensor_vm_for_decode(
                vm, slot.session_token_ids
            )
        for step_i in range(max_new_tokens):
            assert slot.last_logits is not None
            step_logits = slot.last_logits
            if vm is not None:
                step_logits, did_act = _apply_tensor_vm_to_logits(
                    step_logits,
                    vm,
                    cur_emit_act,
                    cur_cmask,
                    cur_emit_logit_delta,
                    constraint_penalty=vm_constraint_penalty,
                )
                if did_act:
                    vm_ever_active = True
            nxt_tid = sample(step_logits)
            emitted.append(nxt_tid)
            if nxt_tid in stop_set:
                raw_stop = nxt_tid
                if bool(req.get("consume_stop_token", False)):
                    if vm is not None:
                        cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                    engine.consume_token(bank, nxt_tid)
                break
            lexical_close = reached_thinking_close(nxt_tid)
            if lexical_close or step_i + 1 < max_new_tokens or bool(req.get("consume_final_token", True)):
                if vm is not None:
                    cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                engine.consume_token(bank, nxt_tid)
            if lexical_close:
                break

    content_ids = emitted[:-1] if raw_stop is not None and emitted else emitted
    stop_reason = {"kind": "stop_delimiter"} if lexical_close else token_or_length_stop(raw_stop)
    if phase == "ThinkingBody":
        text = "".join(thinking_text.pieces)
    else:
        text = engine._decode_token_ids(content_ids)
    reply: dict[str, Any] = {
        "status": "generated_raw_tokens",
        "emitted_token_ids": content_ids,
        "text": text,
        "stop_reason": stop_reason,
        "seq_len_after": len(slot.session_token_ids),
    }
    if mux is not None:
        reply["final_mux_state"] = int(mux.state.item())
        reply["mux_any_active"] = bool(mux_ever_active)
    if vm is not None:
        reply["tensor_vm_any_active"] = bool(vm_ever_active)
    return reply
