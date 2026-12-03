"""Scalar-compatible protocol steps for independently resumable slot lanes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worker_common.banks import _normalize_kv_slot_id, token_or_length_stop

from ..engine import _QWEN_PHASE_IDLE, _QWEN_PHASE_LEASED
from ..siblings.common import _resolve_stop_ids
from ..siblings.raw_tokens import _ThinkingBodyText, _raw_sampling_parameters
from .forwarding import append, effective_bank, refresh
from .raw_sampling import RawDraw


@dataclass(frozen=True)
class SampleLogits:
    slot: Any


def prefill(engine, slot, req, layers=(), residual=False):
    _, slot_id = engine._ensure_kv_slot_table()
    reset = bool(req.get("reset_kv", False))
    if not reset:
        engine._assert_slot_not_poisoned(slot, slot_id)
    bank = effective_bank(engine, req.get("bank", "Base"))
    batches = req.get("token_batches")
    if batches is None:
        batches = [engine.tokenizer.encode(req.get("text", ""), add_special_tokens=False)]
    slot.last_captured_layers.clear()
    engine._begin_prefill(slot, reset)
    ids = []
    for batch in batches:
        chunk = [int(t) for t in batch]
        yield from append(engine, slot, chunk, bank, layers, residual)
        ids.extend(chunk)
    slot.phase, slot.poison_reason = _QWEN_PHASE_IDLE, None
    if req.get("grammar_spec") is not None:
        engine.mount_grammar_cartridge(req["grammar_spec"])
    return {"status": "prefilled", "token_ids": ids}


def consume(engine, slot, req, layers=(), residual=False):
    _, slot_id = engine._ensure_kv_slot_table()
    engine._assert_slot_not_poisoned(slot, slot_id)
    bank = effective_bank(engine, req.get("bank", "Base"))
    tid = int(req["token_id"])
    slot.phase = _QWEN_PHASE_LEASED
    yield from append(engine, slot, [tid], bank, layers, residual)
    slot.phase, slot.poison_reason = _QWEN_PHASE_IDLE, None
    return {"status": "consumed_token", "token_ids": [tid]}


def sample(engine, slot, req, layers=(), residual=False):
    _, slot_id = engine._ensure_kv_slot_table()
    engine._assert_slot_not_poisoned(slot, slot_id)
    sampling = req.get("thinking_sampling") or req
    seed = sampling.get("seed")
    engine._validate_sample_seed(seed)
    raw_bank = req.get("bank", "Base")
    bank = effective_bank(engine, raw_bank)
    phase, grammar = req.get("phase", "PayloadBody"), req.get("grammar_spec")
    engine._check_sample_span(raw_bank, phase, grammar)
    if engine._sample_needs_refresh(slot, bank, layers, residual):
        yield from refresh(engine, slot, bank, layers, residual)
    engine._begin_sample_span(raw_bank, phase, grammar)
    logits = yield SampleLogits(slot)
    tid, piece = engine._finish_sample_token(
        slot, phase, logits, req.get("allowed_token_ids"),
        temperature=sampling.get("temperature"), top_p=sampling.get("top_p"),
        min_p=sampling.get("min_p"), seed=seed,
    )
    return {
        "status": "sampled_token", "token_id": tid, "token_piece": piece,
        "token_ids": list(slot.last_step_token_ids),
    }


def _raw_prepare(engine, slot, req, bank):
    slots, slot_id = engine._ensure_kv_slot_table()
    prompt = req.get("prompt_token_ids")
    if prompt is None and "prompt_text" in req:
        prompt = engine.tokenizer.encode(str(req["prompt_text"]), add_special_tokens=False)
    raw_prefix = req.get("prefix_slot_id")
    has_prefix = raw_prefix is not None and bool(str(raw_prefix).strip())
    spans = req.get("prefill_spans") or ()
    if bool(prompt) + has_prefix > 1:
        raise ValueError("raw slot generation accepts either prompt_token_ids or prefix_slot_id")
    if has_prefix:
        pfx = _normalize_kv_slot_id(raw_prefix)
        if pfx not in slots or (pfx != slot_id and not engine.clone_kv_slot(pfx, slot_id)):
            raise ValueError(f"prefix_slot_id {pfx!r} does not exist")
        if pfx != slot_id:
            engine.select_kv_slot(slot_id)
            slot = engine._current_slot()
        engine._assert_slot_not_poisoned(slot, slot_id)
        ids = [int(t) for t in (req.get("append_token_ids") or [])]
        if slot.mux_spec_sha256 is not None:
            ids = list(slot.session_token_ids) + ids
            if not ids:
                raise ValueError(f"Slot {slot_id!r} has no prefix to replay")
            yield from prefill(engine, slot, {"bank": bank, "reset_kv": True, "token_batches": [ids]})
        else:
            if slot.past_key_values is None or slot.kv_banks_sha256 != getattr(engine, "_mounted_banks_sha256", None):
                slot.past_key_values = None
                slot.last_logits = None
                engine._clear_model_rope_on_reset(slot)
            if ids:
                yield from prefill(engine, slot, {"bank": bank, "token_batches": [ids]})
    elif prompt:
        do_reset = bool(req.get("reset_kv", True))
        if not do_reset and slot.mux_spec_sha256 is not None:
            engine._assert_slot_not_poisoned(slot, slot_id)
            prompt = list(slot.session_token_ids) + prompt
            do_reset = True
        yield from prefill(engine, slot, {"bank": bank, "reset_kv": do_reset, "token_batches": [prompt]})
    elif not spans:
        engine._assert_slot_not_poisoned(slot, slot_id)
    for span in spans:
        span_req = dict(span)
        if "token_ids" in span_req:
            span_req["token_batches"] = [span_req.pop("token_ids")]
        yield from prefill(engine, slot, span_req)
    if slot.last_logits is None or slot.last_logits_bank != bank:
        yield from refresh(engine, slot, bank)
    slot.mux_state = slot.mux_spec_sha256 = None
    slot.kv_banks_sha256 = getattr(engine, "_mounted_banks_sha256", None)
    return slot


def raw(engine, slot, req, _layers=(), _residual=False):
    phase = req.get("phase")
    if phase not in (None, "ThinkingBody"):
        raise ValueError(f"Unsupported raw Qwen relay phase {phase!r}")
    if req.get("register_mux") is not None or req.get("tensor_vm_bundle_dir") is not None:
        raise ValueError("named frontier raw generation does not support runtime register_mux or tensor VM")
    settings = {**req, "seed": req.get("seed", req.get("sampling_seed"))}
    budget, temperature, top_p, min_p, seed = _raw_sampling_parameters(settings)
    bounds = req.get("allowed_vocab_bounds")
    if bounds is not None and (
        not isinstance(bounds, list) or len(bounds) != 2
        or any(type(x) is not int for x in bounds) or not 0 <= bounds[0] < bounds[1]
    ):
        raise ValueError("allowed_vocab_bounds must be a nonempty half-open token-ID range [start, end]")
    stop_ids = frozenset(_resolve_stop_ids(engine, req.get("stop_token_ids")))
    generator = engine.torch.Generator(device="cpu").manual_seed(seed & 0x7FFF_FFFF_FFFF_FFFF)
    vocabulary = engine._sampling_vocabulary
    bank = effective_bank(engine, req.get("bank", "Base"))
    slot = yield from _raw_prepare(engine, slot, req, bank)
    slot.phase = _QWEN_PHASE_LEASED
    emitted = []
    native_stop = None
    lexical_stop = False
    body = _ThinkingBodyText()
    draw = RawDraw(slot, phase, bounds, temperature, top_p, min_p, generator)
    for step in range(budget):
        tid = yield draw
        if tid in stop_ids:
            native_stop = tid
            if req.get("consume_stop_token", False):
                yield from append(engine, slot, [tid], bank)
            break
        emitted.append(tid)
        lexical_stop = phase == "ThinkingBody" and body.push(engine, vocabulary, tid)
        if lexical_stop or step + 1 < budget or req.get("consume_final_token", True):
            yield from append(engine, slot, [tid], bank)
        if lexical_stop:
            break
    slot.phase, slot.poison_reason = _QWEN_PHASE_IDLE, None
    return {
        "status": "generated_raw_tokens", "emitted_token_ids": emitted,
        "text": "".join(body.pieces) if phase == "ThinkingBody" else engine._decode_token_ids(emitted),
        "stop_reason": {"kind": "stop_delimiter"} if lexical_stop else token_or_length_stop(native_stop),
        "seq_len_after": len(slot.session_token_ids),
    }
