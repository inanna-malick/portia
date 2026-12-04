"""Scalar-compatible protocol steps for independently resumable slot lanes."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

from worker_common.checkpoint import unwrap_text_backbone
from worker_common.banks import _normalize_kv_slot_id, token_or_length_stop

from ..engine import _QWEN_PHASE_IDLE, _QWEN_PHASE_LEASED
from ..siblings.common import _resolve_stop_ids
from ..siblings.raw_tokens import _ThinkingBodyText, _raw_sampling_parameters, raw_span_batches, raw_vocab_bounds
from .forwarding import append, effective_bank, refresh
from .raw_sampling import RawDraw
from .cache import FrontierForward, validate_forward_row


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


@dataclass
class RawSpan:
    row: FrontierForward
    draw: RawDraw
    bank: str
    slot: Any
    commit: bool
    forked: bool
    budget: int
    stop_ids: frozenset
    consume_stop: bool
    consume_final: bool
    emitted: list[int] = field(default_factory=list)
    body: _ThinkingBodyText = field(default_factory=_ThinkingBodyText)
    native_stop: int | None = None
    lexical_stop: bool = False

    @property
    def finished(self):
        return self.native_stop is not None or self.lexical_stop or len(self.emitted) >= self.budget

    def accept(self, engine, tid):
        if tid in self.stop_ids:
            self.native_stop = tid
            return self.consume_stop
        self.emitted.append(tid)
        if self.draw.phase == "ThinkingBody":
            vocabulary = engine._sampling_vocabulary
            decoder = self.slot.utf8_decoder
            if tid == vocabulary.think_close:
                decoder.reset()
            piece = decoder.push_token_bytes(engine._raw_token_bytes(tid), final=False)
            self.lexical_stop = self.body.push_piece(piece, vocabulary, tid)
        return self.lexical_stop or not self.finished or self.consume_final

    def response(self, engine):
        return {
            "status": "generated_raw_tokens", "emitted_token_ids": self.emitted,
            "text": "".join(self.body.pieces) if self.draw.phase == "ThinkingBody" else engine._decode_token_ids(self.emitted),
            "stop_reason": {"kind": "stop_delimiter"} if self.lexical_stop else token_or_length_stop(self.native_stop),
        }


def _raw_prepare(engine, target, req, bank, target_id):
    slots, _ = engine._ensure_kv_slot_table()
    prompt = req.get("prompt_token_ids")
    if prompt is None and "prompt_text" in req:
        prompt = engine.tokenizer.encode(str(req["prompt_text"]), add_special_tokens=False)
    raw_prefix = req.get("prefix_slot_id")
    has_prefix = raw_prefix is not None and bool(str(raw_prefix).strip())
    source_id = _normalize_kv_slot_id(raw_prefix) if has_prefix else target_id
    if prompt and has_prefix:
        raise ValueError("raw slot generation accepts either prompt_token_ids or prefix_slot_id")
    if has_prefix and source_id not in slots:
        raise ValueError(f"prefix_slot_id {source_id!r} does not exist")
    source = slots.get(source_id, target)
    spans = list(req.get("prefill_spans") or ())
    if prompt:
        spans.insert(0, {"reset_kv": req.get("reset_kv", True), "bank": bank, "token_ids": prompt})
    elif has_prefix and (req.get("append_token_ids") or source.mux_spec_sha256 is not None):
        spans.insert(0, {"bank": bank, "token_ids": req.get("append_token_ids") or []})
    if source_id != target_id:
        engine._assert_slot_not_poisoned(target, target_id)
    if has_prefix or not spans or not spans[0].get("reset_kv"):
        engine._assert_slot_not_poisoned(source, source_id)
    slot = replace(source, session_token_ids=list(source.session_token_ids),
                   session_token_banks=list(source.session_token_banks), _prefix_hash=source._prefix_hash.copy(),
                   last_step_token_ids=list(source.last_step_token_ids), utf8_decoder=source.utf8_decoder.clone())
    if len(slot.session_token_banks) != len(slot.session_token_ids):
        slot.session_token_banks = [bank] * len(slot.session_token_ids)
        slot.past_key_values = slot.last_logits = None
    if source_id != target_id:
        slot.last_captured_layers = deepcopy(source.last_captured_layers)
        slot.span_error = None
        slot.active_ll_matcher = slot.active_grammar_span_key = None
    if slot.mux_spec_sha256 is not None and (prompt or has_prefix) and not spans[0].get("reset_kv"):
        spans[0] = {**spans[0], "token_ids": slot.session_token_ids + list(spans[0]["token_ids"]), "reset_kv": True}
    if slot.kv_banks_sha256 != getattr(engine, "_mounted_banks_sha256", None):
        slot.past_key_values = slot.last_logits = None
    prefix_len = len(slot.session_token_ids) if slot.past_key_values is not None else 0
    backbone = unwrap_text_backbone(engine.model)
    for span in spans:
        slot.active_ll_matcher = slot.active_grammar_span_key = slot.span_error = None
        slot.utf8_decoder.reset()
        slot.last_captured_layers = {}
        if span.get("reset_kv"):
            slot.session_token_ids.clear()
            slot.session_token_banks.clear()
            slot.last_step_token_ids.clear()
            slot.past_key_values = slot.last_logits = slot.rope_deltas = None
            prefix_len = 0
        span_bank = effective_bank(engine, span.get("bank", "Base"))
        for chunk in raw_span_batches(engine, span):
            chunk = [int(t) for t in chunk]
            if any(not 0 <= t < backbone.config.vocab_size for t in chunk):
                raise ValueError("Qwen frontier token is outside the checkpoint vocabulary")
            slot.record_tokens(chunk, span_bank)
        if span.get("grammar_spec") is not None:
            from worker_common.grammar import _is_unconstrained_grammar_spec
            if not _is_unconstrained_grammar_spec(span["grammar_spec"]):
                slot.active_ll_matcher = engine._ensure_grammar_cache().acquire_matcher(
                    span["grammar_spec"], ll_tokenizer=engine._ensure_ll_tokenizer(), tokenizer=engine.tokenizer)
    ids = slot.session_token_ids
    if not ids:
        raise ValueError("slot has no session_token_ids to refresh last_logits")
    if slot.session_token_banks[-1] != bank or (prefix_len == len(ids) and (
            slot.last_logits is None or slot.last_logits_bank != bank)):
        slot.session_token_banks[-1] = bank
        prefix_len = 0
    if not prefix_len:
        runs = engine._coalesce_bank_token_runs(ids, slot.session_token_banks, default_bank=bank)
        engine._record_replayed_prefix(slot, runs)
        slot.past_key_values = slot.last_logits = slot.rope_deltas = None
    row = FrontierForward(slot.past_key_values, slot.rope_deltas, prefix_len,
                          ids[prefix_len:], slot.session_token_banks[prefix_len:])
    validate_forward_row(engine, row, allow_empty_query=True)
    if not row.token_ids:
        logits = slot.last_logits
        head = engine.model.get_output_embeddings().weight
        if (not isinstance(logits, engine.torch.Tensor) or logits.shape != (backbone.config.vocab_size,)
                or logits.device != head.device or logits.dtype != head.dtype
                or logits.layout != engine.torch.strided):
            raise ValueError("Qwen frontier resident logits do not match the output head")
    return slot, row, source_id != target_id


def raw(engine, slot, req, target_id, commit):
    phase = req.get("phase")
    if phase not in (None, "ThinkingBody"):
        raise ValueError(f"Unsupported raw Qwen relay phase {phase!r}")
    if req.get("register_mux") is not None or req.get("tensor_vm_bundle_dir") is not None:
        raise ValueError("named frontier raw generation does not support runtime register_mux or tensor VM")
    budget, temperature, top_p, min_p, seed = _raw_sampling_parameters(req)
    bounds = raw_vocab_bounds(req)
    stop_ids = frozenset(_resolve_stop_ids(engine, req.get("stop_token_ids")))
    generator = engine.torch.Generator(device="cpu").manual_seed(seed & 0x7FFF_FFFF_FFFF_FFFF)
    bank = effective_bank(engine, req.get("bank", "Base"))
    target = slot
    slot, row, forked = _raw_prepare(engine, target, req, bank, target_id)
    draw = RawDraw(phase, bounds, temperature, top_p, min_p, generator)
    response = yield RawSpan(row, draw, bank, slot, commit, forked, budget, stop_ids,
                             bool(req.get("consume_stop_token", False)), bool(req.get("consume_final_token", True)))
    if commit:
        slot.phase, slot.poison_reason = _QWEN_PHASE_IDLE, None
        slot.mux_state = slot.mux_spec_sha256 = None
        slot.kv_banks_sha256 = getattr(engine, "_mounted_banks_sha256", None)
        vars(target).update(vars(slot))
        slots, active = engine._ensure_kv_slot_table()
        slots[target_id] = target
        if active == target_id:
            engine._write_model_rope_deltas(slot.rope_deltas)
    response["seq_len_after"] = len(target.session_token_ids)
    return response
