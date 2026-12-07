"""Assemble and commit the physical forwards for one named slot."""
from __future__ import annotations

from typing import Any

from worker_common.banks import _clone_past_key_values, resolve_fallback_bank_key
from worker_common.checkpoint import unwrap_text_backbone

from .cache import FrontierForward, validate_forward_row


def effective_bank(engine: Any, bank: Any) -> str:
    steered = engine._steered_bank_keys() if hasattr(engine, "_steered_bank_keys") else engine.cartridges
    return resolve_fallback_bank_key(bank, steered, getattr(engine, "_verified_release", None))


def _forward(engine, cache, rope, length, ids, bank, layers=(), residual=False):
    if layers:
        count = len(unwrap_text_backbone(engine.model).layers)
        layers = [layer for layer in layers if 0 <= layer < count]
    row = FrontierForward(cache, rope, length, ids, [bank] * len(ids), layers, residual)
    validate_forward_row(engine, row)
    return (yield row)


def _replay(engine, runs):
    result = None
    length = 0
    for bank, ids in runs:
        result = yield from _forward(
            engine, result.past_key_values if result else None, result.rope_deltas if result else None,
            length, ids, bank,
        )
        length += len(ids)
    return result


def _commit(engine, slot, result, bank):
    slot.past_key_values = result.past_key_values
    slot.last_logits = result.last_logits
    slot.last_logits_bank = bank
    slot.last_captured_layers = result.captures
    slot.kv_banks_sha256 = getattr(engine, "_mounted_banks_sha256", None)
    slot.rope_deltas = result.rope_deltas
    # The dispatcher selects the lane before resuming it. Keep that selection's
    # model-local RoPE state in sync for the next select/clone/vanilla RPC.
    engine._write_model_rope_deltas(slot.rope_deltas)


def append(engine, slot, ids, bank, layers=(), residual=False):
    if not ids:
        return
    cache, rope = slot.past_key_values, slot.rope_deltas
    length = len(slot.session_token_ids)
    replayed = None
    forward_ids = ids
    if cache is None and length:
        runs = engine._coalesce_bank_token_runs(
            slot.session_token_ids, slot.session_token_banks, default_bank=bank,
        )
        same_tip_bank = runs[-1][0] == bank
        replayed = runs[:-1] if same_tip_bank else runs
        if same_tip_bank:
            forward_ids = runs[-1][1] + ids
        seed = yield from _replay(engine, replayed)
        length = sum(len(chunk) for _, chunk in replayed)
        cache, rope = (seed.past_key_values, seed.rope_deltas) if seed else (None, None)
    result = yield from _forward(engine, cache, rope, length, forward_ids, bank, layers, residual)
    _commit(engine, slot, result, bank)
    slot.mux_state, slot.mux_spec_sha256 = None, None
    if replayed is not None:
        engine._record_replayed_prefix(slot, [*replayed, (bank, forward_ids)])
    else:
        engine._record_forwarded_tokens(slot, ids, bank)


def refresh(engine, slot, bank, layers=(), residual=False):
    length = len(slot.session_token_ids)
    if not length:
        raise ValueError("slot has no session_token_ids to refresh last_logits")
    ids = list(slot.session_token_ids)
    banks = slot.session_token_banks
    has_banks = len(banks) == length
    pkv = slot.past_key_values
    rope = None
    if pkv is None and has_banks:
        runs = engine._coalesce_bank_token_runs(ids, [*banks[:-1], bank], default_bank=bank)
        # The scalar refresh coalesces the tip with the prefix only if the
        # physical cache is absent and the entire bank history is available.
        replay = yield from _replay(engine, runs[:-1])
        cache, rope = (replay.past_key_values, replay.rope_deltas) if replay else (None, None)
        prefix_len = length - len(runs[-1][1])
        result = yield from _forward(engine, cache, rope, prefix_len, runs[-1][1], bank, layers, residual)
        _commit(engine, slot, result, bank)
        engine._record_replayed_prefix(slot, runs)
        return
    replayed = None
    if length == 1:
        cache = None
    elif pkv is not None and getattr(pkv, "layers", ()) and all(
        not hasattr(layer, "conv_states") and not hasattr(layer, "recurrent_states")
        and isinstance(getattr(layer, "keys", None), engine.torch.Tensor)
        and isinstance(getattr(layer, "values", None), engine.torch.Tensor)
        and layer.keys.ndim == 4 and layer.keys.shape[-2] == layer.values.shape[-2] == length
        for layer in pkv.layers
    ):
        cache = _clone_past_key_values(pkv)
        for layer in cache.layers:
            layer.keys = layer.keys[:, :, :length - 1, :].contiguous()
            layer.values = layer.values[:, :, :length - 1, :].contiguous()
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = length - 1
        rope = slot.rope_deltas
    else:
        replayed = engine._coalesce_bank_token_runs(ids[:-1], banks[:-1] if has_banks else [], default_bank="Base")
        replay = yield from _replay(engine, replayed)
        cache, rope = replay.past_key_values, replay.rope_deltas
    result = yield from _forward(engine, cache, rope, length - 1, ids[-1:], bank, layers, residual)
    _commit(engine, slot, result, bank)
    if replayed is not None:
        engine._record_replayed_prefix(slot, [*replayed, (bank, ids[-1:])])
    elif has_banks:
        banks[-1] = bank
