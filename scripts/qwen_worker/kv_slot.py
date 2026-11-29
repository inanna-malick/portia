"""Per-session KV/DeltaNet cache slot state and incremental byte-level UTF-8 decoding."""
from __future__ import annotations

import dataclasses
from typing import Any

from worker_common.banks import (
    _GPT2_UNICODE_TO_BYTE,
    _clone_past_key_values,
    _normalize_kv_slot_id,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder


def _new_utf8_decoder() -> IncrementalUtf8Decoder:
    return IncrementalUtf8Decoder()


@dataclasses.dataclass
class _KvSlotState:
    """Isolated per-session KV/DeltaNet cache, logits, llguidance automaton, and UTF-8 stream state."""

    past_key_values: Any = None
    last_logits: Any = None
    session_token_ids: list[int] = dataclasses.field(default_factory=list)
    session_token_banks: list[str] = dataclasses.field(default_factory=list)
    last_step_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_captured_layers: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    active_ll_matcher: Any = None
    active_grammar_span_key: tuple[str, str] | None = None
    span_error: str | None = None
    utf8_decoder: IncrementalUtf8Decoder = dataclasses.field(default_factory=_new_utf8_decoder)
    rope_deltas: tuple[Any, ...] | None = None
    last_logits_bank: str = "Base"
    role_bank: str = "Base"
    mux_state: int | None = None
    mux_spec_sha256: str | None = None
    kv_banks_sha256: str | None = None
    phase: str = "idle_committed"
    poison_reason: str | None = None

    def fail_span(self, reason: str) -> RuntimeError:
        self.span_error = reason
        self.active_ll_matcher = None
        self.utf8_decoder.reset()
        return RuntimeError(reason)


__all__ = [
    "IncrementalUtf8Decoder",
    "_GPT2_UNICODE_TO_BYTE",
    "_KvSlotState",
    "_clone_past_key_values",
    "_new_utf8_decoder",
    "_normalize_kv_slot_id",
]
