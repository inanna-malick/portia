"""Per-session KV/DeltaNet cache slot state and incremental byte-level UTF-8 decoding."""
from __future__ import annotations

import codecs
import dataclasses
from typing import Any

_BS = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_EXTRA_BS = [b for b in range(256) if b not in _BS]
_GPT2_UNICODE_TO_BYTE = {
    chr(c): b for b, c in zip(_BS + _EXTRA_BS, _BS + [256 + i for i in range(len(_EXTRA_BS))])
}


def _new_utf8_decoder() -> codecs.IncrementalDecoder:
    return codecs.getincrementaldecoder("utf-8")(errors="replace")


@dataclasses.dataclass
class _KvSlotState:
    """Isolated per-session KV/DeltaNet cache, logits, llguidance automaton, and UTF-8 stream state."""

    past_key_values: Any = None
    last_logits: Any = None
    session_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_step_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_captured_layers: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    active_ll_matcher: Any = None
    active_grammar_span_key: tuple[str, str] | None = None
    utf8_decoder: codecs.IncrementalDecoder = dataclasses.field(default_factory=_new_utf8_decoder)
    needs_kv_rebuild: bool = False


def _normalize_kv_slot_id(raw_slot: Any) -> str:
    if raw_slot is None:
        return "default"
    text = str(raw_slot).strip()
    return text if text else "default"
