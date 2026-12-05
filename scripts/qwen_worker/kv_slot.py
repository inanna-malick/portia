"""Per-session KV/DeltaNet cache slot state and incremental byte-level UTF-8 decoding."""
from __future__ import annotations

import dataclasses
import hashlib
from typing import Any

from worker_common.banks import (
    _GPT2_UNICODE_TO_BYTE,
    _clone_past_key_values,
    _normalize_kv_slot_id,
    token_pair_wire_bytes, bind_replay_prefix,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder


def _new_utf8_decoder() -> IncrementalUtf8Decoder:
    return IncrementalUtf8Decoder()


class PoisonedKvSlotError(RuntimeError):
    def __init__(self, slot_id: str, reason: str) -> None:
        self.slot_id = slot_id
        super().__init__(
            f"kv_slot '{slot_id}' is poisoned after failed/cancelled operation ({reason}); "
            "call reset_session or replay from clean snapshot"
        )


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

    # Bank refresh may replace the last token's effective bank. Seal only the
    # immutable prefix; finalize the current last pair on a hash copy at checkout.
    _prefix_hash: Any = dataclasses.field(default_factory=hashlib.sha256, repr=False, compare=False)
    _hashed_tokens: int = dataclasses.field(default=0, repr=False, compare=False)
    _pin_subspace_cache: dict[Any, Any] = dataclasses.field(default_factory=dict, repr=False, compare=False)

    def record_tokens(self, ids: list[int], bank: str) -> None:
        if not self.session_token_ids:
            self._prefix_hash = hashlib.sha256()
            self._hashed_tokens = 0
        self.session_token_ids.extend(ids)
        self.session_token_banks.extend([bank] * len(ids))
        if len(self.session_token_ids) == len(self.session_token_banks):
            self._extend_prefix_hash()

    def _extend_prefix_hash(self) -> None:
        while self._hashed_tokens < len(self.session_token_ids) - 1:
            i = self._hashed_tokens
            self._prefix_hash.update(token_pair_wire_bytes(self.session_token_banks[i], self.session_token_ids[i]))
            self._hashed_tokens += 1

    def prefix_digest(self) -> bytes:
        """Digest the committed cursor, including the refreshable final token/bank pair."""
        if len(self.session_token_ids) != len(self.session_token_banks):
            raise ValueError("Qwen token cursor has incomplete effective bank history")
        if not self.session_token_ids:
            return hashlib.sha256().digest()
        self._extend_prefix_hash()
        digest = self._prefix_hash.copy()
        digest.update(token_pair_wire_bytes(self.session_token_banks[-1], self.session_token_ids[-1]))
        return digest.digest()

    def resident_prefix_sha256(self, mounted_banks_sha256: str | None, verified_release=None) -> str | None:
        if (self.phase != "idle_committed" or self.past_key_values is None or self.last_logits is None
                or self.mux_spec_sha256 is not None or self.kv_banks_sha256 != mounted_banks_sha256
                or not self.session_token_ids or len(self.session_token_ids) != len(self.session_token_banks)
                or self.last_logits_bank != self.session_token_banks[-1]):
            return None
        return bind_replay_prefix(self.prefix_digest().hex(), verified_release)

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
