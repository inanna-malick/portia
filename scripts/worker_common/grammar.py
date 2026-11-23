"""LRU `llguidance` `LLMatcher.deep_copy` cache and pinned H2D logit bitmask buffer (`ADR-06`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class GrammarCache:
    """Bounded LRU cache of compiled `llguidance` matchers cloned via `deep_copy()`."""

    max_entries: int = 64

    def acquire_matcher(self, grammar_spec: dict[str, Any]) -> Any:
        raise NotImplementedError("@scaffold: Station 4")


class PinnedGpuBitmaskBuffer:
    """Reusable pinned CPU -> GPU int32 bitmask buffer (`0` `[V]` logits D2H sync)."""

    def __init__(self, vocab_size: int, device: str = "cuda") -> None:
        self.vocab_size = vocab_size
        self.device = device

    def apply_matcher_mask_inplace(self, matcher: Any, logits_1d: Any) -> None:
        raise NotImplementedError("@scaffold: Station 4")
