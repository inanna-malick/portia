"""SQL wire parsing, cursor logits, operational replay, and payload shadow diagnostics."""

from .thinking_subcones import (
    FRESH_EVIDENCE_HANDS_OFF,
    POST_SETTLEMENT_CIRCULAR_HANDOFF,
    THINKING_SUBCONES,
    UNINSPECTED_SPECULATION_TO_SCOUT,
    classify_thinking_subcone_step,
    cosine_delta_self_similarity,
    partition_thinking_trace_subcones,
    requires_active_steering,
)

__all__ = [
    "FRESH_EVIDENCE_HANDS_OFF",
    "POST_SETTLEMENT_CIRCULAR_HANDOFF",
    "THINKING_SUBCONES",
    "UNINSPECTED_SPECULATION_TO_SCOUT",
    "classify_thinking_subcone_step",
    "cosine_delta_self_similarity",
    "partition_thinking_trace_subcones",
    "requires_active_steering",
]
