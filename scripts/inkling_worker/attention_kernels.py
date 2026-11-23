"""Static-shape `SwaRingAttention` (`40` visits) and online-softmax `SplitLseGlobalAttention` (`8` visits: `5, 11, 17, 23, 29, 35, 41, 47`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SwaRingAttention:
    """Fixed `[B_pad, 8, 1025, 128]` SWA ring + zero-KV sink column via `SDPA(enable_gqa=True)`."""

    window_tokens: int = 1024

    def forward_decode_step(self, q: Any, k_ring: Any, v_ring: Any, sink_logit: Any) -> Any:
        raise NotImplementedError("@scaffold: Station 4")


@dataclass(frozen=True, slots=True)
class SplitLseGlobalAttention:
    """Online-softmax `Split-LSE` (`Far FA2 [dist >= 1024, bias == 0] + Near 1024 RelBias + Sink`, `ADR-10`)."""

    near_window_tokens: int = 1024

    def forward_decode_step(
        self,
        q: Any,
        k_cache: Any,
        v_cache: Any,
        near_rel_bias: Any,
        sink_logit: Any,
    ) -> Any:
        raise NotImplementedError("@scaffold: Station 4")
