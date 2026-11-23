"""Shared worker utilities across `qwen_worker` and `inkling_worker` (`ADR-03`, `ADR-06`, `ADR-10`)."""
from __future__ import annotations

from .banks import (
    INKLING_2_MINI_GLOBAL_VISITS,
    INKLING_2_MINI_TOTAL_VISITS,
    LoopSiteKey,
    coord_to_visit_step,
    parse_canonical_site_key,
    visit_step_to_coord,
    visit_to_cache_idx,
)
from .checkpoint import CheckpointLoadSpec, resolve_local_or_hf_checkpoint
from .grammar import GrammarCache, PinnedGpuBitmaskBuffer
from .utf8_stream import IncrementalUtf8Decoder

__all__ = [
    "CheckpointLoadSpec",
    "GrammarCache",
    "INKLING_2_MINI_GLOBAL_VISITS",
    "INKLING_2_MINI_TOTAL_VISITS",
    "IncrementalUtf8Decoder",
    "LoopSiteKey",
    "PinnedGpuBitmaskBuffer",
    "coord_to_visit_step",
    "parse_canonical_site_key",
    "resolve_local_or_hf_checkpoint",
    "visit_step_to_coord",
    "visit_to_cache_idx",
]
