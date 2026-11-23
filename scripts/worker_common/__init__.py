"""Shared worker utilities across `qwen_worker` and `inkling_worker` (`ADR-03`, `ADR-06`, `ADR-10`, `ADR-12`)."""
from __future__ import annotations

from .banks import (
    INKLING_2_MINI_3PASS,
    INKLING_2_MINI_GLOBAL_VISITS,
    INKLING_2_MINI_TOTAL_VISITS,
    LoopSiteKey,
    RecurrentLoopTopology,
    canonical_manifest_bank,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
    resolve_fallback_bank_key,
    visit_step_to_coord,
    visit_to_cache_idx,
)
from .checkpoint import (
    CheckpointLoadSpec,
    resolve_local_or_hf_checkpoint,
    unwrap_inkling_text_model,
)
from .grammar import (
    INKLING_NATURAL_VOCAB_LIMIT,
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    PlainVocabCodec,
    build_ll_tokenizer,
)
from .utf8_stream import IncrementalUtf8Decoder

__all__ = [
    "CheckpointLoadSpec",
    "GrammarCache",
    "INKLING_2_MINI_3PASS",
    "INKLING_2_MINI_GLOBAL_VISITS",
    "INKLING_2_MINI_TOTAL_VISITS",
    "INKLING_NATURAL_VOCAB_LIMIT",
    "IncrementalUtf8Decoder",
    "LoopSiteKey",
    "PinnedGpuBitmaskBuffer",
    "PlainVocabCodec",
    "RecurrentLoopTopology",
    "build_ll_tokenizer",
    "canonical_manifest_bank",
    "coord_to_visit_step",
    "normalize_bank_key",
    "parse_canonical_site_key",
    "resolve_fallback_bank_key",
    "resolve_local_or_hf_checkpoint",
    "unwrap_inkling_text_model",
    "visit_step_to_coord",
    "visit_to_cache_idx",
]
