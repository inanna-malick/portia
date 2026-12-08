"""Streaming `48`-visit `portia-inkling-visit48-v1` `.safetensors` sidecar exporter with
true Block-4 (`layers.18..23 + final_input`) Goodfire `Coda-Lens`, `4`-channel `MessageGate`
(`[3, T, 4]` + cross-loop `beta_2/beta_3`), top-`16` RMS outlier trajectories, sidecar `AtP*`,
`L23 sink_proj` post-sink clause attention, and `LLMatcher` `FirstUnforcedLocus` (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Iterable
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from worker_common.banks import BASE_BANK, visit_to_cache_idx
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT
from worker_common.inkling_loop_pass import (
    VisitCallContext,
    execute_visit_subblocks,
    lookup_inkling_inputs_embeds,
    unwrap_inkling_text_backbone,
    walk_48_visit_recurrence,
)

from .measurements import (
    PORTIA_INKLING_VISIT48_SCHEMA_V1,
    CODA_LOGIT_CHUNK_TOKENS,
    L23_ATTN_QUERY_CHUNK_TOKENS,
    TOP_OUTLIER_COORDS,
    _clone_cache_for_indices,
    _compute_block_attn_alpha_5tower,
    _compute_message_beta23,
    _compute_l23_clause_attn_with_sink,
    _compute_unforced_token_mask,
)

from .coda import (
    _chunked_softcapped_topk_logits,
    _extract_visit48_captured_lm_head_rows,
    _run_coda_block4_from_visit,
    _slice_patched_lm_head_rows_cpu,
)

from .capture import capture_visit48_safetensors

from .patchscopes import (
    CLOCK4_COORDS,
    DEFAULT_CHOIR_PROMPTS,
    PASS2_EXIT_CLOCK4_POLARITY,
    PASS2_EXIT_REFERENCE_RMS,
    make_coda_patchscope_layer_executor,
    normalize_clock_tensor_for_coda_entry,
    run_bicameral_coda_interview,
    run_patchscopes_three_passes,
)
