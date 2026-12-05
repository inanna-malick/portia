"""Qwen (`Qwen3` pure-GQA & `Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA`) whitened `CGS2` sibling
discovery (`Deflated@K`, `Random@K`, `ShamDeflate@K`) with fibered `V_pin^perp` zero-amnesia
quotient projection, warm KV prefix forking, and per-lane KV persistence."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

import torch

from worker_common.banks import (
    DiscoveryArm,
    _clone_past_key_values,
    _normalize_kv_slot_id,
    canonical_manifest_bank,
    resolve_fallback_bank_key,
    token_or_length_stop,
)
from worker_common.grammar import _is_unconstrained_grammar_spec
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.deflation import (
    DEFAULT_PIN_SUBSPACE_RANK,
    LaneTrajectoryCapture,
    build_retained_keep_mask,
    cgs2_append_column,
    compute_pairwise_divergence_record,
    extract_whitened_pin_subspace,
    load_deflation_safetensors_cached,
    orthonormalize_rows_cgs2,
    project_columns_orthogonal_to_pin,
    project_whitened_deflation,
    sample_sham_orthonormal_basis,
    save_deflation_safetensors_with_metadata,
    validate_discovery_arm_and_gamma,
    whiten_retained_vector,
)

from ..common import (
    MAX_QWEN_DEFLATED_SIBLINGS,
    MAX_QWEN_STEM_TOKENS,
    _can_stack_pure_gqa_dynamic_caches,
    _extract_batch_row_layer_map,
    _parse_intervention_site,
    _register_multi_layer_capture_hooks,
    _register_site_hook,
    _resolve_stop_ids,
    _sample_with_generator,
    _slice_pure_gqa_dynamic_cache_rows,
    _stack_pure_gqa_dynamic_caches,
    derive_lane_seed,
)
from ..raw_tokens import _ThinkingBodyText

from .prefix_and_pin import (
    _persist_sibling_lane_slots,
    _prepare_prefix_and_pin_subspace,
    _resolve_pin_spec,
)
from .request import _prepare_siblings
from .decode import _decode_siblings
from .reply import _siblings_reply


def generate_deflated_siblings_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Execute Qwen (`Qwen3` / `Qwen3.5`) `GenerateDeflatedSiblings` across `Deflated@K`, `Random@K`,
    and `ShamDeflate@K`, sharing prefix KV across lanes and evaluating `last_prompt_tid` per lane."""
    plan = _prepare_siblings(engine, req)
    lanes = _decode_siblings(engine, plan)
    return _siblings_reply(engine, req, plan, lanes)
