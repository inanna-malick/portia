"""Ticket-1 (`CaptureSpec`, `D2`) declarative `0`-hook rollout & `48`-visit forward harvester.

Consumes Rust `CaptureSpecManifest` JSON (`crates/foundation/portia-core/src/exo/lab_bridge.rs`):
1. Runs free autoregressive rollout with **strictly `0` PyTorch forward hooks attached**.
2. Detects all `5` biological hinges (`turn_open_think`, `cot_mid_realization`, `cot_end_handoff`,
   `code_fence_hinge`, `post_probe_digest`) + explicit `anchor_token_offsets` and semantic token spans.
3. Performs a single clean `torch.no_grad()` `48`-visit forward pass extracting `(mlp_in z, resid_post h,
   top8 expert fires, Global L5/L11/L17/L23 post-sink span attention)` and writes the unified
   `{anchors, expert_fires, attn_spans}.parquet ⋈ states.safetensors` bundle.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch
import torch.nn.functional as F

from inkling_worker.deflation import (
    INKLING_CARRIER_OUTLIER_COORDS,
    evaluate_multilag_whitened_rut,
    resolve_outlier_coords_for_dim,
    whiten_visit41_vector,
)
from inkling_worker.engine import (
    EXO_CHANNEL_TOKEN_IDS,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_CONTENT_TOOL_ERROR,
    TOK_END_MESSAGE,
    TOK_INVOKE_TOOL_JSON,
    TOK_MESSAGE_CHILD,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_PARENT,
    TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    tokenize_tml_v0_wire_text,
)
from inkling_worker.kv_snapshots import create_inkling_loop_cache
from inkling_worker.sidecar_banks import VisitStepSidecarBank
from worker_common.banks import (
    BASE_BANK,
    INKLING_2_MINI_3PASS,
    ORIENT_TRUNK_BANK,
    AnchorKind,
    RecurrentLoopTopology,
    visit_step_to_coord,
)
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT, PlainVocabCodec
from worker_common.inkling_loop_pass import (
    VISIT_41_COMMITMENT_IDX,
    VisitStepTrace,
    load_inkling_text_checkpoint,
    patch_inkling_experts_sync_free,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)

from ..bundle_io import (
    GLOBAL_HUB_LAYERS,
    VALID_ANCHOR_KINDS,
    AnchorRecord,
    AttnSpanRecord,
    BundlePaths,
    ExpertFireRecord,
    normalize_anchor_kind,
    normalize_arm_name,
    pad_or_trim_top8,
    write_unified_bundle,
)

from .prompt import (
    _EFFORT_PRESETS,
    _ID_TO_CHANNEL_NAME,
    _ID_TO_EXO_OP,
    _PIVOT_WORDS,
    _TOOL_INVOKE_IDS,
    _sample_next_token_seeded,
    assert_zero_forward_hooks,
    count_registered_hooks,
    encode_prompt_for_inkling,
    format_effort_scalar,
    load_inkling_model_and_tokenizer,
    parse_tml_effort,
    unwrap_inkling_text_model,
)
from .rollout import (
    PhaseBankTracker,
    RolloutResult,
    _apply_sidecar_spans,
    _coalesce_bank_spans,
    _forward_48_visits_with_sidecar,
    resolve_phase_banks_for_tokens,
    run_zero_hook_rollout,
)
from .hinges import (
    _advance_python_comment_hinge,
    _find_markdown_code_fence_hinge,
    resolve_five_hinge_anchors,
    resolve_semantic_spans,
)
from .harvest import (
    SequenceHarvest,
    _compute_global_hub_probs_with_sink,
    _compute_v41_whitened_lag4_cos_at_anchors,
    _parse_explicit_token_id_list,
    _resolve_route_score_domain,
    capture_sequence_48_visits_zero_hooks,
)
from .spec import run_capture_spec
