"""Ticket-2 (`PatchEvalSpec`, `D2`) `0`-hook `.safetensors` weight-overlay evaluator (`stock` vs `sham` vs `patch`).

Implements `InMemorySafetensorsOverlayGuard`:
- Clones **only** touched base parameters / expert slices before applying `SafetensorsOverlay`
  (`is_delta = True` additive or `is_delta = False` replacement).
- Supports dense `bf16`/`fp16`/`fp32`, per-expert 2D slice keys (`layers.23.mlp.experts.4.gate_up_proj`),
  `TmlRaw` interleaved `w13_weight` <-> `HfCausalLm` `gate_up_proj`, and `OCP MXFP8` `1x32`
  (`F8_E4M3` `blocks` + `E8M0` `uint8` `scales`) dequant/requant with **`0` PyTorch forward hooks**.
- Restores base weights on exit and asserts bit-exact `max|W_restored - W_orig| == 0.0` between arms.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from inkling_worker.sidecar_banks import VisitStepSidecarBank
from worker_common.banks import INKLING_2_MINI_3PASS, visit_step_to_coord

from ..bundle_io import (
    VALID_ANCHOR_KINDS,
    VALID_ARMS,
    AnchorRecord,
    AttnSpanRecord,
    BundlePaths,
    ExpertFireRecord,
    normalize_anchor_kind,
    write_unified_bundle,
)
from ..capture_runner import (
    assert_zero_forward_hooks,
    capture_sequence_48_visits_zero_hooks,
    encode_prompt_for_inkling,
    load_inkling_model_and_tokenizer,
    parse_tml_effort,
    resolve_five_hinge_anchors,
    resolve_phase_banks_for_tokens,
    resolve_semantic_spans,
    run_zero_hook_rollout,
    unwrap_inkling_text_model,
)

from .quantization import (
    MXFP8_BLOCK_SIZE,
    MXFP8_E4M3_MAX,
    MXFP8_NEUTRAL_SCALE_E8M0,
    _F8_E4M3FN_LUT,
    _FULL_EXPERT_LAYER_KEY_RE,
    _PER_EXPERT_KEY_RE,
    _build_f8_e4m3fn_lut,
    deinterleave_w13_to_gate_up,
    dequantize_mxfp8_1x32_torch,
    interleave_gate_up_to_w13,
    quantize_mxfp8_1x32_torch,
)
from .overlay import (
    _SavedExpertSlice,
    _SavedFullTensor,
    _SavedLazyExpertOverlay,
    _bytes_view,
    _candidate_model_keys,
    _snapshot_model_state_digests,
    _tensor_sha256_streaming_cpu,
    _verify_model_state_digests,
)
from .guard import InMemorySafetensorsOverlayGuard
from .sham import _resolve_stock_bf16_for_key, export_matched_sham
from .evaluation import _canonical_bundle_arm, _grade_prompt_rollout_h0, run_patch_eval_spec
