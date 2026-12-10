"""Canonical `48`-visit `Inkling2Loop` execution pass and sync-free MoE expert patcher (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import copy
from dataclasses import dataclass
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
from typing import Any
import warnings

import torch
import torch.nn as nn
from transformers.cache_utils import LinearAttentionAndSlidingWindowAttentionLayer

from ..banks import (
    BASE_BANK,
    INKLING_2_MINI_HIDDEN_SIZE,
    ORIENT_TRUNK_BANK,
    AnchorKind,
    RecurrentLoopTopology,
    SpliceRegime,
    visit_to_cache_idx,
)
from ..checkpoint import (
    _load_causal_lm_checked,
    _resolve_hf_repo_cache,
    _resolve_startup_load_dtype,
    _set_hf_download_progress,
    resolve_local_or_hf_checkpoint,
    unwrap_text_backbone,
)

from .backbone import (
    FastNormsAndGatesPatchHandle,
    UnwrappedInklingBackbone,
    VISIT_41_COMMITMENT_IDX,
    _CUDA_SM_MAJOR_CACHE,
    _cuda_sm_major,
    lookup_inkling_inputs_embeds,
    patch_inkling_fast_norms_and_gates,
    unwrap_inkling_text_backbone,
)
from .expert_kernels import (
    ExpertsSyncFreePatchHandle,
    inkling_experts_bmm_forward,
    inkling_experts_grouped_mm_forward,
    patch_inkling_experts_sync_free,
)
from .checkpoint import (
    _BoundedSlidingLayer,
    _WARNED_MISSING_CAUSAL_CONV1D,
    clamp_blas_threads_to_one,
    load_inkling_text_checkpoint,
    prepare_sync_free_inkling_cache,
    reconcile_inkling_cache_for_loop_passes,
    sync_unvisited_loop_pass_caches,
    upgrade_inkling_cache_inplace,
    verify_cuda_causal_conv1d,
)
from .recurrence import (
    LayerVisitResult,
    LoopPassOutput,
    VisitCallContext,
    VisitStepTrace,
    execute_visit_subblocks,
    walk_48_visit_recurrence,
)
from .forward import (
    CLOCK4_COORDS,
    PASS2_EXIT_CLOCK4_POLARITY,
    PASS2_EXIT_REFERENCE_RMS,
    apply_1pass_clock4_exit_polarity,
    run_48_visit_pass,
)
from .triton_dequant import (
    HAS_TRITON,
    _short_conv_1tok_kernel,
    can_use_triton_fast_kernels,
    can_use_triton_gather_dequant,
    triton_dual_rms_norm_cat,
    triton_gather_dequant_mxfp8,
    triton_gather_dequant_nvfp4,
    triton_message_gate_mix,
    triton_short_conv_1tok,
    triton_softcapped_swiglu,
)
from .triton_fused_moe import (
    can_use_triton_fused_moe,
    fused_mxfp8_down_proj,
    fused_mxfp8_gate_up_swiglu,
    fused_nvfp4_down_proj,
    fused_nvfp4_gate_up_swiglu,
    resolve_swiglu_softcaps,
    try_triton_fused_pinned_moe_slice,
)

__all__ = [
    "AnchorKind",
    "BASE_BANK",
    "CLOCK4_COORDS",
    "ExpertsSyncFreePatchHandle",
    "FastNormsAndGatesPatchHandle",
    "HAS_TRITON",
    "INKLING_2_MINI_HIDDEN_SIZE",
    "LayerVisitResult",
    "LoopPassOutput",
    "ORIENT_TRUNK_BANK",
    "PASS2_EXIT_CLOCK4_POLARITY",
    "PASS2_EXIT_REFERENCE_RMS",
    "RecurrentLoopTopology",
    "SpliceRegime",
    "UnwrappedInklingBackbone",
    "VISIT_41_COMMITMENT_IDX",
    "VisitCallContext",
    "VisitStepTrace",
    "_BoundedSlidingLayer",
    "apply_1pass_clock4_exit_polarity",
    "can_use_triton_fast_kernels",
    "can_use_triton_fused_moe",
    "can_use_triton_gather_dequant",
    "clamp_blas_threads_to_one",
    "execute_visit_subblocks",
    "fused_mxfp8_down_proj",
    "fused_mxfp8_gate_up_swiglu",
    "fused_nvfp4_down_proj",
    "fused_nvfp4_gate_up_swiglu",
    "inkling_experts_bmm_forward",
    "inkling_experts_grouped_mm_forward",
    "load_inkling_text_checkpoint",
    "lookup_inkling_inputs_embeds",
    "patch_inkling_experts_sync_free",
    "patch_inkling_fast_norms_and_gates",
    "prepare_sync_free_inkling_cache",
    "reconcile_inkling_cache_for_loop_passes",
    "resolve_swiglu_softcaps",
    "run_48_visit_pass",
    "sync_unvisited_loop_pass_caches",
    "triton_dual_rms_norm_cat",
    "triton_gather_dequant_mxfp8",
    "triton_gather_dequant_nvfp4",
    "triton_message_gate_mix",
    "triton_softcapped_swiglu",
    "try_triton_fused_pinned_moe_slice",
    "unwrap_inkling_text_backbone",
    "upgrade_inkling_cache_inplace",
    "verify_cuda_causal_conv1d",
    "walk_48_visit_recurrence",
]
