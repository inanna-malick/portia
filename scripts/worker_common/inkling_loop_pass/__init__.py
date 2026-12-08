"""Canonical `48`-visit `Inkling2Loop` execution pass and sync-free MoE expert patcher (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import copy
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from types import MethodType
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
    UnwrappedInklingBackbone,
    VISIT_41_COMMITMENT_IDX,
    _CUDA_SM_MAJOR_CACHE,
    _cuda_sm_major,
    lookup_inkling_inputs_embeds,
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
from .forward import run_48_visit_pass
from .triton_dequant import (
    HAS_TRITON,
    can_use_triton_gather_dequant,
    triton_gather_dequant_mxfp8,
    triton_gather_dequant_nvfp4,
)

__all__ = [
    "AnchorKind",
    "BASE_BANK",
    "ExpertsSyncFreePatchHandle",
    "HAS_TRITON",
    "INKLING_2_MINI_HIDDEN_SIZE",
    "LayerVisitResult",
    "LoopPassOutput",
    "ORIENT_TRUNK_BANK",
    "SpliceRegime",
    "UnwrappedInklingBackbone",
    "VISIT_41_COMMITMENT_IDX",
    "VisitCallContext",
    "VisitStepTrace",
    "_BoundedSlidingLayer",
    "can_use_triton_gather_dequant",
    "clamp_blas_threads_to_one",
    "execute_visit_subblocks",
    "inkling_experts_bmm_forward",
    "inkling_experts_grouped_mm_forward",
    "load_inkling_text_checkpoint",
    "lookup_inkling_inputs_embeds",
    "patch_inkling_experts_sync_free",
    "prepare_sync_free_inkling_cache",
    "run_48_visit_pass",
    "triton_gather_dequant_mxfp8",
    "triton_gather_dequant_nvfp4",
    "unwrap_inkling_text_backbone",
    "upgrade_inkling_cache_inplace",
    "verify_cuda_causal_conv1d",
    "walk_48_visit_recurrence",
]
