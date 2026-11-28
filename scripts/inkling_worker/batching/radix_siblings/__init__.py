"""`Split-LSE` shared-prefix `RadixAttention` fork-CoW KV cache (`SharedPrefixRadixBranchCache`, `ADR-03`, `ADR-10`, `D1`, `D4`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from worker_common.banks import (
    RecurrentLoopTopology,
    visit_to_cache_idx,
)
from worker_common.inkling_loop_pass import (
    LayerVisitResult,
    VisitCallContext,
    execute_visit_subblocks,
    prepare_sync_free_inkling_cache,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)

from .kernels import (
    DEFAULT_TOK_END_MESSAGE,
    DEFAULT_TOK_MODEL_END_SAMPLING,
    combine_split_lse,
    _attention_segment_out_and_lse_grouped_gqa,
    _attention_per_sibling_kv_out_and_lse,
    _step_static_short_conv_1tok,
    _step_dynamic_short_conv_1tok,
)

from .cache import (
    _GlobalHubSlot,
    _SwaSlot,
    SharedPrefixRadixBranchCache,
)

__all__ = [
    "SharedPrefixRadixBranchCache",
    "combine_split_lse",
]
