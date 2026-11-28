"""Post-`post_mlp_convolution` `VisitStepSidecarBank` (`0..47`), zero-graph-break `SidecarMoEWrapper`
(`[3, R]` `slot_pass_scales_buf[pass_idx]`), `SoftcappedSwiGLU(4.0, 25.0)` Zener diodes (`[-0.270, +4.0]`),
`(1 + w_conv[:, 3]) / sqrt(5)` `ShortConv` cursor precompensation, and reversible untied `vocab_patches`
(`ADR-01`, `ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from worker_common.banks import (
    INKLING_2_MINI_3PASS,
    LoopSiteKey,
    RecurrentLoopTopology,
    canonical_manifest_bank,
    cartridge_family,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
    visit_step_to_coord,
)

from ..attention_kernels import _get_compiled

from .slots import (
    INKLING_UNPADDED_VOCAB_SIZE,
    TOK_IMAGE_PLACEHOLDER,
    DEFAULT_PASS_SCALE,
    ZENER_GATE_MIN_BOUND,
    ZENER_GATE_MAX_BOUND,
    VocabChannelPatch,
    project_vocab_rows_to_inkling_hypersphere,
    compute_shortconv_cursor_gain,
    precompensate_w_down_for_shortconv,
    softcapped_gate_zener,
    compute_router_scale_batch,
    _opt_tensor_equal,
    _sidecar_zener_swiglu_raw,
    SoftcappedSwiGLUSidecar,
    sidecars_share_identical_pack,
)

from .moe import (
    _BankLayerTensorPack,
    SidecarMoEWrapper,
)

from .manifest import (
    _check_finite_vec,
    _parse_pass_scale,
)

from .bank import VisitStepSidecarBank
