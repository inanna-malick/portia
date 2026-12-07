"""Model layer/norm/unembedding hooks and live SpanCartridge bank mounter across `Qwen3` and `Qwen3.5`."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from worker_common.banks import RmsNormWeightConvention  # noqa: E402
from worker_common.checkpoint import unwrap_text_backbone  # noqa: E402

from .activations import (
    _unwrap_language_model,
    _get_layers,
    _get_norm_eps,
    inspect_hf_norm_spec,
    _get_norm_multiplier,
    apply_exact_rmsnorm,
    _get_unembedding_and_final_norm,
    _resolve_token_ids,
    _collect_multi_layer_io,
    _collect_layer_io,
    find_dormant_slots,
    whiten_readout_against_final_norm,
    probe_turn_close_token_id,
    compute_dual_gram_readout,
    load_qwen_for_mech_interp,
    logits_to_keep_kwargs,
    model_supports_logits_to_keep,
    select_last_token_logits,
    slice_sequence_to_pos,
)

from .validation import (
    QWEN3_FIM_TOKEN_IDS,
    _locate_embed_and_lm_head,
    _validate_native_slot_bounds,
    validate_cartridge_base_width,
)

from .mount import (
    CartridgeBankMounter,
    CartridgeMounter,
)

from .gqa import (
    _apply_rope_qwen3,
    _apply_rope_qwen35,
    _resolve_language_config,
    _apply_generic_rope_slice,
    reconstruct_gqa_layer_head_writes,
)
