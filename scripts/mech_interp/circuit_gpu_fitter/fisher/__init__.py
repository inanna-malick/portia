"""Numerical fit and post-deployment diagnostic functions."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from beartype import beartype as _beartype
    from jaxtyping import Bool, Float, Int, jaxtyped as _jaxtyped

    def jaxtyped(fn):
        return _jaxtyped(typechecker=_beartype)(fn)
except ImportError:
    class _TensorAxisMeta(type):
        def __getitem__(cls, _spec):
            return torch.Tensor

    class Float(metaclass=_TensorAxisMeta):  # type: ignore[no-redef]
        pass

    class Int(metaclass=_TensorAxisMeta):  # type: ignore[no-redef]
        pass

    class Bool(metaclass=_TensorAxisMeta):  # type: ignore[no-redef]
        pass

    def jaxtyped(fn):  # type: ignore[no-redef]
        return fn

from ...model_hooks import (
    CartridgeBankMounter,
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _resolve_language_config,
    inspect_hf_norm_spec,
)
from worker_common.checkpoint import try_resolve_portia_cli_binary
from worker_common.deflation import compute_sibling_pair_midpoint_gram

from .capture import (
    EPISODE_START_RULES,
    OracleFitPolicy,
    _compute_tensors_content_sha256,
    _extract_top_vocab_basis,
    _is_valid_sha256_hex,
    _try_peek_sql_circuit_plan,
    _unwrap_sql_circuit_plan,
    _verify_preloaded_bundle_provenance,
    fit_sibling_pair_g_pair_whitener,
    load_capture_bundle,
    resolve_lowered_circuit_plan,
    segment_capture_episodes,
    segment_capture_trajectories,
)
from .prosthetics import (
    _resolve_gamma_dst,
    _resolve_final_norm_scale,
    _resolve_rmsnorm_convention_and_eps,
    _scale_raw_norm_weight,
    heterodyne_2port,
    ran_intersection_svd,
    skew_judo_2slot,
)
from .guard import (
    _count_recursive_hooks,
    _is_hf_internal_output_capturing_hook,
    evaluate_existing_cartridge_on_split,
    evaluate_slot_entries_on_rows,
    render_fisher_vs_conic_diagnostics_figure,
    verify_deployed_bf16_bank_guard,
)
from .induction import (
    _extract_anti_echo_block,
    eval_swiglu_gated,
    nullsafe_deficit_pedal,
    ov_cotangent_pullback,
    project_out_downstream_anti_echo,
    resolve_obligation_readout_unit,
)
from .subcones import (
    _fit_residual_median,
    _residual_scales,
    _solve_two_factor_span_diode,
    _split_subcones_centered_outliers,
    solve_fisher_reverse_bias_slot_pair,
    solve_positive_neutral_carrier,
    split_into_spherical_subcones,
)
