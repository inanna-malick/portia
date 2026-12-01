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
    MODE_FIRST_BPE_NAME,
    _compute_tensors_content_sha256,
    _is_valid_sha256_hex,
    _try_peek_sql_circuit_plan,
    _unwrap_sql_circuit_plan,
    _verify_preloaded_bundle_provenance,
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
    build_world_midpoint_pair_gram,
    collect_pure_bank_guard_negatives,
    partition_stock_pass_plan_rows,
    record_bank_diode_row_partition,
    resolve_vocab_gram_cholesky,
    whiten_readout_vector,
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
    project_out_downstream_anti_echo,
    resolve_obligation_readout_unit,
)
from .ribbon import (
    _extract_top_vocab_basis,
    _guarded_carry_gate,
    _stage_carry_deltas,
)
from .router import _orient_fit_indices
from .subcones import (
    _fit_residual_median,
    _residual_scales,
    _solve_two_factor_span_diode,
    _split_subcones_centered_outliers,
    build_orient_stage_tables,
    compute_trajectory_pair_midpoint_gram,
    fit_sibling_pair_g_pair_whitener,
    solve_fisher_reverse_bias_slot_pair,
    solve_positive_neutral_carrier,
    split_into_spherical_subcones,
)
