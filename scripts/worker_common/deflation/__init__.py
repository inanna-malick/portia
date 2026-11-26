"""Shared whitened `CGS2` sibling deflation, `.safetensors` basis I/O, divergence observation
records, bidirectional causal donor swap verification, and `[Bp, K_max, d]` retry register."""
from __future__ import annotations

from .basis_io import (
    DEFLATION_SAFETENSORS_LRU_CAP,
    CachedDeflationBasis,
    clear_deflation_safetensors_cache,
    deflation_safetensors_cache_keys,
    load_deflation_safetensors_cached,
    save_deflation_safetensors_with_metadata,
)
from .causal_swap import (
    CausalSwapArmResult,
    DirectionalDonorSwapSummary,
    run_bidirectional_donor_swap_verification,
    run_single_direction_donor_swap,
)
from .cgs2 import (
    DEFAULT_CARRIER_SPIKE_RMS_CLIP,
    EMPIRICAL_OUTLIER_COORDS,
    WhitenerState,
    build_retained_keep_mask,
    cgs2_append_column,
    compute_sigma_factors,
    compute_sigma_sqrt_from_inv_sqrt,
    derive_lane_seed,
    fit_ledoit_wolf,
    orthonormalize_rows_cgs2,
    project_whitened_deflation,
    resolve_outlier_coords_for_dim,
    sample_sham_orthonormal_basis,
    validate_discovery_arm_and_gamma,
    whiten_retained_vector,
)
from .observation import (
    DiscoveryRootDenominatorRecord,
    LaneTrajectoryCapture,
    PairwiseDivergenceRecord,
    PostDivergenceBranchSpan,
    PreDivergenceCursor,
    compute_pairwise_divergence_record,
    compute_sibling_pair_midpoint_gram,
    summarize_discovery_root,
)
from .retry_register import FixedTensorRetryRegister

__all__ = [
    "CachedDeflationBasis",
    "CausalSwapArmResult",
    "DEFAULT_CARRIER_SPIKE_RMS_CLIP",
    "DEFLATION_SAFETENSORS_LRU_CAP",
    "DirectionalDonorSwapSummary",
    "DiscoveryRootDenominatorRecord",
    "EMPIRICAL_OUTLIER_COORDS",
    "FixedTensorRetryRegister",
    "LaneTrajectoryCapture",
    "PairwiseDivergenceRecord",
    "PostDivergenceBranchSpan",
    "PreDivergenceCursor",
    "WhitenerState",
    "build_retained_keep_mask",
    "cgs2_append_column",
    "clear_deflation_safetensors_cache",
    "compute_pairwise_divergence_record",
    "compute_sibling_pair_midpoint_gram",
    "compute_sigma_factors",
    "compute_sigma_sqrt_from_inv_sqrt",
    "deflation_safetensors_cache_keys",
    "derive_lane_seed",
    "fit_ledoit_wolf",
    "load_deflation_safetensors_cached",
    "orthonormalize_rows_cgs2",
    "project_whitened_deflation",
    "resolve_outlier_coords_for_dim",
    "run_bidirectional_donor_swap_verification",
    "run_single_direction_donor_swap",
    "sample_sham_orthonormal_basis",
    "save_deflation_safetensors_with_metadata",
    "summarize_discovery_root",
    "validate_discovery_arm_and_gamma",
    "whiten_retained_vector",
]
