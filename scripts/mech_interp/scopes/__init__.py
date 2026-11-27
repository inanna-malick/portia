"""Mechanistic interpretability scope, Stiefel subspace, Dark Atlas, AtP*, receptor, and DeltaNet modules."""
from __future__ import annotations

from .dark_atlas_scope import (
    DARK_ATLAS_SCHEMA_VERSION,
    DarkAtlasAxisScore,
    DarkAtlasBundle,
    PlatosKeyMap,
    compute_wu_topk_basis,
    compute_wu_topk_visible_projections,
    decode_vector_against_rotated_atlas,
    fit_platos_key_stiefel_map,
    load_dark_atlas_bundle,
    project_into_omega_dark,
    save_dark_atlas_bundle,
    summarize_dark_atlas_scores,
)
from .subspace import (
    Subspace,
    SubspaceEvalResult,
    compute_whitened_recurrence_matrix,
    fit_contrastive_subspace,
    fit_das_rotation,
    principal_angles_cos,
    principal_angles_deg,
    verify_nullspace_submersion,
)

__all__ = [
    "DARK_ATLAS_SCHEMA_VERSION",
    "DarkAtlasAxisScore",
    "DarkAtlasBundle",
    "PlatosKeyMap",
    "Subspace",
    "SubspaceEvalResult",
    "compute_whitened_recurrence_matrix",
    "compute_wu_topk_basis",
    "compute_wu_topk_visible_projections",
    "decode_vector_against_rotated_atlas",
    "fit_contrastive_subspace",
    "fit_das_rotation",
    "fit_platos_key_stiefel_map",
    "load_dark_atlas_bundle",
    "principal_angles_cos",
    "principal_angles_deg",
    "project_into_omega_dark",
    "save_dark_atlas_bundle",
    "summarize_dark_atlas_scores",
    "verify_nullspace_submersion",
]
