"""Mechanistic interpretability scope, Stiefel subspace, AtP*, receptor, and DeltaNet modules."""
from __future__ import annotations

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
    "Subspace",
    "SubspaceEvalResult",
    "compute_whitened_recurrence_matrix",
    "fit_contrastive_subspace",
    "fit_das_rotation",
    "principal_angles_cos",
    "principal_angles_deg",
    "verify_nullspace_submersion",
]
