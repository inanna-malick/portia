"""Portia v6 unified weight-space compiler stations (`propagator`, `relational_bridge`, `ablation`, `static_fusion`)."""
from __future__ import annotations

from .ablation import evaluate_and_prune_organ_slices
from .propagator import fit_laminar_transport_basis, propagate_aux_entries_with_transport
from .relational_bridge import compile_rank_r_nope_relational_bridge
from .static_fusion import fuse_banks_into_static_manifest
from .types import (
    AblationVerdict,
    OrganAblationReport,
    OrganAblationRow,
    OrganSliceSpec,
    RelationalBridgeReceipt,
    RelationalMatchPair,
    StaticFusionReceipt,
    TransportBasisReceipt,
)

__all__ = [
    "AblationVerdict",
    "OrganAblationReport",
    "OrganAblationRow",
    "OrganSliceSpec",
    "RelationalBridgeReceipt",
    "RelationalMatchPair",
    "StaticFusionReceipt",
    "TransportBasisReceipt",
    "compile_rank_r_nope_relational_bridge",
    "evaluate_and_prune_organ_slices",
    "fit_laminar_transport_basis",
    "fuse_banks_into_static_manifest",
    "propagate_aux_entries_with_transport",
]
