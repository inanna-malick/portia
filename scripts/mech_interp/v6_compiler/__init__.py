"""Portia v6 unified weight-space compiler stations (`propagator`, `relational_bridge`, `ablation`, `static_fusion`)."""
from __future__ import annotations

from .ablation import evaluate_and_prune_organ_slices
from .compile_v6_cartridge import (
    _SCALE_CONFIGS,
    _capture_supplemental_bank_rows,
    build_orient_ablation_slices,
    fuse_v6_manifest_two_tier,
    resolve_scale_config,
)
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
    "_SCALE_CONFIGS",
    "_capture_supplemental_bank_rows",
    "build_orient_ablation_slices",
    "compile_rank_r_nope_relational_bridge",
    "evaluate_and_prune_organ_slices",
    "fit_laminar_transport_basis",
    "fuse_banks_into_static_manifest",
    "fuse_v6_manifest_two_tier",
    "propagate_aux_entries_with_transport",
    "resolve_scale_config",
]
