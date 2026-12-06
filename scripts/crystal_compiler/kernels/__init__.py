"""Typed `@scaffold` couplers connecting `solver.py` to `coaxial_and_pedal` (B2) and `submerged_qwen` (B3)."""
from __future__ import annotations

from .coaxial_and_pedal import (
    CoaxialCarrierReceipt,
    GuardVerificationReceipt,
    compute_native_cursor_margins,
    fit_coaxial_b_dark_carriers,
    solve_polished_subcone_diode,
    synthesize_fisher_proportional_slot_pair,
    verify_comounted_bf16_world_guard,
)
from .submerged_qwen import (
    fit_qwen_nope_schema_bridge,
    rank_qwen_passthrough_copy_heads,
    synthesize_mode_plan_parrot_cloak_block,
    synthesize_static_q_proj_parrot_edit,
    synthesize_twin_posture_brake,
)

__all__ = [
    "CoaxialCarrierReceipt",
    "GuardVerificationReceipt",
    "compute_native_cursor_margins",
    "fit_coaxial_b_dark_carriers",
    "fit_qwen_nope_schema_bridge",
    "rank_qwen_passthrough_copy_heads",
    "solve_polished_subcone_diode",
    "synthesize_fisher_proportional_slot_pair",
    "synthesize_mode_plan_parrot_cloak_block",
    "synthesize_static_q_proj_parrot_edit",
    "synthesize_twin_posture_brake",
    "verify_comounted_bf16_world_guard",
]
