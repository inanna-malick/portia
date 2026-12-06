"""`@scaffold` Station B2: Coaxial `B_dark` Jacobian transport, 2-hinge proportional pedal, & co-mounted BF16 world guard."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..adapters.base import CapturedCursorPoint, FittedSlotBlock, ModelGeometry


@dataclass(frozen=True)
class CoaxialCarrierReceipt:
    """Measured `src_layer -> dst_layer` orthonormal dark carrier basis in `ker(v_forb_basis)`."""

    src_layer: int
    dst_layer: int
    b_dark: torch.Tensor
    transported_b_dark: torch.Tensor
    singular_gains: tuple[float, ...]
    max_forb_leak: float


@dataclass(frozen=True)
class GuardVerificationReceipt:
    """Worst-world BF16 order-statistic & `commanded_slots` sibling-collateral guard outcome."""

    accepted: bool
    disposition: str
    worst_world_pos_signed_write: float
    worst_world_uncommanded_neg_bf16_l2: float
    bg_p95_bf16_l2: float
    wu_nullspace_leak: float
    metrics: dict[str, float]


def fit_coaxial_b_dark_carriers(
    model: Any,
    geom: ModelGeometry,
    probe_sequences: Sequence[Sequence[int]],
    v_forb_basis: torch.Tensor,
    *,
    src_layer: int,
    dst_layer: int,
    num_carriers: int = 1,
    probe_rank: int = 24,
    fd_eps: float = 0.05,
) -> CoaxialCarrierReceipt:
    """Measure `src_layer -> dst_layer` FD Jacobian (early-stopped at `dst_layer`) and extract `B_dark`."""
    raise NotImplementedError("Station B2 (@scaffold): implement fit_coaxial_b_dark_carriers")


def compute_native_cursor_margins(
    cursor_points: Sequence[CapturedCursorPoint],
    geom: ModelGeometry,
    pos_token_ids: Sequence[int],
    neg_token_ids: Sequence[int],
    *,
    per_row_contrasts: Sequence[tuple[int, tuple[int, ...]]] | None = None,
) -> torch.Tensor:
    """Compute exact `W_0` native logit margins `y_i = ell_pos(x_i) - max_comp ell_comp(x_i)` from `final_norm_out`."""
    raise NotImplementedError("Station B2 (@scaffold): implement compute_native_cursor_margins")


def solve_polished_subcone_diode(
    xp_sc: torch.Tensor,
    eff_negs: Sequence[torch.Tensor],
    eff_bg: torch.Tensor,
    within_blocks: Sequence[torch.Tensor],
    *,
    g_pair: torch.Tensor | None = None,
    same_mode_siblings: torch.Tensor | None = None,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    pos_mass: torch.Tensor | None = None,
    q_preserve_gate: torch.Tensor | None = None,
    max_l2_leak: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve `(w_gate, w_up)` with `neg_up_target=0.0` + `_correct_physical_gate(..., active_only_pinv=True)`."""
    raise NotImplementedError("Station B2 (@scaffold): implement solve_polished_subcone_diode")


def synthesize_fisher_proportional_slot_pair(
    xp_sc: torch.Tensor,
    y_pos: torch.Tensor,
    eff_negs: Sequence[torch.Tensor],
    eff_bg: torch.Tensor,
    wg_fisher: torch.Tensor,
    b_carrier: torch.Tensor,
    d_chord: torch.Tensor,
    g_reg: torch.Tensor,
    *,
    tau: float,
    delta_sat: float,
    g_pos: float = 4.2,
    k_steep: float = 32.0,
    pos_mass: torch.Tensor | None = None,
    q_forb: torch.Tensor | None = None,
    max_l2_leak: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize self-clamping 2-hinge proportional `MarginAssist` (`w_gate[2,d], w_up[2,d], w_down[d,2]`)."""
    raise NotImplementedError("Station B2 (@scaffold): implement synthesize_fisher_proportional_slot_pair")


def verify_comounted_bf16_world_guard(
    geom: ModelGeometry,
    candidate_block: FittedSlotBlock,
    co_mounted_bank_blocks: Sequence[FittedSlotBlock],
    *,
    x_grd_pos: torch.Tensor,
    pos_worlds: Sequence[str],
    target_dir: torch.Tensor,
    x_grd_neg: torch.Tensor,
    neg_worlds: Sequence[str],
    commanded_neg_mask: torch.Tensor | None = None,
    x_grd_bg: torch.Tensor | None = None,
    q_forb_f64: torch.Tensor | None = None,
    max_uncommanded_bf16_l2: float | None = None,
) -> GuardVerificationReceipt:
    """Enforce worst-world BF16 single-rounding order statistics & `commanded_slots` sibling excusal."""
    raise NotImplementedError("Station B2 (@scaffold): implement verify_comounted_bf16_world_guard")
