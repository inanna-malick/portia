"""`@scaffold` Station B3: Dynamic `ModePlan:*` parrot-head cloak, `TwinPostureBrake`, & `NoPE` relational bridge."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..adapters.base import FittedSlotBlock, ModelGeometry, StaticWeightEdit
from ..optics import ResidencyGrade
from ..tape import EpisodeTape, SiteCoord


def rank_qwen_passthrough_copy_heads(
    model: Any,
    geom: ModelGeometry,
    gqa_layer: int,
    *,
    max_heads: int = 3,
) -> list[int]:
    """Rank Qwen3.5 `FullGqa` query heads by `NoPE` `[rotary_dim..head_dim)` copy singular energy x `||W_V||_F`."""
    raise NotImplementedError("Station B3 (@scaffold): implement rank_qwen_passthrough_copy_heads")


def synthesize_mode_plan_parrot_cloak_block(
    model: Any,
    geom: ModelGeometry,
    *,
    src_layer: int,
    gqa_layer: int,
    bank: str,
    x_parrot_pos: torch.Tensor,
    r_parrot_pos: torch.Tensor,
    x_off_and_select: Sequence[torch.Tensor],
    within_blocks: Sequence[torch.Tensor],
    max_heads: int = 3,
    angle_rad: float = 0.10,
    leaf_name: str = "plan_parrot_cloak",
) -> FittedSlotBlock:
    """Synthesize dynamic `ModePlan:*` OV-weighted pre-sigmoid copy-head cloak (`0` `sigma(1-sigma)` saturation loss)."""
    raise NotImplementedError("Station B3 (@scaffold): implement synthesize_mode_plan_parrot_cloak_block")


def synthesize_static_q_proj_parrot_edit(
    model: Any,
    geom: ModelGeometry,
    *,
    gqa_layer: int,
    x_parrot_pos: torch.Tensor,
    x_select_and_bg: Sequence[torch.Tensor],
    max_heads: int = 3,
    beta: float = 8.0,
) -> StaticWeightEdit:
    """Optional Phase-2 rank-1 pre-sigmoid `.safetensors` edit `W_Q_gate[h] -= beta * 1 * u_parrot^T` (`u_parrot ⊥ X_select`)."""
    raise NotImplementedError("Station B3 (@scaffold): implement synthesize_static_q_proj_parrot_edit")


def synthesize_twin_posture_brake(
    geom: ModelGeometry,
    *,
    site: SiteCoord,
    bank: str,
    leaf_name: str,
    x_fail: torch.Tensor,
    r_fail: torch.Tensor,
    x_pass: torch.Tensor,
    r_pass: torch.Tensor,
    x_bg: torch.Tensor,
    within_blocks: Sequence[torch.Tensor],
    max_angle_rad: float = 0.087,
    residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE,
) -> FittedSlotBlock:
    """Synthesize `ker(W_U_top)`-projected `wrong_minus_right` repeat/scar brake (`passed_twin` in `off_cursor` + `G_pair`)."""
    raise NotImplementedError("Station B3 (@scaffold): implement synthesize_twin_posture_brake")


def fit_qwen_nope_schema_bridge(
    model: Any,
    geom: ModelGeometry,
    tapes: Sequence[EpisodeTape],
    *,
    gqa_layer: int | None = None,
    rank_r: int = 1,
    batch_size: int = 8,
) -> tuple[FittedSlotBlock, FittedSlotBlock, dict[str, float]] | None:
    """Fit `Rung 3` `Prefill:ToolObs` DDL key <-> `ModePayload:Read` query `NoPE` bridge via `fit_relational_bridge`."""
    raise NotImplementedError("Station B3 (@scaffold): implement fit_qwen_nope_schema_bridge")
