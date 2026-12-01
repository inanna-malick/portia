"""Typed rail couplers (`@scaffold`) for Portia v6 weight-space compiler stations."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import torch


@dataclass(frozen=True)
class SupplementalFusionRows:
    """Scheduled replay activations, including the first Base token after each SQL payload."""

    labels: list[str]
    activations: torch.Tensor
    sql_detach_rows: tuple[int, ...]


@dataclass(frozen=True)
class TransportBasisReceipt:
    """Measured multi-layer transport basis `B_dark` from `src_layer` MLP output to `dst_layer` residual.

    Invariants:
      - `b_dark` has shape `[d, C]` (`float32`, CPU) with orthonormal columns (`b_dark.T @ b_dark == I_C`)
        and `||v_forb_basis @ b_dark||_F <= 1e-5` when `v_forb_basis` is non-empty.
      - `transported_b_dark` has shape `[d, C]` (`float32`, CPU): column `c` is the mean empirical
        `dst_layer` pre-MLP residual delta `(R_dst_perturbed - R_dst_clean) / eps` per unit injection along
        `b_dark[:, c]` at `src_layer` MLP output across `probe_sequences`.
      - `singular_gains` (`len == C`) are sorted non-increasing (`> 0.0`).
      - `identity_cos_by_carrier` (`len == C`) records `cos(b_dark[:, c], transported_b_dark[:, c])`
        quantifying how strongly intermediate layers rotate or attenuate naive identity-skip assumptions.
    """

    src_layer: int
    dst_layer: int
    b_dark: torch.Tensor
    transported_b_dark: torch.Tensor
    singular_gains: tuple[float, ...]
    max_forb_leak: float
    identity_cos_by_carrier: tuple[float, ...]


@dataclass(frozen=True)
class RelationalMatchPair:
    """One relational join alignment example at `upstream_layer = gqa_layer - 1`.

    - `x_ddl_pos`: `[d]` hidden state at the matching target column token inside `DESCRIBE` DDL.
    - `x_qry_pos`: `[d]` hidden state at the post-`JOIN` query cursor looking up that column.
    - `x_ddl_decoys`: `[M, d]` (`M >= 1`) hidden states of non-matching decoy columns in the *same* DDL block.
    """

    x_ddl_pos: torch.Tensor
    x_qry_pos: torch.Tensor
    x_ddl_decoys: torch.Tensor


@dataclass(frozen=True)
class RelationalBridgeReceipt:
    """Compiled rank-`r` input-dependent `NoPE[rot_d:hd]` `Q <-> K` relational subspace bridge."""

    upstream_layer: int
    gqa_layer: int
    rank_r: int
    copy_heads: tuple[int, ...]
    key_entries: tuple[dict[str, Any], ...]
    query_entries: tuple[dict[str, Any], ...]
    q_gate_leak_max: float
    wv_leak_max: float
    forb_leak_max: float
    off_cursor_act_max: float
    mean_matched_vs_decoy_margin_before: float
    mean_matched_vs_decoy_margin_after: float


class AblationVerdict(StrEnum):
    """Classification of an organ slice under held-out leave-one-organ-out evaluation."""

    LOAD_BEARING = "load_bearing"
    REDUNDANT_BARNACLE = "redundant_barnacle"
    ACTIVELY_HARMFUL = "actively_harmful"


@dataclass(frozen=True)
class OrganSliceSpec:
    """Identifies a named organ's `(bank_name, layer, slot_lo, slot_hi)` spans inside a cartridge manifest."""

    organ_name: str
    spans: tuple[tuple[str, str, int, int], ...]


@dataclass(frozen=True)
class OrganAblationRow:
    """Held-out evaluation delta when `organ_name` is removed from the baseline manifest."""

    organ_name: str
    verdict: AblationVerdict
    columns_removed: int
    frobenius_norm_removed: float
    baseline_min_q05_margin: float
    ablated_min_q05_margin: float
    delta_min_q05_margin: float
    baseline_worst_min_margin: float
    ablated_worst_min_margin: float
    baseline_max_bleed_l2: float
    ablated_max_bleed_l2: float
    worst_rule_after_ablation: str


@dataclass(frozen=True)
class OrganAblationReport:
    """Full leave-one-organ-out ablation table and compacted pruned manifest."""

    baseline_columns: int
    pruned_columns: int
    baseline_min_q05_margin: float
    pruned_min_q05_margin: float
    baseline_max_bleed_l2: float
    pruned_max_bleed_l2: float
    rows: tuple[OrganAblationRow, ...]
    pruned_manifest: dict[str, Any]
    replay_fixtures: tuple[str, ...] = ()


@dataclass(frozen=True)
class StaticFusionReceipt:
    """Result of fusing dynamic per-phase banks into one static `safetensors-surgeon`-ready manifest."""

    total_static_slots: int
    total_static_columns: int
    banks_fused: tuple[str, ...]
    layers_fused: tuple[str, ...]
    max_cross_bank_leak_l2_f32: float
    max_bisimulation_error_l2_bf16: float
    static_manifest: dict[str, Any]
