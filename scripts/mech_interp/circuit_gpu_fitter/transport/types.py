"""Measured transport bases and fitted physical attention coefficients."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TransportBasisReceipt:
    """Measured multi-layer transport basis `B_dark` from `src_layer` MLP output to `dst_layer` residual.

    Invariants:
      - `b_dark` has shape `[d, C]` (`float32`) with orthonormal columns (`b_dark.T @ b_dark == I_C`)
        and `||v_forb_basis @ b_dark||_F <= 1e-5` when `v_forb_basis` is non-empty.
      - `transported_b_dark` has shape `[d, C]` (`float32`): column `c` is the mean empirical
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
    probe_basis: torch.Tensor
    plus_means: torch.Tensor
    minus_means: torch.Tensor
    source_norms: torch.Tensor


@dataclass(frozen=True)
class RelationalMatchPair:
    """One relational join alignment example at `upstream_layer = gqa_layer - 1`.

    - `x_ddl_pos`: `[d]` hidden state at the matching target column token inside `DESCRIBE` DDL.
    - `x_qry_pos`: `[d]` hidden state at the post-`JOIN` query cursor looking up that column.
    - `x_ddl_decoys`: `[M, d]` (`M >= 1`) hidden states of non-matching decoy columns in the *same* DDL block.
    - A fitted pair also carries the three corresponding raw pre-attention residuals at the GQA layer.
    """

    x_ddl_pos: torch.Tensor
    x_qry_pos: torch.Tensor
    x_ddl_decoys: torch.Tensor
    ddl_residual: torch.Tensor | None = None
    query_residual: torch.Tensor | None = None
    decoy_residuals: torch.Tensor | None = None


@dataclass(frozen=True)
class SwiGLUCoefficients:
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor


@dataclass(frozen=True)
class RelationalBridgeReceipt:
    """Compiled rank-`r` input-dependent `NoPE[rot_d:hd]` `Q <-> K` relational subspace bridge."""

    upstream_layer: int
    gqa_layer: int
    rank_r: int
    copy_heads: tuple[int, ...]
    key: SwiGLUCoefficients
    query: SwiGLUCoefficients
    guard_margins: tuple[float, float] | None
    fit_max_on_write_ratio: float
    fit_median_on_write_ratio: float
    guard_max_on_write_ratio: float | None
    guard_median_on_write_ratio: float | None
    q_gate_leak_max: float
    q_gate_off_head_leak_max: float | None
    wv_leak_max: float
    forb_leak_max: float
    off_cursor_act_max: float
    mean_matched_vs_decoy_margin_before: float
    mean_matched_vs_decoy_margin_after: float
