"""Station S2 (`@scaffold`): Rank-`r` input-dependent `NoPE[rot_d:hd]` relational `Q <-> K` subspace bridge.

Replaces `Machine-2`'s constant rank-1 spotlight (`manual_seed(64256)`) with a cursor-gated rank-`r`
bilinear SwiGLU map (`r` slot pairs on `Prefill:ToolObs` and `r` slot pairs on `ModePayload:Read`)
that projects `upstream_layer = gqa_layer - 1` column/type representations into `copy_heads`'s
`NoPE[rot_d:hd]` query/key subspaces so matched target columns beat same-DDL decoy columns.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .types import RelationalBridgeReceipt, RelationalMatchPair


@torch.no_grad()
def compile_rank_r_nope_relational_bridge(
    model: nn.Module,
    gqa_layer: int,
    edge_pairs: Sequence[RelationalMatchPair],
    X_ddl_off: torch.Tensor,
    X_qry_off: torch.Tensor,
    X_bg: torch.Tensor,
    *,
    v_forb_basis: torch.Tensor | None = None,
    rank_r: int = 6,
    slot_lo_key: int = 0,
    slot_lo_qry: int = 0,
) -> RelationalBridgeReceipt:
    """Compile a rank-`r` input-dependent `NoPE[rot_d:hd]` `Q <-> K` bridge at `upstream_layer = gqa_layer - 1`.

    Contract:
      1. Validate `1 <= gqa_layer < len(layers)`, `hasattr(layers[gqa_layer], 'self_attn')`, `rank_r >= 1`,
         and non-empty `edge_pairs`. Support both rectangular `q_proj` (`[num_q_h * hd, d]`) and
         Qwen3.5 interleaved output-gate `q_proj` (`[2 * num_q_h * hd, d]`), reading `partial_rotary_factor`
         from `model.config` (defaulting cleanly if `0 < rot_d < hd`).
      2. Construct the forbidden subspace basis `Q_forb` from `[W_V * gamma_in; v_forb_basis]` in `float64`
         so all `W_down` columns of both `key_entries` and `query_entries` have `wv_leak_max < 1e-5` and
         `forb_leak_max < 1e-5`.
      3. Fit cursor gates `wg_key` (positive on `X_ddl_pos`, strongly negative `<= -8.5` on `X_ddl_off` and `X_bg`)
         and `wg_qry` (positive on `X_qry_pos`, strongly negative `<= -8.5` on `X_qry_off` and `X_bg`), enforcing
         `off_cursor_act_max < 0.02` across all off-cursor and background rows.
      4. Fit `rank_r` input-dependent `(w_up_k, w_down_k)` and `(w_up_q, w_down_q)` channels via Procrustes /
         contrastive reduced-rank SVD over `(x_qry_pos, x_ddl_pos - mean_decoy)` projected through `copy_heads`'s
         `NoPE[rot_d:hd]` `W_Q` and `W_K` slices (accounting for `input_layernorm`, `q_norm`, and `k_norm`),
         so `mean_matched_vs_decoy_margin_after > mean_matched_vs_decoy_margin_before` even when `x_ddl_pos` and
         `x_ddl_decoys` share equal norm inside the same DDL block!
      5. Emit `WireSlotEntryJson`-compatible dicts (`slot_lo`, `slot_hi`, `w_gate`, `w_up`, `w_down`, 2 columns per entry
         or `1` pair per rank channel) starting at `slot_lo_key` and `slot_lo_qry`.
    """
    raise NotImplementedError("Station S2: implement compile_rank_r_nope_relational_bridge")
