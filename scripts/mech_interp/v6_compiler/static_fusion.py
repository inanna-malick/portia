"""Station S4 (`@scaffold`): Cross-bank static `.safetensors` fusion with `bf16` bisimulation verification.

Unifies Pillar 1 and Pillar 2 by refitting each dynamic `CartridgeBank`'s `(w_gate, w_up)` SwiGLU
diodes against all *other* banks' captured token rows as global off-cursor negatives, packing every
bank into globally disjoint `[base_m .. base_m + R_total)` slots inside a single `"Base"` static
manifest, and verifying `torch.bfloat16` bisimulation against dynamic per-token bank switching.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch

from .types import StaticFusionReceipt


@torch.no_grad()
def fuse_banks_into_static_manifest(
    manifest: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    row_banks: Sequence[str],
    *,
    bisimulation_tol_bf16: float = 0.08,
    max_cross_bank_leak_f32: float = 0.03,
) -> StaticFusionReceipt:
    """Fuse a multi-bank `WireCartridgeManifestJson` into a single zero-bank-switch static manifest.

    Contract:
      1. Validate `len(row_banks) == N` matching `tensors[f'activations.{layer}'].shape[0]` across every
         layer present in `manifest['banks']` (raising `ValueError` on missing layer activations or length mismatch).
      2. For each `(layer, bank_name, entry)` in `manifest['banks']`:
         - Compute the dynamic ground-truth write `dh_dyn[i]` on rows `I_bank = {i : row_banks[i] == bank_name}`:
           identify positive-active rows `I_pos = {i in I_bank : ||dh_entry(x_i)||_2 > 1e-3}` and intra-bank silent rows
           `I_intra_neg = I_bank - I_pos`, plus all cross-bank rows `I_cross_neg = {i : row_banks[i] != bank_name}`.
         - If `entry` already has `max_{i in I_cross_neg} ||dh_entry(x_i)||_2 <= max_cross_bank_leak_f32 / max(1, num_entries)`,
           preserve `(w_gate, w_up, w_down)` unchanged; otherwise refit `(w_gate, w_up)` (holding `w_down` fixed!)
           via weighted IRLS + active-set outlier nulling so:
             * on `I_pos`, the refitted entry reproduces `dh_entry(x_i)` (`matching per-row scalar activation target`), and
             * on `I_intra_neg ∪ I_cross_neg`, `w_gate <= -9.0` and `w_up ≈ 0` clamp off-bank writes below ceiling.
      3. Pack all refitted entries per `layer` into contiguous, non-overlapping slot ranges starting at
         `base_intermediate_size` inside a single `"Base"` bank (`static_manifest['banks'] = {'Base': {layer: [...]}}`,
         with `widened_slots = max_layer_slots_used`).
      4. Verify full-trace `torch.bfloat16` bisimulation across all `i in 0..N` and all fused layers:
         compute `dh_dynamic_bf16[i]` (evaluating ONLY `manifest['banks'].get(row_banks[i], {})` in `bf16`, `0` on `'Base'`
         if `'Base'` was empty) vs `dh_static_bf16[i]` (evaluating ALL fused static slots simultaneously in `bf16` on every row `i`).
         Raise `ValueError` if `max_bisimulation_error_l2_bf16 > bisimulation_tol_bf16` or
         `max_cross_bank_leak_l2_f32 > max_cross_bank_leak_f32`.
    """
    raise NotImplementedError("Station S4: implement fuse_banks_into_static_manifest")
