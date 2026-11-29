"""Station S3 (`@scaffold`): Deterministic leave-one-organ-out ablation & barnacle pruner.

Evaluates each named `OrganSliceSpec` inside a compiled multi-bank `WireCartridgeManifestJson` on
held-out `guard_trajs` using `compute_ribbon_crossfire_and_tail_margins`, classifying each organ as
`LOAD_BEARING`, `REDUNDANT_BARNACLE`, or `ACTIVELY_HARMFUL`, and emitting a compacted manifest with
non-contributing organs unbolted (`EarnedTrunkGate`).
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from .types import OrganAblationReport, OrganSliceSpec


@torch.no_grad()
def evaluate_and_prune_organ_slices(
    manifest: dict[str, Any],
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    guard_trajs: set[int],
    organ_slices: Sequence[OrganSliceSpec],
    *,
    model: nn.Module | None = None,
    margin_eps: float = 0.15,
    bleed_improvement_eps: float = 0.50,
) -> OrganAblationReport:
    """Run leave-one-organ-out evaluation over `organ_slices` and build a slot-compacted pruned manifest.

    Contract:
      1. Deep-copy `manifest` (never mutating the caller's dict). Validate that every `(bank, layer, slot_lo, slot_hi)`
         span in `organ_slices` matches at least one slot entry (`entry['slot_lo'] >= slot_lo` and
         `entry['slot_hi'] <= slot_hi`) in `manifest['banks'][bank][layer]`, raising `ValueError` on unknown or
         overlapping organ slice ownership.
      2. Score the baseline `manifest` on `guard_trajs` via `compute_ribbon_crossfire_and_tail_margins`
         (extracting `min_q05` across `rule_margin_tails`, `worst_min` across `rule_margin_tails`,
         `worst_rule_id`, and `max_cross_mode_bleed_l2`).
      3. For each `OrganSliceSpec`, remove its owned entries and re-evaluate:
         - `ACTIVELY_HARMFUL`: removing the organ *increases* `min_q05` by `> margin_eps` (without worsening `worst_min`
           by `> margin_eps`), OR reduces `max_cross_mode_bleed_l2` by `> bleed_improvement_eps` while keeping
           `delta_min_q05 >= -margin_eps`.
         - `REDUNDANT_BARNACLE`: not `ACTIVELY_HARMFUL`, and removing the organ keeps `ablated_min_q05 >= baseline_min_q05 - margin_eps`
           AND `ablated_worst_min >= baseline_worst_min - margin_eps` AND `ablated_max_bleed <= baseline_max_bleed + bleed_improvement_eps`.
         - `LOAD_BEARING`: removing the organ degrades `min_q05` or `worst_min` beyond `margin_eps` or increases bleed beyond `bleed_improvement_eps`.
      4. Build `pruned_manifest` by removing greedy-safe (`ACTIVELY_HARMFUL` first, then `REDUNDANT_BARNACLE`,
         re-verifying after each removal that cumulative `pruned_min_q05 >= baseline_min_q05 - margin_eps` and
         `pruned_max_bleed <= baseline_max_bleed + bleed_improvement_eps` so co-dependent pairs are never both dropped!),
         compacting remaining `[slot_lo, slot_hi)` contiguously from `base_intermediate_size` per `(bank, layer)` and
         updating `widened_slots` to the tightest even ceiling (`>= 2` if any entries remain, else `0`).
    """
    raise NotImplementedError("Station S3: implement evaluate_and_prune_organ_slices")
