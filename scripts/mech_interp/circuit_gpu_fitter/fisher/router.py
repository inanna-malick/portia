"""Prepare trajectory geometry, fit router slots and collect guard diagnostics."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from portia_schemas._json import Field
from portia_schemas.capture_and_plan import capture_sidecar_path, turn_framing

from .. import fisher as _pkg
from .capture import cold_capture_episodes, require_compilable_capture
from .ribbon import _guarded_carry_gate, _stage_carry_deltas


def _orient_fit_indices(meta, traj_ids, fit_trajs):
    return {
        ob["obligation_id"]: [
            i for i in ob["positive_prompt_indices"]
            if fit_trajs is None or traj_ids[i] in fit_trajs
        ]
        for ob in meta.get("obligations", []) if ob["bank_name"] == "OrientTrunk"
    }


def physical_orient_fit_rows(meta, world_ids, fit_worlds):
    """Expand retained canonical cursors to the observed rows on each source trajectory."""
    canonical = _orient_fit_indices(meta, world_ids, fit_worlds)
    if "oracle_decisions" not in meta:
        return canonical
    allowed = {rule: set(rows) for rule, rows in canonical.items()}
    physical = {rule: [] for rule in canonical}
    for decision in meta["oracle_decisions"]:
        rule = decision["rule"]
        if decision["positive_router_row"] in allowed.get(rule, ()):
            physical[rule].append(decision["router_row"])
    return physical


@torch.no_grad()
def project_auxiliary_rows(entries, activations, residuals, gamma, epsilon, *, weight_dtype=torch.float32, transport=None):
    """Estimate downstream post-norm activations from source-bank writes."""
    if transport is not None:
        from ..transport.propagator import propagate_aux_entries_with_transport
        return propagate_aux_entries_with_transport(residuals, activations, entries, transport, gamma,
                                                    rms_norm_eps=epsilon, weight_dtype=weight_dtype)
    gate, up, down = (torch.cat([torch.as_tensor(entry[key], dtype=weight_dtype).float() for entry in entries], dim=axis)
                      for key, axis in [('w_gate', 0), ('w_up', 0), ('w_down', 1)])
    chunks = []
    for inputs, residual in zip(activations.split(16384), residuals.split(16384), strict=True):
        inputs = inputs.float()
        shifted = residual.float() + (_pkg.F.silu(inputs @ gate.T) * (inputs @ up.T)) @ down.T
        chunks.append(shifted / shifted.square().mean(dim=-1, keepdim=True).add(epsilon).sqrt() * gamma)
    return torch.cat(chunks)
