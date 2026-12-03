"""Physically switch SwiGLU slot projections for exclusive position groups."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ProjectionRows:
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor

    def take(self, slots: torch.Tensor) -> ProjectionRows:
        return ProjectionRows(
            self.gate.index_select(0, slots),
            self.up.index_select(0, slots),
            self.down.index_select(1, slots),
        )


@dataclass(frozen=True)
class SlotProjection:
    slots: slice | torch.Tensor
    rows: ProjectionRows


class ProjectionRestoreError(RuntimeError):
    """A switched projection or its forward could not be restored."""


def _restore(on_error, fn, *args):
    try:
        fn(*args)
    except BaseException as exc:
        error = ProjectionRestoreError(f"physical bank projection restoration failed: {exc}")
        if on_error is not None:
            on_error(error)
        raise error from exc


def _switch(weight, dim, slots, value, cleanup, on_error):
    if isinstance(slots, slice):
        view = weight[slots] if dim == 0 else weight[:, slots]
        cleanup.callback(_restore, on_error, view.copy_, view.clone())
        view.copy_(value)
    else:
        cleanup.callback(_restore, on_error, weight.index_copy_, dim, slots, weight.index_select(dim, slots))
        weight.index_copy_(dim, slots, value)


def _routed_forward(mlp, original, banks, routing, on_error):
    def forward(hidden_states):
        ids, present = routing()
        active = [(column, slots) for column, slots in banks if column in present]
        if not active:
            return original(hidden_states)
        if hidden_states.ndim != 3 or ids.shape != hidden_states.shape[:2]:
            raise ValueError("physical bank routes disagree with MLP activation shape")
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        routes = ids.reshape(-1).to(device=flat.device)
        output = torch.empty_like(flat)
        base = torch.ones_like(routes, dtype=torch.bool)
        with torch.no_grad():
            for column, slots in active:
                selected = routes == column
                positions = selected.nonzero().flatten()
                if not positions.numel():
                    continue
                base &= ~selected
                # Run all three original projections with their full reduction axes.
                # Adding writes to an already-rounded Base dot is a different operation.
                with ExitStack() as cleanup:
                    for spec in slots:
                        _switch(mlp.gate_proj.weight, 0, spec.slots, spec.rows.gate, cleanup, on_error)
                        _switch(mlp.up_proj.weight, 0, spec.slots, spec.rows.up, cleanup, on_error)
                        _switch(mlp.down_proj.weight, 1, spec.slots, spec.rows.down, cleanup, on_error)
                    output.index_copy_(0, positions, original(flat.index_select(0, positions)))
            positions = base.nonzero().flatten()
            if positions.numel():
                output.index_copy_(0, positions, original(flat.index_select(0, positions)))
        return output.view_as(hidden_states)

    return forward


@contextmanager
def physical_bank_projections(layers, bank_specs, routing, *, on_restore_error=None):
    """Route position groups through original MLPs. Outside an edit, use mounted Base.

    bank_specs maps a layer to (route ID, slot projections) pairs. routing()
    returns a [B,T] integer tensor and the route IDs present in that forward.
    Call only with serialized inference on supported SwiGLU projections.
    """
    with ExitStack() as cleanup:
        for layer, banks in sorted(bank_specs.items()):
            mlp = layers[layer].mlp
            original = mlp.forward
            if "forward" in vars(mlp):
                cleanup.callback(_restore, on_restore_error, setattr, mlp, "forward", vars(mlp)["forward"])
            else:
                cleanup.callback(_restore, on_restore_error, delattr, mlp, "forward")
            mlp.forward = _routed_forward(mlp, original, banks, routing, on_restore_error)
        yield
