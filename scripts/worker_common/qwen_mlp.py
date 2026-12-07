"""Physically switch SwiGLU slot projections and hookless `[B, T]` DeltaNet recurrent gates."""
from __future__ import annotations

from collections.abc import Mapping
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


@dataclass(frozen=True)
class StaticBankRouting:
    """Host route IDs for an activation shape shared by repeated forwards."""

    ids: torch.Tensor


@dataclass(frozen=True)
class LayerRecurrentGateTable:
    """Static `[num_cols, n_v_heads]` DeltaNet `in_proj_a`/`in_proj_b` bias tables on target device/dtype.

    Row `0` is exact `+0.0` (`Base` / ungated passthrough), rows `1..=K` carry gated bank biases,
    and optional row `pad_col` (`K + 1`) carries `-inf` for ragged `[B, T]` padding positions.
    """

    in_proj_a_table: torch.Tensor
    in_proj_b_table: torch.Tensor
    active_cols: frozenset[int]


@dataclass(frozen=True)
class StaticRecurrentRouting:
    """Fixed `[B, T]` DeltaNet route column IDs and distinct column membership."""

    ids: torch.Tensor
    present: frozenset[int] | None = None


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


def _position_groups(routes, banks):
    base = torch.ones_like(routes, dtype=torch.bool)
    groups = []
    for column, slots in banks:
        selected = routes == column
        positions = selected.nonzero().flatten()
        if positions.numel():
            groups.append((positions, slots))
            base &= ~selected
    return groups, base.nonzero().flatten()


def _routed_forward(mlp, original, banks, routing, on_error):
    if isinstance(routing, StaticBankRouting):
        shape = routing.ids.shape
        groups, base = _position_groups(routing.ids.reshape(-1), banks)
        device = mlp.gate_proj.weight.device
        static_groups = [(pos.to(device), slots) for pos, slots in groups]
        static_base = base.to(device)

        def route(_hidden_states):
            return shape, static_groups, static_base
    else:
        def route(hidden_states):
            ids, present = routing()
            active = [(column, slots) for column, slots in banks if column in present]
            if not active:
                return None, (), None
            routes = ids.reshape(-1).to(device=hidden_states.device)
            groups, base = _position_groups(routes, active)
            return ids.shape, groups, base

    def forward(hidden_states):
        shape, groups, base = route(hidden_states)
        if shape is None:
            return original(hidden_states)
        if hidden_states.ndim != 3 or shape != hidden_states.shape[:2]:
            raise ValueError("physical bank routes disagree with MLP activation shape")
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        output = torch.empty_like(flat)
        with torch.no_grad():
            for positions, slots in groups:
                # Run all three original projections with their full reduction axes.
                # Adding writes to an already-rounded Base dot is a different operation.
                with ExitStack() as cleanup:
                    for spec in slots:
                        _switch(mlp.gate_proj.weight, 0, spec.slots, spec.rows.gate, cleanup, on_error)
                        _switch(mlp.up_proj.weight, 0, spec.slots, spec.rows.up, cleanup, on_error)
                        _switch(mlp.down_proj.weight, 1, spec.slots, spec.rows.down, cleanup, on_error)
                    output.index_copy_(0, positions, original(flat.index_select(0, positions)))
            if base.numel():
                output.index_copy_(0, base, original(flat.index_select(0, base)))
        return output.view_as(hidden_states)

    return forward


@contextmanager
def physical_bank_projections(layers, bank_specs, routing, *, on_restore_error=None):
    """Route position groups through original MLPs. Outside an edit, use mounted Base.

    bank_specs maps a layer to (route ID, slot projections) pairs. Pass
    StaticBankRouting for a fixed [B,T] route tensor on CPU. For changing
    routes, routing() returns a [B,T] integer tensor and the route IDs present.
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


def _canonical_positive_zero(tensor: torch.Tensor) -> torch.Tensor:
    return torch.where(tensor == 0, torch.zeros_like(tensor), tensor)


def build_recurrent_gate_tables(
    layers,
    staged_gates: Mapping[str, Mapping[int, tuple[torch.Tensor, torch.Tensor]]] | None,
    *,
    include_pad_col: bool = True,
) -> tuple[dict[str, int], int | None, dict[int, LayerRecurrentGateTable]]:
    """Pre-materialize `[num_cols, n_v_heads]` `in_proj_a`/`in_proj_b` tables across `linear_attn` layers."""
    gated_banks = tuple(sorted(b for b, lmap in (staged_gates or {}).items() if b != "Base" and lmap))
    if not gated_banks:
        return {}, None, {}
    bank_to_col = {bank: idx + 1 for idx, bank in enumerate(gated_banks)}
    pad_col = (len(gated_banks) + 1) if include_pad_col else None
    num_cols = len(gated_banks) + (2 if include_pad_col else 1)
    tables: dict[int, LayerRecurrentGateTable] = {}

    for layer_idx, block in enumerate(layers):
        layer_entries = [
            (bank_to_col[bank], staged_gates[bank][layer_idx])  # type: ignore[index]
            for bank in gated_banks
            if layer_idx in staged_gates[bank]  # type: ignore[index]
        ]
        lin = getattr(block, "linear_attn", None)
        if lin is None:
            if layer_entries:
                raise ValueError(f"recurrent_span_gates layer {layer_idx} has no linear_attn module")
            continue
        if not layer_entries and not include_pad_col:
            continue
        proj_a = getattr(lin, "in_proj_a", None)
        proj_b = getattr(lin, "in_proj_b", None)
        if proj_a is None or proj_b is None:
            raise ValueError(f"layer {layer_idx} linear_attn is missing in_proj_a or in_proj_b")
        if getattr(proj_a, "bias", None) is not None or getattr(proj_b, "bias", None) is not None:
            raise ValueError(f"layer {layer_idx} linear_attn in_proj_a/in_proj_b must be bias-free")
        wa, wb = proj_a.weight, proj_b.weight
        if wa.ndim != 2 or tuple(wb.shape) != tuple(wa.shape):
            raise ValueError(f"layer {layer_idx} linear_attn in_proj_a/in_proj_b weight shapes disagree")
        n_v_heads = int(wa.shape[0])
        a_table = torch.zeros((num_cols, n_v_heads), dtype=wa.dtype, device=wa.device)
        b_table = torch.zeros((num_cols, n_v_heads), dtype=wb.dtype, device=wb.device)
        active: set[int] = set()
        for col, (a_vec, b_vec) in layer_entries:
            if tuple(a_vec.shape) != (n_v_heads,) or tuple(b_vec.shape) != (n_v_heads,):
                raise ValueError(f"layer {layer_idx} recurrent gate bias shape disagrees with n_v_heads={n_v_heads}")
            a_table[col] = _canonical_positive_zero(a_vec.detach().to(device=wa.device, dtype=wa.dtype))
            b_table[col] = _canonical_positive_zero(b_vec.detach().to(device=wb.device, dtype=wb.dtype))
            active.add(col)
        if pad_col is not None:
            a_table[pad_col].fill_(float("-inf"))
            b_table[pad_col].fill_(float("-inf"))
            active.add(pad_col)
        tables[layer_idx] = LayerRecurrentGateTable(a_table, b_table, frozenset(active))

    return bank_to_col, pad_col, tables


def _routed_recurrent_proj(original, table: torch.Tensor, active_cols: frozenset[int], routing):
    num_cols = int(table.shape[0])
    if isinstance(routing, StaticRecurrentRouting):
        if routing.ids.ndim != 2:
            raise ValueError("StaticRecurrentRouting.ids must be a 2-D [B, T] integer tensor")
        present = (
            routing.present
            if routing.present is not None
            else frozenset(int(c) for c in torch.unique(routing.ids.detach().cpu()).tolist())
        )
        if any(not 0 <= c < num_cols for c in present):
            raise ValueError("StaticRecurrentRouting column index out of range")
        if not (present & active_cols):
            return original
        shape = routing.ids.shape
        flat_idx = routing.ids.reshape(-1).to(device=table.device, dtype=torch.long)

        def static_forward(hidden_states):
            if hidden_states.ndim != 3 or hidden_states.shape[:2] != shape:
                raise ValueError("recurrent gate routes disagree with linear_attn activation shape")
            out = original(hidden_states)
            return out + table.index_select(0, flat_idx).view_as(out)

        return static_forward

    def dynamic_forward(hidden_states):
        route, present = routing()
        if route is None:
            return original(hidden_states)
        if isinstance(route, int) and not isinstance(route, bool):
            if not 0 <= route < num_cols:
                raise ValueError(f"recurrent gate route column {route} out of range 0..{num_cols}")
            if route not in active_cols:
                return original(hidden_states)
            return original(hidden_states) + table[route]
        if not isinstance(route, torch.Tensor):
            raise ValueError(f"unsupported recurrent gate route type {type(route).__name__}")
        if present is not None:
            if any(not 0 <= c < num_cols for c in present):
                raise ValueError("recurrent gate route column index out of range")
            if not (present & active_cols):
                return original(hidden_states)
        if hidden_states.ndim != 3 or route.ndim != 2 or route.shape != hidden_states.shape[:2]:
            raise ValueError("recurrent gate routes disagree with linear_attn activation shape")
        out = original(hidden_states)
        flat_idx = route.reshape(-1).to(device=out.device, dtype=torch.long)
        return out + table.index_select(0, flat_idx).view_as(out)

    return dynamic_forward


@contextmanager
def physical_recurrent_gates(
    layers,
    gate_tables: Mapping[int, LayerRecurrentGateTable],
    routing,
    *,
    on_restore_error=None,
):
    """Wrap `linear_attn.{in_proj_a,in_proj_b}.forward` once and restore exact methods on exit."""
    with ExitStack() as cleanup:
        for layer_idx, spec in sorted(gate_tables.items()):
            lin = layers[layer_idx].linear_attn
            for proj, table in ((lin.in_proj_a, spec.in_proj_a_table), (lin.in_proj_b, spec.in_proj_b_table)):
                original = proj.forward
                if "forward" in vars(proj):
                    cleanup.callback(_restore, on_restore_error, setattr, proj, "forward", vars(proj)["forward"])
                else:
                    cleanup.callback(_restore, on_restore_error, delattr, proj, "forward")
                proj.forward = _routed_recurrent_proj(original, table, spec.active_cols, routing)
        yield
