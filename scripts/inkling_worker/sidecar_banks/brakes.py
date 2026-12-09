"""Sparse, immutable views of furnished router/expert and attention rows."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from worker_common.inkling_loop_pass import unwrap_inkling_text_backbone


def _module_view(module):
    # Only the registration dictionaries change. Stock parameters keep their identity.
    view = copy(module)
    view._modules = module._modules.copy()
    view._parameters = module._parameters.copy()
    view._buffers = module._buffers.copy()
    return view


def _row(values, template):
    row = torch.as_tensor(values, dtype=template.dtype, device=template.device)
    if row.shape != template.shape or not torch.isfinite(row).all():
        raise ValueError("invalid physical brake tensor shape or nonfinite value")
    return row


def _index(value, upper):
    if type(value) is not int or not 0 <= value < upper:
        raise ValueError(f"invalid physical brake index {value!r} for extent {upper}")
    return value


class _FurnishedExperts(nn.Module):
    """Replace routed contributions at the selected IDs; the full expert tables stay shared."""

    def __init__(self, base, alcoves, reference):
        super().__init__()
        self.base = base
        self.rows = {}
        d = base.hidden_dim
        for spec in alcoves:
            idx = _index(spec["expert_index"], base.num_experts)
            payload = spec["payload"]
            if not isinstance(payload, dict) or len(payload) != 1 or idx in self.rows:
                raise ValueError("invalid or duplicate alcove payload")
            kind, vectors = next(iter(payload.items()))
            if kind == "SingleSlot":
                n = 1
            elif kind == "MultiSlice":
                n = vectors["active_slices"]
            else:
                raise ValueError(f"unknown alcove payload {kind!r}")
            if type(n) is not int or not 1 <= n <= base.intermediate_dim:
                raise ValueError("alcove active_slices exceeds native expert width")
            rows = []
            for name, shape in [("w_gate", (n, d)), ("w_up", (n, d)), ("w_down", (d, n))]:
                row = torch.as_tensor(vectors[name], device=reference.device, dtype=reference.dtype)
                if row.ndim != 1 or row.numel() != n * d or not torch.isfinite(row).all():
                    raise ValueError(f"invalid alcove {name}")
                rows.append(row.reshape(shape))
            self.rows[idx] = (torch.cat(rows[:2]), rows[2])

    def forward(self, x, indices, weights):
        mask = torch.ones_like(indices, dtype=torch.bool)
        contribution = torch.zeros_like(x, dtype=torch.float32)
        for idx, (gate_up, down) in self.rows.items():
            hit = indices == idx
            mask = mask & ~hit
            weight = (weights * hit).sum(dim=-1, keepdim=True)
            activation = self.base._apply_gate(F.linear(x, gate_up))
            contribution = contribution + (F.linear(activation, down) * weight).float()
        return (self.base(x, indices, weights * mask).float() + contribution).to(x.dtype)


def _patched_linear(module, rows):
    view = _module_view(module)
    weights = module.weight.detach().clone()
    for key, values in rows.items():
        idx = _index(int(key), weights.shape[0])
        if str(idx) != str(key):
            raise ValueError(f"noncanonical attention row {key}")
        weights[idx] = _row(values, weights[idx])
    view.weight = nn.Parameter(weights, requires_grad=False)
    return view


_SWA_EXIT_ANTITILT_LAYERS: frozenset[int] = frozenset({5, 11, 17, 23})


def bind_brakes(model, spec):
    backbone = unwrap_inkling_text_backbone(model)
    tm = _module_view(backbone.text_model)
    tm.layers = nn.ModuleList(list(tm.layers))
    raw_alcoves = spec.get("alcoves")
    if raw_alcoves is None:
        raw_alcoves = ()
    elif not isinstance(raw_alcoves, (list, tuple)):
        raise ValueError("alcoves must be a list")
    grouped = {}
    alcove_habitats: set[tuple[int, int]] = set()
    for alcove in raw_alcoves:
        layer = _index(alcove["layer_index"], len(tm.layers))
        habitat = (layer, alcove["expert_index"])
        if habitat not in {(18, 4), (18, 78), (20, 33), (21, 8), (22, 113)}:
            raise ValueError(f"unsupported quiet alcove {habitat}")
        if not alcove["router_bias"] > -1:
            raise ValueError("alcove router bias makes the expert unreachable")
        alcove_habitats.add(habitat)
        grouped.setdefault(layer, []).append(alcove)
    for layer, alcoves in grouped.items():
        lyr = _module_view(tm.layers[layer])
        mlp = _module_view(lyr.mlp)
        gate = _module_view(mlp.gate)
        w = gate.weight.detach().clone()
        b = gate.e_score_correction_bias.detach().clone()
        for alcove in alcoves:
            idx = _index(alcove["expert_index"], w.shape[0])
            w[idx] = _row(alcove["router_row"], w[idx])
            b[idx] = _row(alcove["router_bias"], b[idx])
        gate.weight = nn.Parameter(w, requires_grad=False)
        if "e_score_correction_bias" in gate._parameters:
            gate.e_score_correction_bias = nn.Parameter(b, requires_grad=False)
        else:
            gate.e_score_correction_bias = b
        mlp.gate = gate
        mlp.experts = _FurnishedExperts(mlp.experts, alcoves, tm.embed_tokens.weight)
        lyr.mlp = mlp
        tm.layers[layer] = lyr

    raw_nudges = spec.get("router_nudges")
    if raw_nudges is not None:
        if not isinstance(raw_nudges, (list, tuple)):
            raise ValueError("router_nudges must be a list")
        nudges_by_layer: dict[int, list[tuple[int, float]]] = {}
        seen_nudges: set[tuple[int, int]] = set()
        layer_cap = min(24, len(tm.layers))
        for nudge in raw_nudges:
            if not isinstance(nudge, dict):
                raise ValueError("router_nudges entries must be dicts")
            layer = _index(nudge["layer_index"], layer_cap)
            raw_delta = nudge["bias_delta"]
            if isinstance(raw_delta, bool) or not isinstance(raw_delta, (int, float)):
                raise ValueError(f"invalid router_nudge bias_delta {raw_delta!r}")
            delta = float(raw_delta)
            if not math.isfinite(delta) or abs(delta) > 2.0:
                raise ValueError(f"router_nudge bias_delta {delta!r} must be finite with |bias_delta| <= 2.0")
            expert_cap = min(128, int(tm.layers[layer].mlp.gate.e_score_correction_bias.shape[0]))
            exp_idx = _index(nudge["expert_index"], expert_cap)
            key = (layer, exp_idx)
            if key in seen_nudges or key in alcove_habitats:
                raise ValueError(f"duplicate or alcove-conflicting router_nudge {key}")
            seen_nudges.add(key)
            nudges_by_layer.setdefault(layer, []).append((exp_idx, delta))
        for layer, items in nudges_by_layer.items():
            lyr = _module_view(tm.layers[layer])
            mlp = _module_view(lyr.mlp)
            gate = _module_view(mlp.gate)
            b = gate.e_score_correction_bias.detach().clone()
            for exp_idx, delta in items:
                b[exp_idx] = (b[exp_idx].float() + delta).to(dtype=b.dtype)
            if "e_score_correction_bias" in gate._parameters:
                gate.e_score_correction_bias = nn.Parameter(b, requires_grad=False)
            else:
                gate.e_score_correction_bias = b
            mlp.gate = gate
            lyr.mlp = mlp
            tm.layers[layer] = lyr

    seen_tilt_layers: set[int] = set()
    tilt = spec.get("antitilt")
    if tilt is not None:
        layer = _index(tilt["layer_index"], len(tm.layers))
        if layer != 23:
            raise ValueError("antitilt requires L23")
        seen_tilt_layers.add(layer)
        lyr = _module_view(tm.layers[layer])
        attn = _module_view(lyr.self_attn)
        heads = {h for h in (1, 3, 9, 12, 13) if h < attn.num_heads}
        gate_rows = {h * attn.head_dim + k for h in heads for k in range(attn.head_dim)}
        if (set(map(int, tilt["sink_proj_rows"])) != heads or
                set(map(int, tilt["o_gate_proj_rows"])) != gate_rows):
            raise ValueError("incomplete or unexpected L23 copy-head rows")
        attn.sink_proj = _patched_linear(attn.sink_proj, tilt["sink_proj_rows"])
        output = _module_view(attn.o_proj)
        output.gate_proj = _patched_linear(output.gate_proj, tilt["o_gate_proj_rows"])
        attn.o_proj = output
        lyr.self_attn = attn
        tm.layers[layer] = lyr

    raw_tilts = spec.get("antitilts")
    if raw_tilts is not None:
        if not isinstance(raw_tilts, (list, tuple)):
            raise ValueError("antitilts must be a list")
        for item in raw_tilts:
            if not isinstance(item, dict):
                raise ValueError("antitilts entries must be dicts")
            layer = _index(item["layer_index"], len(tm.layers))
            if layer not in _SWA_EXIT_ANTITILT_LAYERS:
                raise ValueError(f"antitilts layer_index {layer} must be in {{5, 11, 17, 23}}")
            if layer in seen_tilt_layers:
                raise ValueError(f"duplicate antitilt layer {layer}")
            seen_tilt_layers.add(layer)
            lyr = _module_view(tm.layers[layer])
            attn = _module_view(lyr.self_attn)
            sink_rows = item.get("sink_proj_rows")
            gate_rows_map = item.get("o_gate_proj_rows")
            if not isinstance(sink_rows, dict) or not sink_rows or not isinstance(gate_rows_map, dict):
                raise ValueError(f"antitilts on L{layer} requires non-empty sink_proj_rows and o_gate_proj_rows")
            heads_set: set[int] = set()
            for key in sink_rows:
                h = _index(int(key), attn.num_heads)
                if str(h) != str(key):
                    raise ValueError(f"noncanonical attention row {key}")
                heads_set.add(h)
            expected_gate_rows = {h * attn.head_dim + k for h in heads_set for k in range(attn.head_dim)}
            actual_gate_rows: set[int] = set()
            for key in gate_rows_map:
                g_idx = _index(int(key), attn.num_heads * attn.head_dim)
                if str(g_idx) != str(key):
                    raise ValueError(f"noncanonical attention row {key}")
                actual_gate_rows.add(g_idx)
            if actual_gate_rows != expected_gate_rows or len(gate_rows_map) != len(expected_gate_rows):
                raise ValueError(f"incomplete or mismatched copy-head rows on L{layer}")
            attn.sink_proj = _patched_linear(attn.sink_proj, sink_rows)
            output = _module_view(attn.o_proj)
            output.gate_proj = _patched_linear(output.gate_proj, gate_rows_map)
            attn.o_proj = output
            lyr.self_attn = attn
            tm.layers[layer] = lyr
    return replace(backbone, text_model=tm)
