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
        self.hidden_dim = base.hidden_dim
        self.num_experts = base.num_experts
        self.intermediate_dim = base.intermediate_dim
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

    def _apply_gate(self, x):
        return self.base._apply_gate(x)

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


def _rotate_geodesic_rows_so_d(
    w_rows: torch.Tensor,
    u_hat_1d: torch.Tensor,
    theta_rad: float,
    enforce_unit_sphere: bool,
) -> torch.Tensor:
    """Exact `fp64` 2-pass Gram-Schmidt geodesic SO(d) compass rotation (`antitilt.rs` parity)."""
    w_f64 = w_rows.detach().to(dtype=torch.float64)
    orig_norm = torch.linalg.vector_norm(w_f64, dim=-1, keepdim=True)
    if bool((orig_norm <= 1e-12).any().item()):
        raise ValueError("near-zero attention row cannot undergo SO(d) geodesic rotation")
    target_norm = torch.ones_like(orig_norm) if enforce_unit_sphere else orig_norm
    w_hat = w_f64 / orig_norm
    u_row = u_hat_1d.unsqueeze(0)
    t_perp = u_row - (u_row * w_hat).sum(dim=-1, keepdim=True) * w_hat
    t_perp = t_perp - (t_perp * w_hat).sum(dim=-1, keepdim=True) * w_hat
    perp_norm = torch.linalg.vector_norm(t_perp, dim=-1, keepdim=True)
    if bool((perp_norm <= 1e-12).any().item()):
        raise ValueError("target head row is collinear with geodesic tangent_dir")
    tangent = t_perp / perp_norm
    rot_f64 = target_norm * (math.cos(theta_rad) * w_hat + math.sin(theta_rad) * tangent)
    rot_norm = torch.linalg.vector_norm(rot_f64, dim=-1, keepdim=True)
    rot_f64 = rot_f64 * (target_norm / rot_norm)
    out = rot_f64.to(dtype=w_rows.dtype)
    if w_rows.dtype == torch.float32:
        out_n = torch.linalg.vector_norm(out.double(), dim=-1, keepdim=True)
        out = (out.double() * (target_norm / out_n)).to(dtype=w_rows.dtype)
    return out


_SWA_EXIT_ANTITILT_LAYERS: frozenset[int] = frozenset({5, 11, 17, 23})
_LEGACY_QUIET_ALCOVES: frozenset[tuple[int, int]] = frozenset(
    {(18, 4), (18, 78), (20, 33), (21, 8), (22, 113)}
)
_VALID_ANTITILT_VALVE_MODES: frozenset[str] = frozenset(
    {"sink_only", "output_gate_only", "coupled_both", "coupled_both_any_layer"}
)


def has_direct_brakes(spec) -> bool:
    return isinstance(spec, dict) and bool(
        spec.get("alcoves")
        or spec.get("antitilt") is not None
        or spec.get("antitilts")
        or spec.get("router_nudges")
        or spec.get("router_repoints")
    )


def bind_brakes(model, spec, *, stock_model=None):
    backbone = unwrap_inkling_text_backbone(model)
    stock_tm = (
        unwrap_inkling_text_backbone(stock_model).text_model
        if stock_model is not None
        else backbone.text_model
    )
    tm = _module_view(backbone.text_model)
    tm.layers = nn.ModuleList(list(tm.layers))
    raw_alcoves = spec.get("alcoves")
    if raw_alcoves is None:
        raw_alcoves = ()
    elif not isinstance(raw_alcoves, (list, tuple)):
        raise ValueError("alcoves must be a list")
    grouped = {}
    alcove_habitats: set[tuple[int, int]] = set()
    deep_vault_upper = min(22, len(tm.layers) - 1)
    for alcove in raw_alcoves:
        if not isinstance(alcove, dict):
            raise ValueError("alcoves entries must be dicts")
        layer = _index(alcove["layer_index"], len(tm.layers))
        stock_bias_vec = stock_tm.layers[layer].mlp.gate.e_score_correction_bias
        exp_idx = _index(alcove["expert_index"], int(stock_bias_vec.shape[0]))
        habitat = (layer, exp_idx)
        if habitat in alcove_habitats:
            raise ValueError(f"duplicate quiet alcove {habitat}")
        is_certified_deep_vault = (
            20 <= layer <= deep_vault_upper
            and float(stock_bias_vec[exp_idx].item()) <= -0.25
        )
        if habitat not in _LEGACY_QUIET_ALCOVES and not is_certified_deep_vault:
            raise ValueError(f"unsupported quiet alcove {habitat}")
        rb_alc = alcove["router_bias"]
        if (
            isinstance(rb_alc, bool)
            or not isinstance(rb_alc, (int, float))
            or not (math.isfinite(float(rb_alc)) and float(rb_alc) > -1.0)
        ):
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

    seen_nudges: set[tuple[int, int]] = set()
    raw_nudges = spec.get("router_nudges")
    if raw_nudges is not None:
        if not isinstance(raw_nudges, (list, tuple)):
            raise ValueError("router_nudges must be a list")
        nudges_by_layer: dict[int, list[tuple[int, float]]] = {}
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

    raw_repoints = spec.get("router_repoints")
    if raw_repoints is not None:
        if not isinstance(raw_repoints, (list, tuple)):
            raise ValueError("router_repoints must be a list")
        repoints_by_layer: dict[int, list[tuple[int, object, float | None]]] = {}
        seen_repoints: set[tuple[int, int]] = set()
        layer_cap = min(24, len(tm.layers))
        for repoint in raw_repoints:
            if not isinstance(repoint, dict):
                raise ValueError("router_repoints entries must be dicts")
            if "layer_index" not in repoint or "expert_index" not in repoint or "router_row" not in repoint:
                raise ValueError("router_repoints entry requires layer_index, expert_index, and router_row")
            layer = _index(repoint["layer_index"], layer_cap)
            gate_orig = tm.layers[layer].mlp.gate
            expert_cap = min(128, int(gate_orig.weight.shape[0]))
            exp_idx = _index(repoint["expert_index"], expert_cap)
            key = (layer, exp_idx)
            if key in seen_repoints or key in alcove_habitats or key in seen_nudges:
                raise ValueError(f"duplicate or conflicting router_repoint {key}")
            raw_row = repoint["router_row"]
            if isinstance(raw_row, torch.Tensor):
                if raw_row.dtype == torch.bool:
                    raise ValueError("router_repoint router_row cannot be bool")
            elif isinstance(raw_row, (list, tuple)):
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_row):
                    raise ValueError("router_repoint router_row elements must be numbers")
            else:
                raise ValueError("router_repoint router_row must be a list or tensor")
            _ = _row(raw_row, gate_orig.weight[exp_idx])
            raw_rb = repoint.get("router_bias")
            rb_val: float | None = None
            if raw_rb is not None:
                if isinstance(raw_rb, bool) or not isinstance(raw_rb, (int, float)):
                    raise ValueError(f"invalid router_repoint router_bias {raw_rb!r}")
                rb_val = float(raw_rb)
                if not math.isfinite(rb_val) or abs(rb_val) > 10.0:
                    raise ValueError(
                        f"router_repoint router_bias {rb_val!r} must be finite with |router_bias| <= 10.0"
                    )
            seen_repoints.add(key)
            repoints_by_layer.setdefault(layer, []).append((exp_idx, raw_row, rb_val))
        for layer, repoint_items in repoints_by_layer.items():
            lyr = _module_view(tm.layers[layer])
            mlp = _module_view(lyr.mlp)
            gate = _module_view(mlp.gate)
            w = gate.weight.detach().clone()
            has_bias_update = any(rb is not None for _, _, rb in repoint_items)
            b = gate.e_score_correction_bias.detach().clone() if has_bias_update else None
            for exp_idx, raw_row, rb_val in repoint_items:
                w[exp_idx] = _row(raw_row, w[exp_idx])
                if rb_val is not None and b is not None:
                    b[exp_idx] = _row(rb_val, b[exp_idx])
            gate.weight = nn.Parameter(w, requires_grad=False)
            if b is not None:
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
        layer_cap = min(24, len(tm.layers))
        for item in raw_tilts:
            if not isinstance(item, dict):
                raise ValueError("antitilts entries must be dicts")
            layer = _index(item["layer_index"], layer_cap)
            if layer in seen_tilt_layers:
                raise ValueError(f"duplicate antitilt layer {layer}")
            valve_mode = item.get("valve_mode")
            if valve_mode is not None and (
                not isinstance(valve_mode, str) or valve_mode not in _VALID_ANTITILT_VALVE_MODES
            ):
                raise ValueError(f"invalid antitilts valve_mode {valve_mode!r}")
            sink_rows = item.get("sink_proj_rows")
            gate_rows_map = item.get("o_gate_proj_rows")
            geo_heads = item.get("geodesic_heads")
            if sink_rows is not None and (not isinstance(sink_rows, dict) or not sink_rows):
                raise ValueError(f"antitilts on L{layer} sink_proj_rows must be a non-empty dict")
            if gate_rows_map is not None and (not isinstance(gate_rows_map, dict) or not gate_rows_map):
                raise ValueError(f"antitilts on L{layer} o_gate_proj_rows must be a non-empty dict")
            if geo_heads is not None and (not isinstance(geo_heads, (list, tuple)) or not geo_heads):
                raise ValueError(f"antitilts on L{layer} geodesic_heads must be a non-empty list")
            if sink_rows is None and gate_rows_map is None and geo_heads is None:
                raise ValueError(
                    f"antitilts on L{layer} requires sink_proj_rows, o_gate_proj_rows, or geodesic_heads"
                )
            if geo_heads is not None and (sink_rows is not None or gate_rows_map is not None):
                raise ValueError(f"antitilts on L{layer} cannot mix geodesic_heads with explicit row maps")

            lyr = _module_view(tm.layers[layer])
            attn = _module_view(lyr.self_attn)
            if geo_heads is not None:
                d_width = int(attn.sink_proj.weight.shape[1])
                dev = attn.sink_proj.weight.device
                seen_gh: set[int] = set()
                sink_w_clone: torch.Tensor | None = None
                gate_w_clone: torch.Tensor | None = None
                for gh in geo_heads:
                    if not isinstance(gh, dict) or "head" not in gh or "tangent_dir" not in gh:
                        raise ValueError("geodesic_heads entry requires head and tangent_dir")
                    h = _index(gh["head"], attn.num_heads)
                    if h in seen_gh:
                        raise ValueError(f"duplicate geodesic head {h} on L{layer}")
                    seen_gh.add(h)
                    raw_t = gh["tangent_dir"]
                    if isinstance(raw_t, torch.Tensor):
                        if raw_t.dtype == torch.bool:
                            raise ValueError("geodesic_heads tangent_dir cannot be bool")
                        t_f64 = raw_t.detach().to(device=dev, dtype=torch.float64)
                    elif isinstance(raw_t, (list, tuple)):
                        if len(raw_t) != d_width or any(
                            isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_t
                        ):
                            raise ValueError(f"geodesic_heads tangent_dir must have length {d_width}")
                        t_f64 = torch.tensor(raw_t, device=dev, dtype=torch.float64)
                    else:
                        raise ValueError("geodesic_heads tangent_dir must be a list or tensor")
                    if t_f64.shape != (d_width,) or not bool(torch.isfinite(t_f64).all().item()):
                        raise ValueError("nonfinite or misshapen geodesic_heads tangent_dir")
                    t_norm = float(torch.linalg.vector_norm(t_f64).item())
                    if not math.isfinite(t_norm) or t_norm <= 1e-9:
                        raise ValueError("geodesic_heads tangent_dir norm must exceed 1e-9")
                    u_hat = t_f64 / t_norm

                    raw_sa = gh.get("sink_angle_deg")
                    raw_ga = gh.get("o_gate_angle_deg")
                    sa_deg: float | None = None
                    ga_deg: float | None = None
                    if raw_sa is not None:
                        if (
                            isinstance(raw_sa, bool)
                            or not isinstance(raw_sa, (int, float))
                            or not math.isfinite(float(raw_sa))
                            or float(raw_sa) <= 0.0
                        ):
                            raise ValueError(f"invalid sink_angle_deg {raw_sa!r}")
                        sa_deg = float(raw_sa)
                    if raw_ga is not None:
                        if (
                            isinstance(raw_ga, bool)
                            or not isinstance(raw_ga, (int, float))
                            or not math.isfinite(float(raw_ga))
                            or float(raw_ga) <= 0.0
                        ):
                            raise ValueError(f"invalid o_gate_angle_deg {raw_ga!r}")
                        ga_deg = float(raw_ga)
                    if sa_deg is None and ga_deg is None:
                        raise ValueError("geodesic_heads requires sink_angle_deg and/or o_gate_angle_deg")

                    if sa_deg is not None and ga_deg is not None:
                        if valve_mode not in (None, "coupled_both", "coupled_both_any_layer"):
                            raise ValueError(f"geodesic_heads angles mismatch valve_mode={valve_mode!r}")
                        if valve_mode != "coupled_both_any_layer" and layer not in _SWA_EXIT_ANTITILT_LAYERS:
                            raise ValueError(
                                f"coupled geodesic_heads layer_index {layer} must be in {{5, 11, 17, 23}}"
                            )
                    elif sa_deg is not None:
                        if valve_mode not in (None, "sink_only"):
                            raise ValueError(f"geodesic_heads sink_only angles mismatch valve_mode={valve_mode!r}")
                    else:
                        if valve_mode not in (None, "output_gate_only"):
                            raise ValueError(
                                f"geodesic_heads output_gate_only angles mismatch valve_mode={valve_mode!r}"
                            )

                    enf = gh.get("enforce_unit_sphere", True)
                    if not isinstance(enf, bool):
                        raise ValueError("enforce_unit_sphere must be a bool")

                    if sa_deg is not None:
                        if sink_w_clone is None:
                            sink_w_clone = attn.sink_proj.weight.detach().clone()
                        sink_w_clone[h : h + 1] = _rotate_geodesic_rows_so_d(
                            attn.sink_proj.weight[h : h + 1], u_hat, math.radians(sa_deg), enf
                        )
                    if ga_deg is not None:
                        if gate_w_clone is None:
                            gate_w_clone = attn.o_proj.gate_proj.weight.detach().clone()
                        lo_g, hi_g = h * attn.head_dim, (h + 1) * attn.head_dim
                        gate_w_clone[lo_g:hi_g] = _rotate_geodesic_rows_so_d(
                            attn.o_proj.gate_proj.weight[lo_g:hi_g], -u_hat, math.radians(ga_deg), enf
                        )

                if sink_w_clone is not None:
                    sink_view = _module_view(attn.sink_proj)
                    sink_view.weight = nn.Parameter(sink_w_clone, requires_grad=False)
                    attn.sink_proj = sink_view
                if gate_w_clone is not None:
                    output = _module_view(attn.o_proj)
                    gate_view = _module_view(output.gate_proj)
                    gate_view.weight = nn.Parameter(gate_w_clone, requires_grad=False)
                    output.gate_proj = gate_view
                    attn.o_proj = output
                seen_tilt_layers.add(layer)
                lyr.self_attn = attn
                tm.layers[layer] = lyr
                continue

            inferred_mode = (
                "coupled_both"
                if (sink_rows is not None and gate_rows_map is not None)
                else ("sink_only" if sink_rows is not None else "output_gate_only")
            )
            if inferred_mode == "coupled_both":
                if valve_mode not in (None, "coupled_both", "coupled_both_any_layer"):
                    raise ValueError(
                        f"antitilts on L{layer} valve_mode={valve_mode!r} mismatches provided rows ('coupled_both')"
                    )
                if valve_mode != "coupled_both_any_layer" and layer not in _SWA_EXIT_ANTITILT_LAYERS:
                    raise ValueError(f"coupled_both antitilts layer_index {layer} must be in {{5, 11, 17, 23}}")
            elif valve_mode is not None and valve_mode != inferred_mode:
                raise ValueError(
                    f"antitilts on L{layer} valve_mode={valve_mode!r} mismatches provided rows ({inferred_mode!r})"
                )
            seen_tilt_layers.add(layer)
            sink_heads: set[int] = set()
            if sink_rows is not None:
                for key in sink_rows:
                    h = _index(int(key), attn.num_heads)
                    if str(h) != str(key):
                        raise ValueError(f"noncanonical attention row {key}")
                    sink_heads.add(h)
            if gate_rows_map is not None:
                actual_gate_rows: set[int] = set()
                gate_heads: set[int] = set()
                for key in gate_rows_map:
                    g_idx = _index(int(key), attn.num_heads * attn.head_dim)
                    if str(g_idx) != str(key):
                        raise ValueError(f"noncanonical attention row {key}")
                    actual_gate_rows.add(g_idx)
                    gate_heads.add(g_idx // attn.head_dim)
                heads_set = sink_heads if sink_rows is not None else gate_heads
                expected_gate_rows = {h * attn.head_dim + k for h in heads_set for k in range(attn.head_dim)}
                if not heads_set or actual_gate_rows != expected_gate_rows or len(gate_rows_map) != len(expected_gate_rows):
                    raise ValueError(f"incomplete or mismatched copy-head rows on L{layer}")
            if sink_rows is not None:
                attn.sink_proj = _patched_linear(attn.sink_proj, sink_rows)
            if gate_rows_map is not None:
                output = _module_view(attn.o_proj)
                output.gate_proj = _patched_linear(output.gate_proj, gate_rows_map)
                attn.o_proj = output
            lyr.self_attn = attn
            tm.layers[layer] = lyr
    return replace(backbone, text_model=tm)
