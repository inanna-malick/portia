"""Fit the single operation selected for each physical stage by Rust."""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn.functional as F

from .wire import Stage, members


def _roles(inputs, required, optional=()):
    missing = set(required) - inputs.keys()
    unknown = inputs.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"stage inputs missing {sorted(missing)}, unknown {sorted(unknown)}")


def _indices(x, indices):
    if any(i >= x.shape[0] for i in indices):
        raise ValueError("physical selector exceeds the captured row matrix")
    return x[list(indices)]


def _matrix(x, name, width=None):
    if not x.is_floating_point() or x.ndim != 2 or (width is not None and x.shape[1] != width):
        raise ValueError(f"{name}: expected a floating-point row matrix of width {width}")
    return x.float()


def _csr(data, offsets):
    if offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("CSR offsets require a one-dimensional integer tensor")
    bounds = offsets.tolist()
    if (
        len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] != data.shape[0]
        or any(a >= b for a, b in zip(bounds, bounds[1:]))
    ):
        raise ValueError("invalid or empty CSR row")
    return [data[a:b] for a, b in zip(bounds, bounds[1:])]


def _fisher(stage, data):
    from .fisher.subcones import solve_fisher_reverse_bias_slot_pair

    _roles(data, {"activations", "residuals", "target"}, {"world_ids", "row_weights", "pair_gram",
                                                                  "physical_gate_band", "same_mode_fit_siblings"})
    tunables = {
        "pos_weight",
        "neg_weight",
        "bg_weight",
        "within_weight",
        "pair_weight",
        "lam",
        "g_pos",
        "g_neg",
        "u_pos",
        "irls_steps",
    }
    k = stage.kernel
    members(k, {"kind", "slots"}, {"write_scale", "angle_rad", "target_column"} | tunables)
    sizes = k.obj().keys() & {"write_scale", "angle_rad"}
    if len(sizes) != 1:
        k.fail("fisher_diode requires exactly one of write_scale or angle_rad")
    slots = k.get("slots").uint()
    if slots == 0:
        k.get("slots").fail("expected positive slot count")
    cfg = {
        name: (k.get(name).uint() if name == "irls_steps" else k.get(name).number())
        for name in tunables & k.obj().keys()
    }
    for name in {"lam", "pos_weight", "u_pos"} & cfg.keys():
        if cfg[name] <= 0:
            k.get(name).fail("expected a positive weight")
    for name in {"neg_weight", "within_weight", "pair_weight", "bg_weight"} & cfg.keys():
        if cfg[name] < 0:
            k.get(name).fail("expected a nonnegative weight")
    x = _matrix(data["activations"], "activations")
    residual = _matrix(data["residuals"], "residuals", x.shape[1])
    target = data["target"]
    if "target_column" in k.obj():
        column = k.get("target_column").uint()
        if target.ndim != 2 or column >= target.shape[1]:
            k.fail("transport carrier column is outside the measured basis")
        target = target[:, column]
    target = target.flatten().float()
    if residual.shape != x.shape or target.numel() != x.shape[1] or target.norm() == 0:
        raise ValueError("misaligned residuals or empty physical target direction")
    selected = stage.selectors
    pos = _indices(x, selected.fit_positive)
    neg = _indices(x, selected.fit_negative)
    bg = _indices(x, selected.fit_background)
    if not len(pos):
        raise ValueError("fisher_diode lacks a positive fit row")
    within = [pos]
    fit_mass = {}
    band = data.get("physical_gate_band")
    siblings = data.get("same_mode_fit_siblings")
    if band is not None:
        if band.dtype != torch.float64 or band.shape != (1, 5) or not band.isfinite().all():
            raise ValueError("physical_gate_band requires one finite F64 row of five native gate limits")
        fit_mass["physical_gate_band"] = band
    if siblings is not None:
        if band is None or siblings.dtype != torch.float64 or not siblings.isfinite().all():
            raise ValueError("same-mode fit siblings require F64 receiver rows and an authored physical_gate_band")
        fit_mass["same_mode_fit_siblings"] = _matrix(siblings, "same_mode_fit_siblings", x.shape[1])
    masses = worlds = None
    if ("world_ids" in data) != ("row_weights" in data):
        raise ValueError("Fisher root identities and row weights must be supplied together")
    if "world_ids" in data:

        def row_vector(name):
            value = data[name]
            if value.shape not in ((len(x),), (len(x), 1)):
                raise ValueError(f"{name} must index every measured row")
            return value.reshape(-1)

        worlds = row_vector("world_ids")
        if (
            worlds.dtype != torch.float64
            or not torch.isfinite(worlds).all()
            or (worlds != worlds.trunc()).any()
            or (worlds < 0).any()
            or (worlds > 2**53).any()
        ):
            raise ValueError("world_ids require exact nonnegative F64 root IDs")
        worlds = worlds.to(torch.int64)
        masses = row_vector("row_weights")
        if not masses.is_floating_point() or not torch.isfinite(masses).all() or (masses <= 0).any():
            raise ValueError("invalid Fisher row weights")
        roots = {}
        for partition, indices in vars(selected).items():
            fold = partition.split("_", 1)[0]
            group, inv, counts = _indices(worlds, indices).unique(return_inverse=True, return_counts=True)
            if not torch.allclose(
                _indices(masses, indices).double(), counts[inv].double().reciprocal(), atol=0.0, rtol=1e-8
            ):
                raise ValueError("Fisher row mass differs from inverse physical root multiplicity")
            roots.setdefault(fold, set()).update(group.tolist())
        if roots["fit"] & roots["guard"]:
            raise ValueError("Fisher root crosses fit and guard")
        within = []
        within_mass = []
        for role in ("positive", "negative", "background"):
            indices = getattr(selected, "fit_" + role)
            mass = _indices(masses, indices)
            fit_mass[role + "_mass"] = mass
            phys = _indices(worlds, indices)
            vals = _indices(x, indices)
            for root in phys.unique():
                mask = phys == root
                within.append(vals[mask])
                within_mass.append(mass[mask])
        fit_mass["within_mass"] = within_mass
    gram = data.get("pair_gram")
    if gram is not None:
        if worlds is None or gram.shape != (x.shape[1], x.shape[1]) or not torch.allclose(gram, gram.T):
            raise ValueError(
                "paired nuisance covariance requires physical root identities and symmetric hidden-width geometry"
            )
        # Rust binds its construction to matched fit-only post-divergence twins.
        # Reject indefinite input before it can enter the precision matrix.
        g = gram.double()
        eps = max(1.0, g.diag().abs().amax().item()) * 1e-9
        if torch.linalg.cholesky_ex(g + eps * torch.eye(len(g), device=g.device, dtype=g.dtype)).info.item():
            raise ValueError("paired nuisance covariance is not positive semidefinite")
    scale = k.get(next(iter(sizes))).number()
    if scale <= 0:
        k.fail("expected positive fitted write scale or angle")
    if "angle_rad" in sizes:
        if scale >= math.pi / 2:
            k.fail("angle_rad must be below pi/2")
        norms = _indices(residual, selected.fit_positive).norm(dim=1)
        if masses is None:
            norm = norms.median()
        else:
            values, order = norms.sort()
            cumulative = fit_mass["positive_mass"][order].double().cumsum(0)
            norm = values[torch.searchsorted(cumulative, cumulative[-1] * 0.5)]
        scale = math.tan(scale) * norm.item()
    direction = F.normalize(target, dim=0) * scale
    # A Rust stage represents one signed locus. Its physical slot span encodes
    # one actuator; distinct semantic subcones have their own issued stages.
    gate, up = solve_fisher_reverse_bias_slot_pair(pos, [neg], bg, within, gram, **fit_mass, **cfg)
    out = dict(gate=gate.repeat(slots, 1), up=up.repeat(slots, 1), down=(direction / slots).repeat(slots, 1))
    metrics = {}
    for key, indices in vars(selected).items():
        if not indices:
            continue
        rows = _indices(x, indices)
        for dtype, prefix in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
            activation = F.linear(rows.to(dtype), out["gate"].to(dtype))
            carrier = F.linear(rows.to(dtype), out["up"].to(dtype))
            delta = (F.silu(activation) * carrier) @ out["down"].to(dtype)
            metrics[f"{key}_{prefix}_min_gate"] = activation.float().amax(1).amin().item()
            metrics[f"{key}_{prefix}_max_write_l2"] = delta.float().norm(dim=1).amax().item()
    return out, metrics


def fit_stage(stage: Stage, data: Mapping[str, torch.Tensor], model):
    kind = stage.kernel.get("kind").text()
    if kind == "fisher_diode":
        return _fisher(stage, data)
    if kind == "laminar_transport":
        from .transport.propagator import fit_laminar_transport_basis

        _roles(data, {"probe_ids", "probe_offsets", "forbidden"})
        members(stage.kernel, {"kind", "dst_layer", "channels"}, {"probe_rank", "fd_eps"})
        ids = data["probe_ids"]
        if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("probe_ids must be a physical vector of integer token IDs")
        probes = _csr(ids, data["probe_offsets"])
        fit = _indices_by_sequence(probes, stage.selectors.fit_positive)
        dst = stage.kernel.get("dst_layer").uint()
        options = dict(
            num_carriers=stage.kernel.get("channels").uint(),
            probe_subspace_rank=stage.kernel.get("probe_rank", 48).uint(),
            fd_eps=stage.kernel.get("fd_eps", 0.05).number(),
        )
        result = fit_laminar_transport_basis(
            model, stage.layer, dst, [p.tolist() for p in fit], data["forbidden"], **options
        )
        metrics = {"max_forb_leak": result.max_forb_leak}
        def stencil(observation, prefix):
            names = ("probe_basis", "plus_means", "minus_means", "source_norms")
            return {
                prefix + name: getattr(observation, name)
                for name in names
                if prefix + name in stage.outputs
            }

        out = {
            "basis": result.b_dark,
            "transported": result.transported_b_dark,
            "singular_gains": torch.tensor(result.singular_gains),
            **stencil(result, ""),
        }
        if stage.selectors.guard_positive:
            guard = _indices_by_sequence(probes, stage.selectors.guard_positive)
            check = fit_laminar_transport_basis(
                model,
                stage.layer,
                dst,
                [p.tolist() for p in guard],
                data["forbidden"],
                fixed_basis=result.b_dark,
                **options,
            )
            metrics["guard_min_gain"] = min(check.singular_gains)
            metrics["guard_max_prediction_error_l2"] = (
                (check.transported_b_dark - result.transported_b_dark).norm(dim=0).max().item()
            )
            if "guard_transport" in stage.outputs:
                out.update(
                    guard_transport=check.transported_b_dark,
                    guard_gains=torch.tensor(check.singular_gains),
                    **stencil(check, "guard_"),
                )
        return out, metrics
    if kind == "nope_relational_bridge":
        from .transport.relational_bridge import fit_relational_bridge
        from .transport.types import RelationalMatchPair

        _roles(
            data,
            {
                "ddl_positive",
                "query_positive",
                "decoys",
                "decoy_offsets",
                "ddl_off",
                "query_off",
                "background",
                "forbidden",
            },
            {"ddl_residuals", "query_residuals", "decoy_residuals"},
        )
        members(stage.kernel, {"kind", "rank"}, {"gqa_layer", "copy_heads"})
        ddl, query = data["ddl_positive"], data["query_positive"]
        decoys = _csr(data["decoys"], data["decoy_offsets"])
        if ddl.ndim != 2 or ddl.shape != query.shape or len(decoys) != ddl.shape[0]:
            raise ValueError("misaligned physical relational positives and decoy groups")
        if "gqa_layer" in stage.kernel.obj():
            if not {"ddl_residuals","query_residuals","decoy_residuals"} <= data.keys():
                raise ValueError("native relational placement needs observed pre-attention residuals distinct from the upstream MLP hook")
            rk, rq = data["ddl_residuals"], data["query_residuals"]
            if rk.shape != ddl.shape or rq.shape != query.shape or data["decoy_residuals"].shape != data["decoys"].shape:
                raise ValueError("misaligned physical gate inputs and GQA residuals")
            rd = _csr(data["decoy_residuals"],data["decoy_offsets"])
            pairs=[RelationalMatchPair(d,q,de,kr,qr,dr) for d,q,de,kr,qr,dr in zip(ddl,query,decoys,rk,rq,rd)]
        else:
            pairs = [RelationalMatchPair(d, q, de) for d, q, de in zip(ddl, query, decoys)]
        positive = _indices_by_sequence(pairs, stage.selectors.fit_positive)
        held = (
            _indices_by_sequence(pairs, stage.selectors.guard_positive)
            if stage.selectors.guard_positive
            else []
        )
        ddl_off, query_off, bg = (data[k] for k in ("ddl_off", "query_off", "background"))
        sel = stage.selectors
        result = fit_relational_bridge(
            model,
            stage.kernel.get("gqa_layer", stage.layer).uint(),
            positive,
            _indices(ddl_off, sel.fit_negative),
            _indices(query_off, sel.fit_negative),
            _indices(bg, sel.fit_background),
            v_forb_basis=data["forbidden"],
            rank_r=stage.kernel.get("rank").uint(),
            guard_pairs=held,
            requested_heads=tuple(v.uint() for v in stage.kernel.get("copy_heads").items()) if "copy_heads" in stage.kernel.obj() else None,
        )
        out = {
            f"{side}_{role}": getattr(getattr(result, side), role)
            for side in ("key", "query")
            for role in ("gate", "up", "down")
        }
        metrics = {
            key: getattr(result, key)
            for key in (
                "q_gate_leak_max",
                "wv_leak_max",
                "forb_leak_max",
                "off_cursor_act_max",
                "mean_matched_vs_decoy_margin_before",
                "mean_matched_vs_decoy_margin_after",
            )
        }
        if result.guard_margins is not None:
            metrics["guard_margin_before"], metrics["guard_margin_after"] = result.guard_margins
        if result.q_gate_off_head_leak_max is not None:
            metrics["q_gate_off_head_leak_max"] = result.q_gate_off_head_leak_max
        for label, rows, coef in (("key", ddl_off, result.key), ("query", query_off, result.query)):
            controls = torch.cat((_indices(rows, sel.guard_negative), _indices(bg, sel.guard_background))).to(
                torch.bfloat16
            )
            if len(controls):
                act = F.silu(controls @ coef.gate.bfloat16().T) * (controls @ coef.up.bfloat16().T)
                metrics[f"guard_{label}_off_max_bf16_write_l2"] = (
                    (act @ coef.down.bfloat16()).float().norm(dim=1).max().item()
                )
        return out, metrics
    if kind == "semantic_dark_control":
        from .dark_control import fit_dark_control

        return fit_dark_control(stage, data)
    raise ValueError(f"unknown physical fit kernel {kind!r}")


def _indices_by_sequence(rows, selected):
    if not selected or any(i >= len(rows) for i in selected):
        raise ValueError("missing or invalid physical fit selector")
    return [rows[i] for i in selected]
