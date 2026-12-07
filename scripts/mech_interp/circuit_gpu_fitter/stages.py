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


def _extract_model_w_u_top_basis(
    model, d: int, top_k: int, device: torch.device, *, w_u_top_cache: dict[int, torch.Tensor] | None = None
) -> torch.Tensor:
    from ..model_hooks import _get_unembedding_and_final_norm, inspect_hf_norm_spec

    if model is None:
        raise ValueError("protect_w_u_top requires w_u_top_basis input or a loaded model")
    if w_u_top_cache is None:
        w_u_top_cache = getattr(model, "_portia_w_u_top_cache", None)
    k_req = int(top_k)
    if w_u_top_cache is not None and k_req in w_u_top_cache:
        cached = w_u_top_cache[k_req]
        if cached.shape[1] == d:
            return cached.to(device=device, dtype=torch.float64)
    w_u, final_norm = _get_unembedding_and_final_norm(model)
    mat = w_u.detach().to(device=device, dtype=torch.float64)
    if mat.ndim != 2 or mat.shape[1] != d:
        raise ValueError(f"unembedding shape {tuple(mat.shape)} disagrees with hidden width {d}")
    if final_norm is not None:
        if isinstance(final_norm, torch.Tensor):
            scale = final_norm.detach()
        else:
            _, scale, _ = inspect_hf_norm_spec(final_norm, d, device, model=model)
        if int(scale.numel()) == d:
            mat = mat * scale.to(device=device, dtype=torch.float64).reshape(1, d)
    if int(mat.shape[0]) > 2 * d:
        nat_limit = min(int(mat.shape[0]), 248077) if int(mat.shape[0]) >= 248077 else int(mat.shape[0])
        gram = mat[:nat_limit].T @ mat[:nat_limit]
        eigvals, eigvecs = torch.linalg.eigh(gram)
        k = min(k_req, int(eigvecs.shape[1]))
        if k <= 0 or eigvals.numel() == 0 or float(eigvals[-1].item()) <= 0.0:
            basis = torch.zeros((0, d), dtype=torch.float64, device=device)
        else:
            top_v = eigvals[-k:].flip(0)
            top_u = eigvecs[:, -k:].flip(1).T.contiguous()
            basis = top_u[top_v > (1e-20 * float(top_v[0].item()))].contiguous()
    else:
        _, s, vh = torch.linalg.svd(mat, full_matrices=False)
        k = min(k_req, int(vh.shape[0]))
        if k <= 0 or s.numel() == 0 or float(s[0].item()) <= 0.0:
            basis = torch.zeros((0, d), dtype=torch.float64, device=device)
        else:
            basis = vh[:k][s[:k] > (1e-10 * float(s[0].item()))].contiguous()
    if w_u_top_cache is not None:
        w_u_top_cache[k_req] = basis.detach()
    return basis


def _opt_pos_float(kernel, key: str) -> float | None:
    if key not in kernel.obj() or kernel.get(key).value is None:
        return None
    val = float(kernel.get(key).number())
    if not math.isfinite(val) or val <= 0.0:
        kernel.get(key).fail(f"{key} must be a positive finite float")
    return val


def _opt_number(kernel, key: str, default: float) -> float:
    if key not in kernel.obj() or kernel.get(key).value is None:
        return default
    return float(kernel.get(key).number())


def _resolve_softcaps(kernel, model) -> tuple[float | None, float | None]:
    g_cap = _opt_pos_float(kernel, "gate_softcap")
    u_cap = _opt_pos_float(kernel, "up_softcap")
    if model is not None:
        cfg = getattr(model, "config", None)
        tcfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
        if g_cap is None:
            raw_g = getattr(tcfg, "mlp_gate_softcap", None)
            if isinstance(raw_g, (int, float)) and not isinstance(raw_g, bool) and float(raw_g) > 0.0:
                g_cap = float(raw_g)
        if u_cap is None:
            raw_u = getattr(tcfg, "mlp_up_softcap", None)
            if isinstance(raw_u, (int, float)) and not isinstance(raw_u, bool) and float(raw_u) > 0.0:
                u_cap = float(raw_u)
    return g_cap, u_cap


def _resolve_q_forb(kernel, data, model, d: int, device: torch.device, *, default_protect: bool, w_u_top_cache=None):
    from .fisher.subcones import _orthonormal_basis_f64

    protect_wu: bool | None = None
    wu_top_k = 48
    if "protect_w_u_top" in kernel.obj() and kernel.get("protect_w_u_top").value is not None:
        pw_field = kernel.get("protect_w_u_top")
        if isinstance(pw_field.value, bool):
            protect_wu = pw_field.boolean()
        else:
            wu_top_k = pw_field.uint()
            protect_wu = wu_top_k > 0
    if "w_u_top_basis" in data:
        raw_wu = _orthonormal_basis_f64(data["w_u_top_basis"], d, "w_u_top_basis").to(device=device)
        return None if protect_wu is False else raw_wu
    if protect_wu or (protect_wu is None and default_protect):
        return _extract_model_w_u_top_basis(model, d, wu_top_k, device, w_u_top_cache=w_u_top_cache)
    return None


def _validate_worlds_and_masses(data, x: torch.Tensor, selected, *, require_weights: bool = False):
    if require_weights and ("world_ids" not in data or "row_weights" not in data):
        raise ValueError("stage requires world_ids and row_weights")
    if ("world_ids" in data) != ("row_weights" in data) and "row_weights" in data:
        raise ValueError("Fisher root identities and row weights must be supplied together")
    if "world_ids" not in data:
        return None, None, {}, [ _indices(x, selected.fit_positive) ] if selected.fit_positive else []

    def row_vector(name):
        value = data[name]
        if value.shape not in ((len(x),), (len(x), 1)):
            raise ValueError(f"{name} must index every measured row")
        return value.reshape(-1)

    worlds = row_vector("world_ids")
    if worlds.dtype in (torch.int32, torch.int64):
        if (worlds < 0).any():
            raise ValueError("world_ids require nonnegative root IDs")
        worlds = worlds.to(torch.int64)
    else:
        if (
            worlds.dtype != torch.float64
            or not torch.isfinite(worlds).all()
            or (worlds != worlds.trunc()).any()
            or (worlds < 0).any()
            or (worlds > 2**53).any()
        ):
            raise ValueError("world_ids require exact nonnegative F64 root IDs")
        worlds = worlds.to(torch.int64)

    if "row_weights" not in data:
        roots = {}
        for partition, indices in vars(selected).items():
            fold = partition.split("_", 1)[0]
            roots.setdefault(fold, set()).update(_indices(worlds, indices).unique().tolist())
        if roots.get("fit", set()) & roots.get("guard", set()):
            raise ValueError("Fisher root crosses fit and guard")
        return worlds, None, {}, []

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
    fit_mass = {}
    within, within_mass = [], []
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
    return worlds, masses, fit_mass, within


def _slot_metrics(x: torch.Tensor, selected, out: dict[str, torch.Tensor], gate_softcap: float | None, up_softcap: float | None) -> dict[str, float]:
    from .fisher.induction import eval_swiglu_gated

    metrics: dict[str, float] = {}
    for key, indices in vars(selected).items():
        if not indices:
            continue
        rows = _indices(x, indices)
        for dtype, prefix in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
            activation = F.linear(rows.to(dtype), out["gate"].to(dtype))
            carrier = F.linear(rows.to(dtype), out["up"].to(dtype))
            gated = eval_swiglu_gated(
                activation.float(), carrier.float(), gate_softcap=gate_softcap, up_softcap=up_softcap
            ).to(dtype)
            delta = gated @ out["down"].to(dtype)
            metrics[f"{key}_{prefix}_min_gate"] = activation.float().amax(1).amin().item()
            metrics[f"{key}_{prefix}_max_write_l2"] = delta.float().norm(dim=1).amax().item()
    return metrics


def _fisher(stage, data, model=None, *, w_u_top_cache=None):
    from .fisher.induction import eval_swiglu_gated
    from .fisher.subcones import (
        _orthonormal_basis_f64,
        _polish_f32_nullspace,
        _project_out_f64,
        _row_mass,
        construct_stiefel_chordal_frame,
        solve_fisher_reverse_bias_slot_pair,
    )

    _roles(
        data,
        {"activations", "residuals", "target"},
        {
            "world_ids",
            "row_weights",
            "pair_gram",
            "physical_gate_band",
            "same_mode_fit_siblings",
            "w_u_top_basis",
            "q_preserve_gate",
        },
    )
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
        "max_l2_leak",
    }
    k = stage.kernel
    members(
        k,
        {"kind", "slots"},
        {"write_scale", "angle_rad", "target_column", "rot_sod", "protect_w_u_top", "gate_softcap", "up_softcap"} | tunables,
    )
    g_cap, u_cap = _resolve_softcaps(k, model)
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
    for name in {"neg_weight", "within_weight", "pair_weight", "bg_weight", "max_l2_leak"} & cfg.keys():
        if cfg[name] < 0:
            k.get(name).fail("expected a nonnegative weight")
    x = _matrix(data["activations"], "activations")
    d = x.shape[1]
    residual = _matrix(data["residuals"], "residuals", d)
    target = data["target"]
    has_target_column = "target_column" in k.obj()
    if has_target_column:
        column = k.get("target_column").uint()
        if target.ndim != 2 or column >= target.shape[1]:
            k.fail("transport carrier column is outside the measured basis")
        target = target[:, column]
    elif target.ndim == 2 and int(target.shape[1]) == d and int(target.shape[0]) >= 1:
        target = target[0]
    if not target.is_floating_point():
        raise ValueError("target: expected a floating-point direction")
    target_f64 = target.flatten().double()
    if residual.shape != x.shape or target_f64.numel() != d or float(target_f64.norm().item()) == 0.0:
        raise ValueError("misaligned residuals or empty physical target direction")

    q_forb = _resolve_q_forb(k, data, model, d, x.device, default_protect=False, w_u_top_cache=w_u_top_cache)

    if q_forb is not None and q_forb.shape[0] > 0:
        target_f64 = _project_out_f64(target_f64, q_forb)
        if float(target_f64.norm().item()) <= 1e-12:
            raise ValueError("physical target direction vanishes inside ker(W_U_top)")

    selected = stage.selectors
    pos = _indices(x, selected.fit_positive)
    neg = _indices(x, selected.fit_negative)
    bg = _indices(x, selected.fit_background)
    if not len(pos):
        raise ValueError("fisher_diode lacks a positive fit row")
    within = [pos]
    fit_mass = {}
    if "q_preserve_gate" in data:
        fit_mass["q_preserve_gate"] = _orthonormal_basis_f64(
            data["q_preserve_gate"], d, "q_preserve_gate"
        ).to(device=x.device)
    band = data.get("physical_gate_band")
    siblings = data.get("same_mode_fit_siblings")
    if band is not None:
        if band.dtype != torch.float64 or band.shape != (1, 5) or not band.isfinite().all():
            raise ValueError("physical_gate_band requires one finite F64 row of five native gate limits")
        fit_mass["physical_gate_band"] = band
    if siblings is not None:
        if band is None or siblings.dtype != torch.float64 or not siblings.isfinite().all():
            raise ValueError("same-mode fit siblings require F64 receiver rows and an authored physical_gate_band")
        fit_mass["same_mode_fit_siblings"] = _matrix(siblings, "same_mode_fit_siblings", d)
    _, masses, fit_mass_w, within_w = _validate_worlds_and_masses(data, x, selected, require_weights=False)
    if "world_ids" in data:
        worlds = True
        within = within_w
        fit_mass.update(fit_mass_w)
    else:
        worlds = None
    gram = data.get("pair_gram")
    if gram is not None:
        if worlds is None or gram.shape != (d, d) or not torch.allclose(gram, gram.T):
            raise ValueError(
                "paired nuisance covariance requires physical root identities and symmetric hidden-width geometry"
            )
        g = gram.double()
        eps = max(1.0, g.diag().abs().amax().item()) * 1e-9
        if torch.linalg.cholesky_ex(g + eps * torch.eye(len(g), device=g.device, dtype=g.dtype)).info.item():
            raise ValueError("paired nuisance covariance is not positive semidefinite")
    raw_param = k.get(next(iter(sizes))).number()
    if raw_param <= 0:
        k.fail("expected positive fitted write scale or angle")
    if "angle_rad" in sizes and raw_param >= math.pi / 2:
        k.fail("angle_rad must be below pi/2")

    if "rot_sod" in k.obj():
        use_rot_sod = k.get("rot_sod").boolean()
        if use_rot_sod and (slots != 2 or "angle_rad" not in sizes):
            k.get("rot_sod").fail("rot_sod requires slots == 2 and angle_rad")
    else:
        # A two-slot `angle_rad` stage only rotates the slot pair when the caller asked for the
        # `ker(W_U_top)` frame (`w_u_top_basis` data or `protect_w_u_top`). Legacy FisherDiode
        # stages keep the rank-1 sparse `target_dir` write on the single wire `i == *wire`.
        use_rot_sod = slots == 2 and "angle_rad" in sizes and q_forb is not None and int(q_forb.shape[0]) > 0

    gate, up = solve_fisher_reverse_bias_slot_pair(pos, [neg], bg, within, gram, **fit_mass, **cfg)
    if use_rot_sod:
        pos_res = _indices(residual, selected.fit_positive)
        pos_mass = fit_mass.get("positive_mass")
        frame = construct_stiefel_chordal_frame(
            pos_res, target_f64, raw_param, positive_mass=pos_mass, w_u_top_basis=q_forb
        )
        mp = _row_mass(pos.double(), pos_mass)
        acts = eval_swiglu_gated(pos.double() @ gate.double(), pos.double() @ up.double(), gate_softcap=g_cap, up_softcap=u_cap)
        mean_act = float((mp @ acts).item())
        if not math.isfinite(mean_act) or mean_act <= 1e-6:
            raise ValueError("fisher_diode produced non-positive mean slot activation")
        down = frame.scaled_down(mean_act_rad=mean_act, mean_signed_act_tan=mean_act, forbidden_basis=q_forb)
        out = dict(gate=gate.repeat(2, 1), up=up.repeat(2, 1), down=down)
    else:
        scale = raw_param
        if "angle_rad" in sizes:
            norms = _indices(residual, selected.fit_positive).norm(dim=1)
            if masses is None:
                norm = norms.median()
            else:
                values, order = norms.sort()
                cumulative = fit_mass["positive_mass"][order].double().cumsum(0)
                norm = values[torch.searchsorted(cumulative, cumulative[-1] * 0.5)]
            scale = math.tan(scale) * norm.item()
        dir_f64 = (target_f64 / target_f64.norm()) * (scale / slots)
        row_down = (
            _polish_f32_nullspace(dir_f64, q_forb) if (q_forb is not None and q_forb.shape[0] > 0) else dir_f64.float()
        )
        out = dict(gate=gate.repeat(slots, 1), up=up.repeat(slots, 1), down=row_down.repeat(slots, 1))
    return out, _slot_metrics(x, selected, out, g_cap, u_cap)


def _int_row_vector(tensor: torch.Tensor, n_rows: int, name: str) -> torch.Tensor:
    if tensor.shape not in ((n_rows,), (n_rows, 1)):
        raise ValueError(f"{name} must index every measured row ({n_rows})")
    flat = tensor.reshape(-1)
    if flat.dtype in (torch.int32, torch.int64, torch.uint8):
        if (flat < 0).any():
            raise ValueError(f"{name} requires nonnegative integer labels")
        return flat.to(torch.int64)
    if (
        not flat.is_floating_point()
        or not torch.isfinite(flat).all()
        or (flat != flat.trunc()).any()
        or (flat < 0).any()
    ):
        raise ValueError(f"{name} requires exact nonnegative integer labels")
    return flat.to(torch.int64)


def _target_direction_f64(target: torch.Tensor, d: int) -> torch.Tensor:
    if not target.is_floating_point():
        raise ValueError("target: expected a floating-point direction")
    vec = target[0] if (target.ndim == 2 and int(target.shape[1]) == d and int(target.shape[0]) >= 1) else target
    flat = vec.flatten().double()
    if int(flat.numel()) != d or float(flat.norm().item()) == 0.0:
        raise ValueError(f"target: expected nonzero direction of width {d}")
    return flat


def fit_stage(stage: Stage, data: Mapping[str, torch.Tensor], model=None, *, w_u_top_cache=None):
    kind = stage.kernel.get("kind").text()
    if kind == "fisher_diode":
        return _fisher(stage, data, model=model, w_u_top_cache=w_u_top_cache)
    if kind == "nullsafe_deficit_pedal":
        from .fisher.induction import nullsafe_deficit_pedal

        _roles(
            data,
            {"activations", "residuals", "native_margins", "target", "world_ids", "row_weights"},
            {"b_carrier", "w_u_top_basis", "same_mode_fit_siblings", "q_preserve_gate"},
        )
        k = stage.kernel
        members(
            k,
            {"kind", "slots", "angle_rad", "tau", "delta_sat"},
            {"g_pos", "g_neg", "max_l2_leak", "gate_softcap", "up_softcap", "k_steep", "protect_w_u_top"},
        )
        if k.get("slots").uint() != 2:
            k.get("slots").fail("nullsafe_deficit_pedal requires slots == 2")
        x = _matrix(data["activations"], "activations")
        d = int(x.shape[1])
        res = _matrix(data["residuals"], "residuals", d)
        if res.shape != x.shape:
            raise ValueError("misaligned residuals and activations")
        margins = data["native_margins"]
        if not margins.is_floating_point() or margins.shape not in ((len(x),), (len(x), 1)):
            raise ValueError("native_margins must provide one floating-point scalar per row")
        margins_flat = margins.reshape(-1)
        target_f64 = _target_direction_f64(data["target"], d)
        sel = stage.selectors
        if not sel.fit_positive:
            raise ValueError("nullsafe_deficit_pedal lacks a positive fit row")
        _, _, fit_mass, within = _validate_worlds_and_masses(data, x, sel, require_weights=True)
        q_forb = _resolve_q_forb(k, data, model, d, x.device, default_protect=True, w_u_top_cache=w_u_top_cache)
        g_cap, u_cap = _resolve_softcaps(k, model)
        siblings = _matrix(data["same_mode_fit_siblings"], "same_mode_fit_siblings", d).double() if "same_mode_fit_siblings" in data else None
        b_car = data["b_carrier"].flatten() if "b_carrier" in data else None
        if b_car is not None and (not b_car.is_floating_point() or int(b_car.numel()) != d):
            raise ValueError(f"b_carrier expected width {d}")
        wg, wu, wd, k_metrics = nullsafe_deficit_pedal(
            _indices(x, sel.fit_positive),
            _indices(margins_flat, sel.fit_positive),
            _indices(x, sel.fit_negative),
            _indices(x, sel.fit_background),
            _indices(res, sel.fit_positive),
            target_f64,
            angle_rad=float(k.get("angle_rad").number()),
            tau=float(k.get("tau").number()),
            delta_sat=float(k.get("delta_sat").number()),
            b_carrier=b_car,
            q_forb=q_forb,
            q_preserve_gate=data.get("q_preserve_gate"),
            same_mode_siblings=siblings,
            within_blocks=within,
            within_mass=fit_mass.get("within_mass"),
            pos_mass=fit_mass.get("positive_mass"),
            neg_mass=fit_mass.get("negative_mass"),
            bg_mass=fit_mass.get("background_mass"),
            k_steep=_opt_number(k, "k_steep", 32.0),
            g_pos=_opt_number(k, "g_pos", 4.2),
            g_neg=_opt_number(k, "g_neg", -8.4),
            max_l2_leak=_opt_number(k, "max_l2_leak", 0.25),
            gate_softcap=g_cap,
            up_softcap=u_cap,
        )
        out = {"gate": wg, "up": wu, "down": wd}
        return out, {**_slot_metrics(x, sel, out, g_cap, u_cap), **k_metrics}
    if kind == "ov_cotangent_pullback":
        from .fisher.induction import ov_cotangent_pullback

        _roles(data, {"cotangent_dst"}, {"pre_attn_residuals", "w_u_top_basis"})
        k = stage.kernel
        members(k, {"kind", "attn_layer"}, {"heads", "include_residual_identity", "protect_w_u_top"})
        heads = None
        if "heads" in k.obj() and k.get("heads").value is not None:
            parsed_h = tuple(h.uint() for h in k.get("heads").items())
            heads = parsed_h if parsed_h else None
        inc_id = (
            k.get("include_residual_identity").boolean()
            if ("include_residual_identity" in k.obj() and k.get("include_residual_identity").value is not None)
            else False
        )
        cot = data["cotangent_dst"]
        d = int(cot.shape[-1])
        q_forb = _resolve_q_forb(
            k, data, model, d, cot.device, default_protect=("w_u_top_basis" in data), w_u_top_cache=w_u_top_cache
        )
        pre_res = data.get("pre_attn_residuals")
        if pre_res is not None and stage.selectors.fit_positive:
            pre_res = _indices(_matrix(pre_res, "pre_attn_residuals", d), stage.selectors.fit_positive)
        pulled, metrics = ov_cotangent_pullback(
            model,
            cot,
            attn_layer=k.get("attn_layer").uint(),
            pre_attn_residuals=pre_res,
            heads=heads,
            include_residual_identity=inc_id,
            q_forb=q_forb,
        )
        return {"pulled_cotangent": pulled}, metrics
    if kind == "ran_intersection_svd":
        from .fisher.prosthetics import ran_intersection_svd

        _roles(data, {"activations", "guild_ids", "world_ids"}, {"w_u_top_basis", "row_weights"})
        k = stage.kernel
        members(
            k,
            {"kind"},
            {"subspace_rank_per_guild", "output_rank", "min_worst_guild_cos", "protect_w_u_top"},
        )
        x = _matrix(data["activations"], "activations")
        d = int(x.shape[1])
        sel = stage.selectors
        if not sel.fit_positive or not sel.fit_negative:
            raise ValueError("ran_intersection_svd requires fit_positive and fit_negative rows")
        _validate_worlds_and_masses(data, x, sel, require_weights=False)
        guilds = _int_row_vector(data["guild_ids"], len(x), "guild_ids")
        pos_g, neg_g = _indices(guilds, sel.fit_positive), _indices(guilds, sel.fit_negative)
        pos_x, neg_x = _indices(x, sel.fit_positive), _indices(x, sel.fit_negative)
        unique_g = sorted(set(pos_g.unique().tolist()) & set(neg_g.unique().tolist()))
        if len(unique_g) < 2 or set(unique_g) != (set(pos_g.unique().tolist()) | set(neg_g.unique().tolist())):
            raise ValueError("ran_intersection_svd requires >= 2 guilds inhabited in both fit_positive and fit_negative")
        q_forb = _resolve_q_forb(k, data, model, d, x.device, default_protect=True, w_u_top_cache=w_u_top_cache)
        rank_pg = k.get("subspace_rank_per_guild").uint() if ("subspace_rank_per_guild" in k.obj() and k.get("subspace_rank_per_guild").value is not None) else 8
        out_r = k.get("output_rank").uint() if ("output_rank" in k.obj() and k.get("output_rank").value is not None) else 1
        min_cos = _opt_number(k, "min_worst_guild_cos", 0.25)
        subspace, cosines, metrics = ran_intersection_svd(
            [pos_x[pos_g == gid] for gid in unique_g],
            [neg_x[neg_g == gid] for gid in unique_g],
            q_forb,
            subspace_rank_per_guild=rank_pg,
            output_rank=out_r,
            min_worst_guild_cos=min_cos,
        )
        if sel.guard_positive and sel.guard_negative:
            gp_g, gn_g = _indices(guilds, sel.guard_positive), _indices(guilds, sel.guard_negative)
            gp_x, gn_x = _indices(x, sel.guard_positive).double(), _indices(x, sel.guard_negative).double()
            top_v = subspace[0].double()
            g_scores = []
            for gid in sorted(set(gp_g.unique().tolist()) & set(gn_g.unique().tolist())):
                diff_g = gp_x[gp_g == gid].mean(0) - gn_x[gn_g == gid].mean(0)
                dn = float(diff_g.norm().item())
                if dn > 1e-12:
                    g_scores.append(float(((diff_g / dn) @ top_v).item()))
            if g_scores:
                metrics["guard_worst_guild_cosine"] = min(g_scores)
        return {"dark_subspace": subspace, "guild_cosines": cosines}, metrics
    if kind == "skew_judo_2slot":
        from .fisher.prosthetics import skew_judo_2slot

        _roles(
            data,
            {"activations", "residuals", "u_protector", "v_scout", "world_ids", "row_weights"},
            {"w_u_top_basis", "same_mode_fit_siblings", "q_preserve_gate"},
        )
        k = stage.kernel
        members(
            k,
            {"kind", "angle_rad"},
            {"slots", "g_pos", "g_neg", "max_l2_leak", "gate_softcap", "up_softcap", "protect_w_u_top"},
        )
        if "slots" in k.obj() and k.get("slots").value is not None and k.get("slots").uint() != 2:
            k.get("slots").fail("skew_judo_2slot requires slots == 2")
        x = _matrix(data["activations"], "activations")
        d = int(x.shape[1])
        res = _matrix(data["residuals"], "residuals", d)
        if res.shape != x.shape:
            raise ValueError("misaligned residuals and activations")
        sel = stage.selectors
        if not sel.fit_positive:
            raise ValueError("skew_judo_2slot lacks a positive fit row")
        _, _, fit_mass, within = _validate_worlds_and_masses(data, x, sel, require_weights=True)
        q_forb = _resolve_q_forb(k, data, model, d, x.device, default_protect=True, w_u_top_cache=w_u_top_cache)
        g_cap, u_cap = _resolve_softcaps(k, model)
        wg, wu, wd, k_metrics = skew_judo_2slot(
            _indices(x, sel.fit_positive),
            _indices(res, sel.fit_positive),
            _indices(x, sel.fit_negative),
            _indices(x, sel.fit_background),
            _target_direction_f64(data["u_protector"], d),
            _target_direction_f64(data["v_scout"], d),
            angle_rad=float(k.get("angle_rad").number()),
            q_forb=q_forb,
            q_preserve_gate=data.get("q_preserve_gate"),
            within_blocks=within,
            within_mass=fit_mass.get("within_mass"),
            pos_mass=fit_mass.get("positive_mass"),
            neg_mass=fit_mass.get("negative_mass"),
            bg_mass=fit_mass.get("background_mass"),
            g_pos=_opt_number(k, "g_pos", 4.2),
            g_neg=_opt_number(k, "g_neg", -8.2),
            max_l2_leak=_opt_number(k, "max_l2_leak", 0.25),
            gate_softcap=g_cap,
            up_softcap=u_cap,
        )
        out = {"gate": wg, "up": wu, "down": wd}
        return out, {**_slot_metrics(x, sel, out, g_cap, u_cap), **k_metrics}
    if kind == "heterodyne_2port":
        from .fisher.prosthetics import heterodyne_2port

        _roles(
            data,
            {"activations", "port_ab_mask", "residuals", "target", "world_ids", "row_weights"},
            {"w_u_top_basis", "q_preserve_gate"},
        )
        k = stage.kernel
        members(
            k,
            {"kind", "slots", "angle_rad"},
            {"g_pos", "g_neg", "max_l2_leak", "gate_softcap", "up_softcap", "protect_w_u_top"},
        )
        if k.get("slots").uint() != 2:
            k.get("slots").fail("heterodyne_2port requires slots == 2")
        x = _matrix(data["activations"], "activations")
        d = int(x.shape[1])
        res = _matrix(data["residuals"], "residuals", d)
        if res.shape != x.shape:
            raise ValueError("misaligned residuals and activations")
        ab_mask = _int_row_vector(data["port_ab_mask"], len(x), "port_ab_mask")
        if ((ab_mask < 0) | (ab_mask > 3)).any():
            raise ValueError("port_ab_mask entries must lie in 0b00..0b11 (0..3)")
        sel = stage.selectors
        _, masses, _, _ = _validate_worlds_and_masses(data, x, sel, require_weights=True)
        fit_idx = sorted(set(sel.fit_positive) | set(sel.fit_negative) | set(sel.fit_background))
        if not fit_idx:
            raise ValueError("heterodyne_2port lacks fit rows")
        fit_t = torch.tensor(fit_idx, dtype=torch.long, device=x.device)
        m_fit = ab_mask.index_select(0, fit_t)
        ab_idx = fit_t[m_fit == 3]
        a0_idx = fit_t[m_fit == 2]
        b0_idx = fit_t[m_fit == 1]
        n0_idx = fit_t[m_fit == 0]
        if ab_idx.numel() == 0:
            raise ValueError("heterodyne_2port lacks 0b11 coincident positive fit rows")
        q_forb = _resolve_q_forb(k, data, model, d, x.device, default_protect=True, w_u_top_cache=w_u_top_cache)
        g_cap, u_cap = _resolve_softcaps(k, model)
        wg, wu, wd, k_metrics = heterodyne_2port(
            x.index_select(0, ab_idx),
            x.index_select(0, a0_idx),
            x.index_select(0, b0_idx),
            x.index_select(0, n0_idx),
            res.index_select(0, ab_idx),
            _target_direction_f64(data["target"], d),
            angle_rad=float(k.get("angle_rad").number()),
            q_forb=q_forb,
            q_preserve_gate=data.get("q_preserve_gate"),
            pos_mass=masses.index_select(0, ab_idx) if masses is not None else None,
            a_only_mass=masses.index_select(0, a0_idx) if (masses is not None and a0_idx.numel()) else None,
            b_only_mass=masses.index_select(0, b0_idx) if (masses is not None and b0_idx.numel()) else None,
            neither_mass=masses.index_select(0, n0_idx) if (masses is not None and n0_idx.numel()) else None,
            g_pos=_opt_number(k, "g_pos", 4.2),
            g_neg=_opt_number(k, "g_neg", -8.6),
            max_l2_leak=_opt_number(k, "max_l2_leak", 0.25),
            gate_softcap=g_cap,
            up_softcap=u_cap,
        )
        out = {"gate": wg, "up": wu, "down": wd}
        return out, {**_slot_metrics(x, sel, out, g_cap, u_cap), **k_metrics}
    if kind == "micro_probe":
        from .stage_forward.micro_probe import execute_micro_probe_vram, parse_micro_probe_spec

        _roles(data, set())
        k = stage.kernel
        members(k, {"kind", "probe"}, {"export_coefficients"})
        spec = parse_micro_probe_spec(k.get("probe"))
        device = next(model.parameters()).device if model is not None else torch.device("cpu")
        raw_out, metrics = execute_micro_probe_vram(model, spec, device=device, cached_w_u_top=w_u_top_cache)
        prefix = spec["output_prefix"]
        mapped = {}
        for role in stage.outputs:
            cand = role if role in raw_out else f"{prefix}.{role}"
            if cand not in raw_out:
                raise ValueError(f"micro_probe did not produce requested output role {role!r} (available: {sorted(raw_out)})")
            mapped[role] = raw_out[cand]
        return mapped, metrics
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
        from .fisher.induction import eval_swiglu_gated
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
                "ddl_residuals",
                "query_residuals",
                "decoy_residuals",
            },
        )
        members(stage.kernel, {"kind", "rank", "gqa_layer", "copy_heads"}, {"gate_softcap", "up_softcap"})
        g_cap, u_cap = _resolve_softcaps(stage.kernel, model)
        ddl, query = data["ddl_positive"], data["query_positive"]
        decoys = _csr(data["decoys"], data["decoy_offsets"])
        if ddl.ndim != 2 or ddl.shape != query.shape or len(decoys) != ddl.shape[0]:
            raise ValueError("misaligned physical relational positives and decoy groups")
        rk, rq = data["ddl_residuals"], data["query_residuals"]
        if rk.shape != ddl.shape or rq.shape != query.shape or data["decoy_residuals"].shape != data["decoys"].shape:
            raise ValueError("misaligned physical gate inputs and GQA residuals")
        rd = _csr(data["decoy_residuals"], data["decoy_offsets"])
        pairs = [RelationalMatchPair(*rows) for rows in zip(ddl, query, decoys, rk, rq, rd)]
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
            stage.kernel.get("gqa_layer").uint(),
            positive,
            _indices(ddl_off, sel.fit_negative),
            _indices(query_off, sel.fit_negative),
            _indices(bg, sel.fit_background),
            v_forb_basis=data["forbidden"],
            rank_r=stage.kernel.get("rank").uint(),
            guard_pairs=held,
            requested_heads=tuple(v.uint() for v in stage.kernel.get("copy_heads").items()),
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
                "fit_max_on_write_ratio",
                "fit_median_on_write_ratio",
                "mean_matched_vs_decoy_margin_before",
                "mean_matched_vs_decoy_margin_after",
            )
        }
        if result.guard_margins is not None:
            metrics["guard_margin_before"], metrics["guard_margin_after"] = result.guard_margins
            metrics["guard_max_on_write_ratio"] = result.guard_max_on_write_ratio
            metrics["guard_median_on_write_ratio"] = result.guard_median_on_write_ratio
        if result.q_gate_off_head_leak_max is not None:
            metrics["q_gate_off_head_leak_max"] = result.q_gate_off_head_leak_max
        for label, rows, coef in (("key", ddl_off, result.key), ("query", query_off, result.query)):
            controls = torch.cat((_indices(rows, sel.guard_negative), _indices(bg, sel.guard_background))).to(
                torch.bfloat16
            )
            if len(controls):
                act = eval_swiglu_gated(
                    (controls @ coef.gate.bfloat16().T).float(),
                    (controls @ coef.up.bfloat16().T).float(),
                    gate_softcap=g_cap,
                    up_softcap=u_cap,
                ).to(torch.bfloat16)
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
