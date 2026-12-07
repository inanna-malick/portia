"""Resolve readout vectors and fit induction ledges and payload diodes."""
from __future__ import annotations

from .. import fisher as _pkg
from portia_schemas.capture_and_plan import partition_observed_starters
from portia_schemas.sql_modes import MODE_WIRE

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _extract_anti_echo_block(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if model is not None:
        layers = _pkg._get_layers(model)
        if dst_layer + 1 < len(layers):
            nxt = layers[dst_layer + 1]
            dev = next(model.parameters()).device
            p_scale = _pkg._get_norm_multiplier(
                nxt.post_attention_layernorm, d, dev, model=model
            ).float().cpu()
            wg = nxt.mlp.gate_proj.weight.detach().float().cpu()
            wu = nxt.mlp.up_proj.weight.detach().float().cpu()
            wd_cols = nxt.mlp.down_proj.weight.detach().float().cpu().T.contiguous()
            return p_scale, wg, wu, wd_cols

    geom = meta.get("compiler_weight_geometry") or {}
    ae = geom.get("downstream_mlp_anti_echo")
    if not ae:
        return None
    p_raw = ae.get("post_attn_norm_weight")
    if not p_raw or len(p_raw) != d:
        return None
    conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    p_scale = _pkg._scale_raw_norm_weight(p_raw, d, conv)

    wg_t = tensors.get("geometry.downstream_mlp_anti_echo.w_gate")
    wu_t = tensors.get("geometry.downstream_mlp_anti_echo.w_up")
    wd_t = tensors.get("geometry.downstream_mlp_anti_echo.w_down")
    if wg_t is None and ae.get("w_gate"):
        wg_t = _pkg.torch.tensor(ae["w_gate"], dtype=_pkg.torch.float32)
        wu_t = _pkg.torch.tensor(ae["w_up"], dtype=_pkg.torch.float32)
        wd_t = _pkg.torch.tensor(ae["w_down"], dtype=_pkg.torch.float32)
    if wg_t is None or wu_t is None or wd_t is None:
        return None
    wg = wg_t.float()
    wu = wu_t.float()
    wd_cols = wd_t.float().T.contiguous() if wd_t.shape[0] == d else wd_t.float()
    return p_scale, wg, wu, wd_cols


@torch.no_grad()
def project_out_downstream_anti_echo(
    u_raw: torch.Tensor,
    pos_residuals: Optional[torch.Tensor],
    anti_echo_block: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    step_frac: float = 0.28,
    max_suppressors: int = 24,
    passes: int = 2,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    u_cur = u_raw / u_raw.norm().clamp_min(1e-8)
    if anti_echo_block is None or pos_residuals is None or pos_residuals.shape[0] == 0:
        return u_cur

    p_scale, wg, wu, wd_cols = anti_echo_block
    if pos_residuals.shape[0] > 64:
        step_s = max(1, pos_residuals.shape[0] // 64)
        H0 = pos_residuals[::step_s][:64].float()
    else:
        H0 = pos_residuals.float()

    def _rmsnorm(H: torch.Tensor) -> torch.Tensor:
        rms = H.pow(2).mean(dim=-1, keepdim=True).add(float(rms_norm_eps)).sqrt()
        return (H / rms) * p_scale.unsqueeze(0)

    X0 = _rmsnorm(H0)
    A0 = _pkg.F.silu(X0 @ wg.T) * (X0 @ wu.T)
    h_rad = H0.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    accumulated_rows: List[torch.Tensor] = []
    for _ in range(max(1, passes)):
        down_dot_u = wd_cols @ u_cur
        H1 = H0 + (step_frac * h_rad) * u_cur.unsqueeze(0)
        X1 = _rmsnorm(H1)
        A1 = _pkg.F.silu(X1 @ wg.T) * (X1 @ wu.T)
        secant_scores = ((A1 - A0) * down_dot_u.unsqueeze(0)).mean(dim=0)
        bad_mask = secant_scores < -1e-5
        if not bool(bad_mask.any().item()):
            break
        _, bad_idx = _pkg.torch.topk(-secant_scores, k=min(max_suppressors, int(bad_mask.sum().item())))
        for idx_m in bad_idx.tolist():
            accumulated_rows.append(wg[idx_m] * p_scale)
            accumulated_rows.append(wu[idx_m] * p_scale)
        M_sup = _pkg.torch.stack(accumulated_rows, dim=0).double()
        _, S_svd, Vh_svd = _pkg.torch.linalg.svd(M_sup, full_matrices=False)
        keep = S_svd > (1e-4 * float(S_svd[0].item()) if S_svd.numel() > 0 else 1e-4)
        Q_anti = Vh_svd[keep].float()
        u_proj = u_cur - Q_anti.T @ (Q_anti @ u_cur)
        if float(u_proj.norm().item()) < 0.18:
            break
        u_cur = u_proj / u_proj.norm().clamp_min(1e-8)

    return u_cur


def resolve_obligation_readout_unit(
    ob: Dict[str, Any],
    geom: Dict[str, Any],
    mode_readout_mixes: Dict[str, Any],
    *,
    traj_ids: Optional[Sequence[int]] = None,
    fit_trajs: Optional[set[int]] = None,
    meta: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    named = geom["named_token_unembeddings"]
    d_dim = len(geom.get("norm_weight") or next(iter(named.values())))
    norm_w = _pkg._resolve_final_norm_scale(geom, d_dim, meta=meta, model=model)
    conv_ro, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)

    def _eff_vec(key: str) -> torch.Tensor:
        return _pkg.torch.tensor(named[key], dtype=_pkg.torch.float32) * norm_w

    if ob.get("v_target"):
        v = _pkg.torch.tensor(ob["v_target"], dtype=_pkg.torch.float32)
        return v / v.norm().clamp_min(1e-8)

    rc = ob.get("readout_contrast")
    if rc is not None:
        promote = [int(tid) for tid in rc["promote_token_ids"]]
        if not promote:
            raise ValueError(f"Obligation {ob.get('obligation_id')!r} has no promote token IDs")
        comp_by_row = ob.get("competitor_by_row")
        if comp_by_row is None:
            comp_by_row = rc.get("competitor_by_row")
        if comp_by_row:
            negative_counts = _pkg.Counter(
                int(tok)
                for row_idx, tok in comp_by_row.items()
                if (
                    fit_trajs is None
                    or (
                        traj_ids is not None
                        and 0 <= int(row_idx) < len(traj_ids)
                        and traj_ids[int(row_idx)] in fit_trajs
                    )
                )
            )
        else:
            negative_counts = _pkg.Counter(int(tid) for tid in (rc.get("suppress_token_ids") or []))

        required = set(promote).union(negative_counts)
        live_head = None
        if model is not None:
            try:
                live_head, _ = _pkg._get_unembedding_and_final_norm(model)
            except AttributeError:
                pass
        if live_head is not None:
            vocab_size = live_head.shape[0]
            invalid = sorted(tid for tid in required if not 0 <= tid < vocab_size)
            if invalid:
                raise ValueError(f"Obligation {ob.get('obligation_id')!r}: out-of-bounds token IDs {invalid} (vocab_size={vocab_size})")
        else:
            missing = sorted(tid for tid in required if tid < 0 or str(tid) not in named)
            if missing:
                raise ValueError(f"Obligation {ob.get('obligation_id')!r}: missing unembedding token IDs {missing}")

        def token_vec(tid):
            if str(tid) in named:
                return _eff_vec(str(tid))
            return live_head[tid].detach().float().cpu() * norm_w

        v_pos = _pkg.torch.stack([token_vec(tid) for tid in promote]).mean(dim=0)
        total = sum(negative_counts.values())
        v_neg = sum((cnt / total) * token_vec(tid) for tid, cnt in negative_counts.items()) if total else _pkg.torch.zeros_like(v_pos)
        sw = float(rc.get("suppress_weight", 0.6))
        diff = v_pos - sw * v_neg
        return diff.float().cpu() / diff.float().cpu().norm().clamp_min(1e-8)

    mode = ob.get("expected_mode")
    if mode in MODE_WIRE:
        v_pos = _eff_vec(MODE_WIRE[mode])
        mix_spec = mode_readout_mixes.get(str(mode)) or {}
        explicit_w: Dict[str, float] = mix_spec.get("explicit_neg_weights") or {}
        rest_w = float(mix_spec.get("rest_weight", 1.0))
        v_neg = _pkg.torch.zeros_like(v_pos)
        for neg_m, w_val in explicit_w.items():
            if neg_m in MODE_WIRE and MODE_WIRE[neg_m] in named:
                v_neg = v_neg + float(w_val) * _pkg.F.normalize(_eff_vec(MODE_WIRE[neg_m]), dim=0) * _eff_vec(MODE_WIRE[neg_m]).norm()
        other_rest = [
            _eff_vec(k)
            for m, k in MODE_WIRE.items()
            if m != mode and m not in explicit_w and k in named
        ]
        if other_rest and rest_w > 0.0:
            v_neg = v_neg + rest_w * _pkg.torch.stack(other_rest, dim=0).mean(dim=0)
        diff = v_pos - v_neg
        return diff.float().cpu() / diff.float().cpu().norm().clamp_min(1e-8)

    raise ValueError(f"Cannot resolve readout vector for obligation {ob.get('obligation_id')!r}")


def eval_swiglu_gated(
    gate_pre: torch.Tensor,
    up_pre: torch.Tensor,
    *,
    gate_softcap: Optional[float] = None,
    up_softcap: Optional[float] = None,
) -> torch.Tensor:
    """Evaluate standard `SiLU(g) * u` or softcapped `(cap_g * tanh(g / cap_g)) * sigmoid(g) * (cap_u * tanh(u / cap_u))`."""
    if gate_softcap is not None and float(gate_softcap) > 0.0:
        cap_g = float(gate_softcap)
        g_act = (cap_g * torch.tanh(gate_pre / cap_g)) * torch.sigmoid(gate_pre)
    else:
        g_act = _pkg.F.silu(gate_pre)
    if up_softcap is not None and float(up_softcap) > 0.0:
        cap_u = float(up_softcap)
        u_act = cap_u * torch.tanh(up_pre / cap_u)
    else:
        u_act = up_pre
    return g_act * u_act


def _fit_clamped_carrier(
    x_pos_d: torch.Tensor,
    y_target_d: torch.Tensor,
    x_off_d: torch.Tensor,
    pos_mass_d: torch.Tensor,
    *,
    lam: float = 32.0,
    off_cap_abs: float = 0.018,
    q_orth: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fit linear carrier `w_up` matching `x_pos @ w_up ≈ y_target` while clamping `|x_off @ w_up| <= 0.02`."""
    from .subcones import _project_out_f64

    n_p, d = int(x_pos_d.shape[0]), int(x_pos_d.shape[1])
    dev = x_pos_d.device
    row_e = max(1.0, float((pos_mass_d @ x_pos_d.square().sum(dim=-1)).item()) / float(max(1, d)))
    g_base = (lam * row_e) * torch.eye(d, dtype=torch.float64, device=dev)
    if n_p > 1:
        xc = x_pos_d - (pos_mass_d @ x_pos_d)
        g_base = g_base + 24.0 * ((xc.T * pos_mass_d) @ xc)
    g_pos = 220.0 * ((x_pos_d.T * pos_mass_d) @ x_pos_d)
    rhs = 220.0 * (x_pos_d.T @ (pos_mass_d * y_target_d))

    n_off = int(x_off_d.shape[0])
    w_off = (
        torch.full((n_off,), 320.0 / float(max(1, n_off)), dtype=torch.float64, device=dev)
        if n_off > 0
        else None
    )
    w_off_max = (w_off * 1600.0).clamp_min(180.0) if w_off is not None else None

    wu = torch.zeros(d, dtype=torch.float64, device=dev)
    g_cur = g_base + g_pos
    for step in range(8):
        g_cur = g_base + g_pos
        if w_off is not None and n_off > 0:
            g_cur = g_cur + (x_off_d.T * w_off.unsqueeze(0)) @ x_off_d
        wu = torch.linalg.solve(g_cur, rhs)
        if q_orth is not None and q_orth.numel() > 0:
            wu = _project_out_f64(wu, q_orth)
        if step < 7 and w_off is not None and w_off_max is not None and n_off > 0:
            bad = (x_off_d @ wu).abs() > off_cap_abs
            if not bool(bad.any().item()):
                break
            w_off = torch.where(bad, torch.minimum(w_off * 4.2, w_off_max), w_off)

    if n_off > 0:
        pos_mean_dir = pos_mass_d @ x_pos_d
        target_mean = float((pos_mass_d @ y_target_d).item())
        active_rows: List[torch.Tensor] = []
        for _ in range(4):
            err = (x_off_d @ wu).abs()
            bad_idx = (err > off_cap_abs).nonzero(as_tuple=False).reshape(-1)
            if bad_idx.numel() == 0:
                break
            top_bad = bad_idx[err[bad_idx].topk(min(12, int(bad_idx.numel()))).indices]
            for r_i in top_bad.tolist():
                active_rows.append(x_off_d[r_i])
            c_rows = [pos_mean_dir, *active_rows[:36]]
            if q_orth is not None and q_orth.numel() > 0:
                c_rows.extend(q_orth[k] for k in range(int(q_orth.shape[0])))
            c_mat = torch.stack(c_rows, dim=0)
            dual = torch.linalg.solve(g_cur, c_mat.T)
            res_c = c_mat @ wu
            res_c[0] = float((pos_mean_dir @ wu).item()) - target_mean
            cand = wu - dual @ (torch.linalg.pinv(c_mat @ dual, hermitian=True) @ res_c)
            if q_orth is not None and q_orth.numel() > 0:
                cand = _project_out_f64(cand, q_orth)
            if float((x_off_d @ cand).abs().max().item()) <= float(err.max().item()) + 1e-7:
                wu = cand
            else:
                break
    return wu


def _chord_vector_in_nullspace(
    pos_residuals: torch.Tensor,
    d_target: torch.Tensor,
    angle_rad: float,
    *,
    pos_mass: Optional[torch.Tensor] = None,
    q_forb: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build exact `SO(d)` chord vector `r_eff*(cos θ_eff - 1)*h_hat + r_eff*sin θ_eff*v_hat` in `ker(q_forb)`."""
    import math
    from .subcones import _project_out_f64, _row_mass, construct_stiefel_chordal_frame

    d = int(pos_residuals.shape[1])
    if q_forb is not None and q_forb.numel() > 0 and d - int(q_forb.shape[0]) >= 2:
        try:
            frame = construct_stiefel_chordal_frame(
                pos_residuals, d_target, angle_rad, positive_mass=pos_mass, w_u_top_basis=q_forb
            )
            down2 = frame.scaled_down(mean_act_rad=1.0, mean_signed_act_tan=1.0, forbidden_basis=None)
            return down2[0].double() + down2[1].double()
        except ValueError:
            pass
    elif q_forb is None or q_forb.numel() == 0:
        frame = construct_stiefel_chordal_frame(
            pos_residuals, d_target, angle_rad, positive_mass=pos_mass, w_u_top_basis=None
        )
        down2 = frame.scaled_down(mean_act_rad=1.0, mean_signed_act_tan=1.0, forbidden_basis=None)
        return down2[0].double() + down2[1].double()

    res_d = pos_residuals.double()
    mp = _row_mass(res_d, pos_mass)
    mean_h = mp @ res_d
    rad = max(1e-6, float(mean_h.norm().item()))
    v_clean = _project_out_f64(d_target.reshape(-1).double(), q_forb)
    v_norm = float(v_clean.norm().item())
    if v_norm <= 1e-12:
        raise ValueError("physical target direction vanishes inside ker(W_U_top)")
    return (v_clean / v_norm) * (rad * math.tan(angle_rad))


@_pkg.jaxtyped
@torch.no_grad()
def nullsafe_deficit_pedal(
    x_pos: _pkg.Float[torch.Tensor, "n_pos d"],
    y_margin: _pkg.Float[torch.Tensor, "n_pos"],
    x_neg: _pkg.Float[torch.Tensor, "n_neg d"],
    x_bg: _pkg.Float[torch.Tensor, "n_bg d"],
    pos_residuals: _pkg.Float[torch.Tensor, "n_pos d"],
    d_target: _pkg.Float[torch.Tensor, "d"],
    *,
    angle_rad: float,
    tau: float,
    delta_sat: float,
    b_carrier: Optional[_pkg.Float[torch.Tensor, "d"]] = None,
    q_forb: Optional[_pkg.Float[torch.Tensor, "k_forb d"]] = None,
    q_preserve_gate: Optional[_pkg.Float[torch.Tensor, "k_pres d"]] = None,
    same_mode_siblings: Optional[_pkg.Float[torch.Tensor, "n_sib d"]] = None,
    within_blocks: Optional[Sequence[torch.Tensor]] = None,
    within_mass: Optional[Sequence[torch.Tensor]] = None,
    pos_mass: Optional[_pkg.Float[torch.Tensor, "n_pos"]] = None,
    neg_mass: Optional[_pkg.Float[torch.Tensor, "n_neg"]] = None,
    bg_mass: Optional[_pkg.Float[torch.Tensor, "n_bg"]] = None,
    k_steep: float = 32.0,
    g_pos: float = 4.2,
    g_neg: float = -8.4,
    max_l2_leak: float = 0.25,
    gate_softcap: Optional[float] = None,
    up_softcap: Optional[float] = None,
) -> Tuple[
    _pkg.Float[torch.Tensor, "2 d"],
    _pkg.Float[torch.Tensor, "2 d"],
    _pkg.Float[torch.Tensor, "2 d"],
    Dict[str, float],
]:
    """Synthesize self-clamping 2-hinge deficit pedal (`δ_m = τ·b - m`) onto standard `[2, d]` 2-slot wire."""
    import math
    from .subcones import (
        _orthonormal_basis_f64,
        _polish_f32_nullspace,
        _row_mass,
        _solve_soc_quadratic,
        solve_fisher_reverse_bias_slot_pair,
    )

    if x_pos.ndim != 2 or int(x_pos.shape[0]) == 0:
        raise ValueError("nullsafe_deficit_pedal requires non-empty 2D x_pos")
    n_pos, d = int(x_pos.shape[0]), int(x_pos.shape[1])
    if int(y_margin.numel()) != n_pos:
        raise ValueError(f"native_margins length ({y_margin.numel()}) != positive rows ({n_pos})")
    if not (math.isfinite(tau) and math.isfinite(delta_sat) and delta_sat > 0.0):
        raise ValueError(f"invalid tau={tau} or delta_sat={delta_sat}")
    if not (math.isfinite(angle_rad) and 0.0 < angle_rad < math.pi / 2.0):
        raise ValueError(f"angle_rad must lie in (0, pi/2), got {angle_rad}")

    dev = x_pos.device
    has_gate_cap = gate_softcap is not None and float(gate_softcap) > 0.0
    eff_k = float(k_steep)
    q_forb_d = (
        _orthonormal_basis_f64(q_forb, d, "w_u_top_basis").to(device=dev)
        if (q_forb is not None and q_forb.numel() > 0)
        else torch.zeros((0, d), dtype=torch.float64, device=dev)
    )
    q_soc = (
        _orthonormal_basis_f64(q_preserve_gate, d, "q_preserve_gate").to(device=dev)
        if (q_preserve_gate is not None and q_preserve_gate.numel() > 0)
        else q_forb_d
    )
    has_soc = int(q_soc.shape[0]) > 0
    eps_soc = float(max_l2_leak)

    has_sibs = same_mode_siblings is not None and int(same_mode_siblings.shape[0]) > 0
    neg_ceil = -6.0 if float(g_neg) <= -6.0 else min(-0.5, float(g_neg))
    gate_band = (
        torch.tensor([neg_ceil, -0.15, float(g_pos) + 0.55, float(g_pos), float(g_neg)], dtype=torch.float64, device=dev)
        if has_sibs
        else None
    )
    negs_list = [x_neg] if int(x_neg.shape[0]) > 0 else []
    wg_f, wu_f = solve_fisher_reverse_bias_slot_pair(
        x_pos,
        negs_list,
        x_bg,
        list(within_blocks) if within_blocks is not None else [x_pos],
        g_pos=float(g_pos),
        g_neg=float(g_neg),
        u_pos=1.0,
        positive_mass=pos_mass,
        negative_mass=neg_mass if negs_list else None,
        background_mass=bg_mass if int(x_bg.shape[0]) > 0 else None,
        within_mass=within_mass,
        physical_gate_band=gate_band,
        same_mode_fit_siblings=same_mode_siblings if has_sibs else None,
        q_preserve_gate=q_soc if has_soc else None,
        max_l2_leak=eps_soc if has_soc else None,
        neg_up_target=0.0,
        active_only_pinv=True,
    )

    xp_d = x_pos.to(device=dev, dtype=torch.float64)
    y_d = y_margin.to(device=dev, dtype=torch.float64).reshape(-1)
    mp = _row_mass(xp_d, pos_mass)
    off_parts = [t.to(device=dev, dtype=torch.float64) for t in (x_neg, x_bg) if int(t.shape[0]) > 0]
    x_off_d = torch.cat(off_parts, dim=0) if off_parts else xp_d[:0]
    b_d = (b_carrier if b_carrier is not None else wu_f).to(device=dev, dtype=torch.float64).reshape(-1)
    b_mean = float((mp @ (xp_d @ b_d)).item())
    if abs(b_mean) > 1e-4 and b_mean < 0.0:
        b_d, b_mean = -b_d, -b_mean
    b_d = b_d * (1.0 / b_mean) if (1e-4 < b_mean < 0.8) else b_d
    r_pos = (xp_d @ b_d).clamp_min(0.25)
    q_m = None
    if has_gate_cap and n_pos > 1:
        m_cov = (xp_d - (mp @ xp_d)).T @ (mp * (y_d - float((mp @ y_d).item())))
        mu_u = (mp @ xp_d) / (mp @ xp_d).norm().clamp_min(1e-12)
        if float(m_cov.norm().item()) > 1e-6 and abs(float(((m_cov / m_cov.norm()) @ mu_u).item())) < 0.92:
            q_m = (m_cov / m_cov.norm()).unsqueeze(0)
    c_vec = _fit_clamped_carrier(xp_d, torch.ones_like(r_pos) if has_gate_cap else (1.0 / r_pos), x_off_d, mp, off_cap_abs=0.018, q_orth=q_m)
    up_scale = 1.0
    if int(x_off_d.shape[0]) > 0 and float((x_off_d @ c_vec.float().double()).abs().max().item()) > 0.02:
        up_scale = 0.0195 / float((x_off_d @ c_vec.float().double()).abs().max().item())
        c_vec = c_vec * up_scale

    row_e = float((mp @ xp_d.square().sum(dim=-1)).item())
    unit_boost = max(1.0, min(8.0, 4.0 / max(row_e, 0.1))) if (row_e < 2.0 and d >= 8) else 1.0
    w_pos_g = (900.0 if has_gate_cap else 180.0) * unit_boost
    w_off_g = 240.0 * unit_boost
    g_mat = (45.0 * max(1.0, row_e / max(1, d))) * torch.eye(d, dtype=torch.float64, device=dev) + w_pos_g * ((xp_d.T * mp) @ xp_d)
    if int(x_off_d.shape[0]) > 0:
        g_mat = g_mat + (w_off_g / float(x_off_d.shape[0])) * (x_off_d.T @ x_off_d)

    z_clamp = wg_f.to(device=dev, dtype=torch.float64) - float(g_pos) * b_d
    if int(x_off_d.shape[0]) > 0:
        bad_z = (x_off_d @ z_clamp) > -7.8
        if bool(bad_z.any().item()):
            c_bad = x_off_d[bad_z]
            d_bad = torch.full((int(c_bad.shape[0]),), -8.5, dtype=torch.float64, device=dev)
            gz = g_mat + 1e4 * (c_bad.T @ c_bad)
            rz = g_mat @ z_clamp + 1e4 * (c_bad.T @ d_bad)
            z_clamp = _solve_soc_quadratic(gz, rz, q_soc, 0.5 * eps_soc) if has_soc else torch.linalg.solve(gz, rz)

    if has_gate_cap:
        cap_g = float(gate_softcap)
        g_zero, g_sat = -8.6, max(float(g_pos), 2.15 * cap_g, 6.0)
        frac = ((float(tau) - y_d) / float(delta_sat)).clamp(-0.60, 1.80)
        t_g = (g_zero + frac * (g_sat - g_zero)) - (xp_d @ z_clamp)
        dg = _solve_soc_quadratic(g_mat, w_pos_g * (xp_d.T @ (mp * t_g)), q_soc, eps_soc) if has_soc else torch.linalg.solve(g_mat, w_pos_g * (xp_d.T @ (mp * t_g)))
        wg0_base = wg1_base = z_clamp + dg
        act_mask = y_d < float(tau)
        xp_lock, mp_lock = (xp_d[act_mask], mp[act_mask]) if bool(act_mask.any().item()) else (xp_d[:0], mp[:0])
        c_parts = [t for t in (x_off_d, xp_d[~act_mask]) if int(t.shape[0]) > 0]
        c_clamp = torch.cat(c_parts, dim=0) if c_parts else xp_d[:0]
    else:
        g_sat = float(g_pos)
        y_clamped = y_d.clamp(float(tau) - 1.60 * float(delta_sat), float(tau) + 0.50 * float(delta_sat))
        t_dm = (float(tau) - y_clamped) * r_pos - (float(delta_sat) / eff_k) * (xp_d @ z_clamp)
        rhs_dm = w_pos_g * (xp_d.T @ (mp * t_dm))
        delta_m = _solve_soc_quadratic(g_mat, rhs_dm, q_soc, eps_soc) if has_soc else torch.linalg.solve(g_mat, rhs_dm)
        slope = eff_k / float(delta_sat)
        wg0_base = z_clamp + slope * delta_m
        wg1_base = z_clamp + slope * (delta_m - float(delta_sat) * b_d)
        xp_lock, mp_lock, c_clamp = xp_d, mp, x_off_d

    wg0_d, wg1_d = wg0_base, wg1_base
    if int(c_clamp.shape[0]) > 0:
        base_hi = torch.maximum(c_clamp @ wg0_base, c_clamp @ wg1_base)
        active_hi = torch.zeros((int(c_clamp.shape[0]),), dtype=torch.bool, device=dev)
        lock_gram = 1e5 * ((xp_lock.T * mp_lock) @ xp_lock) if int(xp_lock.shape[0]) > 0 else 0.0
        for _ in range(6):
            newly_bad = torch.maximum(c_clamp @ wg0_d, c_clamp @ wg1_d) > -7.8
            if not bool(newly_bad.any().item()):
                break
            active_hi = active_hi | newly_bad
            c_hi = c_clamp[active_hi]
            g_pol = g_mat + lock_gram + 2.5e4 * (c_hi.T @ c_hi)
            rhs_pol = 2.5e4 * (c_hi.T @ (-8.4 - base_hi[active_hi]))
            dz = _solve_soc_quadratic(g_pol, rhs_pol, q_soc, eps_soc) if has_soc else torch.linalg.solve(g_pol, rhs_pol)
            wg0_d, wg1_d = wg0_base + dz, wg1_base + dz

    chord_d = _chord_vector_in_nullspace(
        pos_residuals.to(device=dev), d_target.to(device=dev), angle_rad, pos_mass=pos_mass, q_forb=q_forb_d
    )
    wu_row = c_vec.float()
    if has_gate_cap:
        wg_row = wg0_d.float()
        sat_mask = y_d <= (float(tau) - float(delta_sat))
        g_cal = (xp_d[sat_mask] @ wg_row.double()) if bool(sat_mask.any().item()) else torch.full((n_pos,), g_sat, dtype=torch.float64, device=dev)
        u_cal = (xp_d[sat_mask] if bool(sat_mask.any().item()) else xp_d) @ wu_row.double()
        m_cal = (mp[sat_mask] / mp[sat_mask].sum().clamp_min(1e-12)) if bool(sat_mask.any().item()) else mp
        sat_slot = float((m_cal @ eval_swiglu_gated(g_cal, u_cal, gate_softcap=gate_softcap, up_softcap=up_softcap)).item())
        if not math.isfinite(sat_slot) or sat_slot <= 1e-6:
            raise ValueError("nullsafe_deficit_pedal produced non-positive softcapped slot saturation")
        down_unit = chord_d / (2.0 * sat_slot)
        wd0 = _polish_f32_nullspace(down_unit, q_forb_d) if int(q_forb_d.shape[0]) > 0 else down_unit.float()
        wd1, w_gate = wd0.clone(), torch.stack([wg_row, wg_row], dim=0).contiguous()
    else:
        down_unit = chord_d / (eff_k * up_scale)
        wd0 = _polish_f32_nullspace(down_unit, q_forb_d) if int(q_forb_d.shape[0]) > 0 else down_unit.float()
        wd1 = _polish_f32_nullspace(-down_unit, q_forb_d) if int(q_forb_d.shape[0]) > 0 else (-down_unit).float()
        w_gate = torch.stack([wg0_d.float(), wg1_d.float()], dim=0).contiguous()
    w_up = wu_row.unsqueeze(0).repeat(2, 1).contiguous()
    w_down = torch.stack([wd0, wd1], dim=0).contiguous()

    off_gate_max = (
        float(torch.maximum(x_off_d @ w_gate[0].double(), x_off_d @ w_gate[1].double()).max().item())
        if int(x_off_d.shape[0]) > 0
        else -12.0
    )
    off_up_max = float((x_off_d @ w_up[0].double()).abs().max().item()) if int(x_off_d.shape[0]) > 0 else 0.0
    forb_leak = float((q_forb_d @ w_down.double().T).norm().item()) if int(q_forb_d.shape[0]) > 0 else 0.0
    return w_gate, w_up, w_down, {
        "fit_off_max_gate": off_gate_max,
        "fit_off_max_abs_up": off_up_max,
        "fit_forb_leak_frob": forb_leak,
    }


@_pkg.jaxtyped
@torch.no_grad()
def ov_cotangent_pullback(
    model: nn.Module,
    cotangent_dst: torch.Tensor,
    *,
    attn_layer: int,
    pre_attn_residuals: Optional[torch.Tensor] = None,
    heads: Optional[Sequence[int]] = None,
    include_residual_identity: bool = False,
    q_forb: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Pull back a downstream readout covector through `layers[attn_layer]` `W_O W_V` + `input_layernorm` Jacobian."""
    from ..transport.relational_bridge import _resolve_gqa_geometry
    from .subcones import _orthonormal_basis_f64, _polish_f32_nullspace, _project_out_f64

    if model is None:
        raise ValueError("ov_cotangent_pullback requires a loaded resident model")
    layers = _pkg._get_layers(model)
    if isinstance(attn_layer, bool) or not (0 <= int(attn_layer) < len(layers)):
        raise ValueError(f"attn_layer={attn_layer!r} out of range [0, {len(layers)})")
    block = layers[int(attn_layer)]

    if not isinstance(cotangent_dst, torch.Tensor) or not cotangent_dst.is_floating_point() or cotangent_dst.ndim not in (1, 2):
        raise ValueError("cotangent_dst must be a 1D [d] or 2D [N, d] floating-point tensor")
    is_1d = cotangent_dst.ndim == 1
    w_dst = cotangent_dst.unsqueeze(0).double() if is_1d else cotangent_dst.double()
    d = int(w_dst.shape[1])
    dev = w_dst.device

    attn = getattr(block, "self_attn", None)
    lin_attn = getattr(block, "linear_attn", None)
    if attn is not None:
        wv = attn.v_proj.weight.detach().to(device=dev, dtype=torch.float64)
        wo = attn.o_proj.weight.detach().to(device=dev, dtype=torch.float64)
        if int(wv.shape[1]) != d or int(wo.shape[0]) != d:
            raise ValueError("self_attn v_proj/o_proj width disagrees with cotangent_dst")
        hd, _ = _resolve_gqa_geometry(model, attn, int(wo.shape[1]))
        num_q_h, num_kv_h = int(wo.shape[1]) // hd, int(wv.shape[0]) // hd
        if num_q_h < num_kv_h or num_q_h % num_kv_h != 0:
            raise ValueError(f"invalid GQA head counts num_q_h={num_q_h}, num_kv_h={num_kv_h}")
        grp = num_q_h // num_kv_h
        sel_heads = tuple(range(num_q_h)) if not heads else tuple(int(h) for h in heads)
        if len(set(sel_heads)) != len(sel_heads) or any(not (0 <= h < num_q_h) for h in sel_heads):
            raise ValueError(f"invalid GQA head selection {sel_heads!r} for num_q_h={num_q_h}")
        # Pull back u -> sum_{h in sel_heads} W_{V, h//grp}^T W_{O, h}^T u
        ov_t = torch.zeros((d, d), dtype=torch.float64, device=dev)
        for h in sel_heads:
            wo_h = wo[:, h * hd : (h + 1) * hd]
            kv_h = h // grp
            wv_h = wv[kv_h * hd : (kv_h + 1) * hd, :]
            ov_t = ov_t + (wv_h.T @ wo_h.T)
        pulled_pre_norm = w_dst @ ov_t.T
        used_head_count = float(len(sel_heads))
    elif lin_attn is not None and hasattr(lin_attn, "out_proj"):
        out_w = lin_attn.out_proj.weight.detach().to(device=dev, dtype=torch.float64)
        v_dim = int(out_w.shape[1])
        if hasattr(lin_attn, "in_proj_qkvz"):
            qkvz = lin_attn.in_proj_qkvz.weight.detach().to(device=dev, dtype=torch.float64)
            qk_half = max(0, (int(qkvz.shape[0]) - 2 * v_dim) // 2)
            wv_lin = qkvz[2 * qk_half : 2 * qk_half + v_dim, :]
        elif hasattr(lin_attn, "in_proj_qkv"):
            qkv = lin_attn.in_proj_qkv.weight.detach().to(device=dev, dtype=torch.float64)
            if int(qkv.shape[0]) <= v_dim:
                raise ValueError(f"layer {attn_layer} linear_attn in_proj_qkv rows ({qkv.shape[0]}) <= v_dim ({v_dim})")
            wv_lin = qkv[-v_dim:, :]
        elif hasattr(lin_attn, "v_proj"):
            wv_lin = lin_attn.v_proj.weight.detach().to(device=dev, dtype=torch.float64)
        else:
            raise ValueError(f"layer {attn_layer} linear_attn exposes no value projection")
        if int(wv_lin.shape[1]) != d or int(out_w.shape[0]) != d:
            raise ValueError("linear_attn value/out_proj width disagrees with cotangent_dst")
        ov_t = wv_lin.T @ out_w.T
        pulled_pre_norm = w_dst @ ov_t.T
        used_head_count = 1.0
    else:
        raise ValueError(f"layer {attn_layer} exposes neither self_attn nor linear_attn")

    in_norm = getattr(block, "input_layernorm", None)
    if in_norm is not None:
        _, scale, eps = _pkg.inspect_hf_norm_spec(in_norm, d, dev, model=model)
        gamma = scale.to(device=dev, dtype=torch.float64)
    else:
        gamma, eps = torch.ones(d, dtype=torch.float64, device=dev), 1e-6

    if pre_attn_residuals is not None and pre_attn_residuals.numel() > 0:
        r_mat = pre_attn_residuals.to(device=dev, dtype=torch.float64)
        if r_mat.ndim != 2 or int(r_mat.shape[1]) != d:
            raise ValueError(f"pre_attn_residuals expected [N, {d}], got {tuple(r_mat.shape)}")
        inv_rms = torch.rsqrt(r_mat.square().mean(dim=-1, keepdim=True) + float(eps))
        if int(pulled_pre_norm.shape[0]) == 1 and int(r_mat.shape[0]) > 1:
            gu = pulled_pre_norm * gamma.unsqueeze(0)
            radial = ((r_mat * gu).sum(dim=-1, keepdim=True) / (float(d) * (r_mat.square().mean(dim=-1, keepdim=True) + float(eps)))) * r_mat
            pulled_rows = inv_rms * (gu - radial)
            pulled = pulled_rows.mean(dim=0, keepdim=True) if is_1d or int(w_dst.shape[0]) == 1 else pulled_rows
        else:
            if int(r_mat.shape[0]) != int(pulled_pre_norm.shape[0]):
                r_mean = r_mat.mean(dim=0, keepdim=True)
                inv_m = torch.rsqrt(r_mean.square().mean(dim=-1, keepdim=True) + float(eps))
                gu = pulled_pre_norm * gamma.unsqueeze(0)
                pulled = inv_m * (gu - ((r_mean * gu).sum(dim=-1, keepdim=True) / (float(d) * (r_mean.square().mean(dim=-1, keepdim=True) + float(eps)))) * r_mean)
            else:
                gu = pulled_pre_norm * gamma.unsqueeze(0)
                radial = ((r_mat * gu).sum(dim=-1, keepdim=True) / (float(d) * (r_mat.square().mean(dim=-1, keepdim=True) + float(eps)))) * r_mat
                pulled = inv_rms * (gu - radial)
    else:
        pulled = pulled_pre_norm * gamma.unsqueeze(0)

    if include_residual_identity:
        pulled = pulled + w_dst

    forb_leak = 0.0
    if q_forb is not None and q_forb.numel() > 0:
        q_act = _orthonormal_basis_f64(q_forb, d, "w_u_top_basis").to(device=dev)
        if int(q_act.shape[0]) > 0:
            polished_rows = []
            for r_i in range(int(pulled.shape[0])):
                p_clean = _project_out_f64(pulled[r_i], q_act)
                polished_rows.append(_polish_f32_nullspace(p_clean, q_act))
            out_f32 = torch.stack(polished_rows, dim=0)
            forb_leak = float((q_act @ out_f32.double().T).norm().item())
        else:
            out_f32 = pulled.float()
    else:
        out_f32 = pulled.float()

    pull_norm = float(out_f32.double().norm(dim=-1).mean().item())
    if pull_norm <= 1e-12:
        raise ValueError("ov_cotangent_pullback produced a degenerate zero cotangent")
    result = out_f32[0].contiguous() if (is_1d or (cotangent_dst.ndim == 2 and int(cotangent_dst.shape[0]) == 1 and int(out_f32.shape[0]) == 1 and is_1d)) else out_f32.contiguous()
    if not is_1d and int(cotangent_dst.shape[0]) == 1 and int(result.ndim) == 1:
        result = result.unsqueeze(0)
    return result, {
        "pulled_cotangent_mean_l2": pull_norm,
        "ov_selected_heads": used_head_count,
        "forb_leak_frob": forb_leak,
    }
