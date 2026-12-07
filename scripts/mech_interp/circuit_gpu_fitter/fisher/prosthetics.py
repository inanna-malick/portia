"""Checkpoint RMSNorm convention and layer/final norm scale helpers."""
from __future__ import annotations

from .. import fisher as _pkg

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _resolve_rmsnorm_convention_and_eps(
    meta: Optional[Dict[str, Any]] = None,
    geom: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> Tuple[str, float]:
    """Resolve `('direct_weight' | 'one_plus_offset', rms_norm_eps)` across `Qwen3` (`s = w`) and `Qwen3.5` (`s = 1 + w`)."""
    g = geom or ((meta or {}).get("compiler_weight_geometry") if isinstance(meta, dict) else None) or {}
    m = meta or {}
    prov_hello = ((m.get("provenance") or {}).get("measured_hello") or {}) if isinstance(m, dict) else {}

    eps_cand = (
        g.get("rms_norm_eps")
        or m.get("rms_norm_eps")
        or prov_hello.get("rms_norm_eps")
    )
    if model is not None:
        lm_layers = _pkg._get_layers(model)
        norm_ref = lm_layers[0].post_attention_layernorm if len(lm_layers) > 0 else None
        lang_cfg = _pkg._resolve_language_config(model)
        raw_norm_w = getattr(norm_ref, "weight", None)
        d_m = (
            int(raw_norm_w.numel())
            if isinstance(raw_norm_w, _pkg.torch.Tensor) and int(raw_norm_w.numel()) > 0
            else int(getattr(lang_cfg, "hidden_size", 0) or 1)
        )
        conv_m, _, eps_m = _pkg.inspect_hf_norm_spec(
            norm_ref,
            d_m,
            next(model.parameters()).device,
            model=model,
        )
        return conv_m, float(eps_cand) if isinstance(eps_cand, (int, float)) and float(eps_cand) > 0.0 else eps_m

    explicit_conv = (
        g.get("rmsnorm_convention")
        or m.get("rmsnorm_convention")
        or prov_hello.get("rmsnorm_convention")
    )
    if explicit_conv in ("direct_weight", "one_plus_offset"):
        conv = str(explicit_conv)
    else:
        fam_str = str(
            m.get("canonical_model_family")
            or m.get("model_family")
            or g.get("canonical_model_family")
            or g.get("model_family")
            or prov_hello.get("canonical_model_family")
            or prov_hello.get("model_family")
            or ""
        ).strip()
        fam_low = fam_str.lower()
        mt_str = str(m.get("model_type") or g.get("model_type") or prov_hello.get("hf_model_type") or "").strip().lower()
        if (
            mt_str in ("qwen3", "qwen3_text")
            or fam_low in ("qwen3", "qwen/qwen3")
            or fam_low.startswith("qwen/qwen3-")
            or fam_low.startswith("qwen3-")
        ):
            conv = "direct_weight"
        else:
            conv = "one_plus_offset"

    eps = float(eps_cand) if isinstance(eps_cand, (int, float)) and float(eps_cand) > 0.0 else 1e-6
    return conv, eps


def _scale_raw_norm_weight(raw_w: Sequence[float], d: int, convention: str) -> torch.Tensor:
    t_w = _pkg.torch.tensor(raw_w, dtype=_pkg.torch.float32)
    if convention == "direct_weight":
        return t_w
    return (1.0 + t_w).clamp_min(1e-4)


def _resolve_final_norm_scale(
    geom: Dict[str, Any],
    d: int,
    meta: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Resolve final RMSNorm scale (`s = w` on `Qwen3` `direct_weight`; `s = 1 + w` on `Qwen3.5` `one_plus_offset`)."""
    nw = geom.get("norm_weight")
    if nw and len(nw) == d:
        conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
        return _pkg._scale_raw_norm_weight(nw, d, conv)
    if model is not None:
        try:
            _, fn_w = _pkg._get_unembedding_and_final_norm(model)
            if int(fn_w.numel()) == d:
                return fn_w.detach().float().cpu()
        except (AttributeError, RuntimeError):
            pass
    return _pkg.torch.ones(d, dtype=_pkg.torch.float32)


@torch.no_grad()
def _resolve_gamma_dst(
    meta: Dict[str, Any],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if model is not None:
        layers = _pkg._get_layers(model)
        dev = next(model.parameters()).device
        return _pkg._get_norm_multiplier(
            layers[dst_layer].post_attention_layernorm, d, dev, model=model
        ).float().cpu()
    geom = meta.get("compiler_weight_geometry") or {}
    conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    target_ln_w = geom.get("target_post_attention_layernorm_weight")
    target_layer = _pkg._try_peek_sql_circuit_plan(meta.get("lowered_circuit_plan")).get("target_layer")
    if target_layer is None and meta.get("obligations"):
        target_layer = meta["obligations"][0].get("layer")
    if (
        target_ln_w
        and len(target_ln_w) == d
        and (target_layer is None or int(target_layer) == int(dst_layer))
    ):
        return _pkg._scale_raw_norm_weight(target_ln_w, d, conv)
    qk_map = geom.get("qk_layer_vectors") or {}
    for lk in (str(dst_layer), str(dst_layer + 1), str(dst_layer - 1)):
        ln_g = (qk_map.get(lk) or {}).get("ln_gamma")
        if ln_g and len(ln_g) == d:
            return _pkg._scale_raw_norm_weight(ln_g, d, conv)
    return _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)


@_pkg.jaxtyped
@torch.no_grad()
def ran_intersection_svd(
    guild_pos: Sequence[torch.Tensor],
    guild_neg: Sequence[torch.Tensor],
    w_u_top_basis: Optional[torch.Tensor],
    *,
    subspace_rank_per_guild: int = 8,
    output_rank: int = 1,
    min_worst_guild_cos: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute `RightKanExt` shared `ker(W_U_top)` principal intersection basis across `G >= 2` guilds."""
    from .subcones import _orthonormal_basis_f64, _polish_f32_nullspace, _project_out_f64

    n_guilds = len(guild_pos)
    if n_guilds < 2 or len(guild_neg) != n_guilds:
        raise ValueError(f"ran_intersection_svd requires >= 2 matched guild contrast sets, got {n_guilds}")
    if int(subspace_rank_per_guild) < 1 or int(output_rank) < 1:
        raise ValueError("subspace_rank_per_guild and output_rank must be positive integers")

    first = guild_pos[0]
    if first.ndim != 2 or int(first.shape[0]) == 0:
        raise ValueError("guild_pos[0] must be a non-empty 2D matrix")
    d = int(first.shape[1])
    dev = first.device
    q_forb = (
        _orthonormal_basis_f64(w_u_top_basis, d, "w_u_top_basis").to(device=dev)
        if (w_u_top_basis is not None and w_u_top_basis.numel() > 0)
        else torch.zeros((0, d), dtype=torch.float64, device=dev)
    )
    free_dim = d - int(q_forb.shape[0])
    if free_dim < int(output_rank):
        raise ValueError(f"free nullspace dimension ({free_dim}) < requested output_rank ({output_rank})")

    guild_means: List[torch.Tensor] = []
    guild_subspaces: List[torch.Tensor] = []
    for g_idx, (gp_raw, gn_raw) in enumerate(zip(guild_pos, guild_neg)):
        if gp_raw.ndim != 2 or gn_raw.ndim != 2 or int(gp_raw.shape[1]) != d or int(gn_raw.shape[1]) != d:
            raise ValueError(f"guild {g_idx} contrast matrices disagree with width d={d}")
        if int(gp_raw.shape[0]) == 0 or int(gn_raw.shape[0]) == 0:
            raise ValueError(f"guild {g_idx} lacks positive or negative rows")
        gp = gp_raw.to(device=dev, dtype=torch.float64)
        gn = gn_raw.to(device=dev, dtype=torch.float64)
        if int(gp.shape[0]) == int(gn.shape[0]):
            deltas = gp - gn
        else:
            deltas = gp - gn.mean(dim=0, keepdim=True)
        if int(q_forb.shape[0]) > 0:
            deltas = deltas - (deltas @ q_forb.T) @ q_forb
            deltas = deltas - (deltas @ q_forb.T) @ q_forb
        mu_g = deltas.mean(dim=0)
        mu_norm = float(mu_g.norm().item())
        if mu_norm <= 1e-12:
            raise ValueError(f"guild {g_idx} contrast vanishes inside ker(W_U_top)")
        mu_hat = mu_g / mu_norm
        guild_means.append(mu_hat)

        k_g = min(int(subspace_rank_per_guild), free_dim)
        basis_rows = [mu_hat]
        if k_g > 1 and int(deltas.shape[0]) > 1:
            rem = deltas - (deltas @ mu_hat).unsqueeze(1) * mu_hat.unsqueeze(0)
            _, s_rem, vh_rem = torch.linalg.svd(rem, full_matrices=False)
            if s_rem.numel() > 0 and float(s_rem[0].item()) > 1e-10:
                keep_r = vh_rem[s_rem > (1e-8 * float(s_rem[0].item()))][: k_g - 1]
                for r_i in range(int(keep_r.shape[0])):
                    v_r = _project_out_f64(keep_r[r_i], q_forb)
                    for prev in basis_rows:
                        v_r = v_r - (prev @ v_r) * prev
                    vn = float(v_r.norm().item())
                    if vn > 1e-9:
                        basis_rows.append(v_r / vn)
        guild_subspaces.append(torch.stack(basis_rows, dim=0))

    # Thin SVD of (1/sqrt(G)) * stack(U_1..U_G) computes exact top eigenvectors of (1/G) sum_g P_g in O((G*k)^2 d).
    stacked = torch.cat(guild_subspaces, dim=0) / (float(n_guilds) ** 0.5)
    _, s_int, vh_int = torch.linalg.svd(stacked, full_matrices=False)
    if int(vh_int.shape[0]) < int(output_rank):
        raise ValueError(f"joint guild subspace rank ({vh_int.shape[0]}) < requested output_rank ({output_rank})")

    means_mat = torch.stack(guild_means, dim=0)  # [G, d]
    clean_axes: List[torch.Tensor] = []
    for r_i in range(int(output_rank)):
        axis = _project_out_f64(vh_int[r_i], q_forb)
        for prev in clean_axes:
            axis = axis - (prev @ axis) * prev
        an = float(axis.norm().item())
        if an <= 1e-12:
            raise ValueError("degenerate principal intersection axis after ker(W_U_top) projection")
        axis = axis / an
        if float((means_mat @ axis).sum().item()) < 0.0:
            axis = -axis
        clean_axes.append(axis)

    top_axis = clean_axes[0]
    cosines_f64 = means_mat @ top_axis
    worst_cos = float(cosines_f64.min().item())
    if worst_cos < float(min_worst_guild_cos):
        raise ValueError(
            f"worst guild cosine {worst_cos:.4f} < min_worst_guild_cos {float(min_worst_guild_cos):.4f}"
        )

    if int(q_forb.shape[0]) > 0:
        out_subspace = torch.stack([_polish_f32_nullspace(ax, q_forb) for ax in clean_axes], dim=0).contiguous()
        forb_leak = float((q_forb @ out_subspace.double().T).norm().item())
    else:
        out_subspace = torch.stack([ax.float() for ax in clean_axes], dim=0).contiguous()
        forb_leak = 0.0

    principal_score = float(s_int[0].square().clamp(0.0, 1.0).item())
    return out_subspace, cosines_f64.float().contiguous(), {
        "principal_intersection_cos2": principal_score,
        "worst_guild_cosine": worst_cos,
        "mean_guild_cosine": float(cosines_f64.mean().item()),
        "forb_leak_frob": forb_leak,
    }


@_pkg.jaxtyped
@torch.no_grad()
def skew_judo_2slot(
    x_pos: _pkg.Float[torch.Tensor, "n_pos d"],
    pos_residuals: _pkg.Float[torch.Tensor, "n_pos d"],
    x_neg: _pkg.Float[torch.Tensor, "n_neg d"],
    x_bg: _pkg.Float[torch.Tensor, "n_bg d"],
    u_protector_raw: torch.Tensor,
    v_scout_raw: torch.Tensor,
    *,
    angle_rad: float,
    q_forb: Optional[torch.Tensor] = None,
    q_preserve_gate: Optional[torch.Tensor] = None,
    same_mode_siblings: Optional[torch.Tensor] = None,
    within_blocks: Optional[Sequence[torch.Tensor]] = None,
    within_mass: Optional[Sequence[torch.Tensor]] = None,
    pos_mass: Optional[torch.Tensor] = None,
    neg_mass: Optional[torch.Tensor] = None,
    bg_mass: Optional[torch.Tensor] = None,
    g_pos: float = 4.2,
    g_neg: float = -8.2,
    max_l2_leak: float = 0.25,
    gate_softcap: Optional[float] = None,
    up_softcap: Optional[float] = None,
) -> Tuple[
    _pkg.Float[torch.Tensor, "2 d"],
    _pkg.Float[torch.Tensor, "2 d"],
    _pkg.Float[torch.Tensor, "2 d"],
    Dict[str, float],
]:
    """Compile exact rank-2 `so(d)` Judo generator `((cos θ - 1)(uu^T + vv^T) + sin θ (vu^T - uv^T))r` into 2 SwiGLU slots."""
    import math
    from .induction import _fit_clamped_carrier, eval_swiglu_gated
    from .subcones import (
        _orthonormal_basis_f64,
        _polish_f32_nullspace,
        _project_out_f64,
        _row_mass,
        solve_fisher_reverse_bias_slot_pair,
    )

    if x_pos.ndim != 2 or int(x_pos.shape[0]) == 0 or pos_residuals.shape != x_pos.shape:
        raise ValueError("skew_judo_2slot requires aligned non-empty 2D x_pos and pos_residuals")
    if not (math.isfinite(angle_rad) and 0.0 < abs(angle_rad) < math.pi / 2.0):
        raise ValueError(f"angle_rad must satisfy 0 < |theta| < pi/2, got {angle_rad}")
    d = int(x_pos.shape[1])
    dev = x_pos.device

    q_forb_d = (
        _orthonormal_basis_f64(q_forb, d, "w_u_top_basis").to(device=dev)
        if (q_forb is not None and q_forb.numel() > 0)
        else torch.zeros((0, d), dtype=torch.float64, device=dev)
    )
    if d - int(q_forb.shape[0]) < 2:
        raise ValueError("skew_judo_2slot requires at least 2 free dimensions outside ker(W_U_top)")

    u_raw = u_protector_raw.reshape(-1).to(device=dev, dtype=torch.float64)
    v_raw = v_scout_raw.reshape(-1).to(device=dev, dtype=torch.float64)
    if int(u_raw.numel()) != d or int(v_raw.numel()) != d:
        raise ValueError(f"u_protector / v_scout width mismatch against d={d}")
    u_hat = _project_out_f64(u_raw, q_forb_d)
    un = float(u_hat.norm().item())
    if un <= 1e-12:
        raise ValueError("u_protector vanishes inside ker(W_U_top)")
    u_hat = u_hat / un
    v_hat = _project_out_f64(v_raw, q_forb_d)
    for _ in range(2):
        v_hat = v_hat - (u_hat @ v_hat) * u_hat
        v_hat = _project_out_f64(v_hat, q_forb_d)
    vn = float(v_hat.norm().item())
    if vn <= 1e-12:
        raise ValueError("v_scout is collinear with u_protector inside ker(W_U_top)")
    v_hat = v_hat / vn

    q_soc = (
        _orthonormal_basis_f64(q_preserve_gate, d, "q_preserve_gate").to(device=dev)
        if (q_preserve_gate is not None and q_preserve_gate.numel() > 0)
        else q_forb_d
    )
    has_soc = int(q_soc.shape[0]) > 0
    negs_list = [x_neg] if int(x_neg.shape[0]) > 0 else []
    wg_f, _ = solve_fisher_reverse_bias_slot_pair(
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
        same_mode_fit_siblings=same_mode_siblings,
        q_preserve_gate=q_soc if has_soc else None,
        max_l2_leak=float(max_l2_leak) if has_soc else None,
        neg_up_target=0.0,
        active_only_pinv=True,
    )

    xp_d = x_pos.to(device=dev, dtype=torch.float64)
    res_d = pos_residuals.to(device=dev, dtype=torch.float64)
    mp = _row_mass(xp_d, pos_mass)
    off_parts = [t.to(device=dev, dtype=torch.float64) for t in (x_neg, x_bg) if int(t.shape[0]) > 0]
    x_off_d = torch.cat(off_parts, dim=0) if off_parts else xp_d[:0]

    g_act = eval_swiglu_gated(
        xp_d @ wg_f.to(device=dev, dtype=torch.float64),
        torch.ones(int(xp_d.shape[0]), dtype=torch.float64, device=dev),
        gate_softcap=gate_softcap,
        up_softcap=None,
    ).clamp_min(0.25)

    # Orient u_hat so mean positive protector projection u^T r >= 0 when nonzero.
    u_proj = res_d @ u_hat
    if float((mp @ u_proj).item()) < -1e-9:
        u_hat = -u_hat
        u_proj = -u_proj
    v_proj = res_d @ v_hat

    # Normalize target amplitude by r_scale so w_up stays O(1) even when ||r|| >> ||x||, avoiding up_softcap saturation.
    r_scale = max(1.0, float((mp @ torch.cat([u_proj.abs(), v_proj.abs()]).reshape(2, -1).amax(dim=0)).item()))
    wu0_d = _fit_clamped_carrier(xp_d, (u_proj / r_scale) / g_act, x_off_d, mp, off_cap_abs=0.018)
    wu1_d = _fit_clamped_carrier(xp_d, (v_proj / r_scale) / g_act, x_off_d, mp, off_cap_abs=0.018)

    c, s = math.cos(float(angle_rad)), math.sin(float(angle_rad))
    d0 = ((c - 1.0) * u_hat + s * v_hat) * r_scale
    d1 = (-s * u_hat + (c - 1.0) * v_hat) * r_scale
    if int(q_forb_d.shape[0]) > 0:
        wd0 = _polish_f32_nullspace(d0, q_forb_d)
        wd1 = _polish_f32_nullspace(d1, q_forb_d)
    else:
        wd0, wd1 = d0.float(), d1.float()

    w_gate = wg_f.to(device=dev).float().unsqueeze(0).repeat(2, 1).contiguous()
    w_up = torch.stack([wu0_d.float(), wu1_d.float()], dim=0).contiguous()
    w_down = torch.stack([wd0, wd1], dim=0).contiguous()

    acts_pos = eval_swiglu_gated(xp_d @ w_gate.double().T, xp_d @ w_up.double().T, gate_softcap=gate_softcap, up_softcap=up_softcap)
    delta_pos = acts_pos @ w_down.double()
    plane_before = torch.sqrt((res_d @ u_hat).square() + (res_d @ v_hat).square())
    res_after = res_d + delta_pos
    plane_after = torch.sqrt((res_after @ u_hat).square() + (res_after @ v_hat).square())
    iso_err = float((mp @ (plane_after - plane_before).abs()).item()) / max(1.0, float((mp @ res_d.norm(dim=-1)).item()))
    forb_leak = float((q_forb_d @ w_down.double().T).norm().item()) if int(q_forb_d.shape[0]) > 0 else 0.0
    return w_gate, w_up, w_down, {
        "judo_plane_rel_norm_err": iso_err,
        "judo_scout_gain_mean": float((mp @ (delta_pos @ v_hat)).item()),
        "fit_forb_leak_frob": forb_leak,
    }


@_pkg.jaxtyped
@torch.no_grad()
def heterodyne_2port(
    x_ab_pos: _pkg.Float[torch.Tensor, "n_ab d"],
    x_a_only: _pkg.Float[torch.Tensor, "n_a0 d"],
    x_b_only: _pkg.Float[torch.Tensor, "n_0b d"],
    x_neither: _pkg.Float[torch.Tensor, "n_00 d"],
    pos_residuals: _pkg.Float[torch.Tensor, "n_ab d"],
    d_target: torch.Tensor,
    *,
    angle_rad: float,
    q_forb: Optional[torch.Tensor] = None,
    q_preserve_gate: Optional[torch.Tensor] = None,
    pos_mass: Optional[torch.Tensor] = None,
    a_only_mass: Optional[torch.Tensor] = None,
    b_only_mass: Optional[torch.Tensor] = None,
    neither_mass: Optional[torch.Tensor] = None,
    g_pos: float = 4.2,
    g_neg: float = -8.6,
    max_l2_leak: float = 0.25,
    gate_softcap: Optional[float] = None,
    up_softcap: Optional[float] = None,
) -> Tuple[
    _pkg.Float[torch.Tensor, "2 d"],
    _pkg.Float[torch.Tensor, "2 d"],
    _pkg.Float[torch.Tensor, "2 d"],
    Dict[str, float],
]:
    """Compile bilinear 2-port RF mixer (`w_gate(Carry) ⊥ w_up(Scratch)`, `neg_up = 0`) into 2 SwiGLU slots."""
    import math
    from .induction import _chord_vector_in_nullspace, _fit_clamped_carrier, eval_swiglu_gated
    from .subcones import (
        _orthonormal_basis_f64,
        _polish_f32_nullspace,
        _row_mass,
        construct_stiefel_chordal_frame,
        solve_fisher_reverse_bias_slot_pair,
    )

    if x_ab_pos.ndim != 2 or int(x_ab_pos.shape[0]) == 0 or pos_residuals.shape != x_ab_pos.shape:
        raise ValueError("heterodyne_2port requires aligned non-empty 2D x_ab_pos and pos_residuals")
    if int(x_a_only.shape[0]) == 0 and int(x_b_only.shape[0]) == 0 and int(x_neither.shape[0]) == 0:
        raise ValueError("heterodyne_2port requires at least one non-coincident off-quadrant row")
    if not (math.isfinite(angle_rad) and 0.0 < angle_rad < math.pi / 2.0):
        raise ValueError(f"angle_rad must lie in (0, pi/2), got {angle_rad}")

    d = int(x_ab_pos.shape[1])
    dev = x_ab_pos.device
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

    # Port 1 (w_gate — Carry_A): ON for (A ∧ B) and (A ∧ ¬B); OFF (<= -8.6) for (¬A ∧ B) and (¬A ∧ ¬B).
    gate_pos = torch.cat([t.to(device=dev) for t in (x_ab_pos, x_a_only) if int(t.shape[0]) > 0], dim=0)
    gate_pos_mass = None
    if pos_mass is not None and (int(x_a_only.shape[0]) == 0 or a_only_mass is not None):
        m_parts = [_row_mass(x_ab_pos, pos_mass) * (0.65 if int(x_a_only.shape[0]) > 0 else 1.0)]
        if int(x_a_only.shape[0]) > 0 and a_only_mass is not None:
            m_parts.append(_row_mass(x_a_only, a_only_mass) * 0.35)
        gate_pos_mass = torch.cat(m_parts, dim=0)
    gate_negs = [t.to(device=dev) for t in (x_b_only,) if int(t.shape[0]) > 0]
    gate_bg = x_neither.to(device=dev)
    if not gate_negs and int(gate_bg.shape[0]) > 0:
        gate_negs = [gate_bg]
        gate_neg_mass = neither_mass
        gate_bg = x_ab_pos[:0]
        gate_bg_mass = None
    else:
        gate_neg_mass = b_only_mass if gate_negs else None
        gate_bg_mass = neither_mass if int(gate_bg.shape[0]) > 0 else None

    wg_f, _ = solve_fisher_reverse_bias_slot_pair(
        gate_pos,
        gate_negs,
        gate_bg,
        [x_ab_pos.to(device=dev)],
        g_pos=float(g_pos),
        g_neg=float(g_neg),
        u_pos=1.0,
        positive_mass=gate_pos_mass,
        negative_mass=gate_neg_mass,
        background_mass=gate_bg_mass,
        q_preserve_gate=q_soc if has_soc else None,
        max_l2_leak=float(max_l2_leak) if has_soc else None,
        neg_up_target=0.0,
        active_only_pinv=True,
    )
    wg_d = wg_f.to(device=dev, dtype=torch.float64)
    wg_norm = float(wg_d.norm().item())
    if wg_norm <= 1e-12:
        raise ValueError("heterodyne_2port produced a zero Carry gate")
    q_wg = (wg_d / wg_norm).unsqueeze(0)  # [1, d] — enforces exact w_up ⊥ w_gate

    # Port 2 (w_up — Scratch_B ⊥ w_gate): +1 on (A ∧ B) [and (¬A ∧ B)], 0 (<= 0.018) on (A ∧ ¬B) and (¬A ∧ ¬B).
    xp_ab = x_ab_pos.to(device=dev, dtype=torch.float64)
    mp_ab = _row_mass(xp_ab, pos_mass)
    if int(x_b_only.shape[0]) > 0:
        xb_d = x_b_only.to(device=dev, dtype=torch.float64)
        mb_d = _row_mass(xb_d, b_only_mass)
        up_pos_d = torch.cat([xp_ab, xb_d], dim=0)
        up_pos_m = torch.cat([0.75 * mp_ab, 0.25 * mb_d], dim=0)
    else:
        up_pos_d, up_pos_m = xp_ab, mp_ab
    up_off_parts = [t.to(device=dev, dtype=torch.float64) for t in (x_a_only, x_neither) if int(t.shape[0]) > 0]
    up_off_d = torch.cat(up_off_parts, dim=0) if up_off_parts else xp_ab[:0]
    y_up = torch.ones(int(up_pos_d.shape[0]), dtype=torch.float64, device=dev)
    wu_d = _fit_clamped_carrier(up_pos_d, y_up, up_off_d, up_pos_m, off_cap_abs=0.016, q_orth=q_wg)
    # Polish float32 orthogonality so float32 w_gate @ w_up.T == 0 to < 1e-6.
    wu_f32 = _polish_f32_nullspace(wu_d, (wg_f.to(device=dev).double() / float(wg_f.double().norm().item())).unsqueeze(0))

    acts_ab = eval_swiglu_gated(
        xp_ab @ wg_f.to(device=dev).double(),
        xp_ab @ wu_f32.double(),
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
    )
    mean_act = float((mp_ab @ acts_ab).item())
    if not math.isfinite(mean_act) or mean_act <= 1e-5:
        raise ValueError(f"heterodyne_2port produced non-positive coincident activation ({mean_act})")

    if int(q_forb_d.shape[0]) > 0 and d - int(q_forb_d.shape[0]) >= 2:
        try:
            frame = construct_stiefel_chordal_frame(
                pos_residuals.to(device=dev), d_target.to(device=dev).double(), angle_rad,
                positive_mass=pos_mass, w_u_top_basis=q_forb_d,
            )
            w_down = frame.scaled_down(mean_act_rad=mean_act, mean_signed_act_tan=mean_act, forbidden_basis=q_forb_d)
        except ValueError:
            chord = _chord_vector_in_nullspace(
                pos_residuals.to(device=dev), d_target.to(device=dev), angle_rad, pos_mass=pos_mass, q_forb=q_forb_d
            )
            row_d = _polish_f32_nullspace(chord / (2.0 * mean_act), q_forb_d)
            w_down = row_d.unsqueeze(0).repeat(2, 1).contiguous()
    elif int(q_forb_d.shape[0]) == 0 and d >= 2:
        frame = construct_stiefel_chordal_frame(
            pos_residuals.to(device=dev), d_target.to(device=dev).double(), angle_rad,
            positive_mass=pos_mass, w_u_top_basis=None,
        )
        w_down = frame.scaled_down(mean_act_rad=mean_act, mean_signed_act_tan=mean_act, forbidden_basis=None)
    else:
        chord = _chord_vector_in_nullspace(
            pos_residuals.to(device=dev), d_target.to(device=dev), angle_rad, pos_mass=pos_mass, q_forb=q_forb_d
        )
        row_d = _polish_f32_nullspace(chord / (2.0 * mean_act), q_forb_d)
        w_down = row_d.unsqueeze(0).repeat(2, 1).contiguous()

    w_gate = wg_f.to(device=dev).float().unsqueeze(0).repeat(2, 1).contiguous()
    w_up = wu_f32.unsqueeze(0).repeat(2, 1).contiguous()

    gate_up_cos = float(
        (w_gate[0].double() @ w_up[0].double()).abs().item()
        / max(1e-12, float(w_gate[0].double().norm().item() * w_up[0].double().norm().item()))
    )
    a_only_up_max = float((x_a_only.to(device=dev).double() @ w_up[0].double()).abs().max().item()) if int(x_a_only.shape[0]) > 0 else 0.0
    b_only_gate_max = float((x_b_only.to(device=dev).double() @ w_gate[0].double()).max().item()) if int(x_b_only.shape[0]) > 0 else -12.0
    forb_leak = float((q_forb_d @ w_down.double().T).norm().item()) if int(q_forb_d.shape[0]) > 0 else 0.0
    return w_gate, w_up, w_down, {
        "port_gate_up_abs_cos": gate_up_cos,
        "a_only_max_abs_up": a_only_up_max,
        "b_only_max_gate": b_only_gate_max,
        "fit_forb_leak_frob": forb_leak,
    }
