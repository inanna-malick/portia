"""Partition trajectories, construct Stiefel SO(d) frames, and solve Fisher/SOCP slot pairs."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import torch

from .. import fisher as _pkg

def _orthonormal_basis_f64(basis: torch.Tensor, d: int, name: str = "basis") -> torch.Tensor:
    if not isinstance(basis, torch.Tensor) or not basis.is_floating_point() or basis.ndim != 2:
        raise ValueError(f"{name}: expected a 2D floating-point tensor")
    if basis.numel() > 0 and not torch.isfinite(basis).all():
        raise ValueError(f"{name}: contains non-finite values")
    mat = basis.to(dtype=torch.float64)
    if mat.shape[1] != d:
        if mat.shape[0] == d:
            mat = mat.T.contiguous()
        else:
            raise ValueError(f"{name}: expected width {d}, got shape {tuple(basis.shape)}")
    if mat.shape[0] == 0 or mat.numel() == 0:
        return torch.zeros((0, d), dtype=torch.float64, device=basis.device)
    _, s, vh = torch.linalg.svd(mat, full_matrices=False)
    if s.numel() == 0 or float(s[0].item()) <= 0.0:
        return torch.zeros((0, d), dtype=torch.float64, device=basis.device)
    return vh[s > (1e-10 * float(s[0].item()))].contiguous()
def _project_out_f64(vec: torch.Tensor, q_basis: Optional[torch.Tensor]) -> torch.Tensor:
    out = vec.to(dtype=torch.float64)
    if q_basis is not None and q_basis.numel() > 0:
        for _ in range(2):
            out = out - q_basis.T @ (q_basis @ out)
    return out
def _polish_f32_nullspace(vec_f64: torch.Tensor, q_basis: Optional[torch.Tensor]) -> torch.Tensor:
    base = vec_f64.detach().float()
    if q_basis is None or q_basis.numel() == 0 or vec_f64.numel() == 0:
        return base
    d, r = int(vec_f64.numel()), int(q_basis.shape[0])
    cur = base.clone()
    res = q_basis @ cur.double()
    if float(res.norm().item()) <= 1e-11:
        return cur
    pos_inf = torch.tensor(float("inf"), dtype=torch.float32, device=cur.device)
    neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=cur.device)
    order = torch.argsort(q_basis.square().sum(dim=0), descending=True, stable=True)[: min(d, max(32, 4 * r))].tolist()
    for _ in range(2):
        changed = False
        for j in order:
            b0, cj = base[j], cur[j]
            cv, wj, col = float(cj.double().item()), float(vec_f64[j].item()), q_basis[:, j]
            best_b, best_obj = cj, 1e-16 * (cv - wj) ** 2
            for cand in (torch.nextafter(b0, neg_inf), b0, torch.nextafter(b0, pos_inf)):
                if not torch.isfinite(cand) or cand.item() == cj.item():
                    continue
                cand_v = float(cand.double().item())
                dv = cand_v - cv
                cand_obj = float((dv * col * (2.0 * res + dv * col)).sum().item()) + 1e-16 * (cand_v - wj) ** 2
                if cand_obj + 1e-24 < best_obj:
                    best_obj, best_b = cand_obj, cand
            if best_b.item() != cj.item():
                res = res + (float(best_b.double().item()) - cv) * col
                cur[j] = best_b
                changed = True
        if not changed:
            break
    return cur
def _solve_soc_quadratic(G: torch.Tensor, rhs: torch.Tensor, q_basis: torch.Tensor, max_l2_leak: float) -> torch.Tensor:
    """Minimize 0.5 * w^T G w - rhs^T w subject to ||q_basis @ w||_2 <= max_l2_leak in float64."""
    if q_basis.numel() == 0 or q_basis.shape[0] == 0:
        return _pkg.torch.linalg.solve(G, rhs)
    chol = _pkg.torch.linalg.cholesky(G)
    sol = _pkg.torch.cholesky_solve(_pkg.torch.cat([rhs[:, None], q_basis.T], dim=1), chol)
    w0, U = sol[:, 0], sol[:, 1:]
    z0 = q_basis @ w0
    norm_z0 = float(z0.norm().item())
    M = 0.5 * (q_basis @ U + (q_basis @ U).T)
    if max_l2_leak <= 0.0:
        return _pkg.torch.zeros_like(rhs) if q_basis.shape[0] >= G.shape[0] else _project_out_f64(w0 - U @ _pkg.torch.linalg.solve(M, z0), q_basis)
    if norm_z0 <= max_l2_leak:
        return w0
    eps_target = max_l2_leak * (1.0 - 1e-9)
    eigvals, V = _pkg.torch.linalg.eigh(M)
    eigvals = eigvals.clamp_min(1e-18)
    z_hat = V.T @ z0
    z_hat_sq = z_hat.square()
    tau_lo = max(0.0, (norm_z0 / eps_target - 1.0) / float(eigvals[-1].item()))
    tau_hi = (norm_z0 / eps_target - 1.0) / float(eigvals[0].item())
    tau = 0.5 * (tau_lo + tau_hi)
    for _ in range(28):
        denom = 1.0 + tau * eigvals
        phi = float((z_hat_sq / denom.square()).sum().item())
        sqrt_phi = math.sqrt(max(phi, 1e-300))
        if sqrt_phi > eps_target:
            tau_lo = max(tau_lo, tau)
        else:
            tau_hi = min(tau_hi, tau)
        if abs(sqrt_phi - eps_target) <= 1e-14 * max(1.0, eps_target):
            break
        dphi = float((-2.0 * eigvals * z_hat_sq / (denom * denom * denom)).sum().item())
        cand = tau + (2.0 * phi / (-dphi)) * (sqrt_phi / eps_target - 1.0) if dphi < 0.0 else -1.0
        tau = cand if (tau_lo < cand < tau_hi) else 0.5 * (tau_lo + tau_hi)
    return w0 - U @ (V @ ((tau / (1.0 + tau * eigvals)) * z_hat))

@dataclass(frozen=True)
class StiefelChordalFrame:
    h_radial_hat: torch.Tensor
    v_tangent_hat: torch.Tensor
    residual_radius: float
    angle_rad: float
    effective_radius: float
    effective_angle_rad: float
    orthogonality_err: float
    forbidden_leak_err: float
    radial_forbidden_leak_err: float

    def scaled_down(self, mean_act_rad: float = 1.0, mean_signed_act_tan: Optional[float] = None, forbidden_basis: Optional[torch.Tensor] = None) -> torch.Tensor:
        act_tan = mean_act_rad if mean_signed_act_tan is None else mean_signed_act_tan
        if not (math.isfinite(mean_act_rad) and math.isfinite(act_tan)) or abs(mean_act_rad) <= 1e-12 or abs(act_tan) <= 1e-12:
            raise ValueError("StiefelChordalFrame requires nonzero finite slot activations")
        rad = self.effective_radius if self.effective_radius > 1e-12 else self.residual_radius
        ang = self.effective_angle_rad if self.effective_radius > 1e-12 else self.angle_rad
        down_rad = self.h_radial_hat * (rad * (math.cos(ang) - 1.0) / mean_act_rad)
        down_tan = self.v_tangent_hat * (rad * math.sin(ang) / act_tan)
        if forbidden_basis is not None and forbidden_basis.numel() > 0:
            q_forb = _orthonormal_basis_f64(forbidden_basis, int(down_rad.numel()), "w_u_top_basis")
            return torch.stack([_polish_f32_nullspace(down_rad, q_forb), _polish_f32_nullspace(down_tan, q_forb)], dim=0)
        return torch.stack([down_rad.float(), down_tan.float()], dim=0)

def construct_stiefel_chordal_frame(
    pos_residuals: torch.Tensor, target_dir: torch.Tensor, angle_rad: float, *,
    positive_mass: Optional[torch.Tensor] = None, w_u_top_basis: Optional[torch.Tensor] = None,
) -> StiefelChordalFrame:
    if pos_residuals.ndim != 2 or pos_residuals.shape[0] == 0 or pos_residuals.shape[1] < 2:
        raise ValueError("StiefelChordalFrame requires positive residual rows of width >= 2")
    d = int(pos_residuals.shape[1])
    if target_dir.numel() != d:
        raise ValueError(f"StiefelChordalFrame target width {target_dir.numel()} != {d}")
    if not math.isfinite(angle_rad) or abs(angle_rad) <= 1e-9 or abs(angle_rad) >= math.pi / 2:
        raise ValueError(f"StiefelChordalFrame angle_rad must satisfy 0 < |theta| < pi/2, got {angle_rad}")
    res_d = pos_residuals.to(dtype=torch.float64)
    mean_h = _row_mass(res_d, positive_mass) @ res_d
    residual_radius = float(mean_h.norm().item())
    if residual_radius <= 1e-12:
        raise ValueError("degenerate positive residual mean in StiefelChordalFrame")
    q_forb = _orthonormal_basis_f64(w_u_top_basis, d, "w_u_top_basis") if w_u_top_basis is not None else None
    if q_forb is not None and q_forb.shape[0] > 0:
        h_free = _project_out_f64(mean_h, q_forb)
        free_r = float(h_free.norm().item())
        if d - int(q_forb.shape[0]) < 2 or free_r <= 0.25 * residual_radius:
            raise ValueError("insufficient free-fiber radius outside w_u_top_basis")
        h_radial_hat = h_free / free_r
        eff_radius, eff_angle = free_r, math.asin(max(-0.96, min(0.96, (residual_radius / free_r) * math.sin(angle_rad))))
    else:
        h_radial_hat, eff_radius, eff_angle = mean_h / residual_radius, residual_radius, float(angle_rad)
    v_tan = target_dir.reshape(-1).to(device=res_d.device, dtype=torch.float64)
    for _ in range(2):
        if q_forb is not None and q_forb.shape[0] > 0:
            v_tan = v_tan - q_forb.T @ (q_forb @ v_tan)
        v_tan = v_tan - (h_radial_hat @ v_tan) * h_radial_hat
    tan_norm = float(v_tan.norm().item())
    if tan_norm <= 1e-12:
        raise ValueError("degenerate projected tangential target in StiefelChordalFrame")
    v_tangent_hat = v_tan / tan_norm
    orth_err = float((h_radial_hat @ v_tangent_hat).abs().item())
    forb_tan = float((q_forb @ v_tangent_hat).norm().item()) if (q_forb is not None and q_forb.shape[0] > 0) else 0.0
    forb_rad = float((q_forb @ h_radial_hat).norm().item()) if (q_forb is not None and q_forb.shape[0] > 0) else 0.0
    return StiefelChordalFrame(
        h_radial_hat, v_tangent_hat, residual_radius, float(angle_rad), eff_radius, eff_angle, orth_err, forb_tan, forb_rad
    )
def _fit_residual_median(rows, traj_ids, fit_trajs):
    """Choose calibration rows before subsampling so guard worlds cannot set write norms."""
    if rows is None or not rows.numel():
        return None
    if rows.shape[0] != len(traj_ids):
        raise ValueError("Residual rows do not align with capture trajectory IDs")
    indices = range(len(traj_ids)) if fit_trajs is None else [i for i, t in enumerate(traj_ids) if t in fit_trajs]
    if not indices:
        return None
    return float(rows[list(indices[:: max(1, len(indices) // 4096)])].float().norm(dim=-1).median().item())
def _spherical_cluster_rows(X: torch.Tensor, base: torch.Tensor, min_cos: float, eff_max: int, min_sz: int, iters: int) -> List[torch.Tensor]:
    Xn = _pkg.F.normalize(base, dim=-1)
    S = Xn @ Xn.T
    if float(S.min().item()) >= min_cos or eff_max <= 1:
        return [X]
    for k in range(2, eff_max + 1):
        flat_min = int(S.argmin().item())
        centers = [Xn[flat_min // X.shape[0]], Xn[flat_min % X.shape[0]]]
        while len(centers) < k:
            centers.append(Xn[int((Xn @ _pkg.torch.stack(centers, dim=0).T).max(dim=1).values.argmin().item())])
        C = _pkg.torch.stack(centers, dim=0)
        labels = (Xn @ C.T).argmax(dim=1)
        for _ in range(iters):
            C = _pkg.torch.stack([_pkg.F.normalize(Xn[labels == ci].mean(dim=0), dim=0) if (labels == ci).any() else C[ci] for ci in range(k)], dim=0)
            labels = (Xn @ C.T).argmax(dim=1)
        clusters = [X[labels == ci] for ci in range(k) if int((labels == ci).sum().item()) >= min_sz]
        if not clusters:
            return [X]
        if sum(c.shape[0] for c in clusters) < X.shape[0]:
            surv = _pkg.torch.stack([_pkg.F.normalize(base[labels == ci].mean(dim=0), dim=0) for ci in range(k) if int((labels == ci).sum().item()) >= min_sz], dim=0)
            re_lbl = (Xn @ surv.T).argmax(dim=1)
            clusters = [X[re_lbl == ci] for ci in range(surv.shape[0]) if (re_lbl == ci).any()]
        worst_cos = min(float((_pkg.F.normalize(c, dim=-1) @ _pkg.F.normalize(c, dim=-1).T).min().item()) for c in clusters)
        if worst_cos >= min_cos or k == eff_max:
            return clusters
    return [X]
def split_into_spherical_subcones(X: torch.Tensor, min_internal_cos: float = 0.925, max_subcones: int = 3, min_cluster_size: int = 3) -> List[torch.Tensor]:
    if X.shape[0] < 2 * min_cluster_size:
        return [X]
    return _spherical_cluster_rows(X, X, min_internal_cos, max_subcones, min_cluster_size, 8)
def _split_subcones_centered_outliers(X: torch.Tensor, *, min_cos: float = 0.78, max_k: int = 3, min_sz: int = 2, center_mean: bool = False) -> List[torch.Tensor]:
    if X.shape[0] <= max(1, min_sz) or max_k <= 1:
        return [X]
    base = (X - X.mean(dim=0, keepdim=True)) if (center_mean and X.shape[0] >= 8) else X
    if float(base.norm(dim=-1, keepdim=True).min().item()) < 1e-6:
        base = X
    return _spherical_cluster_rows(X, base, min_cos, min(max_k, X.shape[0] // max(1, min_sz)), min_sz, 6)
def _residual_scales(width_scale, r_med, r_aux_med):
    target = max(0.40 * width_scale, min(6.0 * width_scale, r_med / 21.55)) if (r_med is not None and r_med > 1.0) else width_scale
    aux = min(target * 1.35, r_aux_med / 9.20) if (r_aux_med is not None and r_aux_med > 1.0) else target * 1.15
    return target, aux
def _row_mass(rows: torch.Tensor, weights: Optional[torch.Tensor]) -> torch.Tensor:
    """Unit mass on this physical role, preserving the relative mass of its roots."""
    n = len(rows)
    if weights is None:
        return torch.full((n,), 1 / max(n, 1), dtype=rows.dtype, device=rows.device)
    w = weights.to(device=rows.device, dtype=rows.dtype).reshape(-1)
    if len(w) != n or not torch.isfinite(w).all() or (w <= 0).any():
        raise ValueError("invalid Fisher row mass")
    return w / w.sum() if n else w
def _correct_physical_gate(
    gate,
    up,
    metric,
    positives,
    negatives,
    siblings,
    gate_band,
    q_basis=None,
    max_l2_leak=None,
    active_only_pinv: bool = False,
):
    """Minimum Fisher-metric correction in the span of measured, fit-only constraints."""
    negative_ceiling, sibling_floor, sibling_ceiling, positive_target, negative_target = gate_band.reshape(-1).tolist()
    if not negative_target <= negative_ceiling < sibling_floor <= 0 < positive_target <= sibling_ceiling:
        raise ValueError("invalid native gate targets and sibling band")
    roles = [positives, *negatives, siblings]
    rows, inv = torch.unique(torch.cat(roles).to(torch.bfloat16).double(), dim=0, return_inverse=True)
    at = inv.split([len(role) for role in roles])
    pos = torch.zeros(len(rows), dtype=torch.bool, device=rows.device)
    neg, sib = pos.clone(), pos.clone()
    pos[at[0]] = True
    for indices in at[1:-1]:
        neg[indices] = True
    sib[at[-1]] = True
    if (pos & neg).any():
        raise ValueError("positive and negative fit contracts occupy the same BF16 receiver")
    score, physical, carrier = rows @ gate, rows @ gate.bfloat16().double(), rows @ up.bfloat16().double()
    neutral = sib & ~neg & (physical > negative_ceiling) & (
        (physical < sibling_floor) | (physical > sibling_ceiling) | (torch.nn.functional.silu(physical) * carrier < 0)
    )
    low, high = pos & (physical < 0.5), neg & (physical > negative_ceiling)
    active = neutral | low | high
    if not active.any():
        return gate
    desired = score.clone()
    if active_only_pinv:
        pos_cushion = min(0.08, 0.25 * positive_target)
        neg_cushion = -min(0.08, 0.5 * abs(sibling_floor)) if sibling_floor <= -0.04 else 0.0
        desired[neutral] = 0.0
        desired[neutral & (carrier > 1e-3)] = pos_cushion
        desired[neutral & (carrier < -1e-3)] = neg_cushion
    else:
        desired[neutral] = 0
    desired[low | (neutral & pos)] = positive_target
    desired[high] = negative_target
    if q_basis is not None and q_basis.numel() > 0:
        c_act, d_act = rows[active], desired[active]
        return _solve_soc_quadratic(metric + 1e4 * (c_act.T @ c_act), metric @ gate + 1e4 * (c_act.T @ d_act), q_basis, float(max_l2_leak))
    chol = torch.linalg.cholesky(metric)
    if active_only_pinv:
        whitened = torch.linalg.solve_triangular(chol, rows[active].T, upper=False).T
        displacement = torch.linalg.pinv(whitened) @ (desired[active] - score[active])
    else:
        whitened = torch.linalg.solve_triangular(chol, rows.T, upper=False).T
        displacement = torch.linalg.pinv(whitened) @ (desired - score)
    return gate + torch.linalg.solve_triangular(chol.T, displacement[:, None], upper=True)[:, 0]

def solve_fisher_reverse_bias_slot_pair(
    X_pos_bal: torch.Tensor, X_neg_list: Sequence[torch.Tensor], X_bg: torch.Tensor,
    within_centered_blocks: Sequence[torch.Tensor], G_pair: Optional[torch.Tensor] = None, *,
    pos_weight: float = 95.0, neg_weight: float = 85.0, bg_weight: float = 18.0,
    within_weight: float = 60.0, pair_weight: float = 180.0, lam: float = 55.0,
    g_pos: float = 4.2, g_neg: float = -8.0, u_pos: float = 1.0, irls_steps: int = 5,
    irls_neg_thresh: float = -2.6, irls_neg_mult: float = 2.05, irls_bg_thresh: float = -4.5,
    min_pos_row_cap: Optional[float] = None, min_neg_row_cap: Optional[float] = None,
    centroid_ray_up: bool = True, positive_mass: Optional[torch.Tensor] = None,
    negative_mass: Optional[torch.Tensor] = None, background_mass: Optional[torch.Tensor] = None,
    within_mass: Optional[Sequence[torch.Tensor]] = None, physical_gate_band: Optional[torch.Tensor] = None,
    same_mode_fit_siblings: Optional[torch.Tensor] = None, q_preserve_gate: Optional[torch.Tensor] = None,
    max_l2_leak: Optional[float] = None, neg_up_target: float = 0.22, active_only_pinv: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d, s_dev = int(X_pos_bal.shape[1]), X_pos_bal.device
    Xp = X_pos_bal.to(device=s_dev, dtype=_pkg.torch.float64)
    if max_l2_leak is not None and (not math.isfinite(float(max_l2_leak)) or float(max_l2_leak) < 0.0):
        raise ValueError("max_l2_leak must be finite and nonnegative")
    q_pres = _orthonormal_basis_f64(q_preserve_gate, d, "q_preserve_gate").to(device=s_dev) if q_preserve_gate is not None else None
    eps_leak = (0.25 if max_l2_leak is None else float(max_l2_leak)) if q_pres is not None else None
    has_soc = q_pres is not None and q_pres.shape[0] > 0

    G_reg = lam * _pkg.torch.eye(d, device=s_dev, dtype=_pkg.torch.float64)
    for idx, Xc_raw in enumerate(within_centered_blocks):
        if Xc_raw is not None and Xc_raw.shape[0] > 1:
            Xc = Xc_raw.to(device=s_dev, dtype=_pkg.torch.float64)
            mass = _row_mass(Xc, within_mass[idx] if within_mass is not None else None)
            Xc = Xc - mass @ Xc
            G_reg = G_reg + within_weight * ((Xc.T * mass) @ Xc)
    if G_pair is not None and pair_weight > 0.0:
        G_reg = G_reg + pair_weight * G_pair.to(device=s_dev, dtype=_pkg.torch.float64)

    nonempty_negs = [Xn.to(device=s_dev, dtype=_pkg.torch.float32) for Xn in X_neg_list if Xn is not None and Xn.shape[0] > 0]
    if background_mass is None and X_bg is not None and X_bg.shape[0] > 49152:
        X_bg = X_bg[:: max(1, X_bg.shape[0] // 49152)]
    Xb = X_bg.to(device=s_dev, dtype=_pkg.torch.float32) if (X_bg is not None and X_bg.shape[0] > 0) else None
    if negative_mass is not None and len(nonempty_negs) != 1:
        raise ValueError("weighted role must have one native negative row table")
    w_pos_rows = _row_mass(Xp, positive_mass) * pos_weight
    w_neg_rows = [_row_mass(x, negative_mass) * neg_weight / len(nonempty_negs) for x in nonempty_negs]
    w_bg_rows = _row_mass(Xb, background_mass) * bg_weight if Xb is not None else None
    eff_min_p = float(min_pos_row_cap) if min_pos_row_cap is not None else (pos_weight / 14.0)
    eff_min_n = float(min_neg_row_cap) if min_neg_row_cap is not None else ((neg_weight / float(max(1, len(nonempty_negs)))) / 14.0)
    pos_mult, neg_mult = (64.0, 48.0) if has_soc else (28.0, 18.0)
    w_pos_cap = (w_pos_rows * pos_mult) if positive_mass is not None else _pkg.torch.clamp(w_pos_rows * pos_mult, min=eff_min_p)
    w_neg_caps = [(w * neg_mult) if positive_mass is not None else _pkg.torch.clamp(w * neg_mult, min=eff_min_n) for w in w_neg_rows]
    w_bg_cap = None if w_bg_rows is None else ((w_bg_rows * 48.0) if positive_mass is not None else _pkg.torch.clamp(w_bg_rows * 48.0, min=bg_weight / 20.0))

    wg_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
    wu_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
    pos_irl_floor, eff_steps = max(3.5, g_pos - 0.45), (max(8, irls_steps) if has_soc else irls_steps)

    for step_idx in range(max(1, eff_steps + 1)):
        G = G_reg + (Xp.T * w_pos_rows.unsqueeze(0)) @ Xp
        rhs_g, rhs_u = Xp.T @ (w_pos_rows * g_pos), Xp.T @ (w_pos_rows * u_pos)
        for Xn, wn in zip(nonempty_negs, w_neg_rows):
            G = G + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
            rhs_g = rhs_g + (Xn.T @ (wn * float(g_neg))).double()
        if Xb is not None and w_bg_rows is not None:
            G = G + ((Xb.T * w_bg_rows.unsqueeze(0)) @ Xb).double()
            rhs_g = rhs_g + (Xb.T @ (w_bg_rows * float(g_neg))).double()
        wg_d = _solve_soc_quadratic(G, rhs_g, q_pres, float(eps_leak)) if has_soc else _pkg.torch.linalg.solve(G, rhs_g)
        if not centroid_ray_up and step_idx == 0:
            wu_d = _pkg.torch.linalg.solve(G, rhs_u)
        if step_idx < eff_steps:
            wg_f = wg_d.float()
            bad_p = (Xp @ wg_d) < pos_irl_floor
            if bad_p.any():
                w_pos_rows = _pkg.torch.where(bad_p, _pkg.torch.minimum(w_pos_rows * 3.5, w_pos_cap), w_pos_rows)
            for bi, Xn in enumerate(nonempty_negs):
                bad_n = (Xn @ wg_f) > irls_neg_thresh
                if bad_n.any():
                    w_neg_rows[bi] = _pkg.torch.where(bad_n, _pkg.torch.minimum(w_neg_rows[bi] * irls_neg_mult, w_neg_caps[bi]), w_neg_rows[bi])
            if Xb is not None and w_bg_rows is not None and w_bg_cap is not None:
                bad_b = (Xb @ wg_f) > irls_bg_thresh
                if bad_b.any():
                    w_bg_rows = _pkg.torch.where(bad_b, _pkg.torch.minimum(w_bg_rows * 3.2, w_bg_cap), w_bg_rows)

    with _pkg.torch.no_grad():
        if centroid_ray_up:
            if X_pos_bal.shape[0] > 0:
                g_pair_u = G_pair.to(device=s_dev, dtype=_pkg.torch.float64) if (G_pair is not None and pair_weight > 0.0) else None
                wu = _pkg.solve_positive_neutral_carrier(
                    Xp if Xp.shape[0] == X_pos_bal.shape[0] else X_pos_bal.to(device=s_dev),
                    nonempty_negs, Xb, u_pos=float(u_pos), G_pair_dev=g_pair_u, pair_weight=float(pair_weight),
                    positive_mass=positive_mass, negative_mass=negative_mass, background_mass=background_mass,
                    neg_up_target=float(neg_up_target),
                )
            else:
                wu = _pkg.torch.zeros(d, dtype=_pkg.torch.float32)
        else:
            wu = wu_d.detach().float()
            up_vals = X_pos_bal @ wu
            up_mean = float((_row_mass(Xp, positive_mass) @ up_vals.double()).item()) if up_vals.numel() > 0 else 1.0
            if abs(up_mean) > 0.05:
                wu = wu * (u_pos / up_mean)

    if physical_gate_band is not None:
        siblings = Xp[:0] if same_mode_fit_siblings is None else same_mode_fit_siblings
        wg_d = _correct_physical_gate(
            wg_d, wu, G, Xp, nonempty_negs, siblings, physical_gate_band,
            q_pres if has_soc else None, eps_leak, active_only_pinv=active_only_pinv,
        )
    if has_soc and q_pres is not None and eps_leak is not None:
        if eps_leak <= 0.0:
            return _polish_f32_nullspace(_project_out_f64(wg_d, q_pres), q_pres), wu
        wg_out = wg_d.detach().float()
        proj = q_pres @ wg_out.double()
        leak_f32 = float(proj.norm().item())
        if leak_f32 > eps_leak:
            wg_out = (wg_out.double() - (1.0 - (eps_leak * (1.0 - 1e-6)) / leak_f32) * (q_pres.T @ proj)).float()
        return wg_out, wu
    return wg_d.detach().float(), wu
def _polish_up_outliers(up, metric, positives, negatives):
    """Iteratively null up to 8 worst outlier rows per block at minimum Fisher cost, holding mean positive response fixed."""
    cur, pos_mean, base_pos_err, active_rows = up, positives.mean(dim=0), (positives @ up - 1).abs().max(), []
    for _ in range(4):
        errors = [(block @ cur.float()).abs() for block in negatives]
        added = False
        for block, err in zip(negatives, errors):
            bad_idx = (err > 0.025).nonzero(as_tuple=False).reshape(-1)
            if bad_idx.numel() == 0:
                continue
            for r_i in bad_idx[err[bad_idx].topk(min(8, int(bad_idx.numel()))).indices].tolist():
                active_rows.append(block[r_i].double())
                added = True
        if not added or not active_rows:
            break
        constraints = _pkg.torch.stack([pos_mean, *active_rows[:32]])
        dual = _pkg.torch.linalg.solve(metric, constraints.T)
        residual = constraints @ up
        residual[0] = 0
        candidate = up - dual @ (_pkg.torch.linalg.pinv(constraints @ dual, hermitian=True) @ residual)
        orig_errors = [(block @ up.float()).abs() for block in negatives]
        improved = all((block @ candidate.float()).abs().max() <= o_err.max() + 1e-6 for block, o_err in zip(negatives, orig_errors))
        if improved and (positives @ candidate - 1).abs().max() <= base_pos_err + 1e-6:
            cur = candidate
        else:
            break
    return cur

def _solve_two_factor_span_diode(
    Xp: torch.Tensor, Xn_gate_blocks: Sequence[torch.Tensor], Xn_up_blocks: Sequence[torch.Tensor],
    within_blocks: Sequence[torch.Tensor], *, Xp_up_ref: Optional[torch.Tensor] = None,
    Xp_cal_ref: Optional[torch.Tensor] = None, interior_rows: Optional[torch.Tensor] = None,
    G_pair: Optional[torch.Tensor] = None, max_subcones: int = 2, min_internal_cos: float = 0.82,
    min_cluster_size: int = 2, center_subcone_mean: bool = False, g_pos: float = 6.0,
    g_neg_per_block: Optional[Sequence[float]] = None, pos_weight: float = 280.0,
    neg_weight: float = 250.0, within_weight: float = 35.0, pair_weight: float = 0.0,
    lam_gate: float = 85.0, lam_up: float = 140.0, irls_steps: int = 8,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Two-factor SwiGLU (w_gate x w_up) span-cursor diode solver with Partition-of-Unity ridge."""
    d, s_dev = int(Xp.shape[1]), Xp.device
    subs = _pkg._split_subcones_centered_outliers(
        Xp, min_cos=min_internal_cos, max_k=max(1, max_subcones), min_sz=max(1, min_cluster_size), center_mean=center_subcone_mean
    )
    Xp_u = (Xp_up_ref if (Xp_up_ref is not None and Xp_up_ref.shape[0] > 0) else Xp).to(device=s_dev, dtype=_pkg.torch.float64)
    up_negs = [
        (Xn[:: max(1, Xn.shape[0] // 49152)] if Xn.shape[0] > 49152 else Xn).to(device=s_dev, dtype=_pkg.torch.float32)
        for Xn in Xn_up_blocks if Xn is not None and Xn.shape[0] > 0
    ]
    G_pair_dev = G_pair.to(device=s_dev, dtype=_pkg.torch.float64) if (G_pair is not None and pair_weight > 0.0) else None

    if up_negs:
        ru = (220.0 / float(max(1, Xp_u.shape[0]))) * Xp_u.sum(dim=0)
        wn_u_list = [_pkg.torch.full((Xnu.shape[0],), (300.0 / float(len(up_negs))) / float(Xnu.shape[0]), device=s_dev, dtype=_pkg.torch.float32) for Xnu in up_negs]
        wu_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
        for u_step in range(7):
            Gu = lam_up * _pkg.torch.eye(d, device=s_dev, dtype=_pkg.torch.float64)
            if G_pair_dev is not None:
                Gu = Gu + (0.5 * pair_weight) * G_pair_dev
            Gu = Gu + (220.0 / float(max(1, Xp_u.shape[0]))) * (Xp_u.T @ Xp_u)
            for Xnu, wnu in zip(up_negs, wn_u_list):
                Gu = Gu + ((Xnu.T * wnu.unsqueeze(0)) @ Xnu).double()
            wu_d = _pkg.torch.linalg.solve(Gu, ru)
            if u_step < 6:
                wu_f = wu_d.float()
                for bi, Xnu in enumerate(up_negs):
                    bad_u = (Xnu @ wu_f).abs() > 0.025
                    if bad_u.any():
                        wn_u_list[bi] = _pkg.torch.where(bad_u, (wn_u_list[bi] * 3.0).clamp(min=0.35 * 2.2**u_step, max=24.0), wn_u_list[bi])
        wu_shared = _polish_up_outliers(wu_d, Gu, Xp_u, up_negs).detach().float()
    else:
        c_pos = _pkg.F.normalize(Xp.float().mean(dim=0), dim=0)
        up_mean = float((Xp.float() @ c_pos).mean().item())
        wu_shared = c_pos * (1.0 / max(0.10, abs(up_mean))) * (1.0 if up_mean >= 0.0 else -1.0)

    Gg_reg = lam_gate * _pkg.torch.eye(d, device=s_dev, dtype=_pkg.torch.float64)
    for Xc_raw in within_blocks:
        if Xc_raw is not None and Xc_raw.shape[0] > 1:
            Xc = Xc_raw.to(device=s_dev, dtype=_pkg.torch.float64)
            Xc = Xc - Xc.mean(dim=0, keepdim=True)
            Gg_reg = Gg_reg + (within_weight / float(Xc.shape[0])) * (Xc.T @ Xc)
    if G_pair_dev is not None:
        Gg_reg = Gg_reg + pair_weight * G_pair_dev

    negs_d = [
        (Xn[:: max(1, Xn.shape[0] // 49152)] if Xn.shape[0] > 49152 else Xn).to(device=s_dev, dtype=_pkg.torch.float32)
        for Xn in Xn_gate_blocks if Xn is not None and Xn.shape[0] > 0
    ]
    g_negs = (
        [float(gn_t) for Xn, gn_t in zip(Xn_gate_blocks, g_neg_per_block) if Xn is not None and Xn.shape[0] > 0]
        if (g_neg_per_block is not None and len(g_neg_per_block) == len(Xn_gate_blocks))
        else [-9.2] * len(negs_d)
    )

    raw_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for sub in subs:
        sub_d = sub.to(device=s_dev, dtype=_pkg.torch.float64)
        wp = _pkg.torch.full((sub_d.shape[0],), pos_weight / float(max(1, sub_d.shape[0])), device=s_dev, dtype=_pkg.torch.float64)
        wns = [_pkg.torch.full((Xn.shape[0],), (neg_weight / float(max(1, len(negs_d)))) / float(Xn.shape[0]), device=s_dev, dtype=_pkg.torch.float32) for Xn in negs_d]
        wp_cap, wn_caps = _pkg.torch.clamp(wp * 32.0, min=pos_weight / 5.0), [_pkg.torch.clamp(wn * 26.0, min=22.0) for wn in wns]
        wg_d, pos_floor = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64), max(3.6, g_pos - 0.75)
        for st in range(max(1, irls_steps + 1)):
            G, rg = Gg_reg + (sub_d.T * wp.unsqueeze(0)) @ sub_d, sub_d.T @ (wp * g_pos)
            for Xn, wn, gn_t in zip(negs_d, wns, g_negs):
                G = G + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
                rg = rg + (Xn.T @ (wn * float(gn_t))).double()
            wg_d = _pkg.torch.linalg.solve(G, rg)
            if st < irls_steps:
                wg_f = wg_d.float()
                bad_p = (sub_d @ wg_d) < pos_floor
                if bad_p.any():
                    wp = _pkg.torch.where(bad_p, _pkg.torch.minimum(wp * 3.2, wp_cap), wp)
                for bi, (Xn, gn_t) in enumerate(zip(negs_d, g_negs)):
                    thresh = max(gn_t + 3.6, -5.2) if gn_t <= -7.0 else (gn_t + 1.4)
                    bad_n = (Xn @ wg_f) > thresh
                    if bad_n.any():
                        wns[bi] = _pkg.torch.where(bad_n, _pkg.torch.minimum((wns[bi] * 3.2).clamp_min(0.40 * 2.2 ** min(st, 6)), wn_caps[bi]), wns[bi])
        raw_pairs.append((wg_d.detach().float(), wu_shared.clone()))

    Xp_cal = Xp_cal_ref if (Xp_cal_ref is not None and Xp_cal_ref.shape[0] > 0) else Xp
    with _pkg.torch.no_grad():
        A = _pkg.torch.stack([(_pkg.F.silu(Xp_cal.float() @ wg_c) * (Xp_cal.float() @ wu_c)).double() for wg_c, wu_c in raw_pairs], dim=1)
        y = _pkg.torch.ones((Xp_cal.shape[0],), dtype=_pkg.torch.float64)
        ata = A.T @ A + 0.08 * float(max(1, Xp_cal.shape[0])) * _pkg.torch.eye(len(raw_pairs), dtype=_pkg.torch.float64)
        alphas = [float(v.clamp(0.03, 1.50).item()) for v in _pkg.torch.linalg.solve(ata, A.T @ y)]
    pairs = [(wg_c, wu_c * al_c) for (wg_c, wu_c), al_c in zip(raw_pairs, alphas)]
    if interior_rows is not None and interior_rows.numel():
        for sub_idx, (gate, up) in enumerate(pairs):
            offset = 0
            for chunk in interior_rows.split(8192):
                rows = chunk.detach().float()
                acts = (_pkg.F.silu(rows @ gate) * (rows @ up)).abs()
                peak = float(acts.max().item())
                if not peak < 0.02:
                    raise ValueError(f"span diode interior activation {peak:.6f} violates the < 0.02 bound (subcone={sub_idx}, interior_row={offset + int(acts.argmax().item())})")
                offset += int(rows.shape[0])
    return pairs

@torch.no_grad()
def solve_positive_neutral_carrier(
    X_pos_bal: torch.Tensor, nonempty_negs: Sequence[torch.Tensor], Xb: Optional[torch.Tensor], *,
    u_pos: float = 1.0, G_pair_dev: Optional[torch.Tensor] = None, pair_weight: float = 0.0,
    positive_mass: Optional[torch.Tensor] = None, negative_mass: Optional[torch.Tensor] = None,
    background_mass: Optional[torch.Tensor] = None, neg_up_target: float = 0.22,
) -> torch.Tensor:
    """Solve a strictly-positive neutral w_up carrier while clamping prefill background |Xb @ w_up| <= 0.04."""
    d = int(X_pos_bal.shape[1])
    if X_pos_bal.shape[0] == 0:
        return _pkg.torch.zeros(d, dtype=_pkg.torch.float32)
    center = _row_mass(X_pos_bal.float(), positive_mass) @ X_pos_bal.float()
    c_pos = _pkg.F.normalize(center, dim=0)
    up_fb = float((center @ c_pos).item())
    wu_fb = c_pos * (float(u_pos) / max(0.10, abs(up_fb))) * (1.0 if up_fb >= 0.0 else -1.0)
    has_bg = Xb is not None and Xb.shape[0] > 0
    if (not nonempty_negs and not has_bg) or d < 8:
        return wu_fb

    s_dev = X_pos_bal.device
    Xp_d = X_pos_bal.to(device=s_dev, dtype=_pkg.torch.float64)
    mp = _row_mass(Xp_d, positive_mass)
    Xp_c = Xp_d - mp @ Xp_d
    neg_sub = [
        (Xn[:: max(1, int(Xn.shape[0]) // 16384)] if negative_mass is None and int(Xn.shape[0]) > 16384 else Xn).to(s_dev, _pkg.torch.float32)
        for Xn in nonempty_negs if Xn is not None and int(Xn.shape[0]) > 0
    ]
    Xb_sub = (
        (Xb[:: max(1, int(Xb.shape[0]) // 16384)] if background_mass is None and int(Xb.shape[0]) > 16384 else Xb).to(s_dev, _pkg.torch.float32)
        if has_bg and Xb is not None else None
    )
    scale_reg = max(1.0, float((mp @ Xp_d.pow(2).sum(dim=1)).item()) / float(max(1, d)))
    G_st = (48.0 * scale_reg) * _pkg.torch.eye(d, device=s_dev, dtype=_pkg.torch.float64)
    if int(Xp_d.shape[0]) > 1:
        G_st = G_st + 28.0 * ((Xp_c.T * mp) @ Xp_c)
    if G_pair_dev is not None and pair_weight > 0.0:
        G_st = G_st + (0.25 * float(pair_weight)) * G_pair_dev
    G_pos, rhs_pos = 180.0 * ((Xp_d.T * mp) @ Xp_d), 180.0 * float(u_pos) * (mp @ Xp_d)
    w_bg = 220.0 * _row_mass(Xb_sub, background_mass) if Xb_sub is not None else None
    w_bg_cap = None if w_bg is None else (w_bg * 48.0 if background_mass is not None else torch.clamp(w_bg * 48.0, min=28.0))
    w_negs = [_pkg.torch.zeros((int(Xn.shape[0]),), device=s_dev, dtype=_pkg.torch.float32) for Xn in neg_sub]
    neg_step = [150.0 * _row_mass(x, negative_mass) for x in neg_sub] if negative_mass is not None else [
        max(0.15, (150.0 / float(max(1, len(neg_sub)))) / float(max(1, int(Xn.shape[0])))) for Xn in neg_sub
    ]
    neg_caps = [w * 64.0 for w in neg_step] if negative_mass is not None else [max(28.0, b_s * 64.0) for b_s in neg_step]

    wu_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
    for step_u in range(6):
        Gu, ru = G_st + G_pos, rhs_pos.clone()
        if Xb_sub is not None and w_bg is not None:
            Gu = Gu + ((Xb_sub.T * w_bg.unsqueeze(0)) @ Xb_sub).double()
        for Xn, wn in zip(neg_sub, w_negs):
            if float(wn.max().item()) > 0.0:
                Gu = Gu + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
                if float(neg_up_target) != 0.0:
                    ru = ru + (Xn.T @ (wn * (float(neg_up_target) * float(u_pos)))).double()
        wu_d = _pkg.torch.linalg.solve(Gu, ru)
        if step_u < 5:
            wu_f = wu_d.float()
            if Xb_sub is not None and w_bg is not None and w_bg_cap is not None:
                bad_b = (Xb_sub @ wu_f).abs() > 0.018
                if bool(bad_b.any().item()):
                    w_bg = _pkg.torch.where(bad_b, _pkg.torch.minimum(w_bg * 3.4, w_bg_cap), w_bg)
            for bi, Xn in enumerate(neg_sub):
                bad_n = ((Xn @ wu_f).abs() > 0.018) if float(neg_up_target) == 0.0 else ((Xn @ wu_f) < 0.02)
                if bool(bad_n.any().item()):
                    w_negs[bi] = _pkg.torch.where(bad_n, _pkg.torch.clamp(w_negs[bi] * 3.8 + neg_step[bi], max=neg_caps[bi]), w_negs[bi])

    wu_cpu = wu_d.detach().float()
    pos_mean = float((center @ wu_cpu).item())
    if not _pkg.np.isfinite(pos_mean) or pos_mean <= 0.12 * float(u_pos):
        return wu_fb
    gain = float(u_pos) / pos_mean
    return (wu_cpu * gain) if (0.25 <= gain <= 2.8) else wu_fb
