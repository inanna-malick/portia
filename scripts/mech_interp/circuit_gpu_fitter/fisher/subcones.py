"""Partition trajectories and solve Fisher reverse-bias slot pairs."""
from __future__ import annotations

from .. import fisher as _pkg
from .capture import _fit_sibling_pair_indices
from .router import _orient_fit_indices, physical_orient_fit_rows

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


def fit_sibling_pair_g_pair_whitener(
    tensors: Dict[str, torch.Tensor],
    layer: int,
    d: int,
    *, fit_trajs: set[int] | None = None, meta: dict | None = None, diagnostics: dict | None = None,
    excluded_pairs: Sequence[int] | set[int] = (),
) -> Tuple[Optional[torch.Tensor], int]:
    """Compute `G_pair = sum_p w_p d_p d_p^T` from `sibling_pairs.post_pos_mean.<L>` & `post_neg_mean.<L>` sidecar keys."""
    pos_k, neg_k = f"sibling_pairs.post_pos_mean.{layer}", f"sibling_pairs.post_neg_mean.{layer}"
    if pos_k not in tensors or neg_k not in tensors:
        if diagnostics is not None:
            diagnostics.update(status="absent", total_pairs=0, used_pairs=0)
        return None, 0
    pos_m, neg_m = tensors[pos_k].float(), tensors[neg_k].float()
    if pos_m.ndim != 2 or neg_m.shape != pos_m.shape or int(pos_m.shape[1]) != int(d):
        raise ValueError(
            f"Malformed sibling_pairs midpoint tensors for layer {layer}: pos={tuple(pos_m.shape)}, neg={tuple(neg_m.shape)}, d={d}"
        )
    n_pairs = int(pos_m.shape[0])
    keep, used = _fit_sibling_pair_indices(tensors, meta, n_pairs, fit_trajs, diagnostics, excluded_pairs)
    if not used:
        return (_pkg.torch.zeros((d, d)) if fit_trajs is None else None), 0
    w_t = tensors.get("sibling_pairs.world_weights")
    if w_t is not None and w_t.numel() != n_pairs:
        raise ValueError("sibling_pairs.world_weights must align with the pair rows")
    g_res = _pkg.compute_sibling_pair_midpoint_gram(
        pos_m[keep], neg_m[keep], world_weights=w_t.reshape(-1)[keep].float() if w_t is not None else None,
    )
    return g_res["g_pair"].to(dtype=_pkg.torch.float32), used


def _fit_residual_median(rows, traj_ids, fit_trajs):
    """Choose calibration rows before subsampling so guard worlds cannot set write norms."""
    if rows is None or not rows.numel():
        return None
    if rows.shape[0] != len(traj_ids):
        raise ValueError("Residual rows do not align with capture trajectory IDs")
    indices = range(len(traj_ids)) if fit_trajs is None else [
        i for i, trajectory in enumerate(traj_ids) if trajectory in fit_trajs
    ]
    if not indices:
        return None
    sampled = indices[::max(1, len(indices) // 4096)]
    return float(rows[list(sampled)].float().norm(dim=-1).median().item())


def split_into_spherical_subcones(
    X: torch.Tensor,
    min_internal_cos: float = 0.925,
    max_subcones: int = 3,
    min_cluster_size: int = 3,
) -> List[torch.Tensor]:
    if X.shape[0] < 2 * min_cluster_size:
        return [X]
    Xn = _pkg.F.normalize(X, dim=-1)
    S = Xn @ Xn.T
    if float(S.min().item()) >= min_internal_cos:
        return [X]

    for k in range(2, max_subcones + 1):
        flat_min = int(S.argmin().item())
        i0, i1 = flat_min // X.shape[0], flat_min % X.shape[0]
        centers = [Xn[i0], Xn[i1]]
        while len(centers) < k:
            C_stack = _pkg.torch.stack(centers, dim=0)
            max_sim_to_c = (Xn @ C_stack.T).max(dim=1).values
            centers.append(Xn[int(max_sim_to_c.argmin().item())])
        C = _pkg.torch.stack(centers, dim=0)
        labels = _pkg.torch.zeros(X.shape[0], dtype=_pkg.torch.long)
        for _ in range(8):
            labels = (Xn @ C.T).argmax(dim=1)
            C = _pkg.torch.stack([
                _pkg.F.normalize(Xn[labels == ci].mean(dim=0), dim=0) if (labels == ci).any() else C[ci]
                for ci in range(k)
            ], dim=0)

        clusters = [X[labels == ci] for ci in range(k) if int((labels == ci).sum().item()) >= min_cluster_size]
        if not clusters:
            return [X]
        if sum(c.shape[0] for c in clusters) < X.shape[0]:
            surv_c = _pkg.torch.stack([_pkg.F.normalize(c.mean(dim=0), dim=0) for c in clusters], dim=0)
            re_lbl = (Xn @ surv_c.T).argmax(dim=1)
            clusters = [X[re_lbl == ci] for ci in range(surv_c.shape[0]) if (re_lbl == ci).any()]

        worst_cos = min(
            float((_pkg.F.normalize(c, dim=-1) @ _pkg.F.normalize(c, dim=-1).T).min().item())
            for c in clusters
        )
        if worst_cos >= min_internal_cos or k == max_subcones:
            return clusters
    return [X]


def _residual_scales(width_scale, r_med, r_aux_med):
    target = width_scale
    if r_med is not None and r_med > 1.0:
        target = max(0.40 * width_scale, min(6.0 * width_scale, r_med / 21.55))
    aux = target * 1.15
    if r_aux_med is not None and r_aux_med > 1.0:
        aux = min(target * 1.35, r_aux_med / 9.20)
    return target, aux


def build_orient_stage_tables(
    meta: Dict[str, Any],
    X_all: torch.Tensor,
    traj_ids: Sequence[int],
    allowed_trajs: Optional[set[int]] = None,
    episode_ids: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], torch.Tensor]:
    ep_ids = episode_ids
    if ep_ids is None:
        ep_ids = (_pkg.segment_capture_episodes(meta, len(traj_ids), traj_ids)
                  if "oracle_decisions" in meta else traj_ids)
    physical = physical_orient_fit_rows(meta, traj_ids, allowed_trajs)
    by_rule_rows: Dict[str, List[torch.Tensor]] = {}
    by_traj_stages: Dict[int, Dict[str, List[torch.Tensor]]] = {}
    bg_indices: set[int] = set()

    for ob in meta.get("obligations", []):
        if ob.get("bank_name") != "OrientTrunk":
            continue
        rid = ob["obligation_id"]
        by_rule_rows.setdefault(rid, [])
        for idx in ob.get("positive_prompt_indices", []):
            t_id = traj_ids[idx]
            if allowed_trajs is not None and t_id not in allowed_trajs:
                continue
            by_rule_rows[rid].append(X_all[idx])
        for row in physical[rid]:
            by_traj_stages.setdefault(ep_ids[row], {}).setdefault(rid, []).append(X_all[row])
        for b_idx in ob.get("background_prompt_indices", []):
            t_id = traj_ids[b_idx]
            if allowed_trajs is None or t_id in allowed_trajs:
                bg_indices.add(int(b_idx))

    traj_means: Dict[int, Dict[str, torch.Tensor]] = {
        t_id: {rid: _pkg.torch.stack(rows, dim=0).mean(dim=0) for rid, rows in rmap.items()}
        for t_id, rmap in by_traj_stages.items()
    }
    d = int(X_all.shape[1])
    raw_by_rule = {
        rid: (_pkg.torch.stack(rows, dim=0) if rows else _pkg.torch.zeros((0, d)))
        for rid, rows in by_rule_rows.items()
    }
    sorted_bg = sorted(bg_indices)
    X_bg = X_all[sorted_bg] if sorted_bg else _pkg.torch.zeros((0, d))
    return raw_by_rule, traj_means, X_bg


def compute_trajectory_pair_midpoint_gram(
    traj_means: Dict[int, Dict[str, torch.Tensor]],
    d: int,
    protected_contrast_pairs: Sequence[Sequence[str]],
) -> Tuple[torch.Tensor, int]:
    rule_global_means: Dict[str, torch.Tensor] = {}
    all_rules = sorted({rid for stages in traj_means.values() for rid in stages})
    for r in all_rules:
        r_rows = [stages[r].double() for stages in traj_means.values() if r in stages]
        if r_rows:
            rule_global_means[r] = _pkg.torch.stack(r_rows, dim=0).mean(dim=0)

    contrast_vecs: List[torch.Tensor] = []
    for pair in protected_contrast_pairs:
        if len(pair) == 2 and pair[0] in rule_global_means and pair[1] in rule_global_means:
            diff = rule_global_means[pair[0]] - rule_global_means[pair[1]]
            if float(diff.norm().item()) > 1e-6:
                contrast_vecs.append(diff / diff.norm())

    Q_intent = _pkg.torch.linalg.qr(_pkg.torch.stack(contrast_vecs, dim=1))[0] if contrast_vecs else None

    G_pair = _pkg.torch.zeros((d, d), dtype=_pkg.torch.float64)
    n_pairs_used = 0
    for i in range(len(all_rules)):
        ra = all_rules[i]
        for j in range(i + 1, len(all_rules)):
            rb = all_rules[j]
            shared = [
                0.5 * (stages[ra] + stages[rb]).double()
                for stages in traj_means.values()
                if ra in stages and rb in stages
            ]
            if len(shared) >= 2:
                M = _pkg.torch.stack(shared, dim=0)
                Mc = M - M.mean(dim=0, keepdim=True)
                if Q_intent is not None:
                    Mc = Mc - (Mc @ Q_intent) @ Q_intent.T
                G_pair += (Mc.T @ Mc) / float(len(shared))
                n_pairs_used += 1

    return G_pair, n_pairs_used


def _row_mass(rows: torch.Tensor, weights: Optional[torch.Tensor]) -> torch.Tensor:
    """Unit mass on this physical role, preserving the relative mass of its roots."""
    n = len(rows)
    if weights is None:
        return torch.full((n,), 1 / max(n, 1), dtype=rows.dtype, device=rows.device)
    w = weights.to(device=rows.device, dtype=rows.dtype).reshape(-1)
    if len(w) != n or not torch.isfinite(w).all() or (w <= 0).any():
        raise ValueError("invalid Fisher row mass")
    return w / w.sum() if n else w


def _correct_physical_gate(gate, up, metric, positives, negatives, siblings, gate_band):
    """Minimum Fisher-metric correction in the span of measured, fit-only constraints."""
    negative_ceiling, sibling_floor, sibling_ceiling, positive_target, negative_target = gate_band.reshape(-1).tolist()
    if not negative_target <= negative_ceiling < sibling_floor <= 0 < positive_target <= sibling_ceiling:
        raise ValueError("invalid native gate targets and sibling band")
    # A single physical row is a single constraint irrespective of its root/lane multiplicity.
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
    score = rows @ gate
    physical = rows @ gate.bfloat16().double()
    # Choose a neutral sibling gate for the forbidden SiLU trough, and preserve
    # the strong dormant branch. A coincident positive retains its signed band.
    carrier = rows @ up.bfloat16().double()
    neutral = sib & ~neg & (physical > negative_ceiling) & (
        (physical < sibling_floor) | (physical > sibling_ceiling)
        | (torch.nn.functional.silu(physical) * carrier < 0)
    )
    low = pos & (physical < 0.5)
    high = neg & (physical > negative_ceiling)
    if not (neutral | low | high).any():
        return gate
    desired = score.clone()
    desired[neutral] = 0
    desired[low | (neutral & pos)] = positive_target
    desired[high] = negative_target
    # C delta = desired - C gate, minimizing delta.T @ G @ delta with the
    # original final IRLS metric. The SVD handles dependent physical rows.
    chol = torch.linalg.cholesky(metric)
    whitened = torch.linalg.solve_triangular(chol, rows.T, upper=False).T
    displacement = torch.linalg.pinv(whitened) @ (desired - score)
    return gate + torch.linalg.solve_triangular(chol.T, displacement[:, None], upper=True)[:, 0]


def solve_fisher_reverse_bias_slot_pair(
    X_pos_bal: torch.Tensor,
    X_neg_list: Sequence[torch.Tensor],
    X_bg: torch.Tensor,
    within_centered_blocks: Sequence[torch.Tensor],
    G_pair: Optional[torch.Tensor] = None,
    *,
    pos_weight: float = 95.0,
    neg_weight: float = 85.0,
    bg_weight: float = 18.0,
    within_weight: float = 60.0,
    pair_weight: float = 180.0,
    lam: float = 55.0,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    u_pos: float = 1.0,
    irls_steps: int = 5,
    irls_neg_thresh: float = -2.6,
    irls_neg_mult: float = 2.05,
    irls_bg_thresh: float = -4.5,
    min_pos_row_cap: Optional[float] = None,
    min_neg_row_cap: Optional[float] = None,
    centroid_ray_up: bool = True,
    positive_mass: Optional[torch.Tensor] = None,
    negative_mass: Optional[torch.Tensor] = None,
    background_mass: Optional[torch.Tensor] = None,
    within_mass: Optional[Sequence[torch.Tensor]] = None,
    physical_gate_band: Optional[torch.Tensor] = None,
    same_mode_fit_siblings: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d = int(X_pos_bal.shape[1])
    s_dev = X_pos_bal.device
    Xp = X_pos_bal.to(device=s_dev, dtype=_pkg.torch.float64)

    G_reg = lam * _pkg.torch.eye(d, device=s_dev, dtype=_pkg.torch.float64)
    for idx, Xc_raw in enumerate(within_centered_blocks):
        if Xc_raw is not None and Xc_raw.shape[0] > 1:
            Xc = Xc_raw.to(device=s_dev, dtype=_pkg.torch.float64)
            mass = _row_mass(Xc, within_mass[idx] if within_mass is not None else None)
            Xc = Xc - mass @ Xc
            G_reg = G_reg + within_weight * ((Xc.T * mass) @ Xc)

    if G_pair is not None and pair_weight > 0.0:
        G_reg = G_reg + pair_weight * G_pair.to(device=s_dev, dtype=_pkg.torch.float64)

    nonempty_negs = [
        Xn.to(device=s_dev, dtype=_pkg.torch.float32) for Xn in X_neg_list if Xn is not None and Xn.shape[0] > 0
    ]
    if background_mass is None and X_bg is not None and X_bg.shape[0] > 49152:
        bg_stride = max(1, X_bg.shape[0] // 49152)
        X_bg = X_bg[::bg_stride]
    Xb = X_bg.to(device=s_dev, dtype=_pkg.torch.float32) if (X_bg is not None and X_bg.shape[0] > 0) else None

    if negative_mass is not None and len(nonempty_negs) != 1:
        raise ValueError("weighted role must have one native negative row table")
    w_pos_rows = _row_mass(Xp, positive_mass) * pos_weight
    w_neg_rows = [_row_mass(x, negative_mass) * neg_weight / len(nonempty_negs) for x in nonempty_negs]
    w_bg_rows = _row_mass(Xb, background_mass) * bg_weight if Xb is not None else None
    eff_min_p = float(min_pos_row_cap) if min_pos_row_cap is not None else (pos_weight / 14.0)
    eff_min_n = (
        float(min_neg_row_cap)
        if min_neg_row_cap is not None
        else ((neg_weight / float(max(1, len(nonempty_negs)))) / 14.0)
    )
    w_pos_cap = _pkg.torch.clamp(w_pos_rows * 28.0, min=eff_min_p)
    w_neg_caps = [_pkg.torch.clamp(wn * 18.0, min=eff_min_n) for wn in w_neg_rows]
    w_bg_cap = _pkg.torch.clamp(w_bg_rows * 48.0, min=bg_weight / 20.0) if w_bg_rows is not None else None

    # A duplicated physical row shares its entire IRLS mass and cap with its copies.
    if positive_mass is not None:
        w_pos_cap = w_pos_rows * 28.0
        w_neg_caps = [w * 18.0 for w in w_neg_rows]
        w_bg_cap = None if w_bg_rows is None else w_bg_rows * 48.0

    wg_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
    wu_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
    pos_irl_floor = max(3.5, g_pos - 0.45)

    for step_idx in range(max(1, irls_steps + 1)):
        G = G_reg + (Xp.T * w_pos_rows.unsqueeze(0)) @ Xp
        rhs_g = Xp.T @ (w_pos_rows * g_pos)
        rhs_u = Xp.T @ (w_pos_rows * u_pos)

        for Xn, wn in zip(nonempty_negs, w_neg_rows):
            G = G + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
            rhs_g = rhs_g + (Xn.T @ (wn * float(g_neg))).double()

        if Xb is not None and w_bg_rows is not None:
            G = G + ((Xb.T * w_bg_rows.unsqueeze(0)) @ Xb).double()
            rhs_g = rhs_g + (Xb.T @ (w_bg_rows * float(g_neg))).double()

        wg_d = _pkg.torch.linalg.solve(G, rhs_g)
        if not centroid_ray_up and step_idx == 0:
            wu_d = _pkg.torch.linalg.solve(G, rhs_u)

        if step_idx < irls_steps:
            wg_f = wg_d.float()
            gp_cur = Xp @ wg_d
            bad_p = gp_cur < pos_irl_floor
            if bad_p.any():
                w_pos_rows = _pkg.torch.where(bad_p, _pkg.torch.minimum(w_pos_rows * 3.5, w_pos_cap), w_pos_rows)
            for bi, Xn in enumerate(nonempty_negs):
                gn_cur = Xn @ wg_f
                bad_n = gn_cur > irls_neg_thresh
                if bad_n.any():
                    w_neg_rows[bi] = _pkg.torch.where(
                        bad_n,
                        _pkg.torch.minimum(w_neg_rows[bi] * irls_neg_mult, w_neg_caps[bi]),
                        w_neg_rows[bi],
                    )
            if Xb is not None and w_bg_rows is not None and w_bg_cap is not None:
                gb_cur = Xb @ wg_f
                bad_b = gb_cur > irls_bg_thresh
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
                )
            else:
                wu = _pkg.torch.zeros(d, dtype=_pkg.torch.float32)
        else:
            wu = wu_d.detach().float()
            up_vals = X_pos_bal @ wu
            up_mean = float((_row_mass(Xp,positive_mass) @ up_vals.double()).item()) if up_vals.numel() > 0 else 1.0
            if abs(up_mean) > 0.05:
                wu = wu * (u_pos / up_mean)

    if physical_gate_band is not None:
        siblings = Xp[:0] if same_mode_fit_siblings is None else same_mode_fit_siblings
        wg_d = _correct_physical_gate(wg_d, wu, G, Xp, nonempty_negs, siblings, physical_gate_band)
    return wg_d.detach().float(), wu


def _split_subcones_centered_outliers(
    X: torch.Tensor,
    *,
    min_cos: float = 0.78,
    max_k: int = 3,
    min_sz: int = 2,
    center_mean: bool = False,
) -> List[torch.Tensor]:
    if X.shape[0] <= max(1, min_sz) or max_k <= 1:
        return [X]
    base = (X - X.mean(dim=0, keepdim=True)) if (center_mean and X.shape[0] >= 8) else X
    norms = base.norm(dim=-1, keepdim=True)
    if float(norms.min().item()) < 1e-6:
        base = X
    Xn = _pkg.F.normalize(base, dim=-1)
    S = Xn @ Xn.T
    if float(S.min().item()) >= min_cos:
        return [X]

    eff_max = min(max_k, X.shape[0] // max(1, min_sz))
    if eff_max <= 1:
        return [X]
    for k in range(2, eff_max + 1):
        flat_min = int(S.argmin().item())
        i0, i1 = flat_min // X.shape[0], flat_min % X.shape[0]
        centers = [Xn[i0], Xn[i1]]
        while len(centers) < k:
            c_stack = _pkg.torch.stack(centers, dim=0)
            max_sim = (Xn @ c_stack.T).max(dim=1).values
            centers.append(Xn[int(max_sim.argmin().item())])
        C = _pkg.torch.stack(centers, dim=0)
        labels = (Xn @ C.T).argmax(dim=1)
        for _ in range(6):
            C = _pkg.torch.stack([
                _pkg.F.normalize(Xn[labels == ci].mean(dim=0), dim=0) if (labels == ci).any() else C[ci]
                for ci in range(k)
            ], dim=0)
            labels = (Xn @ C.T).argmax(dim=1)
        clusters = [X[labels == ci] for ci in range(k) if int((labels == ci).sum().item()) >= min_sz]
        if not clusters:
            return [X]
        if sum(c.shape[0] for c in clusters) < X.shape[0]:
            surv = _pkg.torch.stack([
                _pkg.F.normalize((base[labels == ci]).mean(dim=0), dim=0)
                for ci in range(k)
                if int((labels == ci).sum().item()) >= min_sz
            ], dim=0)
            re_lbl = (Xn @ surv.T).argmax(dim=1)
            clusters = [X[re_lbl == ci] for ci in range(surv.shape[0]) if (re_lbl == ci).any()]
        worst_cos = min(
            float((_pkg.F.normalize(c, dim=-1) @ _pkg.F.normalize(c, dim=-1).T).min().item())
            for c in clusters
        )
        if worst_cos >= min_cos or k == eff_max:
            return clusters
    return [X]


def _polish_up_outliers(up, metric, positives, negatives):
    """Iteratively null up to 8 worst outlier rows per block at minimum Fisher cost, holding mean positive response fixed."""
    cur = up
    pos_mean = positives.mean(dim=0)
    base_pos_err = (positives @ up - 1).abs().max()
    active_rows = []
    for _ in range(4):
        errors = [(block @ cur.float()).abs() for block in negatives]
        added = False
        for block, err in zip(negatives, errors):
            bad_idx = (err > 0.025).nonzero(as_tuple=False).reshape(-1)
            if bad_idx.numel() == 0:
                continue
            top_local = err[bad_idx].topk(min(8, int(bad_idx.numel()))).indices
            for r_i in bad_idx[top_local].tolist():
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
        improved = all(
            (block @ candidate.float()).abs().max() <= o_err.max() + 1e-6
            for block, o_err in zip(negatives, orig_errors)
        )
        if improved and (positives @ candidate - 1).abs().max() <= base_pos_err + 1e-6:
            cur = candidate
        else:
            break
    return cur


def _solve_two_factor_span_diode(
    Xp: torch.Tensor,
    Xn_gate_blocks: Sequence[torch.Tensor],
    Xn_up_blocks: Sequence[torch.Tensor],
    within_blocks: Sequence[torch.Tensor],
    *,
    Xp_up_ref: Optional[torch.Tensor] = None,
    Xp_cal_ref: Optional[torch.Tensor] = None,
    interior_rows: Optional[torch.Tensor] = None,
    G_pair: Optional[torch.Tensor] = None,
    max_subcones: int = 2,
    min_internal_cos: float = 0.82,
    min_cluster_size: int = 2,
    center_subcone_mean: bool = False,
    g_pos: float = 6.0,
    g_neg_per_block: Optional[Sequence[float]] = None,
    pos_weight: float = 280.0,
    neg_weight: float = 250.0,
    within_weight: float = 35.0,
    pair_weight: float = 0.0,
    lam_gate: float = 85.0,
    lam_up: float = 140.0,
    irls_steps: int = 8,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Two-factor `SwiGLU` (`w_gate ⊗ w_up`) span-cursor diode solver with Partition-of-Unity ridge:
      1. Solves `w_up` for `(Xp_up_ref -> +1.0, Xn_up_blocks -> 0.0)` with IRLS clamping on
         off-cursor `|Xn @ w_up|`, eliminating residual leakage even across the `-1.28` `SiLU` trough.
      2. Splits `Xp` into unimodal sub-cones (`max_subcones`) without `-8.0` sibling canyons and
         solves per-subcone `w_gate` against per-block `g_neg_per_block` targets.
      3. Calibrates per-subcone `alpha_c` via Partition-of-Unity ridge so
         `∑_c α_c SiLU(Xp_cal @ wg_c) * (Xp_cal @ wu_c) ≈ 1.0`.
    """
    d = int(Xp.shape[1])
    s_dev = Xp.device
    subs = _pkg._split_subcones_centered_outliers(
        Xp,
        min_cos=min_internal_cos,
        max_k=max(1, max_subcones),
        min_sz=max(1, min_cluster_size),
        center_mean=center_subcone_mean,
    )

    Xp_u = (Xp_up_ref if (Xp_up_ref is not None and Xp_up_ref.shape[0] > 0) else Xp).to(
        device=s_dev, dtype=_pkg.torch.float64
    )
    up_negs = [
        (Xn[:: max(1, Xn.shape[0] // 49152)] if Xn.shape[0] > 49152 else Xn).to(device=s_dev, dtype=_pkg.torch.float32)
        for Xn in Xn_up_blocks
        if Xn is not None and Xn.shape[0] > 0
    ]
    G_pair_dev = G_pair.to(device=s_dev, dtype=_pkg.torch.float64) if (G_pair is not None and pair_weight > 0.0) else None

    if up_negs:
        ru = (220.0 / float(max(1, Xp_u.shape[0]))) * Xp_u.sum(dim=0)
        wn_u_list = [
            _pkg.torch.full(
                (Xnu.shape[0],),
                (300.0 / float(len(up_negs))) / float(Xnu.shape[0]),
                device=s_dev,
                dtype=_pkg.torch.float32,
            )
            for Xnu in up_negs
        ]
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
                        wn_u_list[bi] = _pkg.torch.where(
                            bad_u, (wn_u_list[bi] * 3.0).clamp(min=0.35 * 2.2 ** u_step, max=24.0), wn_u_list[bi]
                        )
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
        for Xn in Xn_gate_blocks
        if Xn is not None and Xn.shape[0] > 0
    ]
    if g_neg_per_block is not None and len(g_neg_per_block) == len(Xn_gate_blocks):
        g_negs = [
            float(gn_t)
            for Xn, gn_t in zip(Xn_gate_blocks, g_neg_per_block)
            if Xn is not None and Xn.shape[0] > 0
        ]
    else:
        g_negs = [-9.2] * len(negs_d)

    raw_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for sub in subs:
        sub_d = sub.to(device=s_dev, dtype=_pkg.torch.float64)
        wp = _pkg.torch.full(
            (sub_d.shape[0],), pos_weight / float(max(1, sub_d.shape[0])), device=s_dev, dtype=_pkg.torch.float64
        )
        wns = [
            _pkg.torch.full(
                (Xn.shape[0],),
                (neg_weight / float(max(1, len(negs_d)))) / float(Xn.shape[0]),
                device=s_dev,
                dtype=_pkg.torch.float32,
            )
            for Xn in negs_d
        ]
        wp_cap = _pkg.torch.clamp(wp * 32.0, min=pos_weight / 5.0)
        wn_caps = [_pkg.torch.clamp(wn * 26.0, min=22.0) for wn in wns]
        wg_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
        pos_floor = max(3.6, g_pos - 0.75)
        for st in range(max(1, irls_steps + 1)):
            G = Gg_reg + (sub_d.T * wp.unsqueeze(0)) @ sub_d
            rg = sub_d.T @ (wp * g_pos)
            for Xn, wn, gn_t in zip(negs_d, wns, g_negs):
                G = G + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
                rg = rg + (Xn.T @ (wn * float(gn_t))).double()
            wg_d = _pkg.torch.linalg.solve(G, rg)
            if st < irls_steps:
                wg_f = wg_d.float()
                gp_cur = sub_d @ wg_d
                bad_p = gp_cur < pos_floor
                if bad_p.any():
                    wp = _pkg.torch.where(bad_p, _pkg.torch.minimum(wp * 3.2, wp_cap), wp)
                for bi, (Xn, gn_t) in enumerate(zip(negs_d, g_negs)):
                    gn_cur = Xn @ wg_f
                    thresh = max(gn_t + 3.6, -5.2) if gn_t <= -7.0 else (gn_t + 1.4)
                    bad_n = gn_cur > thresh
                    if bad_n.any():
                        boosted = (wns[bi] * 3.2).clamp_min(0.40 * 2.2 ** min(st, 6))
                        wns[bi] = _pkg.torch.where(bad_n, _pkg.torch.minimum(boosted, wn_caps[bi]), wns[bi])
        raw_pairs.append((wg_d.detach().float(), wu_shared.clone()))

    Xp_cal = Xp_cal_ref if (Xp_cal_ref is not None and Xp_cal_ref.shape[0] > 0) else Xp
    with _pkg.torch.no_grad():
        act_cols = [
            (_pkg.F.silu(Xp_cal.float() @ wg_c) * (Xp_cal.float() @ wu_c)).double()
            for wg_c, wu_c in raw_pairs
        ]
        A = _pkg.torch.stack(act_cols, dim=1)
        y = _pkg.torch.ones((Xp_cal.shape[0],), dtype=_pkg.torch.float64)
        ata = A.T @ A + 0.08 * float(max(1, Xp_cal.shape[0])) * _pkg.torch.eye(len(raw_pairs), dtype=_pkg.torch.float64)
        sol = _pkg.torch.linalg.solve(ata, A.T @ y)
        alphas = [float(v.clamp(0.03, 1.50).item()) for v in sol]
    pairs = [(wg_c, wu_c * al_c) for (wg_c, wu_c), al_c in zip(raw_pairs, alphas)]
    if interior_rows is not None and interior_rows.numel():
        for sub_idx, (gate, up) in enumerate(pairs):
            offset = 0
            for chunk in interior_rows.split(8192):
                rows = chunk.detach().float()
                acts = (_pkg.F.silu(rows @ gate) * (rows @ up)).abs()
                peak = float(acts.max().item())
                if not peak < 0.02:
                    worst_row = offset + int(acts.argmax().item())
                    raise ValueError(
                        f"span diode interior activation {peak:.6f} violates the < 0.02 bound "
                        f"(subcone={sub_idx}, interior_row={worst_row})"
                    )
                offset += int(rows.shape[0])
    return pairs


@torch.no_grad()
def solve_positive_neutral_carrier(
    X_pos_bal: torch.Tensor,
    nonempty_negs: Sequence[torch.Tensor],
    Xb: Optional[torch.Tensor],
    *,
    u_pos: float = 1.0,
    G_pair_dev: Optional[torch.Tensor] = None,
    pair_weight: float = 0.0,
    positive_mass: Optional[torch.Tensor] = None,
    negative_mass: Optional[torch.Tensor] = None,
    background_mass: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Solve a strictly-positive neutral `w_up` carrier eliminating `(-SiLU_trough) * (-w_up) > 0`
    competitor leaks while clamping prefill background `|Xb @ w_up| <= 0.04`."""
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
    np_r = max(1, int(Xp_d.shape[0]))
    mp = _row_mass(Xp_d, positive_mass)
    Xp_c = Xp_d - mp @ Xp_d
    neg_sub = [
        (
            Xn[:: max(1, int(Xn.shape[0]) // 16384)]
            if negative_mass is None and int(Xn.shape[0]) > 16384
            else Xn
        ).to(s_dev, _pkg.torch.float32)
        for Xn in nonempty_negs
        if Xn is not None and int(Xn.shape[0]) > 0
    ]
    Xb_sub = (
        (
            Xb[:: max(1, int(Xb.shape[0]) // 16384)]
            if background_mass is None and int(Xb.shape[0]) > 16384
            else Xb
        ).to(s_dev, _pkg.torch.float32)
        if has_bg and Xb is not None
        else None
    )
    scale_reg = max(1.0, float((mp @ Xp_d.pow(2).sum(dim=1)).item()) / float(max(1, d)))
    G_st = (48.0 * scale_reg) * _pkg.torch.eye(d, device=s_dev, dtype=_pkg.torch.float64)
    if np_r > 1:
        G_st = G_st + 28.0 * ((Xp_c.T * mp) @ Xp_c)
    if G_pair_dev is not None and pair_weight > 0.0:
        G_st = G_st + (0.25 * float(pair_weight)) * G_pair_dev
    G_pos, rhs_pos = 180.0 * ((Xp_d.T * mp) @ Xp_d), 180.0 * float(u_pos) * (mp @ Xp_d)
    w_bg = 220.0 * _row_mass(Xb_sub, background_mass) if Xb_sub is not None else None
    w_bg_cap = (
        None
        if w_bg is None
        else (w_bg * 48.0 if background_mass is not None else torch.clamp(w_bg * 48.0, min=28.0))
    )
    w_negs = [_pkg.torch.zeros((int(Xn.shape[0]),), device=s_dev, dtype=_pkg.torch.float32) for Xn in neg_sub]
    neg_step = [
        max(0.15, (150.0 / float(max(1, len(neg_sub)))) / float(max(1, int(Xn.shape[0])))) for Xn in neg_sub
    ]
    neg_caps = [max(28.0, b_s * 64.0) for b_s in neg_step]

    if negative_mass is not None:
        neg_step = [150.0 * _row_mass(x, negative_mass) for x in neg_sub]
        neg_caps = [w * 64.0 for w in neg_step]

    wu_d = _pkg.torch.zeros(d, device=s_dev, dtype=_pkg.torch.float64)
    for step_u in range(6):
        Gu, ru = G_st + G_pos, rhs_pos.clone()
        if Xb_sub is not None and w_bg is not None:
            Gu = Gu + ((Xb_sub.T * w_bg.unsqueeze(0)) @ Xb_sub).double()
        for Xn, wn in zip(neg_sub, w_negs):
            if float(wn.max().item()) > 0.0:
                Gu = Gu + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
                ru = ru + (Xn.T @ (wn * (0.22 * float(u_pos)))).double()
        wu_d = _pkg.torch.linalg.solve(Gu, ru)
        if step_u < 5:
            wu_f = wu_d.float()
            if Xb_sub is not None and w_bg is not None and w_bg_cap is not None:
                bad_b = (Xb_sub @ wu_f).abs() > 0.018
                if bool(bad_b.any().item()):
                    w_bg = _pkg.torch.where(bad_b, _pkg.torch.minimum(w_bg * 3.4, w_bg_cap), w_bg)
            for bi, Xn in enumerate(neg_sub):
                bad_n = (Xn @ wu_f) < 0.02
                if bool(bad_n.any().item()):
                    w_negs[bi] = _pkg.torch.where(
                        bad_n, _pkg.torch.clamp(w_negs[bi] * 3.8 + neg_step[bi], max=neg_caps[bi]), w_negs[bi]
                    )

    wu_cpu = wu_d.detach().float()
    pos_mean = float((center @ wu_cpu).item())
    if not _pkg.np.isfinite(pos_mean) or pos_mean <= 0.12 * float(u_pos):
        return wu_fb
    gain = float(u_pos) / pos_mean
    return (wu_cpu * gain) if (0.25 <= gain <= 2.8) else wu_fb
