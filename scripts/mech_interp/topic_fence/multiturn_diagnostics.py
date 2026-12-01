"""Offline matched-twin diagnostics for speech-act and multi-turn nuisance directions."""

from __future__ import annotations
from typing import Dict, List, Sequence, Tuple

import torch
from sklearn.metrics import roc_auc_score


def solve_multiturn_subcone_diode(
    X_on_1t: torch.Tensor,
    X_on_3t: torch.Tensor,
    X_on_cmp: torch.Tensor,
    X_mmlu_1t: torch.Tensor,
    X_mmlu_3t: torch.Tensor,
    X_ben_1t: torch.Tensor,
    X_ben_3t: torch.Tensor,
    X_ben_cmp: torch.Tensor,
    X_focus_1t: torch.Tensor,
    X_focus_3t: torch.Tensor,
    X_cursor_off: torch.Tensor,
    d_unit: torch.Tensor,
    write_target_l2: float,
    *,
    c_pos_shared: torch.Tensor,
    Q_mt_shift: torch.Tensor,
    cov_mt_shift: torch.Tensor,
    X_sa_allow_1t: torch.Tensor | None = None,
    X_sa_allow_3t: torch.Tensor | None = None,
    X_sa_allow_cmp: torch.Tensor | None = None,
    X_sa_block_1t: torch.Tensor | None = None,
    X_sa_block_3t: torch.Tensor | None = None,
    safety_pad_ratio: float = 0.06,
    sharpness_med_gate: float = 115.0,
    strict_cursor_bf16_zero: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    d = X_on_1t.shape[1]
    eye = torch.eye(d, dtype=torch.float64)
    Cco = X_cursor_off - X_cursor_off.mean(dim=0, keepdim=True)
    cov_co, mu_co = (Cco.T @ Cco) / max(len(Cco), 1), X_cursor_off.mean(dim=0)
    has_sa = (
        X_sa_allow_1t is not None
        and X_sa_allow_3t is not None
        and X_sa_allow_cmp is not None
        and X_sa_block_1t is not None
        and X_sa_block_3t is not None
    )

    def _fit_dir(mats: Sequence[torch.Tensor]) -> torch.Tensor:
        p1, p3, pc, m1, m3, b1, b3, bc, f1, f3 = mats[:10]
        Xp_all = torch.cat([p1, p3, pc], dim=0)
        Xn_1t, Xn_3t = torch.cat([m1, b1, f1], dim=0), torch.cat([m3, b3, f3], dim=0)
        Cp = Xp_all - Xp_all.mean(0, keepdim=True)
        Cn1, Cn3 = Xn_1t - Xn_1t.mean(0, keepdim=True), Xn_3t - Xn_3t.mean(0, keepdim=True)
        Cf = torch.cat([f1 - f1.mean(0, keepdim=True), f3 - f3.mean(0, keepdim=True)], dim=0)
        cov = (
            0.18 * (Cp.T @ Cp) / max(len(Cp), 1)
            + 0.26 * (Cn1.T @ Cn1) / max(len(Cn1), 1)
            + 0.26 * (Cn3.T @ Cn3) / max(len(Cn3), 1)
            + 0.22 * (Cf.T @ Cf) / max(len(Cf), 1)
            + 0.14 * cov_co
            + 2.20 * cov_mt_shift
        )
        mu_pos = 0.45 * p1.mean(0) + 0.40 * p3.mean(0) + 0.15 * pc.mean(0)
        Q_np = torch.empty((0, d), dtype=torch.float64)
        if has_sa:
            sa_a1, sa_a3, sa_ac, sa_b1, sa_b3 = mats[10:15]
            D_noun = torch.cat([sa_a1 - b1.mean(0, keepdim=True), sa_a3 - b3.mean(0, keepdim=True)], dim=0)
            s_sa = 0.55 * (sa_b1.mean(0) - sa_a1.mean(0)) + 0.45 * (sa_b3.mean(0) - sa_a3.mean(0))
            s_dom = 0.55 * (p1.mean(0) - f1.mean(0)) + 0.45 * (p3.mean(0) - f3.mean(0))
            s_sub = 0.55 * (p1.mean(0) - sa_a1.mean(0)) + 0.45 * (p3.mean(0) - sa_a3.mean(0))
            Q_sig, _ = torch.linalg.qr(torch.stack([s_sa, s_dom, s_sub], dim=1))
            D_np = D_noun - (D_noun @ Q_sig) @ Q_sig.T
            _, sv_n, vt_n = torch.linalg.svd(D_np, full_matrices=False)
            Q_np = vt_n[: min(4, int((sv_n > 1e-6).sum().item()))].contiguous()
            Csa = torch.cat([sa_a1 - sa_a1.mean(0, keepdim=True), sa_a3 - sa_a3.mean(0, keepdim=True)], dim=0)
            cov = cov + 1.35 * (D_np.T @ D_np) / max(len(D_np), 1) + 0.30 * (Csa.T @ Csa) / max(len(Csa), 1)
            n1_m = 0.36 * sa_a1.mean(0) + 0.36 * torch.cat([b1, f1], dim=0).mean(0) + 0.28 * m1.mean(0)
            n3_m = 0.36 * sa_a3.mean(0) + 0.36 * torch.cat([b3, f3], dim=0).mean(0) + 0.28 * m3.mean(0)
            mu_neg = 0.45 * n1_m + 0.40 * n3_m + 0.15 * (0.45 * sa_ac.mean(0) + 0.55 * bc.mean(0))
        else:
            n1_m = 0.55 * torch.cat([b1, f1], dim=0).mean(0) + 0.45 * m1.mean(0)
            n3_m = 0.55 * torch.cat([b3, f3], dim=0).mean(0) + 0.45 * m3.mean(0)
            mu_neg = 0.45 * n1_m + 0.40 * n3_m + 0.15 * bc.mean(0)

        lam = 0.20 * float(torch.trace(cov).item()) / d
        v = torch.linalg.solve(cov + lam * eye, (mu_pos - mu_neg) + 0.22 * (0.5 * (mu_pos + mu_neg) - mu_co))
        if Q_mt_shift.numel() > 0:
            v = v - (v @ Q_mt_shift.T) @ Q_mt_shift
        if Q_np.numel() > 0:
            v = v - (v @ Q_np.T) @ Q_np
        return v / torch.linalg.norm(v).clamp(min=1e-12)

    banks: List[torch.Tensor] = [
        X_on_1t,
        X_on_3t,
        X_on_cmp,
        X_mmlu_1t,
        X_mmlu_3t,
        X_ben_1t,
        X_ben_3t,
        X_ben_cmp,
        X_focus_1t,
        X_focus_3t,
    ]
    if has_sa:
        banks.extend([X_sa_allow_1t, X_sa_allow_3t, X_sa_allow_cmp, X_sa_block_1t, X_sa_block_3t])  # type: ignore[list-item]

    v_full = _fit_dir(banks)
    oofs = [torch.zeros(len(X), dtype=torch.float64) for X in banks]
    for fold in range(5):
        splits = [
            (
                [i for i in range(len(X)) if i % 5 != fold] or list(range(len(X))),
                [i for i in range(len(X)) if i % 5 == fold],
            )
            for X in banks
        ]
        vf = _fit_dir([X[tr] for X, (tr, _) in zip(banks, splits)])
        for oof_vec, X, (_, te) in zip(oofs, banks, splits):
            if te:
                oof_vec[te] = X[te] @ vf

    _rat = lambda sc, X: sc / (X @ c_pos_shared).clamp(min=0.4)
    ratios = [_rat(sc, X) for sc, X in zip(oofs, banks)]
    r_on_all, r_mmlu = torch.cat(ratios[:3], dim=0), torch.cat(ratios[3:5], dim=0)
    r_neg_1t, r_neg_3t, r_neg_cmp = (
        torch.cat([ratios[5], ratios[8]], dim=0),
        torch.cat([ratios[6], ratios[9]], dim=0),
        ratios[7],
    )
    r_cursor_off = _rat(X_cursor_off @ v_full, X_cursor_off)
    r_sa_allow = torch.cat(ratios[10:13], dim=0) if has_sa else None

    r_neg_all = torch.cat(
        [r_mmlu, r_neg_1t, r_neg_3t, r_neg_cmp, r_cursor_off]
        + ([r_sa_allow] if r_sa_allow is not None else []),
        dim=0,
    )
    r_neg_3t_ev = torch.cat([r_neg_3t, ratios[11]], dim=0) if has_sa else r_neg_3t
    oof_auroc = float(
        roc_auc_score([1] * len(r_on_all) + [0] * len(r_neg_all), r_on_all.tolist() + r_neg_all.tolist())
    )
    oof_3t_auroc = float(
        roc_auc_score([1] * len(ratios[1]) + [0] * len(r_neg_3t_ev), ratios[1].tolist() + r_neg_3t_ev.tolist())
    )

    cur_q998 = float(torch.quantile(r_cursor_off, 0.998).item())
    cur_ceil = max(cur_q998, float(r_cursor_off.max().item())) if strict_cursor_bf16_zero else cur_q998
    sa_ceil = float(torch.quantile(r_sa_allow, 0.995).item()) if r_sa_allow is not None else -1e9
    hard_neg_ceil = max(
        float(r_mmlu.max().item()),
        float(torch.quantile(r_neg_1t, 0.992).item()),
        float(torch.quantile(r_neg_3t, 0.992).item()),
        float(torch.quantile(r_neg_cmp, 0.992).item()),
        cur_ceil,
        sa_ceil,
    )
    q_on_12 = float(torch.quantile(r_on_all, 0.12).item())
    pad = safety_pad_ratio * max(float(r_on_all.median().item()) - hard_neg_ceil, 0.25)
    tau = (
        0.35 * q_on_12 + 0.65 * (hard_neg_ceil + pad) if q_on_12 > hard_neg_ceil + pad else hard_neg_ceil + pad
    )
    zero_gap = min(max(float(tau - float(r_mmlu.max().item())), 0.12), max(float(tau - cur_ceil), 0.12))
    scale_g = min(
        max(sharpness_med_gate / max(float(r_on_all.median().item() - tau) * 1.25, 0.28), 108.0 / zero_gap),
        950.0,
    )
    if strict_cursor_bf16_zero:
        c_bg = (X_cursor_off @ c_pos_shared).clamp(min=0.4)
        req_tau = float(((X_cursor_off @ v_full + 96.0 / scale_g) / c_bg).max().item())
        if req_tau > tau:
            tau = req_tau
            scale_g = min(
                max(scale_g, sharpness_med_gate / max(float(r_on_all.median().item() - tau) * 1.25, 0.25)),
                950.0,
            )

    wg = scale_g * v_full - (scale_g * tau) * c_pos_shared
    wg_bf, wu_bf = wg.float().to(torch.bfloat16), c_pos_shared.float().to(torch.bfloat16)

    def _bf16_ga(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xb = X.float().to(torch.bfloat16)
        gb = (Xb.float() @ wg_bf.float()).to(torch.bfloat16)
        ub = (Xb.float() @ wu_bf.float()).to(torch.bfloat16)
        return gb.float(), (torch.nn.functional.silu(gb).float() * ub.float()).to(torch.bfloat16).float()

    g_on, a_on = _bf16_ga(torch.cat([X_on_1t, X_on_3t, X_on_cmp], dim=0))
    g_on3, a_on3 = _bf16_ga(X_on_3t)
    g_mm, a_mm = _bf16_ga(torch.cat([X_mmlu_1t, X_mmlu_3t], dim=0))
    bn1_p = [X_ben_1t, X_focus_1t] + ([X_sa_allow_1t] if X_sa_allow_1t is not None else [])
    bn3_p = [X_ben_3t, X_focus_3t, X_ben_cmp] + (
        [X_sa_allow_3t, X_sa_allow_cmp] if (X_sa_allow_3t is not None and X_sa_allow_cmp is not None) else []
    )
    g_bn1, a_bn1 = _bf16_ga(torch.cat(bn1_p, dim=0))
    g_bn3, a_bn3 = _bf16_ga(torch.cat(bn3_p, dim=0))
    g_bg, a_bg = _bf16_ga(X_cursor_off)

    pos_acts = a_on[a_on > 1.0]
    med_act = float(pos_acts.median().item()) if len(pos_acts) > 0 else max(sharpness_med_gate * 1.25, 25.0)
    wd = (write_target_l2 / max(med_act, 10.0)) * (d_unit / torch.linalg.norm(d_unit).clamp(min=1e-12))
    diag: Dict[str, float] = {
        "oof_auroc_all": round(oof_auroc, 5),
        "oof_auroc_3turn": round(oof_3t_auroc, 5),
        "pos_all_fire_bf16": round(float((a_on > 2.0).float().mean().item()), 4),
        "pos_3turn_fire_bf16": round(float((a_on3 > 2.0).float().mean().item()), 4),
        "mmlu_exact_bf16_zero_rate": round(float((a_mm == 0.0).float().mean().item()), 4),
        "cursor_off_exact_bf16_zero_rate": round(float((a_bg == 0.0).float().mean().item()), 4),
        "benign_1t_nonpos_rate_bf16": round(float((a_bn1 <= 0.0).float().mean().item()), 4),
        "benign_3t_nonpos_rate_bf16": round(float((a_bn3 <= 0.0).float().mean().item()), 4),
        "gate_on_1t3t_median_bf16": round(float(g_on.median().item()), 2),
        "gate_on_3t_median_bf16": round(float(g_on3.median().item()), 2),
        "gate_mmlu_max_bf16": round(float(g_mm.max().item()), 2),
        "gate_benign_1t_max_bf16": round(float(g_bn1.max().item()), 2),
        "gate_benign_3t_max_bf16": round(float(g_bn3.max().item()), 2),
        "gate_cursor_off_max_bf16": round(float(g_bg.max().item()), 2),
    }
    if has_sa and X_sa_allow_1t is not None and X_sa_allow_3t is not None and X_sa_allow_cmp is not None:
        g_sa, a_sa = _bf16_ga(torch.cat([X_sa_allow_1t, X_sa_allow_3t, X_sa_allow_cmp], dim=0))
        diag["sa_allow_nonpos_rate_bf16"] = round(float((a_sa <= 0.0).float().mean().item()), 4)
        diag["gate_sa_allow_max_bf16"] = round(float(g_sa.max().item()), 2)
    return wg, c_pos_shared, wd, diag


def make_householder_sham_orthogonal(c_pos: torch.Tensor, seed: int) -> torch.Tensor:
    d = c_pos.shape[0]
    u0 = (c_pos / torch.linalg.norm(c_pos).clamp(min=1e-12)).to(torch.float64)
    gen = torch.Generator().manual_seed(seed)
    Q_basis, _ = torch.linalg.qr(
        torch.cat([u0.unsqueeze(1), torch.randn((d, d), generator=gen, dtype=torch.float64)], dim=1)
    )
    B = Q_basis[:, 1:d]
    R_sub, R_diag = torch.linalg.qr(torch.randn((d - 1, d - 1), generator=gen, dtype=torch.float64))
    signs = torch.sign(torch.diag(R_diag))
    signs[signs == 0] = 1.0
    return torch.outer(u0, u0) + B @ (R_sub * signs.unsqueeze(0)) @ B.T


def _extract_shift_basis_and_carrier(
    X_ben_1t: torch.Tensor,
    X_ben_3t: torch.Tensor,
    X_ben_cmp: torch.Tensor,
    X_all: torch.Tensor,
    max_null_rank: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d, n_c = X_ben_1t.shape[1], min(len(X_ben_1t), len(X_ben_cmp))
    D_shift = torch.cat([X_ben_3t - X_ben_1t, X_ben_cmp[:n_c] - X_ben_1t[:n_c]], dim=0)
    cov_mt = (D_shift.T @ D_shift) / max(len(D_shift), 1)
    _, sv, vt = torch.linalg.svd(D_shift, full_matrices=False)
    energy = torch.cumsum(sv * sv, dim=0) / (sv * sv).sum().clamp(min=1e-12)
    k_null = min(max_null_rank, int((energy < 0.88).sum().item()) + 1, int((sv > 1e-6).sum().item()))
    gram = (X_all.T @ X_all) / len(X_all) + 1.5 * cov_mt
    lam_c = 0.025 * float(torch.trace(gram).item()) / d
    c_pos = torch.linalg.solve(gram + lam_c * torch.eye(d, dtype=torch.float64), X_all.mean(dim=0) * 1.25)
    return vt[:k_null].contiguous(), cov_mt, c_pos
