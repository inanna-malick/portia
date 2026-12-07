"""Station S2 (`@scaffold`): Rank-`r` input-dependent `NoPE[rot_d:hd]` relational `Q <-> K` subspace bridge.

Projects `upstream_layer = gqa_layer - 1` column/type representations into `copy_heads`'s
`NoPE[rot_d:hd]` query/key subspaces so matched columns beat same-DDL decoys
with off-cursor leakage `< 0.02`. Writers annihilate all value rows, the
protected query gates and the declared forbidden basis. A measured shortage
of full-head null directions permits protection of the declared heads alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp.model_hooks import _get_layers, apply_exact_rmsnorm, inspect_hf_norm_spec

from .types import RelationalBridgeReceipt, RelationalMatchPair, SwiGLUCoefficients


_MAX_ON_WRITE_RATIO = 0.18


def _check_tensor(
    t: Any, ndim: int, d: int, name: str, *, min_rows: int = 0, device: torch.device | None = None
) -> torch.Tensor:
    ok = isinstance(t, torch.Tensor) and t.ndim == ndim and int(t.shape[-1]) == d and (ndim == 1 or int(t.shape[0]) >= min_rows)
    if not ok:
        got = tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__
        raise ValueError(f"{name} invalid shape {got} (expected ndim={ndim}, width={d}, min_rows={min_rows})")
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains non-finite values")
    return t.detach().to(device=t.device if device is None else device, dtype=torch.float64)


def _eval_norm_f32(norm_mod: nn.Module | None, x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    if norm_mod is None:
        return x
    if isinstance(norm_mod, nn.LayerNorm):
        w = norm_mod.weight.detach().to(device=x.device, dtype=torch.float32) if getattr(norm_mod, "weight", None) is not None else None
        b = norm_mod.bias.detach().to(device=x.device, dtype=torch.float32) if getattr(norm_mod, "bias", None) is not None else None
        return F.layer_norm(x, (int(x.shape[-1]),), weight=w, bias=b, eps=float(norm_mod.eps))
    if "RMSNorm" in type(norm_mod).__name__ or hasattr(norm_mod, "_portia_rmsnorm_convention"):
        return apply_exact_rmsnorm(x, scale, eps=eps)
    params = list(norm_mod.parameters())
    dev, dt = (params[0].device, params[0].dtype) if params else (x.device, torch.float32)
    return norm_mod(x.to(device=dev, dtype=dt)).detach().to(device=x.device, dtype=torch.float32)


def _head_norm_tangent(module, pre_norm, scale, epsilon):
    """Mean head-coordinate Jacobian on fit rows, before slicing away rotary coordinates."""
    width = pre_norm.shape[1]
    identity = torch.eye(width, dtype=pre_norm.dtype, device=pre_norm.device)
    if module is None:
        return identity
    if isinstance(module, nn.LayerNorm):
        pre_norm = pre_norm - pre_norm.mean(dim=-1, keepdim=True)
        identity = identity - 1.0 / width
    elif "RMSNorm" not in type(module).__name__ and not hasattr(module, "_portia_rmsnorm_convention"):
        raise ValueError(f"Unsupported head normalization for S2 tangent: {type(module).__name__}")
    inv_rms = torch.rsqrt(pre_norm.square().mean(dim=-1) + epsilon)
    radial = pre_norm.T @ (pre_norm * inv_rms.pow(3).unsqueeze(1)) / (width * len(pre_norm))
    return scale.to(device=pre_norm.device, dtype=pre_norm.dtype)[:, None] * (inv_rms.mean() * identity - radial)


def _resolve_gqa_geometry(model: nn.Module, attn: nn.Module, o_cols: int) -> tuple[int, float]:
    cfg = getattr(model, "config", None)
    tcfg = getattr(cfg, "text_config", None) or getattr(cfg, "language_config", None) or cfg
    hd = next(
        (int(nw.numel()) for a in ("q_norm", "k_norm") if isinstance((nw := getattr(getattr(attn, a, None), "weight", None)), torch.Tensor) and int(nw.numel()) > 0),
        None,
    )
    if hd is None:
        for cand in (getattr(attn, "head_dim", None), getattr(tcfg, "head_dim", None) if tcfg is not None else None):
            if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0:
                hd = int(cand)
                break
    if hd is None:
        nh = getattr(tcfg, "num_attention_heads", None) if tcfg is not None else None
        if isinstance(nh, int) and not isinstance(nh, bool) and nh > 0 and o_cols % nh == 0:
            hd = o_cols // nh
    if hd is None or hd <= 0:
        raise ValueError("Cannot infer positive head_dim from self_attn or model.config")

    raw_prf: Any = None
    for owner in (tcfg, cfg):
        if owner is None or raw_prf is not None:
            continue
        for r_attr in ("rope_parameters", "rope_scaling"):
            r_dict = getattr(owner, r_attr, None)
            if isinstance(r_dict, dict) and r_dict.get("partial_rotary_factor") is not None:
                raw_prf = r_dict["partial_rotary_factor"]
                break
        if raw_prf is None and getattr(owner, "partial_rotary_factor", None) is not None:
            raw_prf = getattr(owner, "partial_rotary_factor")
    if raw_prf is None:
        raw_prf = getattr(attn, "partial_rotary_factor", None)
    if raw_prf is None:
        return hd, 0.25
    if isinstance(raw_prf, bool) or not isinstance(raw_prf, (int, float)) or not math.isfinite(float(raw_prf)):
        raise ValueError(f"Invalid partial_rotary_factor={raw_prf!r}")
    return hd, float(raw_prf)


def _fit_cursor_gate(X_pos: torch.Tensor, X_off: torch.Tensor, diffs: torch.Tensor | None) -> torch.Tensor:
    np_r, d, dev = int(X_pos.shape[0]), int(X_pos.shape[1]), X_pos.device
    msq = max(1e-6, float(X_pos.pow(2).sum().item()) / float(max(1, np_r)))
    G_reg = (0.03 * msq) * torch.eye(d, dtype=torch.float64, device=dev)
    if np_r > 1:
        Xc = X_pos - X_pos.mean(dim=0, keepdim=True)
        G_reg = G_reg + (6.0 / float(np_r)) * (Xc.T @ Xc)
    if diffs is not None and int(diffs.shape[0]) > 0:
        G_reg = G_reg + (5.0 / float(diffs.shape[0])) * (diffs.T @ diffs)

    w_pos = torch.full((np_r,), 260.0 / float(np_r), dtype=torch.float64, device=dev)
    w_pos_cap = w_pos * 180.0
    n_off = int(X_off.shape[0])
    w_off = torch.full((n_off,), 380.0 / float(max(1, n_off)), dtype=torch.float64, device=dev) if n_off > 0 else None
    w_off_cap = (w_off * 1800.0).clamp_min(120.0) if w_off is not None else None

    wg = torch.zeros(d, dtype=torch.float64, device=dev)
    for step in range(14):
        G = G_reg + (X_pos.T * w_pos.unsqueeze(0)) @ X_pos
        rhs = X_pos.T @ (w_pos * 5.2)
        if w_off is not None and n_off > 0:
            G = G + (X_off.T * w_off.unsqueeze(0)) @ X_off
            rhs = rhs + X_off.T @ (w_off * -10.4)
        wg = torch.linalg.solve(G, rhs)
        if step < 13:
            bad_p = (X_pos @ wg) < 4.0
            if bool(bad_p.any().item()):
                w_pos = torch.where(bad_p, torch.minimum(w_pos * 3.4, w_pos_cap), w_pos)
            if w_off is not None and w_off_cap is not None and n_off > 0:
                bad_n = (X_off @ wg) > -9.3
                if bool(bad_n.any().item()):
                    w_off = torch.where(bad_n, torch.minimum(w_off * 4.5, w_off_cap), w_off)

    min_p = float((X_pos @ wg).min().item())
    max_n = float((X_off @ wg).max().item()) if n_off > 0 else -12.0
    if min_p > 0.05 and max_n < -0.05 and (max_n > -9.4 or min_p < 4.0):
        wg = wg * min(200.0, max(1.0, -9.6 / max_n, 4.2 / min_p))
    return wg


def _fit_multichannel_up(
    X_t: torch.Tensor, Y_t: torch.Tensor, w_t: torch.Tensor, X_off: torch.Tensor, wg: torch.Tensor, lam_s: float
) -> torch.Tensor:
    d, eff_r, dev = int(X_t.shape[1]), int(Y_t.shape[1]), X_t.device
    G_base = max(1e-8, 1.5e-3 * lam_s) * torch.eye(d, dtype=torch.float64, device=dev) + (X_t.T * w_t.unsqueeze(0)) @ X_t
    rhs = (X_t.T * w_t.unsqueeze(0)) @ Y_t
    n_off = int(X_off.shape[0])
    if n_off == 0:
        return torch.linalg.solve(G_base, rhs).T.contiguous()

    silu_off = F.silu((X_off @ wg).float()).double().abs()
    w_off = (320.0 / float(n_off)) * (1.0 + 60.0 * silu_off).pow(2)
    w_off_cap = (w_off * 900.0).clamp_min(140.0)
    W_up_T = torch.zeros((d, eff_r), dtype=torch.float64, device=dev)
    for step in range(8):
        W_up_T = torch.linalg.solve(G_base + (X_off.T * w_off.unsqueeze(0)) @ X_off, rhs)
        if step < 7:
            proj_n = (X_off @ W_up_T).norm(dim=-1)
            bad = ((silu_off * proj_n) > 0.0015) | (proj_n > 0.025)
            if not bool(bad.any().item()):
                break
            w_off = torch.where(bad, torch.minimum(w_off * 4.5, w_off_cap), w_off)
    return W_up_T.T.contiguous()


def _build_signatures(
    X_ddl: torch.Tensor, X_qry: torch.Tensor, decoys_list: Sequence[torch.Tensor], eff_r: int
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    n_p, dev = int(X_ddl.shape[0]), X_ddl.device
    q_base = X_qry - X_qry.mean(dim=0, keepdim=True) if n_p > 1 else X_qry
    c_rows = [
        F.normalize(df if float(df.norm().item()) > 1e-8 else X_ddl[i], dim=0, eps=1e-12)
        for i in range(n_p)
        if (df := X_ddl[i] - decoys_list[i].mean(dim=0)) is not None
    ]
    q_rows = [
        F.normalize(q_base[i] if float(q_base[i].norm().item()) > 1e-8 else X_qry[i], dim=0, eps=1e-12)
        for i in range(n_p)
    ]
    U_s, S_s, _ = torch.linalg.svd(torch.cat([torch.stack(c_rows), 0.5 * torch.stack(q_rows)], dim=1), full_matrices=False)
    if eff_r == 1:
        T = torch.ones((1, 1), dtype=torch.float64, device=dev) if n_p == 1 else torch.where(U_s[:, :1] >= 0.0, 1.0, -1.0)
    else:
        k_av, s0 = min(eff_r, int(U_s.shape[1])), max(1e-12, float(S_s[0].item()))
        T_raw = torch.zeros((n_p, eff_r), dtype=torch.float64, device=dev)
        T_raw[:, :k_av] = U_s[:, :k_av] * (S_s[:k_av] / torch.sqrt(S_s[:k_av].pow(2) + (0.15 * s0) ** 2)).unsqueeze(0)
        for i in range(n_p):
            if float(T_raw[i].norm().item()) < 1e-4:
                T_raw[i, i % eff_r] = 1.0
        T = F.normalize(T_raw, dim=-1, eps=1e-12)

    pure_decoys: list[tuple[torch.Tensor, list[int]]] = []
    for i, dec_mat in enumerate(decoys_list):
        for m in range(int(dec_mat.shape[0])):
            y, yn = dec_mat[m], max(1e-6, float(dec_mat[m].norm().item()))
            if any(float((y - X_ddl[j]).norm().item()) <= 1e-4 * yn for j in range(n_p)):
                continue
            hit = next((owners for y_ex, owners in pure_decoys if float((y - y_ex).norm().item()) <= 1e-4 * yn), None)
            if hit is None:
                pure_decoys.append((y, [i]))
            elif i not in hit:
                hit.append(i)

    dec_targets: list[tuple[torch.Tensor, torch.Tensor]] = []
    for y, owners in pure_decoys:
        t_sum = T[owners].sum(dim=0)
        tsn = float(t_sum.norm().item())
        if tsn > 1e-4:
            t_dec = (-1.0 if eff_r == 1 else -0.80) * (t_sum / tsn)
        elif eff_r > len(owners):
            _, s_o, vh_o = torch.linalg.svd(T[owners], full_matrices=True)
            t_dec = vh_o[min(int((s_o > 1e-6).sum().item()), eff_r - 1)]
        else:
            t_dec = torch.zeros(eff_r, dtype=torch.float64, device=dev)
        dec_targets.append((y, t_dec))
    return T, dec_targets


def _row_space_basis(mat: torch.Tensor) -> tuple[torch.Tensor, float]:
    if not mat.numel():
        return mat.double(), 0.0
    _, S, Vh = torch.linalg.svd(mat.double(), full_matrices=False)
    s0 = float(S[0].item()) if S.numel() > 0 else 0.0
    r = int((S > 1e-10 * max(1.0, s0)).sum().item()) if s0 > 0.0 else 0
    return Vh[:r], s0


def _protected_subspaces(fixed_bases, gate: torch.Tensor):
    bases = [*fixed_bases, _row_space_basis(gate)]
    scale = max(scale for _, scale in bases)
    for basis, _ in bases:
        if len(basis) == gate.shape[1]:
            return basis, basis[:, :0], scale
    rows = torch.cat([basis for basis, _ in bases])
    if not len(rows):
        return rows, torch.eye(gate.shape[1], dtype=gate.dtype, device=gate.device), 0.0
    _, singular, vh = torch.linalg.svd(rows, full_matrices=rows.shape[0] < rows.shape[1])
    rank = int((singular > 1e-9 * singular[0]).sum().item())
    return vh[:rank], vh[rank:].T.contiguous(), scale


@dataclass
class _RelationalRows:
    # Keys contain all matched rows, followed by each same-DDL decoy group.
    keys: torch.Tensor
    queries: torch.Tensor
    raw_keys: torch.Tensor
    raw_queries: torch.Tensor
    decoy_counts: list[int]

    def split_keys(self, rows):
        return rows.split([len(self.queries), *self.decoy_counts])

    @classmethod
    def collect(cls, pairs, width, fold, *, device: torch.device | None = None):
        keys, queries, decoys, raw_keys, raw_queries, raw_decoys = [], [], [], [], [], []
        target_dev = device
        for i, pair in enumerate(pairs):
            if target_dev is None and isinstance(getattr(pair, "x_ddl_pos", None), torch.Tensor):
                target_dev = pair.x_ddl_pos.device
            for attr, group, ndim in (
                ("x_ddl_pos", keys, 1), ("x_qry_pos", queries, 1), ("x_ddl_decoys", decoys, 2),
                ("ddl_residual", raw_keys, 1), ("query_residual", raw_queries, 1), ("decoy_residuals", raw_decoys, 2),
            ):
                group.append(_check_tensor(getattr(pair, attr), ndim, width, f"{fold}[{i}].{attr}", min_rows=1, device=target_dev))
            if len(raw_decoys[-1]) != len(decoys[-1]):
                raise ValueError(f"{fold}[{i}] decoy operands and raw residuals have different row counts")
        return cls(torch.cat([torch.stack(keys), *decoys]), torch.stack(queries),
                   torch.cat([torch.stack(raw_keys), *raw_decoys]), torch.stack(raw_queries),
                   [len(group) for group in decoys])


def _write_ratios(delta: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    write = delta.double().norm(dim=1)
    raw = residual.double().norm(dim=1)
    # A zero baseline admits only a zero increment. Keep every positive denominator exact.
    return torch.where((raw == 0) & (write == 0), 0., write / raw)


def _writes(rows: torch.Tensor, coef: SwiGLUCoefficients) -> torch.Tensor:
    x = rows.float()
    return (F.silu(x @ coef.gate.T) * (x @ coef.up.T)) @ coef.down


def _coefficients(gate: torch.Tensor, up: torch.Tensor, writes: torch.Tensor) -> SwiGLUCoefficients:
    channels = 2 * up.shape[0]
    return SwiGLUCoefficients(
        gate.float().expand(channels, -1),
        up.float().repeat_interleave(2, dim=0),
        (0.5 * writes.T.float()).repeat_interleave(2, dim=0),
    )


@torch.no_grad()
def fit_relational_bridge(
    model: nn.Module,
    gqa_layer: int,
    edge_pairs: Sequence[RelationalMatchPair],
    X_ddl_off: torch.Tensor,
    X_qry_off: torch.Tensor,
    X_bg: torch.Tensor,
    *,
    v_forb_basis: torch.Tensor | None = None,
    rank_r: int = 6,
    guard_pairs: Sequence[RelationalMatchPair] = (),
    requested_heads: tuple[int, ...] | None = None,
) -> RelationalBridgeReceipt:
    """Compile a rank-`r` input-dependent `NoPE[rot_d:hd]` `Q <-> K` bridge at `upstream_layer = gqa_layer - 1`."""
    layers = _get_layers(model)
    if isinstance(gqa_layer, bool) or not isinstance(gqa_layer, int) or not (1 <= gqa_layer < len(layers)):
        raise ValueError(f"gqa_layer={gqa_layer!r} out of range [1, {len(layers)})")
    if isinstance(rank_r, bool) or not isinstance(rank_r, int) or rank_r < 1:
        raise ValueError(f"rank_r={rank_r!r} must be >= 1")
    if not edge_pairs:
        raise ValueError("edge_pairs must be non-empty")

    gqa_block, upstream_layer = layers[gqa_layer], gqa_layer - 1
    attn = getattr(gqa_block, "self_attn", None)
    if attn is None:
        raise ValueError(f"layers[{gqa_layer}] missing self_attn")

    wq = attn.q_proj.weight.detach().to(dtype=torch.float64)
    wk = attn.k_proj.weight.detach().to(dtype=torch.float64)
    wv = attn.v_proj.weight.detach().to(dtype=torch.float64)
    wo = attn.o_proj.weight.detach().to(dtype=torch.float64)
    bq = attn.q_proj.bias.detach().float() if getattr(attn.q_proj, "bias", None) is not None else None
    bk = attn.k_proj.bias.detach().float() if getattr(attn.k_proj, "bias", None) is not None else None

    d = int(wq.shape[1])
    if int(wk.shape[1]) != d or int(wv.shape[1]) != d or int(wo.shape[0]) != d or int(wk.shape[0]) != int(wv.shape[0]):
        raise ValueError("Inconsistent self_attn projection dimensions")
    up_mlp = getattr(layers[upstream_layer], "mlp", None)
    if up_mlp is not None and getattr(up_mlp, "down_proj", None) is not None and int(up_mlp.down_proj.weight.shape[0]) != d:
        raise ValueError("upstream_layer mlp width mismatch")

    hd, rotary_factor = _resolve_gqa_geometry(model, attn, int(wo.shape[1]))
    if int(wo.shape[1]) < hd or int(wo.shape[1]) % hd != 0 or int(wk.shape[0]) < hd or int(wk.shape[0]) % hd != 0:
        raise ValueError(f"Attention projections incompatible with head_dim={hd}")
    num_q_h, num_kv_h = int(wo.shape[1]) // hd, int(wk.shape[0]) // hd
    if num_q_h < num_kv_h or num_q_h % num_kv_h != 0:
        raise ValueError(f"Invalid GQA head counts num_q_h={num_q_h}, num_kv_h={num_kv_h}")
    grp = num_q_h // num_kv_h

    if int(wq.shape[0]) not in (num_q_h * hd, 2 * num_q_h * hd):
        raise ValueError(f"Unsupported q_proj shape {tuple(wq.shape)} for num_q_h={num_q_h}, hd={hd}")
    has_interleaved_gate = int(wq.shape[0]) == 2 * num_q_h * hd

    rot_exact = hd * rotary_factor
    rot_d = int(round(rot_exact)) if abs(rot_exact - round(rot_exact)) < 1e-6 else int(rot_exact)
    if not (0.0 < rotary_factor < 1.0) or rot_d <= 0 or rot_d >= hd:
        raise ValueError(f"Invalid NoPE slice rot_d={rot_d} for hd={hd}, partial_rotary_factor={rotary_factor}")
    pass_d = hd - rot_d

    fit = _RelationalRows.collect(edge_pairs, d, "fit")
    work_dev = fit.keys.device
    wq, wk, wv, wo = (t.to(device=work_dev, dtype=torch.float64) for t in (wq, wk, wv, wo))
    bq = bq.to(device=work_dev, dtype=torch.float32) if bq is not None else None
    bk = bk.to(device=work_dev, dtype=torch.float32) if bk is not None else None
    X_ddl_pos, *decoys_l = fit.split_keys(fit.keys)
    X_qry_pos = fit.queries
    X_ddl_off_d = _check_tensor(X_ddl_off, 2, d, "X_ddl_off", device=work_dev)
    X_qry_off_d = _check_tensor(X_qry_off, 2, d, "X_qry_off", device=work_dev)
    X_bg_d = _check_tensor(X_bg, 2, d, "X_bg", device=work_dev)
    v_forb_d = _check_tensor(v_forb_basis, 2, d, "v_forb_basis", device=work_dev) if v_forb_basis is not None else None

    def _norm_spec(mod: nn.Module | None, width: int) -> tuple[torch.Tensor, float]:
        ps = list(mod.parameters()) if mod is not None else []
        _, s, eps = inspect_hf_norm_spec(mod, width, ps[0].device if ps else work_dev, model=model)
        return s.to(device=work_dev, dtype=torch.float32), eps

    in_norm_mod, q_norm_mod, k_norm_mod = getattr(gqa_block, "input_layernorm", None), getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
    gamma_in_f32, in_eps = _norm_spec(in_norm_mod, d)
    q_norm_f32, q_eps = _norm_spec(q_norm_mod, hd)
    k_norm_f32, k_eps = _norm_spec(k_norm_mod, hd)
    gamma_in, q_norm_d, k_norm_d = gamma_in_f32.double(), q_norm_f32.double(), k_norm_f32.double()

    X_ddl_u = F.normalize(X_ddl_pos, dim=-1, eps=1e-12)
    head_scores = sorted(
        (
            (
                0.5 * float((wo[:, h * hd : (h + 1) * hd].T * (wv[(h // grp) * hd : (h // grp + 1) * hd] * gamma_in.unsqueeze(0))).sum().item()) / float(d)
                + 0.5 * float((X_ddl_u * ((X_ddl_u @ (wv[(h // grp) * hd : (h // grp + 1) * hd] * gamma_in.unsqueeze(0)).T) @ wo[:, h * hd : (h + 1) * hd].T)).sum(dim=-1).mean().item()),
                -h,
            )
            for h in range(num_q_h)
        ),
        reverse=True,
    )
    copy_heads = tuple(int(-nh) for _, nh in head_scores[: min(3, num_q_h)])
    if requested_heads is not None:
        if not requested_heads or len(set(requested_heads)) != len(requested_heads) or any(not 0 <= h < num_q_h for h in requested_heads):
            raise ValueError("invalid Rust-allocated GQA copy heads")
        copy_heads = requested_heads
    wv_scaled = wv * gamma_in.unsqueeze(0)
    gate_by_head = (wq.reshape(num_q_h, 2 * hd, d)[:, hd:] * gamma_in
                    if has_interleaved_gate else wq[:0].reshape(0, hd, d))
    gate_scaled = gate_by_head.reshape(-1, d)
    off_head_gate = None
    fixed_bases = [_row_space_basis(wv_scaled)]
    if v_forb_d is not None:
        fixed_bases.append(_row_space_basis(v_forb_d))
    Q_forb, B_null, constraint_scale = _protected_subspaces(fixed_bases, gate_scaled)
    if (B_null.shape[1] < 2 * rank_r and has_interleaved_gate
            and requested_heads is not None and len(copy_heads) < num_q_h):
        gate_scaled = gate_by_head[list(copy_heads)].reshape(-1, d)
        off_head_gate = gate_by_head[[h for h in range(num_q_h) if h not in copy_heads]].reshape(-1, d)
        Q_forb, B_null, constraint_scale = _protected_subspaces(fixed_bases, gate_scaled)
    null_dim = int(B_null.shape[1])
    if null_dim < 2 * rank_r:
        raise ValueError(f"Nullspace dimension {null_dim} < {2 * rank_r} for planned rank {rank_r} after V, query-gate and forbidden protection")
    eff_r = min(rank_r, len(edge_pairs), int(pass_d))
    if eff_r < rank_r:
        raise ValueError(f"physical rank {eff_r} cannot satisfy planned rank {rank_r}")

    inv_hc = 1.0 / math.sqrt(float(len(copy_heads)))
    q_subs, k_subs = [], []
    query_inputs = _eval_norm_f32(in_norm_mod, X_qry_pos.float(), gamma_in_f32, in_eps).double()
    key_inputs = _eval_norm_f32(in_norm_mod, X_ddl_pos.float(), gamma_in_f32, in_eps).double()
    for h in copy_heads:
        q_start = h * (2 * hd if has_interleaved_gate else hd)
        k_start = (h // grp) * hd
        for start, weight, bias, inputs, norm, scale, epsilon, outputs in (
            (q_start, wq, bq, query_inputs, q_norm_mod, q_norm_d, q_eps, q_subs),
            (k_start, wk, bk, key_inputs, k_norm_mod, k_norm_d, k_eps, k_subs),
        ):
            head = weight[start:start + hd]
            pre_norm = F.linear(inputs, head, bias[start:start + hd].double() if bias is not None else None)
            tangent = _head_norm_tangent(norm, pre_norm, scale, epsilon)
            outputs.append((tangent[rot_d:] @ ((head * gamma_in) @ B_null)) * inv_hc)

    U_qe, S_qe, Vh_qe = torch.linalg.svd(torch.cat(q_subs, dim=0), full_matrices=False)
    U_ke, S_ke, Vh_ke = torch.linalg.svd(torch.cat(k_subs, dim=0), full_matrices=False)
    if S_qe.numel() == 0 or S_ke.numel() == 0 or float(S_qe[0].item()) <= 1e-12 or float(S_ke[0].item()) <= 1e-12:
        raise ValueError("Degenerate zero NoPE Q/K projection inside ker(Q_forb)")

    dq_inv = 1.0 / torch.sqrt(S_qe.pow(2) + (0.08 * float(S_qe[0].item())) ** 2)
    dk_inv = 1.0 / torch.sqrt(S_ke.pow(2) + (0.08 * float(S_ke[0].item())) ** 2)
    P_k, _, Ph_q = torch.linalg.svd((U_ke * (S_ke * dk_inv).unsqueeze(0)).T @ (U_qe * (S_qe * dq_inv).unsqueeze(0)), full_matrices=False)
    Z_k, Z_q = Vh_ke.T @ (dk_inv.unsqueeze(1) * P_k[:, :eff_r]), Vh_qe.T @ (dq_inv.unsqueeze(1) * Ph_q.T[:, :eff_r])

    wd_sc = min(1.0, 5.0 / max(1.0, constraint_scale))

    def _lift_writers(Z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = B_null @ Z
        for _ in range(2):
            if Q_forb.numel() > 0:
                u = u - Q_forb.T @ (Q_forb @ u)
        cn = u.norm(dim=0).clamp_min(1e-12)
        u_unit = u / cn.unsqueeze(0)
        if Q_forb.numel() > 0:
            u_unit = F.normalize(u_unit - Q_forb.T @ (Q_forb @ u_unit), dim=0, eps=1e-12)
        return u_unit * wd_sc, (cn / float(cn.min().item())).clamp(1.0, 4.0) / wd_sc

    U_key, s_key = _lift_writers(Z_k)
    U_qry, s_qry = _lift_writers(Z_q)

    X_off_key, X_off_qry = torch.cat([X_ddl_off_d, X_bg_d], dim=0), torch.cat([X_qry_off_d, X_bg_d], dim=0)
    diff_cat = torch.cat([key - decoys for key, decoys in zip(X_ddl_pos, decoys_l)])
    wg_key, wg_qry = _fit_cursor_gate(X_ddl_pos, X_off_key, diff_cat), _fit_cursor_gate(X_qry_pos, X_off_qry, None)

    T_sig, decoy_targets = _build_signatures(X_ddl_pos, X_qry_pos, decoys_l, eff_r)
    gk_pos = F.silu((X_ddl_pos @ wg_key).float()).double().clamp_min(0.25)
    gq_pos = F.silu((X_qry_pos @ wg_qry).float()).double().clamp_min(0.25)

    k_rows, k_ys = [X_ddl_pos], [(T_sig * s_key.unsqueeze(0)) / gk_pos.unsqueeze(1)]
    k_ws = [torch.full((len(edge_pairs),), 240.0 / float(len(edge_pairs)), dtype=torch.float64, device=work_dev)]
    if decoy_targets:
        X_dp, T_dp = torch.stack([it[0] for it in decoy_targets]), torch.stack([it[1] for it in decoy_targets])
        gk_dp = F.silu((X_dp @ wg_key).float()).double().abs().clamp_min(0.5 * float(gk_pos.median().item()))
        k_rows.append(X_dp)
        k_ys.append((T_dp * s_key.unsqueeze(0)) / gk_dp.unsqueeze(1))
        k_ws.append(torch.full((len(decoy_targets),), 190.0 / float(len(decoy_targets)), dtype=torch.float64, device=work_dev))

    lam_k = float(diff_cat.pow(2).sum().item()) / float(max(1, int(diff_cat.shape[0])))
    qc = X_qry_pos - X_qry_pos.mean(dim=0, keepdim=True) if len(edge_pairs) > 1 else X_qry_pos
    lam_q = float(qc.pow(2).sum().item()) / float(len(edge_pairs))
    if lam_q <= 1e-10:
        lam_q = float(X_qry_pos.pow(2).sum().item()) / float(len(edge_pairs))

    W_up_k0 = _fit_multichannel_up(torch.cat(k_rows), torch.cat(k_ys), torch.cat(k_ws), X_off_key, wg_key, lam_k)
    W_up_q0 = _fit_multichannel_up(
        X_qry_pos,
        (T_sig * s_qry.unsqueeze(0)) / gq_pos.unsqueeze(1),
        torch.full((len(edge_pairs),), 240.0 / float(len(edge_pairs)), dtype=torch.float64, device=work_dev),
        X_off_qry,
        wg_qry,
        lam_q,
    )

    wq_f32, wk_f32 = wq.float(), wk.float()

    def _nope(r_f: torch.Tensor, is_q: bool) -> torch.Tensor:
        x_sa = _eval_norm_f32(in_norm_mod, r_f, gamma_in_f32, in_eps)
        if is_q:
            ql = F.linear(x_sa, wq_f32, bq)
            qr = ql.view(-1, num_q_h, 2 * hd)[..., :hd] if has_interleaved_gate else ql.view(-1, num_q_h, hd)
            return _eval_norm_f32(q_norm_mod, qr, q_norm_f32, q_eps)[:, :, rot_d:hd]
        kr = F.linear(x_sa, wk_f32, bk).view(-1, num_kv_h, hd)
        return _eval_norm_f32(k_norm_mod, kr, k_norm_f32, k_eps)[:, :, rot_d:hd]

    def _margin(rows, key_write=0., query_write=0.) -> float:
        qn_all = _nope(rows.raw_queries.float() + query_write, True)
        kp_all, *decoys = rows.split_keys(_nope(rows.raw_keys.float() + key_write, False))
        total = 0.
        for i, kd_all in enumerate(decoys):
            p_dot = sum(float((qn_all[i, h] * kp_all[i, h // grp]).sum()) for h in copy_heads)
            d_dots = sum((kd_all[:, h // grp, :] * qn_all[i, h]).sum(dim=-1) for h in copy_heads)
            total += (p_dot - float(d_dots.mean())) / len(copy_heads)
        return total / len(decoys)

    def _bleed(rows, coef) -> float:
        if not len(rows):
            return 0.
        x = rows.float()
        acts = F.silu(x @ coef.gate.T) * (x @ coef.up.T)
        return max(float((acts @ coef.down).norm(dim=1).max()), float(acts.abs().max()))

    def fit_budget(writes, raw, off, coef):
        unit_ratio = float(_write_ratios(writes, raw).max())
        if not math.isfinite(unit_ratio):
            raise ValueError("fit ON write is non-finite or has a nonzero increment on a zero raw residual")
        # Leave two BF16 ulps of headroom for rounding the published factors.
        budget = _MAX_ON_WRITE_RATIO * (1. - 2 * torch.finfo(torch.bfloat16).eps)
        cap = budget / unit_ratio if unit_ratio > 0. else 1.
        off_at_unit = _bleed(off, coef)
        return min(cap, 0.014 / off_at_unit) if off_at_unit > 0. else cap

    unit_key = _coefficients(wg_key, W_up_k0, U_key)
    unit_query = _coefficients(wg_qry, W_up_q0, U_qry)
    k0, q0 = _writes(fit.keys, unit_key), _writes(fit.queries, unit_query)
    cap_k = fit_budget(k0, fit.raw_keys, X_off_key, unit_key)
    cap_q = fit_budget(q0, fit.raw_queries, X_off_qry, unit_query)
    margin_before = _margin(fit)
    # Within the Fit trust region select the greatest signed margin gain per unit of write.
    # Both arms and the maximum per-row perturbation scale by f.
    fraction = max((0.125, 0.25, 0.5, 0.75, 1.0),
                   key=lambda f: (_margin(fit, k0 * (f * cap_k), q0 * (f * cap_q)) - margin_before) / f)
    key = _coefficients(wg_key, W_up_k0 * (fraction * cap_k), U_key)
    query = _coefficients(wg_qry, W_up_q0 * (fraction * cap_q), U_qry)
    off_cursor_act_max = max(_bleed(X_off_key, key), _bleed(X_off_qry, query))

    def measure(fold, rows, before):
        kw, qw = _writes(rows.keys, key), _writes(rows.queries, query)
        ratios = torch.cat((_write_ratios(kw, rows.raw_keys), _write_ratios(qw, rows.raw_queries)))
        maximum = float(ratios.max())
        if not maximum <= _MAX_ON_WRITE_RATIO:
            raise ValueError(f"{fold} ON write / raw residual ratio {maximum:.6g} exceeds {_MAX_ON_WRITE_RATIO}")
        after = _margin(rows, kw, qw)
        if not after > before:
            raise ValueError(f"{fold} relational margin failed to improve: before={before:.4f}, after={after:.4f}")
        return (before, after), maximum, float(torch.quantile(ratios, 0.5))

    (_, margin_after), fit_max, fit_median = measure("fit", fit, margin_before)
    wv_leak_max, gate_leak_max, forb_leak_max, off_head_leak_max = 0.0, 0.0, 0.0, 0.0
    for col in torch.cat((key.down, query.down)).double():
        wv_leak_max = max(wv_leak_max, float((wv_scaled @ col).norm().item()))
        gate_leak_max = max(gate_leak_max, float((gate_scaled @ col).norm().item()))
        if v_forb_d is not None and v_forb_d.numel() > 0:
            forb_leak_max = max(forb_leak_max, float((v_forb_d @ col).norm().item()))
        if off_head_gate is not None:
            off_head_leak_max = max(off_head_leak_max, float((off_head_gate @ col).norm().item()))

    if not max(wv_leak_max, gate_leak_max, forb_leak_max) < 1e-5:
        raise ValueError(f"Nullspace leak bound violated: wv={wv_leak_max:.3e}, q_gate={gate_leak_max:.3e}, forb={forb_leak_max:.3e}")
    if not (off_cursor_act_max < 0.02):
        raise ValueError(f"Off-cursor activation bound violated: {off_cursor_act_max:.6f} >= 0.02")
    guard_margins = guard_max = guard_median = None
    if guard_pairs:
        guard = _RelationalRows.collect(guard_pairs, d, "guard", device=work_dev)
        guard_margins, guard_max, guard_median = measure("guard", guard, _margin(guard))

    return RelationalBridgeReceipt(
        upstream_layer=int(upstream_layer),
        gqa_layer=int(gqa_layer),
        rank_r=int(eff_r),
        copy_heads=copy_heads,
        guard_margins=guard_margins,
        fit_max_on_write_ratio=fit_max,
        fit_median_on_write_ratio=fit_median,
        guard_max_on_write_ratio=guard_max,
        guard_median_on_write_ratio=guard_median,
        key=key,
        query=query,
        wv_leak_max=float(wv_leak_max),
        q_gate_leak_max=float(gate_leak_max),
        q_gate_off_head_leak_max=off_head_leak_max if off_head_gate is not None else None,
        forb_leak_max=float(forb_leak_max),
        off_cursor_act_max=float(off_cursor_act_max),
        mean_matched_vs_decoy_margin_before=float(margin_before),
        mean_matched_vs_decoy_margin_after=float(margin_after),
    )
