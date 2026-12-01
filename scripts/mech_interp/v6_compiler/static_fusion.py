"""Station S4: Cross-bank static `.safetensors` fusion with `bf16` bisimulation verification.

Unifies Pillar 1 and Pillar 2 by refitting each dynamic `CartridgeBank`'s `(w_gate, w_up)` SwiGLU
diodes against all *other* banks' captured token rows as global off-cursor negatives, packing every
bank into globally disjoint `[base_m .. base_m + R_total)` slots inside a `permanent_static`
manifest, and verifying `torch.bfloat16` bisimulation against dynamic per-token bank switching.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .types import StaticFusionReceipt
from worker_common.banks import validate_mlp_bundle_tensors, validate_mlp_slot_ownership

_MAX_WIRE_LAYER_INDEX: int = 1024
_ACTIVE_WRITE_L2_FLOOR: float = 1e-3
_ParsedEntry = tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]


def _is_canonical_layer_key(raw: Any) -> bool:
    return (
        isinstance(raw, str) and bool(raw) and raw.isascii() and raw.isdigit()
        and not (len(raw) > 1 and raw.startswith("0")) and 0 <= int(raw) < _MAX_WIRE_LAYER_INDEX
    )


def _solve_spd(gram: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    try:
        return torch.linalg.solve(gram, rhs)
    except RuntimeError:
        return torch.linalg.lstsq(gram, rhs).solution


def _parse_matrix(raw: Any, shape: tuple[int, int], name: str, dev: torch.device) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        if raw.dtype == torch.bool or raw.is_complex():
            raise ValueError(f"Invalid tensor dtype for {name}: {raw.dtype}")
        mat = raw.detach().to(device=dev, dtype=torch.float32)
        if tuple(mat.shape) != shape or not bool(torch.isfinite(mat).all().item()):
            raise ValueError(f"Invalid shape or non-finite values in {name}: {tuple(mat.shape)}")
        return mat
    r_exp, c_exp = shape
    if not isinstance(raw, (list, tuple)) or len(raw) != r_exp:
        raise ValueError(f"Invalid row count for {name}: expected {shape}")
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) != c_exp:
            raise ValueError(f"Invalid column count for {name}: expected {shape}")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in row):
            raise ValueError(f"Non-finite or invalid scalar in {name}")
    return torch.tensor(raw, dtype=torch.float32, device=dev)


def _parse_and_validate(
    manifest: dict[str, Any], tensors: dict[str, torch.Tensor], row_banks: Sequence[str],
    bisimulation_tol_bf16: float, max_cross_bank_leak_f32: float,
) -> tuple[int, int, tuple[str, ...], dict[str, dict[str, list[_ParsedEntry]]], dict[str, list[_ParsedEntry]]]:
    if not isinstance(manifest, dict) or not isinstance(tensors, dict):
        raise ValueError("manifest and tensors must be dicts")
    for name, val in (("bisimulation_tol_bf16", bisimulation_tol_bf16), ("max_cross_bank_leak_f32", max_cross_bank_leak_f32)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid {name}={val!r}: expected finite float >= 0.0")

    base_m = manifest.get("base_intermediate_size")
    if isinstance(base_m, bool) or not isinstance(base_m, int) or base_m <= 0:
        raise ValueError(f"Invalid base_intermediate_size={base_m!r}: expected int > 0")
    hdr = manifest.get("header")
    if hdr is not None and not isinstance(hdr, dict):
        raise ValueError("manifest['header'] must be a dict when present")
    if isinstance(hdr, dict) and hdr.get("base_intermediate_size", base_m) != base_m:
        raise ValueError("Conflicting base_intermediate_size between manifest and header")

    if isinstance(row_banks, (str, bytes)) or not isinstance(row_banks, Sequence) or not row_banks:
        raise ValueError("row_banks must be a non-empty sequence of bank name strings")
    if any(not isinstance(b, str) or not b.strip() for b in row_banks):
        raise ValueError("All elements of row_banks must be non-empty strings")
    n_rows = len(row_banks)

    banks = manifest.get("banks")
    if not isinstance(banks, dict):
        raise ValueError("manifest['banks'] must be a dict")
    perm_raw = manifest.get("permanent_static")
    if perm_raw is not None and not isinstance(perm_raw, dict):
        raise ValueError("manifest['permanent_static'] must be a dict when present")

    groups = [(b, lm) for b, lm in banks.items()]
    if any(not isinstance(b, str) or not b.strip() or not isinstance(lm, dict) for b, lm in groups):
        raise ValueError("Invalid bank entry in manifest['banks']")
    if isinstance(perm_raw, dict) and perm_raw:
        groups.append(("__permanent_static__", perm_raw))

    layer_set = {l_str for _, l_map in groups for l_str in l_map}
    if not layer_set or any(not _is_canonical_layer_key(l_str) for l_str in layer_set):
        raise ValueError("Invalid or empty layer keys in manifest['banks']")
    sorted_layers = tuple(sorted(layer_set, key=int))

    d_model: int | None = None
    dev_by_layer: dict[str, torch.device] = {}
    for l_str in sorted_layers:
        act_key = f"activations.{l_str}"
        if act_key not in tensors:
            raise ValueError(f"Missing required activation tensor {act_key!r}")
        x_t = tensors[act_key]
        if not isinstance(x_t, torch.Tensor) or not x_t.is_floating_point() or x_t.ndim != 2:
            raise ValueError(f"{act_key!r} must be a 2D floating-point torch.Tensor")
        if int(x_t.shape[0]) != n_rows or int(x_t.shape[1]) <= 0 or not bool(torch.isfinite(x_t).all().item()):
            raise ValueError(f"{act_key!r} has invalid shape {tuple(x_t.shape)} or non-finite values")
        d_cur = int(x_t.shape[1])
        if d_model is not None and d_model != d_cur:
            raise ValueError(f"Inconsistent hidden dimension across layers: {d_model} vs {d_cur}")
        d_model, dev_by_layer[l_str] = d_cur, x_t.device

    assert d_model is not None
    if isinstance(hdr, dict) and any(hdr.get(k, d_model) != d_model for k in ("hidden_dim", "d_model")):
        raise ValueError("Header hidden_dim / d_model mismatches activation tensor width")

    parsed_banks: dict[str, dict[str, list[_ParsedEntry]]] = {}
    parsed_perm: dict[str, list[_ParsedEntry]] = {}
    total_entries = 0
    for b_name, l_map in groups:
        dst_lmap = parsed_perm if b_name == "__permanent_static__" else parsed_banks.setdefault(b_name, {})
        for l_str, entries in l_map.items():
            if not isinstance(entries, list):
                raise ValueError(f"Entries for bank={b_name!r} layer={l_str!r} must be a list")
            raw_pairs: list[tuple[int, int, dict[str, Any]]] = []
            for ent in entries:
                if not isinstance(ent, dict):
                    raise ValueError(f"Slot entry in bank={b_name!r} layer={l_str!r} must be a dict")
                lo, hi = ent.get("slot_lo"), ent.get("slot_hi")
                if any(isinstance(x, bool) or not isinstance(x, int) for x in (lo, hi)) or lo < base_m or lo >= hi:  # type: ignore[operator]
                    raise ValueError(f"Invalid slot bounds [{lo!r}, {hi!r}) in bank={b_name!r} layer={l_str!r}")
                raw_pairs.append((int(lo), int(hi), ent))  # type: ignore[arg-type]
            dev_l = dev_by_layer[l_str]
            parsed_list = [
                (
                    hi_i - lo_i,
                    _parse_matrix(ent.get("w_gate"), (hi_i - lo_i, d_model), "w_gate", dev_l),
                    _parse_matrix(ent.get("w_up"), (hi_i - lo_i, d_model), "w_up", dev_l),
                    _parse_matrix(ent.get("w_down"), (d_model, hi_i - lo_i), "w_down", dev_l),
                    ent,
                )
                for lo_i, hi_i, ent in sorted(raw_pairs, key=lambda t: (t[0], t[1]))
            ]
            total_entries += len(parsed_list)
            if parsed_list:
                dst_lmap[l_str] = parsed_list
    if total_entries == 0:
        raise ValueError("manifest['banks'] contains zero slot entries")
    validate_mlp_slot_ownership(banks, perm_raw or {})
    return base_m, d_model, sorted_layers, parsed_banks, parsed_perm


def _fit_cross_bank_gate(x_pos_d: torch.Tensor, x_neg_d: torch.Tensor, wg_orig_d: torch.Tensor) -> torch.Tensor:
    """IRLS reverse-bias gate solver targeting `clamp(X_pos @ wg_orig, 4.0, 8.0)` and `X_neg @ wg_new <= -9.5`."""
    n_p, d = int(x_pos_d.shape[0]), int(x_pos_d.shape[1])
    n_n = int(x_neg_d.shape[0])
    if n_n == 0:
        return wg_orig_d.float()
    dev = x_pos_d.device
    g_target_pos, g_neg_base = (x_pos_d @ wg_orig_d).clamp(min=4.0, max=8.0), -11.2
    r_sq = max(1e-8, float((x_pos_d.pow(2).sum() + x_neg_d.pow(2).sum()).item()) / float(max(1, n_p + n_n)))
    eye_g = (0.02 * (r_sq / float(max(1, d)))) * torch.eye(d, dtype=torch.float64, device=dev)
    w_p = torch.full((n_p,), 260.0 / float(n_p), dtype=torch.float64, device=dev)
    w_n = torch.full((n_n,), 260.0 / float(n_n), dtype=torch.float64, device=dev)
    w_p_cap, w_n_cap = torch.clamp(w_p * 256.0, min=240.0), torch.clamp(w_n * 512.0, min=360.0)
    wg_d = wg_orig_d.clone()
    gp, gn = x_pos_d @ wg_d, x_neg_d @ wg_d
    for st in range(12):
        tp = g_target_pos if st == 0 else (0.05 * g_target_pos + 0.95 * torch.maximum(gp, g_target_pos).clamp(max=20.0))
        tn = torch.full((n_n,), g_neg_base, dtype=torch.float64, device=dev) if st == 0 else (0.05 * g_neg_base + 0.95 * gn.clamp(min=-40.0, max=-10.8))
        gram = eye_g + (x_pos_d.T * w_p.unsqueeze(0)) @ x_pos_d + (x_neg_d.T * w_n.unsqueeze(0)) @ x_neg_d
        wg_d = _solve_spd(gram, x_pos_d.T @ (w_p * tp) + x_neg_d.T @ (w_n * tn))
        gp, gn = x_pos_d @ wg_d, x_neg_d @ wg_d
        if st >= 1 and bool((gp >= g_target_pos - 0.12).all().item()) and bool((gn <= -10.0).all().item()):
            break
        bad_p = gp < torch.clamp(g_target_pos - 0.25, min=3.85)
        if bool(bad_p.any().item()):
            w_p = torch.where(bad_p, torch.minimum((w_p * 3.6).clamp_min(0.6 * (2.2 ** min(st, 6))), w_p_cap), w_p)
        sev_n, mild_n = gn > -5.0, (gn > -9.9) & (gn <= -5.0)
        if bool(sev_n.any().item()):
            w_n = torch.where(sev_n, torch.minimum((w_n * 5.0).clamp_min(1.0 * (2.5 ** min(st, 6))), w_n_cap), w_n)
        if bool(mild_n.any().item()):
            w_n = torch.where(mild_n, torch.minimum((w_n * 3.2).clamp_min(0.45 * (2.1 ** min(st, 6))), w_n_cap), w_n)
    return wg_d.float().to(torch.bfloat16).float()


def _fit_cross_bank_up(
    x_pos_f32: torch.Tensor, x_neg_d: torch.Tensor, wg_f32: torch.Tensor,
    a_orig_pos_d: torch.Tensor, wd_norm: float, per_col_leak_tol: float,
) -> torch.Tensor:
    """Weighted ridge + active-set KKT outlier nulling for `wu_new` holding `wd_c` fixed."""
    n_p, d = int(x_pos_f32.shape[0]), int(x_pos_f32.shape[1])
    n_n, dev = int(x_neg_d.shape[0]), x_pos_f32.device
    xp_b = x_pos_f32.to(torch.bfloat16)
    s_pos = F.silu(F.linear(xp_b, wg_f32.to(torch.bfloat16).unsqueeze(0)).squeeze(-1)).double()
    z_pos = s_pos.unsqueeze(1) * xp_b.double()
    wg_d = wg_f32.double()
    z_sq = max(1e-8, float(z_pos.pow(2).sum().item()) / float(max(1, n_p)))
    eye_u = (5e-3 * z_sq) * torch.eye(d, dtype=torch.float64, device=dev)
    if n_n == 0:
        w0 = 2400.0 / float(n_p)
        return _solve_spd(eye_u + w0 * (z_pos.T @ z_pos), w0 * (z_pos.T @ a_orig_pos_d)).float()

    gn = x_neg_d @ wg_d
    z_neg = F.silu(gn).unsqueeze(1) * x_neg_d
    scale_u = z_sq / max(1e-8, float(x_neg_d.pow(2).sum().item()) / float(n_n))
    gate_prox = torch.sigmoid((gn + 12.5) * 0.8)
    eff_wd, eff_tol = max(wd_norm, 1e-6), max(per_col_leak_tol, 1e-6)

    w_pu = torch.full((n_p,), 2400.0 / float(n_p), dtype=torch.float64, device=dev)
    w_zn = torch.full((n_n,), 2400.0 / float(n_n), dtype=torch.float64, device=dev)
    w_pu_cap, w_zn_cap = torch.clamp(w_pu * 128.0, min=2400.0), torch.clamp(w_zn * 2048.0, min=4800.0)
    w_un, w_un_cap = (1.5 * scale_u / float(n_n)) * gate_prox, torch.clamp((24.0 * scale_u) * gate_prox, min=1e-6)

    wu_d, gram_u = torch.zeros(d, dtype=torch.float64, device=dev), eye_u
    for u_st in range(7):
        gram_u = eye_u + (z_pos.T * w_pu.unsqueeze(0)) @ z_pos + (z_neg.T * w_zn.unsqueeze(0)) @ z_neg + (x_neg_d.T * w_un.unsqueeze(0)) @ x_neg_d
        wu_d = _solve_spd(gram_u, z_pos.T @ (w_pu * a_orig_pos_d))
        if u_st < 6:
            pos_err, neg_leak, neg_up = (z_pos @ wu_d - a_orig_pos_d).abs() * eff_wd, (z_neg @ wu_d).abs() * eff_wd, gate_prox * (x_neg_d @ wu_d).abs()
            if bool((pos_err > 1.5e-3).any().item()):
                w_pu = torch.where(pos_err > 1.5e-3, torch.minimum(w_pu * 3.2, w_pu_cap), w_pu)
            if bool((neg_leak > 0.12 * eff_tol).any().item()):
                w_zn = torch.where(neg_leak > 0.12 * eff_tol, torch.minimum((w_zn * 4.5).clamp_min(2.0 * (2.5 ** u_st)), w_zn_cap), w_zn)
            if bool((neg_up > 0.02).any().item()):
                w_un = torch.where(neg_up > 0.02, torch.minimum(w_un * 2.6, w_un_cap), w_un)

    _, s_vals, vh_p = torch.linalg.svd(z_pos, full_matrices=False)
    v_pos = vh_p[s_vals > 2e-3 * float(s_vals[0].item())] if (s_vals.numel() > 0 and float(s_vals[0].item()) > 1e-12) else z_pos[:0]
    r_p = int(v_pos.shape[0])
    if r_p < d:
        q_span, c_rows = [v_pos[k] for k in range(r_p)], [v_pos[k] for k in range(r_p)]
        base_pos_err = float(((z_pos @ wu_d - a_orig_pos_d).abs().max().item()) * eff_wd)
        cur, max_c = wu_d, min(d, r_p + 32)
        for _ in range(4):
            cur_leak, cur_up = (z_neg @ cur).abs() * eff_wd, gate_prox * (x_neg_d @ cur).abs()
            bad_idx = (cur_leak > 0.08 * eff_tol).nonzero(as_tuple=False).reshape(-1)
            scores = cur_leak if bad_idx.numel() > 0 else cur_up
            if bad_idx.numel() == 0:
                bad_idx = (cur_up > 0.015).nonzero(as_tuple=False).reshape(-1)
            if bad_idx.numel() == 0 or len(c_rows) >= max_c:
                break
            added = 0
            for idx_i in bad_idx[scores[bad_idx].argsort(descending=True)].tolist():
                if len(c_rows) >= max_c or added >= 8:
                    break
                row = x_neg_d[idx_i]
                rn = float(row.norm().item())
                if rn <= 1e-12:
                    continue
                perp = row.clone()
                if q_span:
                    q_mat = torch.stack(q_span, dim=0)
                    perp = perp - q_mat.T @ (q_mat @ perp)
                    perp = perp - q_mat.T @ (q_mat @ perp)
                pn = float(perp.norm().item())
                if pn > 1e-3 * rn:
                    q_span.append(perp / pn)
                    c_rows.append(row / rn)
                    added += 1
            if added == 0:
                break
            c_mat = torch.stack(c_rows, dim=0)
            dual = _solve_spd(gram_u, c_mat.T)
            res = c_mat @ cur
            res[:r_p] = 0.0
            kkt_gram = 0.5 * (c_mat @ dual + (c_mat @ dual).T)
            cand = cur - dual @ (torch.linalg.pinv(kkt_gram, hermitian=True) @ res)
            if float(((z_pos @ cand - a_orig_pos_d).abs().max().item()) * eff_wd) <= max(base_pos_err + 1e-5, 2e-3) and float(((z_neg @ cand).abs().max().item()) * eff_wd) <= float(cur_leak.max().item()) + 1e-7:
                cur = cand
            else:
                break
        wu_d = cur
    return wu_d.float()


@torch.no_grad()
def fusion_capture_indices(manifest, tensors, labels, *, device, budget=320):
    """Retain all on-bank writes and cover the remaining inactive rows across each bank."""
    keep = []
    for bank in sorted(set(labels)):
        rows = [index for index, label in enumerate(labels) if label == bank]
        if len(rows) <= budget:
            keep.extend(rows)
            continue
        active = torch.zeros(len(rows), dtype=torch.bool, device=device)
        for layer, entries in manifest['banks'].get(bank, {}).items():
            x = tensors.get(f'activations.{layer}')
            if x is None or not entries:
                continue
            if x.ndim != 2 or x.shape[0] != len(labels) or not torch.isfinite(x).all():
                raise ValueError(f'Invalid fusion capture rows for layer {layer}')
            matrices = [torch.cat([torch.as_tensor(entry[key], dtype=torch.float32, device=device)
                                   for entry in entries], dim=axis)
                        for key, axis in [('w_gate', 0), ('w_up', 0), ('w_down', 1)]]
            gate, up, down = matrices
            norms = down.norm(dim=0)
            for start in range(0, len(rows), 1024):
                chunk = x[rows[start:start + 1024]].to(device=device, dtype=torch.float32)
                writes = (F.silu(chunk @ gate.T) * (chunk @ up.T)).abs() * norms
                active[start:start + len(chunk)] |= (writes > _ACTIVE_WRITE_L2_FLOOR).any(dim=1)
        active_rows, inactive = [], []
        for row, positive in zip(rows, active.tolist(), strict=True):
            (active_rows if positive else inactive).append(row)
        keep.extend(active_rows)
        # The budget limits background sampling. A larger positive panel survives intact.
        count = min(len(inactive), max(1, budget - len(active_rows)))
        keep.extend(inactive[i * len(inactive) // count] for i in range(count))
    return sorted(keep)


def _refit_column(
    x_f32: torch.Tensor, x_d: torch.Tensor, wg_c: torch.Tensor, wu_c: torch.Tensor, wd_c: torch.Tensor,
    i_bank: list[int], i_cross: list[int], per_col_leak_tol: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    wd_norm = float(wd_c.norm().item())
    a_orig = F.silu(x_f32 @ wg_c) * (x_f32 @ wu_c)
    l2_orig = a_orig.abs() * wd_norm
    if not i_cross or float(l2_orig[i_cross].max().item()) <= per_col_leak_tol:
        return wg_c.clone(), wu_c.clone()
    i_pos = [i for i in i_bank if float(l2_orig[i].item()) > _ACTIVE_WRITE_L2_FLOOR]
    if not i_pos:
        return torch.zeros_like(wg_c), torch.zeros_like(wu_c)
    i_neg = [i for i in i_bank if float(l2_orig[i].item()) <= _ACTIVE_WRITE_L2_FLOOR] + i_cross
    xn_d = x_d[i_neg] if i_neg else x_d[:0]
    wg_new = _fit_cross_bank_gate(x_d[i_pos], xn_d, wg_c.double())
    xp_b = x_f32[i_pos].to(torch.bfloat16)
    a_pos_bf16 = (
        F.silu(F.linear(xp_b, wg_c.to(torch.bfloat16).unsqueeze(0))) * F.linear(xp_b, wu_c.to(torch.bfloat16).unsqueeze(0))
    ).squeeze(-1).double()
    wu_new = _fit_cross_bank_up(x_f32[i_pos], xn_d, wg_new, a_pos_bf16, wd_norm, per_col_leak_tol)
    return wg_new, wu_new


def _eval_bf16_mats(x_bf16: torch.Tensor, mats: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], d_model: int) -> torch.Tensor:
    if not mats:
        return torch.zeros((int(x_bf16.shape[0]), d_model), dtype=torch.float32, device=x_bf16.device)
    wg = torch.cat([m[0] for m in mats], dim=0).to(torch.bfloat16)
    wu = torch.cat([m[1] for m in mats], dim=0).to(torch.bfloat16)
    wd = torch.cat([m[2] for m in mats], dim=1).to(torch.bfloat16)
    return F.linear(F.silu(F.linear(x_bf16, wg)) * F.linear(x_bf16, wu), wd).float()


@torch.no_grad()
def fuse_banks_into_static_manifest(
    manifest: dict[str, Any], tensors: dict[str, torch.Tensor], row_banks: Sequence[str],
    *, bisimulation_tol_bf16: float = 0.08, max_cross_bank_leak_f32: float = 0.03,
) -> StaticFusionReceipt:
    """Fuse a multi-bank `WireCartridgeManifestJson` into a single zero-bank-switch static manifest."""
    base_m, d_model, all_layers, parsed_banks, parsed_perm = _parse_and_validate(
        manifest, tensors, row_banks, bisimulation_tol_bf16, max_cross_bank_leak_f32
    )
    n_rows, row_banks_list = len(row_banks), list(row_banks)
    rows_by_bank = {b: [i for i, rb in enumerate(row_banks_list) if rb == b] for b in sorted(set(row_banks_list))}
    banks_fused_set: set[str] = set()
    layers_fused_list: list[str] = []
    static_base_layers: dict[str, list[dict[str, Any]]] = {}
    max_slots_used, total_static_columns = 0, 0
    max_cross_bank_leak_l2_f32, max_bisimulation_error_l2_bf16 = 0.0, 0.0

    def _pack_entry(raw_e: dict[str, Any], lo: int, cols: int, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> dict[str, Any]:
        out = copy.deepcopy(raw_e)
        out.update(slot_lo=lo, slot_hi=lo + cols, w_gate=wg.cpu().tolist(), w_up=wu.cpu().tolist(), w_down=wd.cpu().tolist())
        return out

    for l_str in all_layers:
        perm_ents = parsed_perm.get(l_str, [])
        bank_ents = [(b, parsed_banks[b][l_str]) for b in sorted(parsed_banks) if l_str in parsed_banks[b]]
        if not perm_ents and not bank_ents:
            continue
        layers_fused_list.append(l_str)
        x_f32 = tensors[f"activations.{l_str}"].detach().float()
        dev, x_d = x_f32.device, x_f32.double()
        total_cols_layer = sum(e[0] for e in perm_ents) + sum(e[0] for _, ents in bank_ents for e in ents)
        per_col_leak_tol = float(max_cross_bank_leak_f32) / float(max(1, total_cols_layer))
        cursor, fused_entries_l = base_m, []
        stat_mats_l: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        dh_f32_by_src_bank: dict[str, torch.Tensor] = {}

        for k_cols, wg_p, wu_p, wd_p, raw_p in perm_ents:
            fused_entries_l.append(_pack_entry(raw_p, cursor, k_cols, wg_p, wu_p, wd_p))
            stat_mats_l.append((wg_p, wu_p, wd_p))
            cursor += k_cols

        for bank_name, ents in bank_ents:
            banks_fused_set.add(bank_name)
            i_bank = rows_by_bank.get(bank_name)
            if not i_bank:
                raise ValueError(f'Static fusion: no on-bank rows for {bank_name} on layer {l_str}')
            i_cross = [i for i, b in enumerate(row_banks_list) if b != bank_name]
            if not i_cross:
                raise ValueError(f'Static fusion: no off-bank rows for {bank_name} on layer {l_str}')
            dh_bank_f32 = torch.zeros((n_rows, d_model), dtype=torch.float32, device=dev)
            for k_cols, wg_mat, wu_mat, wd_mat, raw_ent in ents:
                if k_cols == 2 and bool(torch.equal(wg_mat[0], wg_mat[1])) and bool(torch.equal(wu_mat[0], wu_mat[1])) and float(wd_mat[:, 0].norm().item()) == float(wd_mat[:, 1].norm().item()):
                    wg_0, wu_0 = _refit_column(x_f32, x_d, wg_mat[0], wu_mat[0], wd_mat[:, 0], i_bank, i_cross, per_col_leak_tol)
                    wg_out, wu_out = torch.stack([wg_0, wg_0.clone()], dim=0), torch.stack([wu_0, wu_0.clone()], dim=0)
                else:
                    pairs = [_refit_column(x_f32, x_d, wg_mat[c], wu_mat[c], wd_mat[:, c], i_bank, i_cross, per_col_leak_tol) for c in range(k_cols)]
                    wg_out, wu_out = torch.stack([p[0] for p in pairs], dim=0), torch.stack([p[1] for p in pairs], dim=0)
                dh_bank_f32 = dh_bank_f32 + F.linear(F.silu(F.linear(x_f32, wg_out)) * F.linear(x_f32, wu_out), wd_mat)
                fused_entries_l.append(_pack_entry(raw_ent, cursor, k_cols, wg_out, wu_out, wd_mat))
                stat_mats_l.append((wg_out, wu_out, wd_mat))
                cursor += k_cols
            dh_f32_by_src_bank[bank_name] = dh_bank_f32

        static_base_layers[l_str] = fused_entries_l
        slots_used_l = cursor - base_m
        max_slots_used, total_static_columns = max(max_slots_used, slots_used_l), total_static_columns + slots_used_l

        for b_cur, r_idx in rows_by_bank.items():
            cross_sum = torch.zeros((len(r_idx), d_model), dtype=torch.float32, device=dev)
            for src_b, dh_src in dh_f32_by_src_bank.items():
                if src_b != b_cur:
                    cross_sum = cross_sum + dh_src[r_idx]
            max_cross_bank_leak_l2_f32 = max(max_cross_bank_leak_l2_f32, float(cross_sum.norm(dim=-1).max().item()))

        x_bf16 = x_f32.to(torch.bfloat16)
        dh_static_bf16 = _eval_bf16_mats(x_bf16, stat_mats_l, d_model)
        dh_dynamic_bf16 = torch.zeros((n_rows, d_model), dtype=torch.float32, device=dev)
        perm_mats = [(e[1], e[2], e[3]) for e in perm_ents]
        for b_cur, r_idx in rows_by_bank.items():
            dyn_mats = perm_mats + [(e[1], e[2], e[3]) for e in parsed_banks.get(b_cur, {}).get(l_str, ())]
            if dyn_mats:
                dh_dynamic_bf16[r_idx] = _eval_bf16_mats(x_bf16[r_idx], dyn_mats, d_model)
        max_bisimulation_error_l2_bf16 = max(max_bisimulation_error_l2_bf16, float((dh_static_bf16 - dh_dynamic_bf16).norm(dim=-1).max().item()))

    if not math.isfinite(max_cross_bank_leak_l2_f32) or max_cross_bank_leak_l2_f32 > float(max_cross_bank_leak_f32):
        raise ValueError(f"Cross-bank f32 leak {max_cross_bank_leak_l2_f32:.6f} > {max_cross_bank_leak_f32:.6f}")
    if not math.isfinite(max_bisimulation_error_l2_bf16) or max_bisimulation_error_l2_bf16 > float(bisimulation_tol_bf16):
        raise ValueError(f"Deployed bf16 bisimulation error {max_bisimulation_error_l2_bf16:.6f} > {bisimulation_tol_bf16:.6f}")

    widened_slots = max(2, max_slots_used + (max_slots_used % 2)) if max_slots_used > 0 else 0
    static_manifest = copy.deepcopy(manifest)
    static_manifest.update(widened_slots=widened_slots, banks={}, permanent_static=static_base_layers)
    header = static_manifest.get('header')
    if header is not None:
        if not isinstance(header, dict) or not isinstance(header.get('model_family'), str) or not all(
            header.get(key) is None or isinstance(header[key], str) for key in ('checkpoint_revision', 'capture_sha256')
        ):
            raise ValueError('Invalid cartridge header: expected model_family and optional string provenance')
        header.pop('bf16_guard_receipt', None)
    validate_mlp_bundle_tensors(static_manifest, base_m=base_m, d_model=d_model, num_layers=max(map(int, all_layers)) + 1)
    return StaticFusionReceipt(
        total_static_slots=widened_slots, total_static_columns=total_static_columns,
        banks_fused=tuple(sorted(banks_fused_set)), layers_fused=tuple(layers_fused_list),
        max_cross_bank_leak_l2_f32=max_cross_bank_leak_l2_f32, max_bisimulation_error_l2_bf16=max_bisimulation_error_l2_bf16,
        static_manifest=static_manifest,
    )
