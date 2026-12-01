"""Machine 1: DeltaNet memory, cardinality and the final GQA loop-echo eyelid."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import LinearConstraint, linprog, minimize

from mech_interp.branch_tree_xray.lineage import resolve_qwen35_header
from mech_interp.model_hooks import _get_layers, _get_norm_multiplier, _get_unembedding_and_final_norm

from . import _project_orth
from .diagnostics_and_rails import _count_grazing


class Machine1ReplayError(ValueError):
    """A Machine-1 publication check could not be certified."""


def _deployed_z_min(rows, entry):
    columns = torch.tensor(entry['w_down'], dtype=torch.bfloat16).double()
    drives = rows.double() @ columns
    open_gates = drives.isfinite() & (drives > 0)
    if not open_gates.all():
        row, column = (~open_gates).nonzero()[0].tolist()
        raise Machine1ReplayError(f'Machine1 bf16 receiver column {column} does not open selected z row {row}: {drives[row, column].item()}')
    return drives.min().item()


def _open_receiver(query, rows, forbidden):
    """Minimum-norm correction to the projected query subject to all z half-spaces."""
    rows = F.normalize(rows.double(), dim=1)
    _, singular, right = torch.linalg.svd(forbidden.double(), full_matrices=False)
    basis = right[singular > 1e-8 * singular.max()]
    free = rows - (rows @ basis.T) @ basis
    seed = query.double() - basis.T @ (basis @ query.double())
    seed = F.normalize(seed, dim=0)
    if not len(rows):
        raise ValueError('Machine1 selected z gate missing or excluded by receiver constraints')
    _, singular, right = torch.linalg.svd(free, full_matrices=False)
    axes = right[singular > torch.finfo(free.dtype).eps * max(free.shape) * max(1., singular[0].item())]
    if not len(axes):
        raise ValueError('Machine1 z half-spaces excluded by receiver constraints')
    matrix = (free @ axes.T).numpy()
    lower = (1.0000001 - rows @ seed).numpy()
    feasible = linprog([0.] * len(axes), A_ub=-matrix, b_ub=-lower, bounds=(None, None), method='highs')
    if not feasible.success:
        raise ValueError(f'Machine1 z half-space feasibility: {feasible.message}')
    scale = max(1., float(torch.from_numpy(feasible.x).norm()))
    fit = minimize(lambda fit: .5 * (fit @ fit), feasible.x / scale, jac=lambda fit: fit,
                   method='SLSQP', constraints=LinearConstraint(matrix * scale, lower, float('inf')),
                   options=dict(ftol=1e-12, maxiter=1000))
    if not fit.success:
        raise ValueError(f'Machine1 z minimum-norm solve: {fit.message}')
    solution = seed + axes.T @ torch.from_numpy(scale * fit.x)
    solution -= basis.T @ (basis @ solution)
    if not (rows @ solution >= 1.).all():
        raise ValueError('Machine1 receiver missed pre-normalization z margin')
    vector = F.normalize(solution.float(), dim=0)
    if not (rows @ vector.double() > 0).all():
        raise ValueError('Machine1 projected receiver cannot open every selected z gate')
    return vector


@torch.no_grad()
def build_cgs2_deltanet_nerve_vectors(
    model: nn.Module,
    tokenizer: Any,
    dn_l: int,
    *,
    v_pin_basis: torch.Tensor | None = None,
    forb_basis: torch.Tensor | None = None,
    extra_recv_forb_basis: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Target native CGS2 deflation (`S_t = S_{t-1}(I - d_j d_j^T)`) in the ideal zero-value limit:
      - `u_desc`: stamps key `k = d_j`, positive-orthant `v = v_unread` (`pro-READ`), `α_t -> 1` (`-w_a`),
      - `u_sel`: removes the retained right singular directions of `[W_V, M_modes, V_pin, V_top]`
        (rank-capped truncated-SVD projection at `d - 32`, not necessarily the full kernel),
        driving `k = d_j`, `α_t -> 1` (`-w_a`), `β_t -> 1` (`+w_b`) on `mem_heads` + flushing non-memory `pro-READ` heads!
      - `u_ambig_tx` and `u_zero_tx`: write ASK and ABSTAIN on separate key lanes from unread.
      - `u_recv`: queries all three key lanes and opens their union of value gates at `[MODE:`.
    """
    layers = _get_layers(model)
    dev = next(model.parameters()).device
    dn_mod = layers[dn_l].linear_attn
    d = int(layers[dn_l - 1].mlp.down_proj.weight.shape[0])

    w_u, gamma_f = _get_unembedding_and_final_norm(model)
    try:
        mode_tids = {mode: resolve_qwen35_header(tokenizer, mode.title())[0]
                     for mode in ('READ', 'RESULT', 'ABSTAIN', 'WRITE', 'ASK', 'PROBE')}
    except ValueError as error:
        raise Machine1ReplayError(f'Machine1 mode readouts: {error}') from error
    mode_rows = {mode: w_u[tid].float().cpu() * gamma_f.float().cpu() for mode, tid in mode_tids.items()}
    exits = sum(mode_rows[mode] for mode in ('RESULT', 'ABSTAIN', 'WRITE', 'ASK')) / 4.0
    v_read_vs_exit = F.normalize(mode_rows['READ'] - exits, dim=0)
    competitors = 0.55 * mode_rows['WRITE'] + 0.45 * mode_rows['READ']
    v_ask_dir = F.normalize(mode_rows['ASK'] - competitors, dim=0)
    v_abs_dir = F.normalize(mode_rows['ABSTAIN'] - competitors, dim=0)
    M_modes = torch.stack(list(mode_rows.values())).double()

    base_forb_list = [M_modes]
    if v_pin_basis is not None and v_pin_basis.numel() > 0:
        base_forb_list.append(v_pin_basis.double())
    if forb_basis is not None and forb_basis.numel() > 0:
        base_forb_list.append(forb_basis.double())
    F_base = torch.cat(base_forb_list, dim=0)
    _, S_b, Vh_b = torch.linalg.svd(F_base, full_matrices=False)
    Q_base = Vh_b[S_b > 1e-6 * float(S_b[0].item())]

    gamma_dn = _get_norm_multiplier(layers[dn_l].input_layernorm, d, dev, model=model).float().cpu()
    w_a = dn_mod.in_proj_a.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    w_b = dn_mod.in_proj_b.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    in_z = dn_mod.in_proj_z.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    in_qkv = dn_mod.in_proj_qkv.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    w_lag0 = dn_mod.conv1d.weight.detach().float().cpu()[:, 0, -1]
    A_exp = dn_mod.A_log.detach().float().cpu().exp()
    dt_b = dn_mod.dt_bias.detach().float().cpu()
    wo = dn_mod.out_proj.weight.detach().float().cpu()
    n_h = int(w_a.shape[0])
    d_v = int(wo.shape[1]) // n_h
    n_k_h = int(dn_mod.num_k_heads)
    d_k = int(dn_mod.head_k_dim)
    k_dim = n_k_h * d_k
    grp_kv = max(1, n_h // max(1, n_k_h))
    norm_v = _get_norm_multiplier(dn_mod.norm, d_v, dev, model=model).float().cpu()

    alpha_idle = torch.exp(-A_exp * F.softplus(dt_b))
    head_rank = sorted(
        [
            (
                float(alpha_idle[h].item()) * float((wo[:, h * d_v : (h + 1) * d_v].T @ v_read_vs_exit).norm().item()),
                h,
            )
            for h in range(n_h)
            if float(alpha_idle[h].item()) >= 0.85
        ],
        reverse=True,
    )
    if not head_rank:
        raise ValueError('no DeltaNet heads match idle-alpha selection')
    mem_heads = [head for _, head in head_rank[:4]]

    wv_mem_rows = torch.cat(
        [in_qkv[2 * k_dim + h * d_v : 2 * k_dim + (h + 1) * d_v] for h in mem_heads],
        dim=0,
    ).double()
    F_sel = torch.cat([F_base, wv_mem_rows], dim=0)
    _, S_s, Vh_s = torch.linalg.svd(F_sel, full_matrices=False)
    max_sel_rank = min(int((S_s > 1e-6 * float(S_s[0].item())).sum().item()), max(0, d - 32))
    Q_sel = Vh_s[:max_sel_rank]

    desc_raw = torch.zeros(d, dtype=torch.float32)
    sel_raw = torch.zeros(d, dtype=torch.float32)
    recv_raw = torch.zeros(d, dtype=torch.float32)
    ambig_raw, zero_raw = torch.zeros_like(desc_raw), torch.zeros_like(desc_raw)
    key_lanes = {}
    z_rows = []

    def signed_pull(offset, channels):
        rows = F.normalize(in_qkv[offset + channels], dim=1)
        return F.normalize((w_lag0[offset + channels].sign().unsqueeze(1) * rows).sum(dim=0), dim=0)

    for h in mem_heads:
        kh = h // grp_kv
        q_off = kh * d_k
        k_off = k_dim + kh * d_k
        v_off = 2 * k_dim + h * d_v

        joint_tap = w_lag0[q_off : q_off + d_k].abs() * w_lag0[k_off : k_off + d_k].abs()
        top_c = torch.topk(joint_tap, k=min(18, d_k)).indices
        c_unread, c_ambig, c_zero = top_c[0::3], top_c[1::3], top_c[2::3]
        lanes = torch.zeros(d_k, dtype=torch.long)
        lanes[c_ambig], lanes[c_zero] = 1, 2
        key_lanes[k_off] = lanes
        k_pull = signed_pull(k_off, c_unread)
        q_pull = signed_pull(q_off, top_c)

        eff_wo_h = wo[:, h * d_v : (h + 1) * d_v] * norm_v.unsqueeze(0)
        v_taps = w_lag0[v_off : v_off + d_v]
        def value_channels(target):
            score = (eff_wo_h.T @ target) * (v_taps.abs() > 0.04)
            values, indices = torch.topk(score, k=min(16, d_v))
            return indices[values > 0]

        j_read, j_ask, j_abs = map(value_channels, (v_read_vs_exit, v_ask_dir, v_abs_dir))
        value_union = torch.cat((j_read, j_ask, j_abs)).unique(sorted=True)
        z_rows.append(in_z[h * d_v + value_union])

        wb_unit = F.normalize(w_b[h], dim=0)
        wa_lock = -F.normalize(w_a[h], dim=0)  # α_t -> 1.0

        # DESCRIBE: graded β_desc (~0.42 so 2 DESCRIBEs accumulate) + V_unread write + α_t -> 1:
        desc_raw += 1.20 * k_pull + 1.25 * signed_pull(v_off, j_read) - 0.18 * wb_unit + 0.55 * wa_lock
        sel_raw += 1.65 * k_pull + 0.85 * wb_unit + 0.55 * wa_lock
        recv_raw += q_pull
        for accum, keys, values in ((ambig_raw, c_ambig, j_ask), (zero_raw, c_zero, j_abs)):
            if values.numel():
                accum.add_(1.35 * signed_pull(k_off, keys) + 2.35 * signed_pull(v_off, values) + 0.65 * wb_unit + 0.55 * wa_lock)

    flush_heads = [h for h in range(n_h) if h not in mem_heads]
    if flush_heads:
        sel_raw = sel_raw + 0.65 * F.normalize(sum(F.normalize(w_a[h], dim=0) for h in flush_heads), dim=0)

    keys = torch.cat([in_qkv[offset:offset + d_k] for offset in key_lanes]).double()
    lanes_by_channel = torch.cat(list(key_lanes.values()))

    def isolated_key(raw, forbidden, lane, name):
        """Null off-register W_K rows jointly with existing constraints, before depthwise conv/SiLU."""
        off_rows = keys[lanes_by_channel != lane]
        if off_rows.numel():
            residual = off_rows - (off_rows @ forbidden.T) @ forbidden
            _, singular, right = torch.linalg.svd(residual, full_matrices=False)
            cutoff = torch.finfo(residual.dtype).eps * max(residual.shape) * off_rows.norm()
            forbidden = torch.cat((forbidden, right[singular > cutoff]))
        vector = _project_orth(raw, forbidden, require_direction=f'Machine1 {name}')
        for offset, lanes in key_lanes.items():
            rows = in_qkv[offset:offset + d_k].double()
            impulse = rows @ vector.double()
            available = lanes == lane
            if available.any():
                strength = (impulse * w_lag0[offset:offset + d_k])[available].norm()
                if not strength > 1e-8 * rows.norm():
                    raise ValueError(f'Machine1 {name}: inactive key register at {offset}')
                tolerance = 1e-5 * impulse[available].norm()
            else:
                tolerance = 1e-7 * rows.norm()
            if not impulse[~available].norm() <= tolerance:
                raise ValueError(f'Machine1 {name}: key register leakage at {offset}')
        return vector

    u_desc = isolated_key(desc_raw, Q_base, 0, 'describe')
    u_sel = isolated_key(sel_raw, Q_sel, 0, 'one row')
    selected_z = torch.cat(z_rows)
    Q_recv = (
        torch.cat((Q_base, extra_recv_forb_basis.double()), dim=0)
        if (extra_recv_forb_basis is not None and extra_recv_forb_basis.numel() > 0)
        else Q_base
    )
    u_recv = _open_receiver(recv_raw, selected_z, Q_recv)
    Q_tx = Q_base[:max(0, d - 64)]
    vt_cgs2_leak = float((wv_mem_rows.float() @ u_sel).norm().item())
    vpin_leak = float((v_pin_basis.float() @ u_sel).norm().item()) if (v_pin_basis is not None and v_pin_basis.numel() > 0) else 0.0
    return {
        "u_desc": u_desc,
        "u_sel": u_sel,
        "u_recv": u_recv,
        "selected_z": selected_z,
        "u_ambig_tx": isolated_key(ambig_raw, Q_tx, 1, 'ambiguity'),
        "u_zero_tx": isolated_key(zero_raw, Q_tx, 2, 'zero rows'),
        "tx_forbidden_basis": Q_tx,
        "mode_rows": mode_rows,
        "mem_heads": mem_heads,
        "alphas": [round(float(alpha_idle[h].item()), 4) for h in mem_heads],
        "vt_cgs2_leak_norm": round(vt_cgs2_leak, 7),
        "vpin_leak_norm": round(vpin_leak, 7),
        "M_modes": M_modes,
        "mode_tids": mode_tids,
    }


def _off_target_scores(classes, cold, interior, catalog, obs, recv, locations, dtype, *, eye_check=None):
    groups = dict(zip(('describe', 'one_read', 'zero', 'ambig_cand'), classes, strict=True))
    checks = [(name, entry, groups | dict(interior=interior, catalog=catalog), dtype)
              for name, entry in zip(groups, obs, strict=True)]
    receiver, = recv
    checks.append(('recv', receiver, {'cold': cold}, dtype))
    if eye_check is not None:
        checks.append(('eyelid', *eye_check))
    maximum, grazes = 0., 0
    eye_report = {}
    peak_at = graze_at = None
    for own, entry, negatives, dtype in checks:
        gates, ups = (torch.tensor(entry[key], dtype=dtype) for key in ('w_gate', 'w_up'))
        if not torch.equal(gates, gates[:1].expand_as(gates)):
            raise ValueError(f'Machine1 {own} slot pair has different gates')
        for label, rows in negatives.items():
            if label == own:
                continue
            inputs = rows.to(dtype)
            logits = inputs @ gates.T
            acts = (F.silu(logits) * (inputs @ ups.T)).float().abs().amax(dim=1)
            if not torch.isfinite(acts).all():
                raise ValueError(f'Machine1 nonfinite {own} activation: {locations[label][int((~acts.isfinite()).nonzero()[0])]}')
            label_grazes = _count_grazing(logits[:, 0])
            grazes += label_grazes
            if graze_at is None:
                hits = ((logits[:, 0] >= -3) & (logits[:, 0] <= .5)).nonzero()
                if len(hits):
                    graze_at = f'{own} on {locations[label][int(hits[0])]}'
            peak, index = acts.max(dim=0)
            if own == 'eyelid':
                eye_report[label] = dict(tokens=len(rows), grazing=label_grazes, act_max=peak.item(),
                                         peak_at=locations[label][int(index)])
            if peak_at is None or peak > maximum:
                maximum, peak_at = peak.item(), f'{own} on {locations[label][int(index)]}'
    return dict(off_target_boundary_grazing_count=grazes, off_target_act_max=maximum,
                off_target_peak_at=peak_at, first_grazing_at=graze_at, final_eyelid_replay=eye_report)


def _retained_fraction(parent, child, log_decay):
    """Signed projection of the surviving causal contrast onto the parent contrast."""
    energy = parent.square().sum(dim=(-2, -1))
    reference = energy @ log_decay.exp()
    if not reference.isfinite() or reference <= 0:
        raise ValueError('missing parent ambiguity witness or native decay reference')
    value = (parent * child).sum() / reference
    if not value.isfinite():
        raise ValueError('nonfinite child witness projection')
    return value.item()
