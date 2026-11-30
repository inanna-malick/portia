"""Machine 1: DeltaNet memory, cardinality and the final GQA loop-echo eyelid."""
from __future__ import annotations

from contextlib import ExitStack
from typing import Any, NamedTuple

import torch
import duckdb
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import LinearConstraint, linprog, minimize

from mech_interp import CartridgeBankMounter
from mech_interp.branch_tree_xray.lineage import (
    POST_THINK_MODE_OPEN_FRAMING,
    POST_THINK_TURN_OPEN_PREFILL,
    TURN_OPEN_PREFILL,
    resolve_qwen35_header,
)
from mech_interp.branch_tree_xray.span_forward import _IncrementalSpanScheduledModelProxy, _segment_wire_text_into_spans
from mech_interp.fisher_compiler import _extract_top_vocab_basis, solve_fisher_reverse_bias_slot_pair
from mech_interp.model_hooks import _get_layers, _get_norm_multiplier, _get_unembedding_and_final_norm

from . import _project_orth
from .diagnostics_and_rails import _count_grazing
from .operational_replay import replay_tape
from .wire_templates import (
    OBS_CLOSE,
    OBS_OPEN,
    PRE_THINK_WIRE_STYLE,
    QWEN_STOP_MARKERS,
    at_char,
    encoded_offsets,
    POST_THINK_WIRE_STYLE,
    valid_warm_thought,
)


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


@torch.no_grad()
def compile_machine1_cgs2_and_cardinality_organ(
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    v5b_base_manifest: dict[str, Any],
    *,
    target_layer: int,
    model: nn.Module,
    tokenizer: Any,
    guard_rows: dict,
    tapes,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fit ToolObs transmitters, the OrientTrunk receiver, and the final W_Q_gate eyelid in order."""
    tapes = tuple(t for t in tapes if t.world_id % 2 == 0)
    fit_worlds = {t.world_id for t in tapes}
    row_worlds = meta["row_trajectory_ids"]
    fit_rows = [i for i, world in enumerate(row_worlds) if world in fit_worlds]
    if not fit_rows:
        raise Machine1ReplayError("no independently identified fit-world rows for Machine1")
    layers = _get_layers(model)
    n_layers = len(layers)
    dn_layers = [li for li in range(n_layers) if hasattr(layers[li], "linear_attn")]
    dn_l = dn_layers[-1]
    if dn_l != target_layer:
        raise ValueError(f"Machine1 eyelid requires router capture at last DeltaNet layer {dn_l}")
    up_l = dn_l - 1
    d = int(layers[up_l].mlp.down_proj.weight.shape[0])
    dev = next(model.parameters()).device

    classes, Xp_recv, Xn_cold, Xn_int, catalog, U_pin = _capture_machine1_rows(
        model, tokenizer, v5b_base_manifest, up_l, tapes=tapes
    )
    Xp_desc, Xp_sel, Xp_zero, Xp_ambig = classes
    guard_rows[f'negative_rows.Prefill:ToolObs.{up_l}'] = torch.cat((Xn_int, catalog))
    guard_rows[f'negative_rows.OrientTrunk.{up_l}'] = Xn_cold
    bg_indices = fit_rows[::max(1, len(fit_rows) // 512)][:512]
    Xb = tensors[f"activations.{up_l}"][bg_indices].float() if f"activations.{up_l}" in tensors else Xn_int

    guard_rows.setdefault(f"activations.{up_l}", torch.cat((Xp_desc, Xp_sel, Xp_zero, Xp_ambig, Xp_recv, Xb[:512])))
    _, S_p, Vh_p = torch.linalg.svd(U_pin.double(), full_matrices=False)
    V_pin = Vh_p[: min(6, int((S_p > 1e-4 * float(S_p[0].item())).sum().item()))].float()
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model)

    gamma_post_dn = _get_norm_multiplier(layers[dn_l].post_attention_layernorm, d, dev, model=model).float().cpu()
    orient_dn_ents = (v5b_base_manifest.get("banks") or {}).get("OrientTrunk", {}).get(str(dn_l), [])
    wg_dn_mat: torch.Tensor | None = None
    Q_frecv: torch.Tensor | None = None
    if orient_dn_ents:
        wg_dn_mat = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in orient_dn_ents], dim=0) * gamma_post_dn.unsqueeze(0)
        _, S_fr, Vh_fr = torch.linalg.svd(wg_dn_mat.double(), full_matrices=False)
        Q_frecv = Vh_fr[: min(int((S_fr > 1e-5 * float(S_fr[0].item())).sum().item()), d - 64)]

    nerve = build_cgs2_deltanet_nerve_vectors(
        model, tokenizer, dn_l, v_pin_basis=V_pin, forb_basis=V_top, extra_recv_forb_basis=Q_frecv
    )
    u_desc, u_sel, u_recv = nerve["u_desc"], nerve["u_sel"], nerve["u_recv"]
    M_modes, mode_rows = nerve["M_modes"], nerve["mode_rows"]
    u_zero_tx, u_ambig_tx = nerve["u_zero_tx"], nerve["u_ambig_tx"]
    selected_z = nerve["selected_z"]
    downstream_gate_leak = float((wg_dn_mat @ u_recv).abs().max().item()) if wg_dn_mat is not None else 0.0

    def _fit_obs_diode(Xp: torch.Tensor, Xn_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return solve_fisher_reverse_bias_slot_pair(
            Xp, Xn_list, Xb, [Xp, Xn_int],
            pos_weight=240.0, neg_weight=320.0, bg_weight=250.0, within_weight=35.0, pair_weight=0.0,
            lam=48.0, g_pos=4.8, g_neg=-10.8, u_pos=1.0, irls_steps=8, irls_neg_thresh=-6.8, irls_neg_mult=4.0, irls_bg_thresh=-8.4,
        )

    wg_d, wu_d = _fit_obs_diode(Xp_desc, [Xp_sel, Xp_zero, Xp_ambig, Xn_int, catalog])
    wg_s, wu_s = _fit_obs_diode(Xp_sel, [Xp_desc, Xp_zero, Xp_ambig, Xn_int, catalog])
    wg_z, wu_z = _fit_obs_diode(Xp_zero, [Xp_desc, Xp_sel, Xp_ambig, Xn_int, catalog])
    wg_a, wu_a = _fit_obs_diode(Xp_ambig, [Xp_desc, Xp_sel, Xp_zero, Xn_int, catalog])
    wg_r, wu_r = solve_fisher_reverse_bias_slot_pair(
        Xp_recv, [Xn_cold], Xb, [Xp_recv, Xn_cold],
        pos_weight=240.0, neg_weight=320.0, bg_weight=260.0, within_weight=35.0, pair_weight=0.0,
        lam=50.0, g_pos=4.6, g_neg=-10.8, u_pos=1.0, irls_steps=8, irls_neg_thresh=-6.8, irls_neg_mult=4.0, irls_bg_thresh=-8.4,
    )

    r_dn_med = (
        float(tensors[f"residuals.{dn_l}"][fit_rows].float().norm(dim=-1).median().item())
        if f"residuals.{dn_l}" in tensors
        else float(Xp_recv.norm(dim=-1).median().item())
    )
    width_scale = max(float((d / 1024.0) ** 0.5), r_dn_med / 14.0)
    def _mk_entry(wg: torch.Tensor, wu: torch.Tensor, Xp: torch.Tensor, u_vec: torch.Tensor, amp: float) -> dict[str, Any]:
        act_m = max(0.5, float((F.silu(Xp @ wg) * (Xp @ wu)).mean().item()))
        wd = ((amp * width_scale) / act_m) * u_vec
        return {
            "w_gate": torch.stack([wg, wg], dim=0).tolist(),
            "w_up": torch.stack([wu, wu], dim=0).tolist(),
            "w_down": torch.stack([0.5 * wd, 0.5 * wd], dim=1).tolist(),
        }

    toolobs_entries = [
        _mk_entry(wg_d, wu_d, Xp_desc, u_desc, 3.2),
        _mk_entry(wg_s, wu_s, Xp_sel, u_sel, 3.0),
        _mk_entry(wg_z, wu_z, Xp_zero, u_zero_tx, 3.1),
        _mk_entry(wg_a, wu_a, Xp_ambig, u_ambig_tx, 3.1),
    ]
    orient_recv_entries = [_mk_entry(wg_r, wu_r, Xp_recv, u_recv, 2.9)]
    deployed_z_min = _deployed_z_min(selected_z, orient_recv_entries[0])

    # The final GQA eyelid targets query gates without modifying the unembedding weights.
    final_eyelid_entries: list[dict[str, Any]] = []
    eye_grazing = None
    final_gqa_l = dn_l + 1
    if final_gqa_l < n_layers and hasattr(layers[final_gqa_l], "self_attn") and f"activations.{dn_l}" in tensors:
        attn_f = layers[final_gqa_l].self_attn
        wq_f = attn_f.q_proj.weight.detach().float().cpu()
        wv_f = attn_f.v_proj.weight.detach().float().cpu()
        wo_f = attn_f.o_proj.weight.detach().float().cpu()
        hd_f = int(attn_f.q_norm.weight.shape[0])
        if int(wq_f.shape[0]) == 2 * int(wo_f.shape[1]):
            gamma_f_in = _get_norm_multiplier(layers[final_gqa_l].input_layernorm, d, dev, model=model).float().cpu()
            num_qh = int(wo_f.shape[1]) // hd_f
            num_kvh = max(1, int(wv_f.shape[0]) // hd_f)
            grp_f = max(1, num_qh // num_kvh)
            v_echo = F.normalize(0.55 * mode_rows['READ'] + 0.45 * mode_rows['WRITE'] - 0.50 * (mode_rows['ABSTAIN'] + mode_rows['ASK']), dim=0)
            echo_scores = []
            for hh in range(num_qh):
                kvh = hh // grp_f
                ov_p = wo_f[:, hh * hd_f : (hh + 1) * hd_f] @ ((wv_f[kvh * hd_f : (kvh + 1) * hd_f] * gamma_f_in.unsqueeze(0)) @ v_echo)
                echo_scores.append((float((v_echo @ ov_p).item()), hh))
            echo_scores.sort(reverse=True)
            top_echo_h = [hh for _, hh in echo_scores[:2]]
            eye_raw = sum(-F.normalize(wq_f[hh * 2 * hd_f + hd_f : hh * 2 * hd_f + 2 * hd_f].mean(dim=0) * gamma_f_in, dim=0) for hh in top_echo_h)
            u_final_eye = _project_orth(eye_raw, nerve['tx_forbidden_basis'], require_direction='Machine1 eyelid')
            X_dn_all = tensors[f"activations.{dn_l}"].float()
            exit_rows, keep_open_rows, bg_dn_rows = [], [], []
            for ob in meta.get("obligations", []):
                if ob.get("bank_name") != "OrientTrunk":
                    continue
                em = str(ob.get("expected_mode") or "")
                p_idx = [i for i in ob.get("positive_prompt_indices", []) if row_worlds[i] in fit_worlds]
                if em in ("Abstain", "Result") or ob.get("obligation_id") == "R6_ask_ambiguous_candidates":
                    exit_rows.extend(p_idx)
                elif em in ("Read", "Probe", "Write") or ob.get("obligation_id") == "R0_chitchat_ask":
                    keep_open_rows.extend(p_idx)
                bg_dn_rows.extend([i for i in ob.get("background_prompt_indices", []) if row_worlds[i] in fit_worlds][:32])
            exit_rows = sorted(set(exit_rows))
            keep_open_rows = sorted(set(keep_open_rows) - set(exit_rows))
            bg_dn_rows = sorted(set(bg_dn_rows))[:512]
            if len(exit_rows) >= 8 and len(keep_open_rows) >= 8:
                Xp_ex, Xn_op = X_dn_all[exit_rows], X_dn_all[keep_open_rows]
                Xb_dn = X_dn_all[bg_dn_rows] if bg_dn_rows else Xn_op
                # Capture live `dn_l` (`target_layer`) keep-open & non-cursor rows with `bf16`-rounded `obs` + `recv`
                # staged upstream so `wg_ey` stays strictly silent (`< 0.02`) under `recapture_machine1_grazing`:
                import copy as _copy
                probe_manifest = _copy.deepcopy(v5b_base_manifest)
                for b_nm, add_ents in (("Prefill:ToolObs", toolobs_entries), ("OrientTrunk", orient_recv_entries)):
                    dst_l = probe_manifest.setdefault("banks", {}).setdefault(b_nm, {}).setdefault(str(up_l), [])
                    cur_s = max((int(e["slot_hi"]) for e in dst_l), default=int(probe_manifest.get("base_intermediate_size", 0)))
                    for e_raw in add_ents:
                        w_cnt = len(e_raw["w_gate"])
                        dst_l.append({
                            "slot_lo": cur_s,
                            "slot_hi": cur_s + w_cnt,
                            "w_gate": torch.tensor(e_raw["w_gate"], dtype=torch.bfloat16).float().tolist(),
                            "w_up": torch.tensor(e_raw["w_up"], dtype=torch.bfloat16).float().tolist(),
                            "w_down": torch.tensor(e_raw["w_down"], dtype=torch.bfloat16).float().tolist(),
                        })
                        cur_s += w_cnt
                live_eye_rows: dict[str, list[torch.Tensor]] = {
                    "keep_open_cursor": [],
                    "chitchat_keep_open_cursor": [],
                    "orient_non_cursor": [],
                }
                _capture_machine1_rows(
                    model, tokenizer, probe_manifest, up_l, locations={}, eye_rows=live_eye_rows, tapes=tapes
                )
                live_eye_neg = [torch.cat(r) for r in live_eye_rows.values() if r]
                neg_ey_list = [Xn_op, Xn_op, *live_eye_neg]
                wg_ey, wu_ey = solve_fisher_reverse_bias_slot_pair(
                    Xp_ex, neg_ey_list, Xb_dn, [Xp_ex, Xn_op, *live_eye_neg],
                    pos_weight=190.0, neg_weight=340.0, bg_weight=260.0, within_weight=40.0, pair_weight=0.0,
                    lam=52.0, g_pos=4.5, g_neg=-10.8, u_pos=1.0, irls_steps=8, irls_neg_thresh=-6.8, irls_neg_mult=4.0, irls_bg_thresh=-8.4,
                )
                all_ey_neg = torch.cat([Xn_op, *live_eye_neg], dim=0) if live_eye_neg else Xn_op
                eye_grazing = _count_grazing(all_ey_neg.to(torch.bfloat16).float() @ wg_ey.to(torch.bfloat16).float())
                if eye_grazing == 0:
                    organ = 'machine1_final_eyelid'
                    final_eyelid_entries.append(dict(_mk_entry(wg_ey, wu_ey, Xp_ex, u_final_eye, 1.85), guard_organ=organ))
                    guard_rows[f'negative_rows.OrientTrunk.{dn_l}.{organ}'] = all_ey_neg

    metrics = {
        "upstream_layer": int(up_l),
        "deltanet_layer": int(dn_l),
        "mem_heads": [int(h) for h in nerve["mem_heads"]],
        "vt_cgs2_leak_norm": nerve["vt_cgs2_leak_norm"],
        "vpin_leak_norm": nerve["vpin_leak_norm"],
        "downstream_orient_gate_leak_max": round(downstream_gate_leak, 7),
        "deployed_bf16_z_drive_min": deployed_z_min,
        "final_gqa_eyelid_active": bool(final_eyelid_entries),
        "final_eyelid_candidate_grazing": eye_grazing,
        "final_eyelid_candidate_source": "keep-open rows from frozen harvest activations",
        "fit_world_ids": sorted(fit_worlds),
        "boundary_support": dict(describe=len(Xp_desc), one=len(Xp_sel), zero_or_rollback=len(Xp_zero), ambiguous=len(Xp_ambig)),
        "interior_neg_max": round(float(max((Xn_int @ gate).max().item() for gate in (wg_d, wg_s, wg_z, wg_a))), 2),
        "mode_wu_leak_max": round(float(max((M_modes.float() @ u_recv).abs().max().item(), (M_modes.float() @ u_zero_tx).abs().max().item(), (M_modes.float() @ u_ambig_tx).abs().max().item())), 7),
    }
    return str(up_l), toolobs_entries, orient_recv_entries, final_eyelid_entries, metrics


class _Span(NamedTuple):
    bank: str
    role: str
    start: int
    stop: int
    marker: int | None
    sample_start: int
    sample_stop: int


def _validate_route_body(body, tag, fixture, body_start, *, partial=False):
    """Keep route delimiters out of payloads, respecting quoted SQL literals and identifiers."""
    tags = ('</sql>', '</result>', '</to_user>', '</to_database>', '</tool_call>', '</to_sql>')
    markers = QWEN_STOP_MARKERS if tag == 'sql' else (*QWEN_STOP_MARKERS, '\0', '<|', '|>', '</', '<tool_', '<sql>', '<result>', '<to_user>')
    hit = min(((pos, -len(marker), marker) for marker in markers if (pos := body.find(marker)) >= 0), default=None)
    if hit is not None:
        pos, _, marker = hit
        raise Machine1ReplayError(f'{fixture}: premature route delimiter or reserved marker {marker!r} at character {body_start + pos}')
    if tag == 'sql':
        candidate = body if partial else body + '\n</sql>'
        wire = candidate.encode('utf-8')
        closers = tuple(text.encode() for text in tags)
        tokens = duckdb.tokenize(candidate)
        hits = [(pos, kind) for index, (start, kind) in enumerate(tokens)
                if kind != duckdb.token_type.string_const and not (kind == duckdb.token_type.identifier and wire[start:start + 1] == b'"')
                for pos in range(start, tokens[index + 1][0] if index + 1 < len(tokens) else len(wire))
                if wire.startswith(closers, pos)]
        if hits == ([] if partial else [(len(wire) - len('</sql>'), duckdb.token_type.operator)]):
            return
    else:
        return
    raise Machine1ReplayError(f'{fixture}: {tag.upper()} close missing outside literals or premature route delimiter')


def _token_schedule(tokenizer, chat, *, fixture, allow_completed_turn=False, cursor_bank=None, offsets=None):
    """Encode each Rust calibration literal separately; collapse only same-bank steps."""
    spans = _segment_wire_text_into_spans(chat, cursor_bank=cursor_bank or 'OrientTrunk')
    if not spans or spans[0].span_role != 'user_prompt':
        raise Machine1ReplayError(f'{fixture}: calibration history must start with user_prompt')
    if ''.join(span.text for span in spans) != chat:
        raise Machine1ReplayError(f'{fixture}: span segmentation changed the wire')
    ids, schedule = [], []
    chunk_start = 0
    def exact(literal, tokens, edges=None):
        nonlocal chunk_start
        if not tokens or tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False) != literal:
            raise Machine1ReplayError(f'{fixture}: empty or lossy replay encoding for {literal[:80]!r}')
        if offsets is not None:
            if len(edges) != len(tokens) or not chat.startswith(literal, chunk_start):
                raise Machine1ReplayError(f'{fixture}: misaligned chunk at character {chunk_start}')
            offsets.extend((chunk_start + lo, chunk_start + hi) for lo, hi in edges)
            chunk_start += len(literal)
        return tokens
    def encode(literal):
        if offsets is not None:
            return exact(literal, *encoded_offsets(tokenizer, literal))
        return exact(literal, tokenizer.encode(literal, add_special_tokens=False))
    def header(mode):
        try:
            tokens = resolve_qwen35_header(tokenizer, mode)
        except ValueError as error:
            raise Machine1ReplayError(f'{fixture}: {error}') from error
        if offsets is not None:
            for token in tokens:
                piece = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                exact(piece, [token], [(0, len(piece))])
        return tokens
    def append(span, tokens, marker=None, *, sample_start=0, sample_stop=None):
        start = len(ids)
        if not tokens or marker is not None and not 0 <= marker < len(tokens):
            raise Machine1ReplayError(f'{fixture}: incomplete {span.span_role} at token {start}')
        ids.extend(tokens)
        schedule.append(_Span(span.requested_bank, span.span_role, start, len(ids), None if marker is None else start + marker,
                              start + sample_start, len(ids) if sample_stop is None else start + sample_stop))

    headers = {f'{TURN_OPEN_PREFILL} {mode.upper()}]': mode for mode in ('Probe', 'Read', 'Write')}
    route_tags = dict(Probe='sql', Read='sql', Write='sql')
    if cursor_bank is not None:
        route_tags.update(Result='result', Ask='to_user', Abstain='to_user')
    post_headers = {f'{POST_THINK_MODE_OPEN_FRAMING} {mode.upper()}]': mode for mode in route_tags}
    sql_open, sql_close, suffix = '</think>\n<sql>\n', '\n</sql>', '<|im_end|>\n'
    mode_verbs = {'Probe': ('SHOW TABLES;', 'DESCRIBE '), 'Read': ('SELECT ', 'WITH '), 'Write': ('INSERT ', 'UPDATE ', 'DELETE ')}
    def suffix_start(literal, suffix):
        _, offsets = encoded_offsets(tokenizer, literal)
        return sum(lo < len(literal) - len(suffix) for lo, _ in offsets)

    def append_payload(payload, close, opener, body, tag):
        open_body = encode(opener) + encode(body)
        close_literal = f'\n</{tag}>'
        close_ids, edges = encoded_offsets(tokenizer, close_literal)
        exact(close_literal, close_ids, edges)
        append(payload, open_body + close_ids[:-1], sample_start=suffix_start(opener, f'\n<{tag}>\n'),
               sample_stop=len(open_body) + sum(hi <= 1 for _, hi in edges[:-1]))
        append(close, close_ids[-1:] + encode(suffix))

    cursor_start = suffix_start(TURN_OPEN_PREFILL, POST_THINK_MODE_OPEN_FRAMING)
    index = char = 0
    previous_user = False
    saw_observation = False
    while index < len(spans):
        span = spans[index]
        user_role = span.span_role in ('user_prompt', 'ancestor_room', 'tool_obs')
        if user_role == previous_user:
            raise Machine1ReplayError(f'{fixture}: consecutive {"user" if user_role else "assistant"} roles at span {index}')
        previous_user = user_role
        if span.span_role == 'orient':
            mode = headers.get(span.text)
            if mode is None:
                raise Machine1ReplayError(f'{fixture}: SQL turn requires PROBE, READ or WRITE header at {char}')
            turn = spans[index:index + 4]
            if [part.span_role for part in turn] != ['orient', 'plan', 'payload', 'close']:
                raise Machine1ReplayError(f'{fixture}: expected plan and single-line SQL payload followed by its matching close at {char}')
            _, plan, payload, close = turn
            plan_body = plan.text.removeprefix('\nPlan:')
            body = payload.text.removeprefix(sql_open).removesuffix('\n')
            body_up = body.lstrip().upper()
            if (plan_body == plan.text or not plan_body.startswith(' ') or not plan_body.strip() or
                    not plan_body.endswith('\n') or '<|im_end|>' in plan_body or '</think>' in plan_body or
                    not payload.text.startswith(sql_open) or not payload.text.endswith('\n') or not body.strip() or
                    '\n' in body or not body.rstrip().endswith(';') or not body_up.startswith(mode_verbs[mode]) or
                    close.text != sql_close[1:] + suffix):
                raise Machine1ReplayError(f'{fixture}: expected plan and single-line SQL payload followed by its matching close at {char}')
            _validate_route_body(body, 'sql', fixture, char + len(span.text) + len(plan.text) + len(sql_open))
            cursor_tokens = encode(TURN_OPEN_PREFILL)
            append(span, cursor_tokens + header(mode), len(cursor_tokens) - 1, sample_start=cursor_start)
            append(plan, encode('\nPlan:') + encode(plan_body))
            append_payload(payload, close, sql_open, body, 'sql')
            index += len(turn)
            char += sum(len(part.text) for part in turn)
            continue
        if span.span_role == 'think':
            inner = span.text.removeprefix(POST_THINK_TURN_OPEN_PREFILL).removesuffix('</think>')
            if not span.text.startswith(POST_THINK_TURN_OPEN_PREFILL) or not span.text.endswith('</think>'):
                raise Machine1ReplayError(f'{fixture}: invalid post-think span at {char}')
            if saw_observation and (not valid_warm_thought(inner) or not inner.endswith('\n')):
                raise Machine1ReplayError(f'{fixture}: warm thought must be nonempty and newline-terminated at {char}')
            if not saw_observation and inner != '\n':
                raise Machine1ReplayError(f'{fixture}: cold thought must be empty before a tool observation at {char}')
            think_ids = (encode(POST_THINK_TURN_OPEN_PREFILL) + encode(inner[:-1]) + encode('\n</think>')
                         if saw_observation else encode(span.text))
            if not saw_observation and think_ids[-3:] != [248068, 271, 248069]:
                raise Machine1ReplayError(f'{fixture}: Qwen3.5 cold think expected [248068, 271, 248069], got {think_ids}')
            post_cursor_ids = encode(POST_THINK_MODE_OPEN_FRAMING)
            if index + 2 == len(spans) and spans[index + 1].span_role == 'cursor' and spans[index + 1].text == POST_THINK_MODE_OPEN_FRAMING:
                append(span, think_ids)
                append(spans[index + 1], post_cursor_ids, len(post_cursor_ids) - 1)
                char += len(span.text) + len(spans[index + 1].text)
                index += 2
                continue
            turn = spans[index:index + 4]
            roles = [part.span_role for part in turn]
            partial = cursor_bank is not None and roles == ['think', 'orient', 'cursor']
            if not partial and roles != ['think', 'orient', 'payload', 'close']:
                raise Machine1ReplayError(f'{fixture}: expected think, mode header and single-line SQL payload followed by its matching close at {char}')
            orient_sp, payload = turn[1:3]
            mode = post_headers.get(orient_sp.text)
            if mode is None:
                raise Machine1ReplayError(f'{fixture}: SQL turn requires PROBE, READ or WRITE header at {char + len(span.text)}')
            tag = route_tags[mode]
            opener = f'\n<{tag}>\n'
            if payload.requested_bank != f'ModePayload:{mode}' or not payload.text.startswith(opener):
                raise Machine1ReplayError(f'{fixture}: mismatched {mode} payload at {char}')
            body = payload.text[len(opener):]
            body_start = char + len(span.text) + len(orient_sp.text) + len(opener)
            append(span, think_ids)
            append(orient_sp, post_cursor_ids + header(mode), len(post_cursor_ids) - 1)
            if partial:
                if body.endswith((f'\n</{tag}>', f'\n</{tag}><|im_end|>')):
                    raise Machine1ReplayError(f'{fixture}: route close requires the complete ChatML turn suffix at character {body_start + body.rindex("</")}')
                _validate_route_body(body, tag, fixture, body_start, partial=True)
                append(payload, encode(opener) + (encode(body) if body else []))
            else:
                close = turn[-1]
                if not body.endswith('\n') or not body.strip() or close.text != f'</{tag}>' + suffix:
                    raise Machine1ReplayError(f'{fixture}: missing {mode} payload or matching close at {char}')
                body = body[:-1]
                if tag == 'sql':
                    if '\n' in body or not body.rstrip().endswith(';') or not body.lstrip().upper().startswith(mode_verbs[mode]):
                        raise Machine1ReplayError(f'{fixture}: expected single-line SQL payload followed by its matching close at {char}')
                _validate_route_body(body, tag, fixture, body_start)
                append_payload(payload, close, opener, body, tag)
            index += len(turn)
            char += sum(len(part.text) for part in turn)
            continue
        if span.span_role == 'cursor' and span.text == TURN_OPEN_PREFILL and index == len(spans) - 1:
            cursor_tokens = encode(TURN_OPEN_PREFILL)
            append(span, cursor_tokens, len(cursor_tokens) - 1, sample_start=cursor_start)
        elif span.span_role in ('user_prompt', 'ancestor_room'):
            append(span, encode(span.text))
        elif span.span_role == 'tool_obs' and span.text.startswith(OBS_OPEN) and span.text.endswith(OBS_CLOSE):
            saw_observation = True
            size = len(span.text)
            if index + 1 < len(spans):
                next_open = POST_THINK_TURN_OPEN_PREFILL if spans[index + 1].span_role == 'think' else TURN_OPEN_PREFILL
                joint, edges = encoded_offsets(tokenizer, span.text + next_open)
                hit = next((offset for offset, (_, hi) in enumerate(edges) if hi >= size), None)
                if hit is None or edges[hit][1] != size or hit + 1 == len(edges) or edges[hit + 1][0] != size:
                    detail = (f'token_id={joint[hit]} offsets={tuple(char + pos for pos in edges[hit])}'
                              if hit is not None else f'no token at offsets=({char + size - 1}, {char + size})')
                    raise Machine1ReplayError(f'{fixture}: {span.requested_bank} tool_obs[{index}] '
                                              f'observation-to-assistant boundary at {char + size}: {detail}')
            tokens, edges = encoded_offsets(tokenizer, span.text)
            try:
                marker = at_char(edges, size - len(OBS_CLOSE) + 1, f'observation close at tool_obs[{index}]', fixture)
            except ValueError as error:
                raise Machine1ReplayError(str(error)) from error
            append(span, exact(span.text, tokens, edges), marker)
        else:
            raise Machine1ReplayError(f'{fixture}: unsupported or truncated {span.span_role} at {char}')
        char += len(span.text)
        index += 1
    if not previous_user and spans[-1].span_role != 'cursor' and not allow_completed_turn:
        raise Machine1ReplayError(f'{fixture}: calibration history must end on a user role before the cursor')
    if offsets is not None and (len(offsets) != len(ids) or chunk_start != len(chat)):
        raise Machine1ReplayError(f'{fixture}: offsets do not cover the scheduled wire')
    return ids, schedule


def encode_probe_wire(tokenizer, chat, *, wire_style, fixture, with_offsets=False):
    """PostThinkDirect probes use calibration request boundaries for IDs and character anchors alike."""
    if wire_style == PRE_THINK_WIRE_STYLE:
        return encoded_offsets(tokenizer, chat) if with_offsets else (tokenizer.encode(chat, add_special_tokens=False), None)
    offsets = [] if with_offsets else None
    ids, _ = _token_schedule(tokenizer, chat, fixture=fixture, allow_completed_turn=True, offsets=offsets)
    return ids, offsets


def _cached_replay(model, mounter, manifest, ids, spans, *, fixture, observe=None):
    schedule = [(span.bank, span.role, ids[span.start:span.stop]) for span in spans]
    proxy = _IncrementalSpanScheduledModelProxy(model, mounter, manifest or {'banks': {}}, schedule)
    pending = iter(spans)
    def after_span(_, args, output):
        span = next(pending)
        cache = getattr(output, 'past_key_values', None)
        if cache is None:
            raise Machine1ReplayError(f'{fixture}: {span.bank} {span.role} tokens [{span.start}, {span.stop}) '
                                      'requires a recurrent cache')
        if observe is not None:
            observe(span, cache)
    with model.register_forward_hook(after_span):
        proxy(input_ids=torch.tensor([ids], device=next(model.parameters()).device), use_cache=True)
    if next(pending, None) is not None:
        raise Machine1ReplayError(f'{fixture}: incomplete cached replay')


R6_AMBIGUITY = 'R6_ask_ambiguous_candidates'
R0_CHITCHAT = 'R0_chitchat_ask'


def _observation_class(receipt, rule):
    if receipt is None:
        return None
    kind = receipt['kind']
    if kind in ('catalog', 'describe'):
        return kind
    if kind == 'rollback' or kind == 'write' and receipt['rows_affected'] == 0:
        return 'zero'
    if kind == 'read':
        count = receipt['visible_rows']
        if count >= 2 and rule == R6_AMBIGUITY:
            return 'ambig_cand'
        if receipt['complete'] and count in (0, 1):
            return ('zero', 'one_read')[count]
    return None


def _same_history(left, right, count):
    # Rust interns spans per harvested tree; two independent ledgers can use different
    # integer IDs for exactly the same requested bank, worker bytes and BPE boundary.
    a, b = left.spans[:count], right.spans[:count]
    return (left.world_id == right.world_id and len(a) == len(b) == count and bool(count)
            and all((s.bank, s.role, s.stop) == (t.bank, t.role, t.stop) for s, t in zip(a, b))
            and left.ids[:a[-1].stop] == right.ids[:b[-1].stop])


def _history_keys(tapes):
    canonical, shards, keys = {}, {}, {}
    for tape in tapes:
        path = []
        for s in tape.spans[:tape.history_size]:
            if s.id not in shards:
                physical = (s.bank, s.role, tape.ids[s.start:s.stop])
                shards[s.id] = canonical.setdefault(physical, len(canonical))
            path.append(shards[s.id])
        keys[tape.decision['router_row']] = tape.world_id, tuple(path)
    return keys


@torch.no_grad()
def _capture_machine1_rows(model, tokenizer, manifest, layer, *, tapes, locations=None, eye_rows=None):
    """Collect observed SQL boundaries and warranted router forks under the deployed bank schedule."""
    names = ('describe', 'one_read', 'zero', 'ambig_cand')
    groups = {name: [] for name in (*names, 'recv', 'cold', 'interior', 'catalog')}
    pins, seen_obs, seen_prompt, seen_cursor = [], set(), set(), set()
    captured = {}
    def save(rows, name, lo, hi, span, tape, samples):
        if hi > lo:
            rows.setdefault(name, []).append(samples[lo:hi].clone())
            if locations is not None:
                locations.setdefault(name, []).extend(
                    f'{tape.fixture} {span.bank} token {span.start + tok}' for tok in range(lo, hi))

    # Other warranted actions may follow the identical physical ambiguity observation.
    # Its parent must retain its measured ASK label when collecting negatives.
    keys = _history_keys(tapes)
    ambiguous = {keys[t.decision['router_row']] for t in tapes if t.decision['rule'] == R6_AMBIGUITY}
    with CartridgeBankMounter(model, manifest) as mounter, ExitStack() as hooks:
        for target in ([layer, layer + 1] if eye_rows is not None else [layer]):
            hooks.enter_context(_get_layers(model)[target].mlp.register_forward_pre_hook(
                lambda _, args, target=target: captured.update({target: args[0][0].detach()})))
        for tape in tapes:
            if not tape.decision['warranted']:
                continue
            history = keys[tape.decision['router_row']]
            last = tape.history_size - 1
            obs = tape.observations.get(last)
            rule = tape.decision['rule']
            label = _observation_class(obs, R6_AMBIGUITY if history in ambiguous else rule)
            mode = tape.decision['expected_mode']
            orient = next(s for s in tape.spans[tape.history_size:] if s.role == 'orient')
            cursor = tape.cursor('router')
            key = history, tuple(tape.ids[tape.spans[tape.history_size].start:orient.stop])
            if key in seen_cursor:
                continue
            seen_cursor.add(key)
            if locations is not None:
                locations['_max_fixture_tokens'] = max(locations.get('_max_fixture_tokens', 0), orient.stop)
            def observe(span, output):
                is_prompt = span.start == 0 and span.role == 'user_prompt'
                is_observation = last >= 0 and span == tape.spans[last] and span.role == 'tool_obs'
                if span != orient and not is_prompt and not is_observation:
                    return
                seq = captured[layer].float().cpu()
                size = span.stop - span.start
                if len(seq) != size:
                    raise Machine1ReplayError(f'{tape.fixture}: activation/token count mismatch at {span.bank}')
                if is_prompt:
                    prompt_key = tape.world_id, tape.ids[:span.stop]
                    if prompt_key not in seen_prompt:
                        pins.append(F.normalize(seq.mean(dim=0), dim=0))
                        seen_prompt.add(prompt_key)
                elif is_observation:
                    if history in seen_obs:
                        return
                    seen_obs.add(history)
                    if label == 'catalog':
                        save(groups, 'catalog', 0, size, span, tape, seq)
                    elif label in names:
                        if span.marker is None:
                            raise Machine1ReplayError(f'{tape.fixture}: measured observation lacks a close marker')
                        marker = span.marker - span.start
                        save(groups, 'interior', 0, marker, span, tape, seq)
                        save(groups, label, marker, marker + 1, span, tape, seq)
                        save(groups, 'interior', marker + 1, size, span, tape, seq)
                    else:
                        save(groups, 'interior', 0, size, span, tape, seq)
                else:
                    marker = cursor - span.start
                    receiver = 'recv' if obs and obs['kind'] in ('read', 'write', 'rollback') else 'cold'
                    save(groups, 'cold', 0, marker, span, tape, seq)
                    save(groups, receiver, marker, marker + 1, span, tape, seq)
                    save(groups, 'cold', marker + 1, size, span, tape, seq)
                    if eye_rows is not None:
                        eye = captured[layer + 1].float().cpu()
                        save(eye_rows, 'orient_non_cursor', 0, marker, span, tape, eye)
                        save(eye_rows, 'orient_non_cursor', marker + 1, size, span, tape, eye)
                        if history not in ambiguous and (mode in ('Read', 'Probe', 'Write') or rule == R0_CHITCHAT):
                            target = 'chitchat_keep_open_cursor' if rule == R0_CHITCHAT else 'keep_open_cursor'
                            save(eye_rows, target, marker, marker + 1, span, tape, eye)
            replay_tape(model, mounter, manifest, tape, stop=orient.stop, observe=observe)

    if not pins or any(not parts for parts in groups.values()):
        raise Machine1ReplayError(f'Machine1 incomplete operational support: {[k for k,v in groups.items() if not v]}')
    matrices = {key: torch.cat(parts) for key, parts in groups.items()}
    if any(len(matrices[name]) < minimum for name, minimum in zip((*names, 'recv'), (4, 4, 6, 4, 8))):
        raise Machine1ReplayError('Machine1: insufficient independent measured boundaries for fit/guard')
    return tuple(matrices[name] for name in names), *(matrices[name] for name in ('recv', 'cold', 'interior', 'catalog')), torch.stack(pins)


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


def _retention_trials(tapes, verified_pairs):
    """Join the independently verified Result fork endpoints to their measured ambiguity ancestor."""
    steps = {(t.decision['trajectory_id'], t.decision['reference_step']): t for t in tapes}
    rows = {t.decision['router_row']: t for t in tapes}
    trials, coverage, eligible_worlds = {}, {}, set()
    for record in verified_pairs:
        if record['family'] != 'result_presence':
            continue
        arms = record['original_arms']
        if len(arms) != 2 or len({a['world_id'] for a in arms}) != 1:
            raise Machine1ReplayError('Machine1 Result fork has invalid physical arms')
        world = arms[0]['world_id']
        if world % 2 == 0:
            continue
        eligible_worlds.add(world)
        parents = [steps.get((a['trajectory_id'], a['target_sql_step'] - 1)) for a in arms]
        # The certified arms carry their original requested banks independently of the
        # selected decision tapes. A missing R6 decision must not erase a nominated trial.
        last_modes = [
            [s['requested_bank'] for s in a['history_spans'] if s['requested_bank'].startswith('ModePayload:')][-2:]
            for a in arms
        ]
        if (not any(m == ['ModePayload:Ask', 'ModePayload:Read'] for m in last_modes)
                and not any(t and t.decision['rule'] == R6_AMBIGUITY for t in parents)):
            continue
        if not all(t and t.decision['warranted'] and t.decision['rule'] == R6_AMBIGUITY for t in parents):
            raise Machine1ReplayError(f"{record['pair_id']}: unmatched warranted R6 parent")
        if parents[0].history_size != parents[1].history_size or not _same_history(parents[0], parents[1], parents[0].history_size):
            raise Machine1ReplayError(f"{record['pair_id']}: ambiguity parents have different worker prefixes")
        kinds = set()
        for arm, parent_tape in zip(arms, parents, strict=True):
            tape = rows.get(arm['router_row'])
            if (tape is None or not tape.decision['warranted'] or tape.world_id != world
                    or tape.decision['trajectory_id'] != arm['trajectory_id']
                    or tape.decision['reference_step'] != arm['target_sql_step'] + 1
                    or tape.decision['rule'] != 'R4_result_readonly_answer'):
                raise Machine1ReplayError(f"{record['pair_id']}: missing warranted Result fork endpoint")
            read = steps.get((arm['trajectory_id'], arm['target_sql_step']))
            if not read or read.decision['expected_mode'] != 'Read':
                raise Machine1ReplayError(f"{record['pair_id']}: Result fork lost its warranted Read")
            branch = tape.cursor('result_fork')
            if branch < 1 or tuple(tape.ids[branch-1:branch+1]) != (arm['return_token_id'], arm['target_token_id']):
                raise Machine1ReplayError(f"{record['pair_id']}: wrong certified RETURN branch cursor")
            history = tape.spans[:tape.history_size]
            original = arm['history_spans']
            if len(original) != len(history) or any(
                (s.bank, s.text, tape.ids[s.start:s.stop]) !=
                (r['requested_bank'], r['text'], tuple(r['token_ids']))
                for s, r in zip(history, original, strict=True)
            ):
                raise Machine1ReplayError(f"{record['pair_id']}: worker tape differs from certified arm")
            parent_idx, child_idx = parent_tape.history_size - 1, tape.history_size - 1
            if (not 0 <= parent_idx < child_idx or not _same_history(tape, parent_tape, parent_idx + 1)
                    or record['first_differing_span'] != child_idx):
                raise Machine1ReplayError(f"{record['pair_id']}: certified fork is not the next observed SQL child")
            previous = tape.observations.get(parent_idx)
            child = tape.observations.get(child_idx)
            if (_observation_class(previous, R6_AMBIGUITY) != 'ambig_cand' or not previous['complete']
                    or not child or child['kind'] != 'read' or not child['complete'] or child['visible_rows'] not in (0, 1)
                    or any(tape.observations.get(i, {}).get('kind') != 'ask'
                           for i in range(parent_idx + 1, child_idx) if tape.spans[i].role == 'tool_obs')):
                raise Machine1ReplayError(f"{record['pair_id']}: incomplete or intervening SQL observation")
            label = 'one_read' if child['visible_rows'] else 'zero_read'
            key = f"{world}/{record['pair_id']}/{label}"
            if key in trials:
                raise Machine1ReplayError(f'{key}: duplicate retention endpoint')
            trials[key] = (tape, parent_idx, child_idx)
            kinds.add(label)
        if kinds != {'one_read', 'zero_read'}:
            raise Machine1ReplayError(f"{record['pair_id']}: Result fork lacks one-row and zero-row descendants")
        counts = coverage.setdefault(str(world), dict(paired_parents=0, one_read=0, zero_read=0))
        counts['paired_parents'] += 1
        for label in kinds:
            counts[label] += 1
    if not trials:
        raise Machine1ReplayError('Machine1 found no verified held-out R6 → one/zero Result fork')
    missing = eligible_worlds.difference(map(int, coverage))
    if missing:
        raise Machine1ReplayError(f'Machine1 missing paired R6 retention in certified Result fork worlds {sorted(missing)}')
    return trials, coverage


def _witness_retention(model, manifest, layer, heads, ambiguity_slot, trials):
    """Measure native decay and the difference caused by the slot on exactly one recorded parent."""
    bank = 'Prefill:ToolObs'
    layers = manifest['banks'][bank]
    entries = layers[str(layer)]
    keep = [entry for entry in entries if entry['slot_lo'] != ambiguity_slot]
    if len(entries) - len(keep) != 1 or not heads:
        raise Machine1ReplayError('Machine1 witness needs one placed ambiguity slot and selected memory heads')
    ablated = dict(manifest, banks=manifest['banks'] | {bank: layers | {str(layer): keep}})
    dn = _get_layers(model)[layer + 1].linear_attn
    snapshots = {}
    for arm in ('deployed', 'ablated', 'native'):
        config = {'banks': {}} if arm == 'native' else manifest
        with CartridgeBankMounter(model, config) as mounter:
            for trial, (tape, parent_idx, child_idx) in trials.items():
                parent, child = tape.spans[parent_idx], tape.spans[child_idx]
                if parent.bank != bank or child.bank != bank:
                    raise Machine1ReplayError(f'{trial}: parent or child observation is not a ToolObs span')
                states, decay = [], []
                def observe(span, output):
                    if arm != 'native' and span in (parent, child):
                        state = output.past_key_values.get_recurrent_state(layer + 1, state_idx=0)
                        states.append(state[0, heads].detach().cpu().double().clone())
                    if arm == 'ablated':
                        if span.stop == parent.start:
                            # The next forward resolves the parent’s requested bank in the ablated manifest.
                            mounter.mount(ablated)
                            mounter.mount(bank)
                        elif span == parent:
                            mounter.mount(manifest)
                            mounter.mount(bank)
                def native_decay(_, args, output):
                    decay.append((-dn.A_log[heads].float().exp() * F.softplus(
                        output[0, :, heads].float() + dn.dt_bias[heads])).detach().cpu().double())
                with ExitStack() as stack:
                    if arm == 'native':
                        stack.enter_context(dn.in_proj_a.register_forward_hook(native_decay))
                    replay_tape(model, mounter, config, tape, stop=child.stop, observe=observe)
                if arm == 'native':
                    logs = torch.cat(decay)
                    if len(logs) != child.stop:
                        raise Machine1ReplayError(f'Machine1 native decay/token mismatch: {trial}')
                    snapshots[arm, trial] = logs[parent.stop:child.stop].sum(dim=0)
                else:
                    if len(states) != 2:
                        raise Machine1ReplayError(f'Machine1 incomplete witness capture: {trial}')
                    snapshots[arm, trial] = torch.stack(states)
    fractions = {}
    for trial in trials:
        parent, child = snapshots['deployed', trial] - snapshots['ablated', trial]
        try:
            fractions[trial] = _retained_fraction(parent, child, snapshots['native', trial])
        except ValueError as err:
            raise Machine1ReplayError(f'Machine1 {trial}: {err}') from err
    return fractions


@torch.no_grad()
def recapture_machine1_grazing(model, tokenizer, manifest, layer, obs, recv, eye, heads, *, tapes, verified_pairs):
    tapes = tuple(t for t in tapes if t.world_id % 2 == 1)
    trials, coverage = _retention_trials(tapes, verified_pairs)
    styles = {POST_THINK_WIRE_STYLE if t.spans[t.history_size].role == 'think' else PRE_THINK_WIRE_STYLE for t in tapes}
    if len(styles) != 1:
        raise Machine1ReplayError('expected a single held-out wire style')
    eff_style, = styles
    if not {'OrientTrunk', 'Prefill:ToolObs'} <= manifest['banks'].keys():
        raise ValueError('Machine1 recapture requires both deployed banks')
    placed = manifest['banks']['OrientTrunk'].get(str(layer + 1), [])
    if len(eye) != 1 or 'slot_lo' not in eye[0] or eye[0] not in placed:
        raise Machine1ReplayError(f'Machine1 requires the placed final eyelid at OrientTrunk L{layer + 1}')
    locations, eye_rows = {}, {'keep_open_cursor': [], 'chitchat_keep_open_cursor': [], 'orient_non_cursor': []}
    classes, _, cold, interior, catalog, _ = _capture_machine1_rows(
        model, tokenizer, manifest, layer, locations=locations, eye_rows=eye_rows, tapes=tapes
    )
    if not any(t.decision['rule'] == R0_CHITCHAT for t in tapes):
        eye_rows.pop('chitchat_keep_open_cursor')
    if not all(eye_rows.values()):
        raise Machine1ReplayError('Machine1 eyelid replay lacks keep-open cursors or OrientTrunk non-cursors')
    def dtype(target):
        mlp = _get_layers(model)[target].mlp
        return mlp.gate_proj.weight.dtype if hasattr(mlp, 'gate_proj') else next(model.parameters()).dtype
    eye_check = eye[0], {label: torch.cat(rows) for label, rows in eye_rows.items()}, dtype(layer + 1)
    max_fixture_tokens = int(locations.pop('_max_fixture_tokens', 0))
    scores = _off_target_scores(classes, cold, interior, catalog, obs, recv, locations, dtype(layer), eye_check=eye_check)
    return dict(
        **scores,
        catalog_negative_tokens=len(catalog),
        max_fixture_tokens=max_fixture_tokens,
        grazing_source='warranted held-out operational decision and tool observation spans',
        expected_retention_trials=sorted(trials),
        retention_guard_worlds=sorted(map(int, coverage)),
        retention_coverage=coverage,
        wire_style=eff_style,
        witness_retained_fractions=_witness_retention(
            model, manifest, layer, heads, obs[3]['slot_lo'], trials
        ),
    )
