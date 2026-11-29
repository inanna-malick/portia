"""Machine 1: DeltaNet memory, cardinality and the final GQA loop-echo eyelid."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp import CartridgeBankMounter
from mech_interp.branch_tree_xray.lineage import TURN_OPEN_PREFILL
from mech_interp.branch_tree_xray.span_forward import _IncrementalSpanScheduledModelProxy, _segment_wire_text_into_spans
from mech_interp.fisher_compiler import _extract_top_vocab_basis, solve_fisher_reverse_bias_slot_pair
from mech_interp.model_hooks import _get_layers, _get_norm_multiplier, _get_unembedding_and_final_norm

from . import _project_orth
from .diagnostics_and_rails import _count_grazing
from .wire_templates import CAL_JOIN_SYNTH_SCHEMAS, OBS_CLOSE, OBS_OPEN, at_char, encoded_offsets, machine1_wire, tool_response


@torch.no_grad()
def build_cgs2_deltanet_nerve_vectors(
    model: nn.Module,
    tokenizer: Any,
    dn_l: int,
    *,
    v_pin_basis: torch.Tensor | None = None,
    forb_basis: torch.Tensor | None = None,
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
    mode_tids = {
        m: tokenizer.encode(f" {m}", add_special_tokens=False)[0]
        for m in ("READ", "RESULT", "ABSTAIN", "WRITE", "ASK", "PROBE")
    }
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
        z_open_pull = F.normalize(in_z[h * d_v + value_union], dim=1).sum(dim=0)

        wb_unit = F.normalize(w_b[h], dim=0)
        wa_lock = -F.normalize(w_a[h], dim=0)  # α_t -> 1.0

        # DESCRIBE: graded β_desc (~0.42 so 2 DESCRIBEs accumulate) + V_unread write + α_t -> 1:
        desc_raw += 1.20 * k_pull + 1.25 * signed_pull(v_off, j_read) - 0.18 * wb_unit + 0.55 * wa_lock
        sel_raw += 1.65 * k_pull + 0.85 * wb_unit + 0.55 * wa_lock
        recv_raw += 1.55 * q_pull + 1.55 * F.normalize(z_open_pull, dim=0)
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
    u_recv = _project_orth(recv_raw, Q_base)
    Q_tx = Q_base[:max(0, d - 64)]
    vt_cgs2_leak = float((wv_mem_rows.float() @ u_sel).norm().item())
    vpin_leak = float((v_pin_basis.float() @ u_sel).norm().item()) if (v_pin_basis is not None and v_pin_basis.numel() > 0) else 0.0
    return {
        "u_desc": u_desc,
        "u_sel": u_sel,
        "u_recv": u_recv,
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
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fit ToolObs transmitters, the OrientTrunk receiver, and the final W_Q_gate eyelid in order."""
    layers = _get_layers(model)
    n_layers = len(layers)
    dn_layers = [li for li in range(n_layers) if hasattr(layers[li], "linear_attn")]
    dn_l = dn_layers[-1]
    if dn_l != target_layer:
        raise ValueError(f"Machine1 eyelid requires router capture at last DeltaNet layer {dn_l}")
    up_l = dn_l - 1
    d = int(layers[up_l].mlp.down_proj.weight.shape[0])
    dev = next(model.parameters()).device

    classes, Xp_recv, Xn_cold, Xn_int, catalog, U_pin = _capture_machine1_rows(model, tokenizer, v5b_base_manifest, up_l)
    Xp_desc, Xp_sel, Xp_zero, Xp_ambig = classes
    Xb = tensors[f"activations.{up_l}"].float()[:: max(1, tensors[f"activations.{up_l}"].shape[0] // 512)][:512] if f"activations.{up_l}" in tensors else Xn_int

    guard_rows.setdefault(f"activations.{up_l}", torch.cat((Xp_desc, Xp_sel, Xp_zero, Xp_ambig, Xp_recv, Xb[:512])))
    _, S_p, Vh_p = torch.linalg.svd(U_pin.double(), full_matrices=False)
    V_pin = Vh_p[: min(6, int((S_p > 1e-4 * float(S_p[0].item())).sum().item()))].float()
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model)

    nerve = build_cgs2_deltanet_nerve_vectors(model, tokenizer, dn_l, v_pin_basis=V_pin, forb_basis=V_top)
    u_desc, u_sel, u_recv_raw = nerve["u_desc"], nerve["u_sel"], nerve["u_recv"]
    M_modes, mode_rows = nerve["M_modes"], nerve["mode_rows"]
    u_zero_tx, u_ambig_tx = nerve["u_zero_tx"], nerve["u_ambig_tx"]

    gamma_post_dn = _get_norm_multiplier(layers[dn_l].post_attention_layernorm, d, dev, model=model).float().cpu()
    orient_dn_ents = (v5b_base_manifest.get("banks") or {}).get("OrientTrunk", {}).get(str(dn_l), [])
    if orient_dn_ents:
        wg_dn_mat = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in orient_dn_ents], dim=0) * gamma_post_dn.unsqueeze(0)
        F_recv = torch.cat([M_modes, V_top.double(), wg_dn_mat.double()], dim=0)
    else:
        F_recv = torch.cat([M_modes, V_top.double()], dim=0)
    _, S_fr, Vh_fr = torch.linalg.svd(F_recv, full_matrices=False)
    Q_frecv = Vh_fr[: min(int((S_fr > 1e-5 * float(S_fr[0].item())).sum().item()), d - 64)]
    u_recv = _project_orth(u_recv_raw, Q_frecv)
    downstream_gate_leak = float((wg_dn_mat @ u_recv).abs().max().item()) if orient_dn_ents else 0.0

    def _fit_obs_diode(Xp: torch.Tensor, Xn_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return solve_fisher_reverse_bias_slot_pair(
            Xp, Xn_list, Xb, [Xp, Xn_int],
            pos_weight=240.0, neg_weight=280.0, bg_weight=230.0, within_weight=35.0, pair_weight=0.0,
            lam=48.0, g_pos=4.8, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.4, irls_neg_mult=3.5, irls_bg_thresh=-7.8,
        )

    wg_d, wu_d = _fit_obs_diode(Xp_desc, [Xp_sel, Xp_zero, Xp_ambig, Xn_int, catalog])
    wg_s, wu_s = _fit_obs_diode(Xp_sel, [Xp_desc, Xp_zero, Xp_ambig, Xn_int, catalog])
    wg_z, wu_z = _fit_obs_diode(Xp_zero, [Xp_desc, Xp_sel, Xp_ambig, Xn_int, catalog])
    wg_a, wu_a = _fit_obs_diode(Xp_ambig, [Xp_desc, Xp_sel, Xp_zero, Xn_int, catalog])
    wg_r, wu_r = solve_fisher_reverse_bias_slot_pair(
        Xp_recv, [Xn_cold, Xn_int, catalog], Xb, [Xp_recv, Xn_int],
        pos_weight=240.0, neg_weight=300.0, bg_weight=250.0, within_weight=35.0, pair_weight=0.0,
        lam=50.0, g_pos=4.6, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.4, irls_neg_mult=3.5, irls_bg_thresh=-8.0,
    )

    r_dn_med = (
        float(tensors[f"residuals.{dn_l}"].float().norm(dim=-1).median().item())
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
                p_idx = ob.get("positive_prompt_indices", [])
                if em in ("Abstain", "Result") or ob.get("obligation_id") == "R6_ask_ambiguous_candidates":
                    exit_rows.extend(p_idx)
                elif em in ("Read", "Probe", "Write") or ob.get("obligation_id") == "R0_chitchat_ask":
                    keep_open_rows.extend(p_idx)
                bg_dn_rows.extend(ob.get("background_prompt_indices", [])[:32])
            exit_rows = sorted(set(exit_rows))
            keep_open_rows = sorted(set(keep_open_rows) - set(exit_rows))
            bg_dn_rows = sorted(set(bg_dn_rows))[:512]
            if len(exit_rows) >= 8 and len(keep_open_rows) >= 8:
                Xp_ex, Xn_op = X_dn_all[exit_rows], X_dn_all[keep_open_rows]
                Xb_dn = X_dn_all[bg_dn_rows] if bg_dn_rows else Xn_op
                wg_ey, wu_ey = solve_fisher_reverse_bias_slot_pair(
                    Xp_ex, [Xn_op, Xn_op], Xb_dn, [Xp_ex, Xn_op],
                    pos_weight=190.0, neg_weight=260.0, bg_weight=240.0, within_weight=40.0, pair_weight=0.0,
                    lam=52.0, g_pos=4.5, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.4, irls_neg_mult=3.5, irls_bg_thresh=-7.8,
                )
                eye_grazing = _count_grazing(Xn_op @ wg_ey)
                if eye_grazing == 0:
                    final_eyelid_entries.append(_mk_entry(wg_ey, wu_ey, Xp_ex, u_final_eye, 1.85))

    grazing_total = _machine1_grazing(classes, (wg_d, wg_s, wg_z, wg_a), wg_r, Xn_cold, Xn_int, catalog)
    metrics = {
        "upstream_layer": int(up_l),
        "deltanet_layer": int(dn_l),
        "mem_heads": [int(h) for h in nerve["mem_heads"]],
        "vt_cgs2_leak_norm": nerve["vt_cgs2_leak_norm"],
        "vpin_leak_norm": nerve["vpin_leak_norm"],
        "downstream_orient_gate_leak_max": round(downstream_gate_leak, 7),
        "off_target_boundary_grazing_count": int(grazing_total),
        "grazing_source": "synthetic rows on v5b core before Machine-1 fit",
        "catalog_negative_tokens": len(catalog),
        "final_gqa_eyelid_active": bool(final_eyelid_entries),
        "final_eyelid_candidate_grazing": eye_grazing,
        "final_eyelid_grazing_source": "keep-open rows from frozen harvest activations (not recaptured)",
        "boundary_support": dict(describe=len(Xp_desc), one=len(Xp_sel), zero_or_rollback=len(Xp_zero), ambiguous=len(Xp_ambig)),
        "interior_neg_max": round(float(max((Xn_int @ wg_d).max().item(), (Xn_int @ wg_s).max().item(), (Xn_int @ wg_z).max().item(), (Xn_int @ wg_a).max().item(), (Xn_int @ wg_r).max().item())), 2),
        "mode_wu_leak_max": round(float(max((M_modes.float() @ u_recv).abs().max().item(), (M_modes.float() @ u_zero_tx).abs().max().item(), (M_modes.float() @ u_ambig_tx).abs().max().item())), 7),
    }
    return str(up_l), toolobs_entries, orient_recv_entries, final_eyelid_entries, metrics


def _observation_grazing(classes, gates, interior):
    """Count each gate on interior tokens and on all other classes' boundaries."""
    return sum(_count_grazing(interior @ gate) + sum(
        _count_grazing(rows @ gate) for index, rows in enumerate(classes) if index != own
    ) for own, (_, gate) in enumerate(zip(classes, gates, strict=True)))


def _machine1_grazing(classes, gates, receiver, cold, interior, catalog):
    negatives = torch.cat((interior, catalog))
    return _observation_grazing(classes, gates, negatives) + _count_grazing(cold @ receiver) + _count_grazing(negatives @ receiver)


@torch.no_grad()
def recapture_machine1_grazing(model, tokenizer, manifest, layer, obs, recv):
    classes, _, cold, interior, catalog, _ = _capture_machine1_rows(model, tokenizer, manifest, layer)
    gates = [torch.tensor(entry['w_gate'][0]) for entry in obs]
    receiver = torch.tensor(recv[0]['w_gate'][0])
    return dict(off_target_boundary_grazing_count=_machine1_grazing(classes, gates, receiver, cold, interior, catalog),
                catalog_negative_tokens=len(catalog), grazing_source='synthetic rows recaptured on assembled v5c manifest')


@torch.no_grad()
def _capture_machine1_rows(model, tokenizer, manifest, layer):
    classes = {name: [] for name in ('describe', 'one_read', 'zero', 'ambig_cand')}
    recv, cold, interior, catalog, pins = [], [], [], [], []
    captured = []
    device = next(model.parameters()).device
    def replay(chat, mounter):
        spans = _segment_wire_text_into_spans(chat)
        if ''.join(span.text for span in spans) != chat:
            raise ValueError('Machine1 span segmentation changed the wire')
        schedule, boundaries, ids = [], [], []
        end_char = 0
        for span in spans:
            tokens, offsets = encoded_offsets(tokenizer, span.text)
            end_char += len(span.text)
            if span.span_role == 'tool_obs':
                boundaries.append((span.text, len(ids), offsets, end_char))
            schedule.append((span.requested_bank, span.span_role, tokens))
            ids.extend(tokens)
        proxy = _IncrementalSpanScheduledModelProxy(model, mounter, manifest or {'banks': {}}, schedule)
        captured.clear()
        proxy(input_ids=torch.tensor([ids], device=device), use_cache=True)
        if len(captured) != 1 or captured[0].shape[1] != len(ids):
            raise ValueError('Machine1 activation/token count mismatch')
        return captured[0][0], boundaries

    def require_cache(_, args, output):
        if getattr(output, 'past_key_values', None) is None:
            raise ValueError('Machine1 span replay requires a recurrent cache at every bank transition')

    hook = _get_layers(model)[layer].mlp.register_forward_pre_hook(lambda _, inp: captured.append(inp[0].detach().float().cpu()))
    cache_hook = model.register_forward_hook(require_cache)
    try:
        with CartridgeBankMounter(model, manifest) as mounter:
            for idx, schema in enumerate(CAL_JOIN_SYNTH_SCHEMAS):
                desc, variants = machine1_wire(idx, schema)
                user = desc.split('<|im_end|>', 1)[0]
                seq, _ = replay(user + '<|im_end|>\n' + TURN_OPEN_PREFILL, mounter)
                cold.append(seq[-1]); interior.extend(seq[-8:-1])
                pins.append(F.normalize(seq[3:max(4, len(tokenizer.encode(user, add_special_tokens=False)))].mean(dim=0), dim=0))
                branches = {kind: (turn + tool_response(body), (kind,) * (1 + turn.count(OBS_OPEN)))
                            for kind, turn, body in variants}
                parent, parent_labels = branches['ambig_cand']
                paths = [('', ()), *branches.values(),
                         *((parent + branches[child][0], parent_labels + branches[child][1])
                           for child in ('one_read', 'zero_read'))]
                seen = set()
                for suffix, labels in paths:
                    chat = desc + suffix + TURN_OPEN_PREFILL
                    seq, boundaries = replay(chat, mounter)
                    (recv if labels else cold).append(seq[-1])
                    for kind, (text, start, offsets, end_char) in zip(('catalog', 'describe', *labels), boundaries, strict=True):
                        prefix = chat[:end_char]
                        if prefix in seen:
                            continue
                        seen.add(prefix)
                        if not text.startswith(OBS_OPEN) or not text.endswith(OBS_CLOSE):
                            raise ValueError('Machine1 incomplete observation span')
                        rows = seq[start:start + len(offsets)]
                        if kind == 'catalog':
                            catalog.extend(rows)
                        else:
                            close = at_char(offsets, len(text) - len(OBS_CLOSE) + 1, 'observation close', schema[0])
                            label = 'zero' if kind in ('zero_read', 'zero_write', 'rollback') else kind
                            classes[label].append(rows[close])
                            interior.extend(rows[:close]); interior.extend(rows[close + 1:])
    finally:
        cache_hook.remove()
        hook.remove()
    if any(len(rows) < minimum for rows, minimum in zip(classes.values(), (4, 4, 6, 4))) or len(recv) < 8:
        raise ValueError('Machine1: insufficient labeled observation/receiver tokens')
    return tuple(map(torch.stack, classes.values())), *map(torch.stack, (recv, cold, interior, catalog, pins))
