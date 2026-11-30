"""Machine 2: the factored NoPE relational JOIN bus and OV copy-head opener."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp import CartridgeBankMounter
from mech_interp.fisher_compiler import _extract_top_vocab_basis, solve_fisher_reverse_bias_slot_pair
from mech_interp.model_hooks import _get_layers, _get_norm_multiplier, _get_unembedding_and_final_norm

from . import _project_orth
from .diagnostics_and_rails import _count_grazing
from .machine1_deltanet_eyelid import encode_probe_wire
from .wire_templates import (
    CAL_JOIN_SYNTH_SCHEMAS,
    at_char,
    contained_tokens,
    machine2_wire,
    resolve_qwen_wire_style,
)


@torch.no_grad()
def compile_machine2_nope_relational_join_bus(
    meta: dict[str, Any],
    tensors: dict[str, torch.Tensor],
    v5b_manifest: dict[str, Any],
    *,
    target_layer: int,
    model: nn.Module,
    tokenizer: Any,
    guard_rows: dict,
    wire_style: str | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fit the NoPE[64:256] factored JOIN bus with the upstream v5b banks mounted.

    Project away the leading right singular vectors of the value, vocabulary and
    downstream read-gate constraints. The d - 32 rank cap leaves at least 32
    dimensions available; discarded constraint directions can retain leakage.
    """
    layers = _get_layers(model)
    n_layers = len(layers)
    gqa_layers = [li for li in range(n_layers) if hasattr(layers[li], "self_attn")]
    gqa_l = gqa_layers[-2] if len(gqa_layers) >= 2 else gqa_layers[-1]
    if gqa_l - 1 == target_layer and len(gqa_layers) >= 3:
        gqa_l = gqa_layers[-3]
    up_l = gqa_l - 1
    attn = layers[gqa_l].self_attn
    d = int(layers[up_l].mlp.down_proj.weight.shape[0])
    dev = next(model.parameters()).device

    wq = attn.q_proj.weight.detach().float().cpu()
    wk = attn.k_proj.weight.detach().float().cpu()
    wv = attn.v_proj.weight.detach().float().cpu()
    wo = attn.o_proj.weight.detach().float().cpu()
    gamma_in = _get_norm_multiplier(layers[gqa_l].input_layernorm, d, dev, model=model).float().cpu()
    q_norm_w = _get_norm_multiplier(attn.q_norm, int(attn.q_norm.weight.shape[0]), dev, model=model).float().cpu()
    k_norm_w = _get_norm_multiplier(attn.k_norm, int(attn.k_norm.weight.shape[0]), dev, model=model).float().cpu()
    hd = int(q_norm_w.shape[0])
    config = getattr(model.config, 'text_config', model.config)
    rope = getattr(config, 'rope_parameters', None) or {}
    factor = rope.get('partial_rotary_factor', getattr(config, 'partial_rotary_factor', None))
    if factor is None:
        raise ValueError('Machine2 requires checkpoint partial_rotary_factor')
    rot_d = int(hd * factor)
    pass_d = hd - rot_d
    if (rot_d, hd) != (64, 256):
        raise ValueError(f'unsupported NoPE head geometry: {rot_d}:{hd}')
    num_q_h = int(wo.shape[1]) // hd
    num_kv_h = int(wk.shape[0]) // hd
    grp = max(1, num_q_h // max(1, num_kv_h))

    wv_scaled = (wv * gamma_in.unsqueeze(0)).double()
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model).double()
    read_dn_ents = (v5b_manifest.get("banks") or {}).get("ModePayload:Read", {}).get(str(target_layer), [])
    forb_list = [wv_scaled, V_top] if V_top.shape[0] > 0 else [wv_scaled]
    if read_dn_ents:
        gamma_post_t = _get_norm_multiplier(layers[target_layer].post_attention_layernorm, d, dev, model=model).float().cpu()
        wg_rd_mat = (torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in read_dn_ents], dim=0) * gamma_post_t.unsqueeze(0)).double()
        forb_list.append(wg_rd_mat)
    forb_mat = torch.cat(forb_list, dim=0)
    _, S_f, Vh_f = torch.linalg.svd(forb_mat, full_matrices=False)
    Q_wv_wu = Vh_f[: min(int((S_f > 1e-5 * float(S_f[0].item())).sum().item()), d - 32)]

    w_u, gamma_f = _get_unembedding_and_final_norm(model)
    w_u_eff = w_u.float().cpu() * gamma_f.float().cpu().unsqueeze(0)
    cal_col_tids = [tokenizer.encode(col_s, add_special_tokens=False)[0] for col_s in ("batch_no", "job_no", "well_no", "soak_deg")]
    decoy_tid = tokenizer.encode("SELECT", add_special_tokens=False)[0]
    head_ov_scores = []
    for h in range(num_q_h):
        kv_h = h // grp
        wo_h = wo[:, h * hd : (h + 1) * hd]
        wv_g = wv[kv_h * hd : (kv_h + 1) * hd] * gamma_in.unsqueeze(0)
        sc_h = sum(float(((w_u_eff[tid] - w_u_eff[decoy_tid]) @ (wo_h @ (wv_g @ F.normalize(w_u_eff[tid], dim=0)))).item()) for tid in cal_col_tids)
        head_ov_scores.append((sc_h, h))
    head_ov_scores.sort(reverse=True)
    copy_heads = [h for _, h in head_ov_scores[: min(3, num_q_h)]]
    active_kv_heads = sorted({h // grp for h in copy_heads})

    # Explicit 3-Axis Factored `(PK/FK_Edge[64] × TableSlot[32] × ColType[96])` code in `NoPE[64..256)`:
    g_code = torch.Generator().manual_seed(64256)
    pk_fk_edge_code = F.normalize(torch.randn(64, generator=g_code), dim=0)
    table_slot_b_code = F.normalize(torch.randn(32, generator=g_code), dim=0)
    col_type_code = F.normalize(torch.randn(max(16, pass_d - 96), generator=g_code), dim=0)
    code_pass = torch.cat([0.80 * pk_fk_edge_code, 0.55 * table_slot_b_code, 0.45 * col_type_code], dim=0)[:pass_d]

    key_raw = sum((wk[kv_h * hd + rot_d : kv_h * hd + hd].T @ (code_pass * k_norm_w[rot_d:])) * gamma_in for kv_h in active_kv_heads)
    u_key_stamp = _project_orth(key_raw, Q_wv_wu)

    query_raw = torch.zeros(d, dtype=torch.float32)
    has_interleaved_gate = int(wq.shape[0]) == 2 * int(wo.shape[1])
    for h in copy_heads:
        q_r0 = (h * 2 * hd if has_interleaved_gate else h * hd) + rot_d
        query_raw = query_raw + (wq[q_r0 : q_r0 + pass_d].T @ (code_pass * q_norm_w[rot_d:])) * gamma_in
        if has_interleaved_gate:
            gate_open_dir = wq[h * 2 * hd + hd : h * 2 * hd + 2 * hd].mean(dim=0) * gamma_in
            query_raw = query_raw + 0.45 * F.normalize(gate_open_dir, dim=0) * float(query_raw.norm().item() + 1.0)
    u_query_read = _project_orth(query_raw, Q_wv_wu)

    wv_leak_key = float((wv_scaled.float() @ u_key_stamp).norm().item())
    wv_leak_qry = float((wv_scaled.float() @ u_query_read).norm().item())

    eff_style = resolve_qwen_wire_style(wire_style=wire_style, meta=meta)
    ddl_col_pos, ddl_other_neg, join_qry_pos, sql_close_and_other_neg = [], [], [], []
    nonjoin_read_rows = []
    captured: list[torch.Tensor] = []
    h_pre = layers[up_l].mlp.register_forward_pre_hook(lambda _m, inp: captured.append(inp[0].detach().float().cpu()))
    try:
        # Sequential `f >=> g`: harvest `up_l` residuals with `v5b`'s upstream `Prefill:ToolObs` mounted!
        with CartridgeBankMounter(model, v5b_manifest) as mounter:
            for schema in CAL_JOIN_SYNTH_SCHEMAS:
                mounter.mount("Prefill:ToolObs")
                chat_join, ddl_span = machine2_wire(schema, wire_style=eff_style)
                fixture = f'{schema[0]}/{schema[1]} JOIN'
                ids, offsets = encode_probe_wire(tokenizer, chat_join, wire_style=eff_style, fixture=fixture, with_offsets=True)
                obs2_lo, obs2_hi = contained_tokens(offsets, *ddl_span)
                captured.clear()
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
                seq_act = captured[0][0]

                if len(seq_act) != len(ids):
                    raise ValueError("Machine2 activation/token count mismatch")
                ddl_col_pos.extend(seq_act[obs2_lo:obs2_hi])
                ddl_other_neg.extend(seq_act[:obs2_lo])
                ddl_other_neg.extend(seq_act[obs2_hi:at_char(offsets, chat_join.rindex("</tool_response>"), 'DDL close', fixture) + 1])
                mounter.mount("ModePayload:Read")
                captured.clear()
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
                seq_act = captured[0][0]
                sql_open_pos = at_char(offsets, chat_join.rindex("SELECT "), 'SELECT', fixture)
                join_kw_pos = at_char(offsets, chat_join.rindex(" JOIN ") + 1, 'JOIN', fixture)
                semi_close_pos = at_char(offsets, chat_join.rindex(";\n</sql>"), 'SQL terminator', fixture)
                join_qry_pos.extend(seq_act[join_kw_pos:semi_close_pos])
                sql_close_and_other_neg.extend(seq_act[sql_open_pos:join_kw_pos])
                sql_close_and_other_neg.extend(seq_act[semi_close_pos:])
                nonjoin, _ = machine2_wire(schema, join=False, wire_style=eff_style)
                ids, offsets = encode_probe_wire(tokenizer, nonjoin, wire_style=eff_style, fixture=f'{schema[0]} non-JOIN', with_offsets=True)
                captured.clear()
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
                start = at_char(offsets, nonjoin.rindex('SELECT '), 'SELECT', f'{schema[0]} non-JOIN')
                nonjoin_read_rows.append(captured[0][0][start:])
    finally:
        h_pre.remove()

    if len(ddl_col_pos) < 4 or len(join_qry_pos) < 4:
        raise ValueError("Machine2: insufficient DDL or JOIN tokens")

    Xp_ddl, Xn_ddl = torch.stack(ddl_col_pos, dim=0), torch.stack(ddl_other_neg, dim=0)
    Xp_jq, Xn_jq = torch.stack(join_qry_pos, dim=0), torch.stack(sql_close_and_other_neg, dim=0)
    X_nonjoin = torch.cat(nonjoin_read_rows, dim=0) if nonjoin_read_rows else Xn_jq[:0]
    guard_rows[f'negative_rows.Prefill:ToolObs.{up_l}'] = Xn_ddl
    guard_rows[f'negative_rows.ModePayload:Read.{up_l}'] = torch.cat((Xn_jq, X_nonjoin))
    if f"activations.{up_l}" in tensors:
        X_cap_up = tensors[f"activations.{up_l}"].float()
        Xb_all = X_cap_up[:: max(1, X_cap_up.shape[0] // 768)][:768]
    else:
        Xb_all = Xn_ddl[::max(1, len(Xn_ddl) // 512)][:512]

    guard_rows.setdefault(f"activations.{up_l}", torch.cat((Xp_ddl, Xp_jq, Xn_jq, X_nonjoin, Xb_all[:512])))
    wg_k, wu_k = solve_fisher_reverse_bias_slot_pair(
        Xp_ddl, [Xn_ddl], Xb_all, [Xp_ddl, Xn_ddl],
        pos_weight=220.0, neg_weight=280.0, bg_weight=240.0, within_weight=35.0, pair_weight=0.0,
        lam=50.0, g_pos=4.6, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.4, irls_neg_mult=3.5, irls_bg_thresh=-8.0,
    )
    jq_negs = [Xn_jq, X_nonjoin] if len(X_nonjoin) else [Xn_jq]
    wg_q, wu_q = solve_fisher_reverse_bias_slot_pair(
        Xp_jq, jq_negs, Xb_all, [Xp_jq, *jq_negs],
        pos_weight=220.0, neg_weight=300.0, bg_weight=270.0, within_weight=35.0, pair_weight=0.0,
        lam=52.0, g_pos=4.5, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.4, irls_neg_mult=3.5, irls_bg_thresh=-8.2,
    )
    r_t_med = (
        float(tensors[f"residuals.{target_layer}"].float().norm(dim=-1).median().item())
        if f"residuals.{target_layer}" in tensors
        else float(Xp_jq.norm(dim=-1).median().item())
    )
    width_scale = max(float((d / 1024.0) ** 0.5), r_t_med / 15.0)
    act_k = max(0.5, float((F.silu(Xp_ddl @ wg_k) * (Xp_ddl @ wu_k)).mean().item()))
    act_q = max(0.5, float((F.silu(Xp_jq @ wg_q) * (Xp_jq @ wu_q)).mean().item()))
    wd_k = ((2.6 * width_scale) / act_k) * u_key_stamp
    wd_q = ((2.4 * width_scale) / act_q) * u_query_read

    toolobs_entry = {
        "w_gate": torch.stack([wg_k, wg_k], dim=0).tolist(),
        "w_up": torch.stack([wu_k, wu_k], dim=0).tolist(),
        "w_down": torch.stack([0.5 * wd_k, 0.5 * wd_k], dim=1).tolist(),
    }
    read_payload_entry = {
        "w_gate": torch.stack([wg_q, wg_q], dim=0).tolist(),
        "w_up": torch.stack([wu_q, wu_q], dim=0).tolist(),
        "w_down": torch.stack([0.5 * wd_q, 0.5 * wd_q], dim=1).tolist(),
    }
    off_target_read = torch.cat([Xn_jq, *nonjoin_read_rows])
    off_target_gate = off_target_read @ wg_q
    metrics = {
        "gqa_layer": int(gqa_l),
        "upstream_layer": int(up_l),
        "nope_slice": [int(rot_d), int(hd)],
        "ddl_positive_tokens": len(ddl_col_pos),
        "join_positive_tokens": len(join_qry_pos),
        "background_source": "capture" if f"activations.{up_l}" in tensors else "same_layer_synthetic",
        "factored_axes": {"pk_fk_edge_dims": 64, "table_slot_dims": 32, "col_type_dims": int(pass_d - 96)},
        "copy_heads": [int(h) for h in copy_heads],
        "wv_linear_leakage_key": round(wv_leak_key, 7),
        "wv_linear_leakage_query": round(wv_leak_qry, 7),
        "nonjoin_read_tokens": sum(len(rows) for rows in nonjoin_read_rows),
        "off_target_read_act_max": (F.silu(off_target_gate) * (off_target_read @ wu_q)).abs().max().item(),
        "off_target_boundary_grazing_count": _count_grazing(off_target_gate) + _count_grazing(Xn_ddl @ wg_k),
        "close_and_bg_gate_max": round(float(max((Xn_jq @ wg_q).max().item(), (Xb_all @ wg_q).max().item())), 2),
    }
    return str(up_l), [toolobs_entry], [read_payload_entry], metrics
