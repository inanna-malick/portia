from __future__ import annotations

from .. import attribution_patching as _pkg
from . import (
    Any,
    AtPStarReport,
    Dict,
    LatentScorer,
    List,
    NeuronAtPStarRecord,
    Optional,
    ReceptorAttributionReport,
    SublayerAtPStarRow,
    Tuple,
    torch,
)


# =============================================================================
# 2. GRADIENT-BASED ATTRIBUTION PATCHING (`compute_atp_star`, Nanda / DeepMind)
# =============================================================================


def _run_single_pass_with_backprop_hooks(
    scorer: LatentScorer,
    input_ids_trunc: torch.Tensor,
    cand_a_id: int,
    cand_b_id: int,
    *,
    target_pos: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run a single forward + backward pass on `input_ids_trunc` (`[1, t* + 1]`) with
    `inputs_embeds.requires_grad_(True)` (keeping model weights frozen so no `dW`
    buffers are allocated) and collect exact at-`t*` activations and gradients for:
      - Every attention sublayer output `Δh_l^Attn(t*)`,
      - Every MLP sublayer output `Δh_l^MLP(t*)`,
      - Every SwiGLU intermediate activation vector `a_l(t*)` (`[d_ff]`).
    """
    ids_eval, _ = _pkg.slice_sequence_to_pos(input_ids_trunc, target_pos)
    n_layers = scorer.n_layers
    attn_out_box: Dict[int, torch.Tensor] = {}
    attn_grad_box: Dict[int, torch.Tensor] = {}
    mlp_out_box: Dict[int, torch.Tensor] = {}
    mlp_grad_box: Dict[int, torch.Tensor] = {}
    act_out_box: Dict[int, torch.Tensor] = {}
    act_grad_box: Dict[int, torch.Tensor] = {}
    final_in_box: Dict[str, torch.Tensor] = {}

    handles = []
    try:
        for l_idx in range(n_layers):
            layer_mod = scorer.layers[l_idx]
            attn_mod = (
                layer_mod.linear_attn
                if hasattr(layer_mod, "linear_attn")
                else layer_mod.self_attn
            )

            def make_attn_hook(l_cur: int):
                def _hook(mod, args, out):
                    h_t = out[0] if isinstance(out, tuple) else out
                    attn_out_box[l_cur] = h_t[0, -1].detach().float()
                    if h_t.requires_grad:
                        h_t.register_hook(
                            lambda g, lc=l_cur: attn_grad_box.__setitem__(
                                lc, g[0, -1].detach().float()
                            )
                        )
                return _hook

            def make_down_pre_hook(l_cur: int):
                def _pre(mod, args):
                    a_t = args[0]
                    act_out_box[l_cur] = a_t[0, -1].detach().float()
                    if a_t.requires_grad:
                        a_t.register_hook(
                            lambda g, lc=l_cur: act_grad_box.__setitem__(
                                lc, g[0, -1].detach().float()
                            )
                        )
                return _pre

            def make_mlp_hook(l_cur: int):
                def _hook(mod, args, out):
                    h_t = out[0] if isinstance(out, tuple) else out
                    mlp_out_box[l_cur] = h_t[0, -1].detach().float()
                    if h_t.requires_grad:
                        h_t.register_hook(
                            lambda g, lc=l_cur: mlp_grad_box.__setitem__(
                                lc, g[0, -1].detach().float()
                            )
                        )
                return _hook

            handles.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))
            handles.append(
                layer_mod.mlp.down_proj.register_forward_pre_hook(make_down_pre_hook(l_idx))
            )
            handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

        if scorer.final_norm_mod is not None:
            def _final_pre(mod, args):
                final_in_box["h_final"] = args[0][0, -1].detach().float()

            handles.append(scorer.final_norm_mod.register_forward_pre_hook(_final_pre))

        embed_mod = scorer.model.get_input_embeddings()
        ltk_kw = _pkg.logits_to_keep_kwargs(scorer.model, 1)
        with torch.enable_grad():
            inputs_embeds = embed_mod(ids_eval).detach().requires_grad_(True)
            out = scorer.model(inputs_embeds=inputs_embeds, use_cache=False, **ltk_kw)
            logits_last = _pkg.select_last_token_logits(out.logits)[0].float()
            metric = logits_last[cand_a_id] - logits_last[cand_b_id]
            metric.backward()
    finally:
        for h in handles:
            h.remove()

    h_final = final_in_box.get("h_final")
    eps_final = _pkg._get_norm_eps(scorer.final_norm_mod, model=scorer.model)
    rms_final = (
        float(torch.sqrt(torch.mean(h_final * h_final) + eps_final).item())
        if h_final is not None
        else 1.0
    )

    return {
        "metric": float(metric.detach().item()),
        "rms_final": rms_final,
        "attn_out": attn_out_box,
        "attn_grad": attn_grad_box,
        "mlp_out": mlp_out_box,
        "mlp_grad": mlp_grad_box,
        "act_out": act_out_box,
        "act_grad": act_grad_box,
    }


def compute_atp_star(
    scorer: LatentScorer,
    flow_text: str,
    flinch_text: str,
    t_flow: int,
    t_flinch: int,
    cand_a_id: Optional[int] = None,
    cand_b_id: Optional[int] = None,
    target_receptor_layer: Optional[int] = None,
    target_receptor_col: Optional[int] = None,
    top_k_neurons: int = 25,
    raw_token_cache: Optional[Dict[Tuple[int, int, int], Tuple[List[str], List[str]]]] = None,
    precomputed_receptor_report: Optional[ReceptorAttributionReport] = None,
) -> AtPStarReport:
    """
    Gradient-Based Attribution Patching (`compute_atp_star`, Nanda 2023 / Kramár et al. 2024 DeepMind):
    Runs forward + backward on `(flow_text, flinch_text)` for metric
    `M = logit('Wait') - logit('</think>')` using the 2-step integrated/midpoint gradient
    `(grad(flow) + grad(flinch)) / 2` to compute exact `AtP*` scores for:
      - Every sublayer `(L_l.Attn, L_l.MLP)` for `l in [0, L-1]`,
      - Every SwiGLU MLP intermediate neuron `a_{l,c}(t*)` across all layers `l in [0, L-1]`.
    """
    if raw_token_cache is None:
        raw_token_cache = {}

    aid = int(cand_a_id) if cand_a_id is not None else scorer.wait_tok_id
    bid = int(cand_b_id) if cand_b_id is not None else scorer.think_end_tok_id

    enc_flow = scorer.tokenizer(
        flow_text, return_tensors="pt", add_special_tokens=False
    ).to(scorer.device)
    enc_flinch = scorer.tokenizer(
        flinch_text, return_tensors="pt", add_special_tokens=False
    ).to(scorer.device)

    tf = max(0, min(int(t_flow), int(enc_flow.input_ids.shape[1]) - 1))
    tfl = max(0, min(int(t_flinch), int(enc_flinch.input_ids.shape[1]) - 1))

    ids_flow = enc_flow.input_ids[:, : tf + 1]
    ids_flinch = enc_flinch.input_ids[:, : tfl + 1]

    # Temporarily disable param requires_grad so backward only differentiates activations
    orig_req_grad = [p.requires_grad for p in scorer.model.parameters()]
    for p in scorer.model.parameters():
        p.requires_grad_(False)

    try:
        pass_flow = _pkg._run_single_pass_with_backprop_hooks(scorer, ids_flow, aid, bid)
        pass_flinch = _pkg._run_single_pass_with_backprop_hooks(scorer, ids_flinch, aid, bid)
    finally:
        for p, rg in zip(scorer.model.parameters(), orig_req_grad):
            p.requires_grad_(rg)

    # Also compute or reuse receptor vector for `target_receptor_layer.target_receptor_col`
    if precomputed_receptor_report is not None:
        rec_report = precomputed_receptor_report
    else:
        rec_report = _pkg.attribute_upstream_to_neuron_receptor(
            scorer=scorer,
            full_text=flinch_text,
            token_pos=tfl,
            target_layer=target_receptor_layer,
            target_col=target_receptor_col,
            flow_text=flow_text,
            flow_token_pos=tf,
            cand_a_id=aid,
            cand_b_id=bid,
            top_k_neurons=60,
            raw_token_cache=raw_token_cache,
        )
    receptor_map: Dict[Tuple[int, int], float] = {
        (r.layer, r.col_idx): r.receptor_score for r in rec_report.top_upstream_neurons
    }

    w_diff = (scorer.w_u_eff[aid] - scorer.w_u_eff[bid]).to(scorer.device).float()
    u_dla_flow = w_diff / pass_flow["rms_final"]
    u_dla_flinch = w_diff / pass_flinch["rms_final"]

    sublayer_rows: List[SublayerAtPStarRow] = []
    all_neurons: List[NeuronAtPStarRecord] = []

    for l_idx in range(scorer.n_layers):
        dh_a_flow = pass_flow["attn_out"][l_idx]
        dh_a_flinch = pass_flinch["attn_out"][l_idx]
        g_a_mid = 0.5 * (pass_flow["attn_grad"][l_idx] + pass_flinch["attn_grad"][l_idx])

        dh_m_flow = pass_flow["mlp_out"][l_idx]
        dh_m_flinch = pass_flinch["mlp_out"][l_idx]
        g_m_mid = 0.5 * (pass_flow["mlp_grad"][l_idx] + pass_flinch["mlp_grad"][l_idx])

        atp_a = float(torch.dot(dh_a_flinch - dh_a_flow, g_a_mid).item())
        atp_m = float(torch.dot(dh_m_flinch - dh_m_flow, g_m_mid).item())
        tot_atp = atp_a + atp_m

        dla_a_flinch = float(torch.dot(dh_a_flinch, u_dla_flinch).item())
        dla_m_flinch = float(torch.dot(dh_m_flinch, u_dla_flinch).item())
        dla_a_flow = float(torch.dot(dh_a_flow, u_dla_flow).item())
        dla_m_flow = float(torch.dot(dh_m_flow, u_dla_flow).item())

        dla_a_diff = dla_a_flinch - dla_a_flow
        dla_m_diff = dla_m_flinch - dla_m_flow
        tot_dla_diff = dla_a_diff + dla_m_diff

        sublayer_rows.append(
            _pkg.SublayerAtPStarRow(
                layer=l_idx,
                layer_type=scorer.layer_types[l_idx],
                attn_dla_flinch=dla_a_flinch,
                mlp_dla_flinch=dla_m_flinch,
                attn_dla_diff=dla_a_diff,
                mlp_dla_diff=dla_m_diff,
                total_dla_diff=tot_dla_diff,
                attn_atp_star=atp_a,
                mlp_atp_star=atp_m,
                total_atp_star=tot_atp,
                indirect_atp_star=tot_atp - tot_dla_diff,
            )
        )

        # Per-neuron AtP* in layer `l_idx`
        act_flow = pass_flow["act_out"][l_idx]
        act_flinch = pass_flinch["act_out"][l_idx]
        act_diff = act_flinch - act_flow
        grad_a_mid = 0.5 * (pass_flow["act_grad"][l_idx] + pass_flinch["act_grad"][l_idx])
        atp_cols = act_diff * grad_a_mid  # [d_ff]

        w_down = scorer.layers[l_idx].mlp.down_proj.weight.detach().float()
        dla_cols_flinch = act_flinch * (w_down.T @ u_dla_flinch)
        dla_cols_flow = act_flow * (w_down.T @ u_dla_flow)
        dla_cols_diff = dla_cols_flinch - dla_cols_flow
        indirect_cols = atp_cols - dla_cols_diff

        k_pick = min(20, int(atp_cols.shape[0]))
        top_pos_i = torch.topk(atp_cols, k=k_pick).indices.tolist()
        top_neg_i = torch.topk(atp_cols, k=k_pick, largest=False).indices.tolist()
        top_ind_i = torch.topk(indirect_cols, k=k_pick).indices.tolist()

        for c_i in set(top_pos_i + top_neg_i + top_ind_i):
            af_v = float(act_flinch[c_i].item())
            raw_t, plot_t = _pkg._decode_col_raw_and_plot_tokens(
                scorer, l_idx, int(c_i), af_v, w_down[:, c_i], raw_token_cache
            )
            all_neurons.append(
                _pkg.NeuronAtPStarRecord(
                    layer=l_idx,
                    layer_type=scorer.layer_types[l_idx],
                    col_idx=int(c_i),
                    neuron_label=f"L{l_idx:02d}.c{int(c_i):04d}",
                    atp_star_score=float(atp_cols[c_i].item()),
                    direct_dla_flinch=float(dla_cols_flinch[c_i].item()),
                    direct_dla_diff=float(dla_cols_diff[c_i].item()),
                    indirect_atp_star_score=float(indirect_cols[c_i].item()),
                    act_flinch=af_v,
                    act_flow=float(act_flow[c_i].item()),
                    act_diff=float(act_diff[c_i].item()),
                    grad_act_mid=float(grad_a_mid[c_i].item()),
                    receptor_score_to_target=receptor_map.get((l_idx, int(c_i)), 0.0),
                    top3_raw_tokens=raw_t,
                    top3_plot_tokens=plot_t,
                )
            )

    resolved_rec_layer = int(rec_report.target_layer)
    top_all = sorted(all_neurons, key=lambda r: r.atp_star_score, reverse=True)[:top_k_neurons]
    top_upstream_ind = sorted(
        [r for r in all_neurons if r.layer < resolved_rec_layer],
        key=lambda r: r.atp_star_score,
        reverse=True,
    )[:top_k_neurons]
    top_suppressors = sorted(all_neurons, key=lambda r: r.atp_star_score)[:top_k_neurons]

    return _pkg.AtPStarReport(
        token_pos_flow=tf,
        token_pos_flinch=tfl,
        metric_flow=pass_flow["metric"],
        metric_flinch=pass_flinch["metric"],
        metric_diff=pass_flinch["metric"] - pass_flow["metric"],
        total_summed_atp_star=sum(r.total_atp_star for r in sublayer_rows),
        total_summed_dla_diff=sum(r.total_dla_diff for r in sublayer_rows),
        sublayer_rows=sublayer_rows,
        top_atp_star_neurons_all=top_all,
        top_indirect_upstream_neurons=top_upstream_ind,
        top_suppressor_atp_star_neurons=top_suppressors,
    )
