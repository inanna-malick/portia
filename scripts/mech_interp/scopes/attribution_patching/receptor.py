from __future__ import annotations

from .. import attribution_patching as _pkg
from . import (
    Any,
    Dict,
    LatentScorer,
    List,
    Optional,
    ReceptorAttributionReport,
    Tuple,
    UpstreamNeuronReceptorRecord,
    UpstreamSublayerReceptorRow,
    np,
    torch,
)


# =============================================================================
# 1. EXACT 2-HOP UPSTREAM RECEPTOR ATTRIBUTION (`attribute_upstream_to_neuron_receptor`)
# =============================================================================


def _decode_col_raw_and_plot_tokens(
    scorer: LatentScorer,
    layer_idx: int,
    col_idx: int,
    sign_val: float,
    w_down_col: torch.Tensor,
    raw_cache: Dict[Tuple[int, int, int], Tuple[List[str], List[str]]],
) -> Tuple[List[str], List[str]]:
    s_int = 1 if sign_val >= 0.0 else -1
    key = (int(layer_idx), int(col_idx), s_int)
    if key in raw_cache:
        return raw_cache[key]

    vec = w_down_col * float(s_int)
    raw_toks = scorer.decode_vector_top_tokens(vec, k=4, ascii_only=False)
    asc_toks = scorer.decode_vector_top_tokens(vec, k=3, ascii_only=True)

    # Combine raw tokens (preserving explicit CJK math bridges like '答案是', '检查一下')
    # and clean plot tokens (guaranteed 100% printable ASCII).
    plot_toks: List[str] = []
    for rt in raw_toks:
        cleaned = _pkg._clean_plot_token(rt)
        if cleaned == "CJK_tok" and asc_toks:
            cleaned = _pkg._clean_plot_token(asc_toks[0])
        if cleaned and cleaned not in plot_toks:
            plot_toks.append(cleaned)
    for at in asc_toks:
        cleaned = _pkg._clean_plot_token(at)
        if cleaned and cleaned not in plot_toks:
            plot_toks.append(cleaned)

    res = (raw_toks[:3], plot_toks[:3])
    raw_cache[key] = res
    return res


@torch.no_grad()
def compute_softcapped_swiglu_2hop_receptor(
    z_pre_mlp: torch.Tensor,
    w_gate_col: torch.Tensor,
    w_up_col: torch.Tensor,
    w_down_col: Optional[torch.Tensor] = None,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    post_mlp_conv_weight: Optional[torch.Tensor] = None,
    u_dla: Optional[torch.Tensor] = None,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> Dict[str, Any]:
    """
    Exact 2-Hop Jacobian Receptor Vector `u_receptor` in `R^D` for `Inkling2Loop`'s
    `SoftcappedSwiGLU(4.0, 25.0)` + `ShortConv(k=4)` MLP / Cartridge Slot:
      `zener(g) = (gate_cap * tanh(g / gate_cap)) * sigmoid(g)`
      `u_act(u) = up_cap * tanh(u / up_cap)`
      `a(g, u)  = zener(g) * u_act(u)`
    Returns `u_gate`, `u_up`, `u_receptor`, `shortconv_cursor_gain`, and `shortconv_taps_4`.
    """
    z_vec = z_pre_mlp.detach().float().reshape(-1)
    d_dim = int(z_vec.shape[0])
    wg = w_gate_col.detach().float().reshape(d_dim)
    wu = w_up_col.detach().float().reshape(d_dim)
    rms_z = float(torch.sqrt(torch.mean(z_vec * z_vec) + 1e-6).item())
    gamma = (
        norm_weight.detach().float().reshape(d_dim)
        if norm_weight is not None and int(norm_weight.numel()) == d_dim
        else torch.ones(d_dim, dtype=torch.float32, device=z_vec.device)
    )
    x_normed = (z_vec / rms_z) * gamma

    g_val = float(torch.dot(wg, x_normed).item())
    u_val = float(torch.dot(wu, x_normed).item())

    g_t = torch.tensor(g_val, dtype=torch.float32)
    u_t = torch.tensor(u_val, dtype=torch.float32)
    tanh_g = float(torch.tanh(g_t / gate_cap).item())
    sech2_g = max(0.0, 1.0 - tanh_g * tanh_g)
    sig_g = float(torch.sigmoid(g_t).item())
    zener_g = (gate_cap * tanh_g) * sig_g
    dzener_dg = sech2_g * sig_g + (gate_cap * tanh_g) * sig_g * (1.0 - sig_g)

    tanh_u = float(torch.tanh(u_t / up_cap).item())
    sech2_u = max(0.0, 1.0 - tanh_u * tanh_u)
    u_capped = up_cap * tanh_u
    du_du = sech2_u

    act_val = zener_g * u_capped
    d_act_dg = dzener_dg * u_capped
    d_act_du = zener_g * du_du

    u_gate = (gamma * wg) / rms_z
    u_up = (gamma * wu) / rms_z

    if post_mlp_conv_weight is not None:
        cw = post_mlp_conv_weight.detach().float()
        k_sz = int(cw.shape[-1])
        cw_2d = cw.reshape(d_dim, k_sz)
        scale = float((k_sz + 1) ** -0.5)
        cursor_gain = (1.0 + cw_2d[:, -1]) * scale
        taps_4 = torch.stack(
            [
                cursor_gain,
                *(
                    [(cw_2d[:, k_sz - 1 - lag] * scale) for lag in range(1, min(4, k_sz))]
                    + [torch.zeros(d_dim, dtype=torch.float32, device=cw.device)] * max(0, 4 - k_sz)
                ),
            ],
            dim=0,
        )[:4]
    else:
        cursor_gain = torch.ones(d_dim, dtype=torch.float32, device=z_vec.device)
        taps_4 = torch.zeros((4, d_dim), dtype=torch.float32, device=z_vec.device)
        taps_4[0] = 1.0

    down_loading = 1.0
    if w_down_col is not None and u_dla is not None:
        wd = w_down_col.detach().float().reshape(d_dim) * cursor_gain.to(w_down_col.device)
        down_loading = float(torch.dot(wd, u_dla.detach().float().reshape(d_dim)).item())

    orient_sign = (
        (1.0 if act_val >= 0.0 else -1.0)
        if abs(act_val) > 1e-9
        else (1.0 if down_loading >= 0.0 else -1.0)
    )
    u_receptor = orient_sign * (d_act_dg * u_gate + d_act_du * u_up)

    return {
        "activation": act_val,
        "gate_pre": g_val,
        "up_pre": u_val,
        "zener_gate": zener_g,
        "d_act_dg": d_act_dg,
        "d_act_du": d_act_du,
        "down_dla_loading": down_loading,
        "u_gate": u_gate,
        "u_up": u_up,
        "u_receptor": u_receptor,
        "shortconv_cursor_gain": cursor_gain,
        "shortconv_taps_4": taps_4,
    }


@torch.no_grad()
def attribute_upstream_to_neuron_receptor(
    scorer: LatentScorer,
    full_text: str,
    token_pos: int,
    target_layer: Optional[int] = None,
    target_col: Optional[int] = None,
    flow_text: Optional[str] = None,
    flow_token_pos: Optional[int] = None,
    cand_a_id: Optional[int] = None,
    cand_b_id: Optional[int] = None,
    top_k_neurons: int = 25,
    raw_token_cache: Optional[Dict[Tuple[int, int, int], Tuple[List[str], List[str]]]] = None,
    *,
    input_ids_override: Optional[Sequence[int]] = None,
    flow_ids_override: Optional[Sequence[int]] = None,
) -> ReceptorAttributionReport:
    """
    Exact 2-Hop Upstream Receptor Attribution (`attribute_upstream_to_neuron_receptor`):
    Extracts the input receptor vectors `u_gate`, `u_up`, and linearized SwiGLU sensitivity
    `u_receptor` for `(target_layer, target_col)` in `1024-D` residual space, and decomposes
    `h_{L,in}(t*)` across all upstream sublayers (`L00..L_{L-1}`) and upstream SwiGLU columns
    (`L00.cxxxx .. L_{L-1}.cxxxx`).
    """
    if raw_token_cache is None:
        raw_token_cache = {}

    aid = int(cand_a_id) if cand_a_id is not None else scorer.wait_tok_id
    bid = int(cand_b_id) if cand_b_id is not None else scorer.think_end_tok_id

    def ids_for(text, recorded):
        if recorded is not None:
            return torch.tensor([list(recorded)], device=scorer.device, dtype=torch.long)
        return scorer.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(scorer.device).input_ids

    ids = ids_for(full_text, input_ids_override)
    t = max(0, min(int(token_pos), ids.shape[1] - 1))
    ids_trunc = ids[:, : t + 1]

    max_hook_layer = (
        max(1, min(int(target_layer), scorer.n_layers - 1))
        if (target_layer is not None and target_col is not None)
        else (scorer.n_layers - 1)
    )

    attn_delta_box: Dict[int, torch.Tensor] = {}
    mlp_delta_box: Dict[int, torch.Tensor] = {}
    mlp_pre_norm_box: Dict[int, torch.Tensor] = {}
    mlp_post_norm_box: Dict[int, torch.Tensor] = {}
    final_in_box: Dict[str, torch.Tensor] = {}

    handles = []
    try:
        for l_idx in range(max_hook_layer + 1):
            layer_mod = scorer.layers[l_idx]
            attn_mod = (
                layer_mod.linear_attn
                if hasattr(layer_mod, "linear_attn")
                else layer_mod.self_attn
            )

            def make_attn_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    attn_delta_box[l_cur] = h[0, -1].detach().float()
                return _hook

            def make_pre_norm_hook(l_cur: int):
                def _pre(mod, args):
                    mlp_pre_norm_box[l_cur] = args[0][0, -1].detach().float()
                return _pre

            def make_mlp_pre_hook(l_cur: int):
                def _pre(mod, args):
                    mlp_post_norm_box[l_cur] = args[0][0, -1].detach().float()
                return _pre

            def make_mlp_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    mlp_delta_box[l_cur] = h[0, -1].detach().float()
                return _hook

            handles.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))
            handles.append(
                layer_mod.post_attention_layernorm.register_forward_pre_hook(
                    make_pre_norm_hook(l_idx)
                )
            )
            handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp_pre_hook(l_idx)))
            handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

        if scorer.final_norm_mod is not None:
            def _final_pre(mod, args):
                final_in_box["h_final"] = args[0][0, -1].detach().float()

            handles.append(scorer.final_norm_mod.register_forward_pre_hook(_final_pre))

        out = scorer.model(
            input_ids=ids_trunc,
            output_hidden_states=True,
            use_cache=False,
            **_pkg.logits_to_keep_kwargs(scorer.model, 1),
        )
    finally:
        for h in handles:
            h.remove()

    h_embed = out.hidden_states[0][0, -1].detach().float()
    h_final_t = final_in_box.get("h_final", out.hidden_states[-1][0, -1].detach().float())
    eps_final = _pkg._get_norm_eps(scorer.final_norm_mod, model=scorer.model)
    rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())
    u_dla = (scorer.w_u_eff[aid] - scorer.w_u_eff[bid]).to(scorer.device).float() / rms_final

    # Target neuron (L, c) exact pre-norm residual input & RMSNorm scaling (auto-discovers top-|DLA| neuron when None)
    if target_layer is None or target_col is None:
        best_abs = -1.0
        best_lc = (max(1, scorer.n_layers - 2), 0)
        scan_start = max(1, scorer.n_layers // 3) if scorer.n_layers >= 3 else 1
        for l_cand in range(scan_start, scorer.n_layers):
            if target_layer is not None and l_cand != max(1, min(int(target_layer), scorer.n_layers - 1)):
                continue
            mlp_cand = scorer.layers[l_cand].mlp
            x_cand = mlp_post_norm_box[l_cand]
            x_cand_proj = x_cand.to(dtype=mlp_cand.gate_proj.weight.dtype)
            act_cand = _pkg.F.silu(mlp_cand.gate_proj(x_cand_proj).float()) * mlp_cand.up_proj(x_cand_proj).float()
            dla_cand = (act_cand * (mlp_cand.down_proj.weight.detach().float().T @ u_dla)).abs()
            col_best = int(torch.argmax(dla_cand).item())
            val_best = float(dla_cand[col_best].item())
            if val_best > best_abs:
                best_abs = val_best
                best_lc = (l_cand, col_best)
        L, c = best_lc
    else:
        L = max(1, min(int(target_layer), scorer.n_layers - 1))
        max_col = int(scorer.layers[L].mlp.gate_proj.weight.shape[0]) - 1
        c = max(0, min(int(target_col), max_col))
    h_L_in = mlp_pre_norm_box[L]
    x_L_in = mlp_post_norm_box[L]
    eps_mlp_L = _pkg._get_norm_eps(scorer.layers[L].post_attention_layernorm, model=scorer.model)
    rms_L_in = float(torch.sqrt(torch.mean(h_L_in * h_L_in) + eps_mlp_L).item())
    gamma_mlp_L = _pkg._get_norm_multiplier(
        scorer.layers[L].post_attention_layernorm, scorer.d_model, scorer.device, model=scorer.model
    )

    target_mlp = scorer.layers[L].mlp
    w_gate_L_c = target_mlp.gate_proj.weight[c, :].detach().float()
    w_up_L_c = target_mlp.up_proj.weight[c, :].detach().float()
    w_down_L_c = target_mlp.down_proj.weight[:, c].detach().float()

    # Exact input receptor vectors in 1024-D residual space:
    # u_gate = (gamma_mlp_norm^(L) * W_gate^(L)[c, :]) / RMS(h_{L,in}(t*))
    # u_up   = (gamma_mlp_norm^(L) * W_up^(L)[c, :])   / RMS(h_{L,in}(t*))
    u_gate = (gamma_mlp_L * w_gate_L_c) / rms_L_in
    u_up = (gamma_mlp_L * w_up_L_c) / rms_L_in

    g_val = float(torch.dot(w_gate_L_c, x_L_in).item())
    u_val = float(torch.dot(w_up_L_c, x_L_in).item())
    sig_g = 1.0 / (1.0 + float(np.exp(-np.clip(g_val, -40.0, 40.0))))
    silu_g = g_val * sig_g
    silu_prime_g = sig_g * (1.0 + g_val * (1.0 - sig_g))
    act_L_c = silu_g * u_val

    d_act_d_g = silu_prime_g * u_val
    d_act_d_u = silu_g

    down_dla_loading = float(torch.dot(w_down_L_c, u_dla).item())
    target_direct_dla = act_L_c * down_dla_loading

    # Orient receptor with sign(a_{L,c}) (or sign(down_dla_loading) if a_{L,c} == 0)
    # so positive receptor score pushes `(target_layer, target_col)` toward firing `' wait'`.
    if abs(act_L_c) > 1e-9:
        orient_sign = 1.0 if act_L_c >= 0.0 else -1.0
    else:
        orient_sign = 1.0 if down_dla_loading >= 0.0 else -1.0

    u_receptor = orient_sign * (d_act_d_g * u_gate + d_act_d_u * u_up)
    u_gate_oriented = (1.0 if d_act_d_g * orient_sign >= 0.0 else -1.0) * u_gate
    u_up_oriented = (1.0 if d_act_d_u * orient_sign >= 0.0 else -1.0) * u_up
    norm_u_rec = float(torch.linalg.norm(u_receptor).item()) + 1e-12
    logit_scale = abs(down_dla_loading)

    # Optional flow baseline activations for differential receptor attribution
    flow_mlp_post_norm: Dict[int, torch.Tensor] = {}
    if flow_text is not None or flow_ids_override is not None:
        flow_ids = ids_for(flow_text, flow_ids_override)
        tf = flow_ids.shape[1] - 1
        if flow_token_pos is not None:
            tf = max(0, min(int(flow_token_pos), tf))
        ids_f = flow_ids[:, : tf + 1]
        h_f_list = []
        try:
            for l_idx in range(L):
                def make_f_pre(l_cur: int):
                    def _pre(mod, args):
                        flow_mlp_post_norm[l_cur] = args[0][0, -1].detach().float()
                    return _pre
                h_f_list.append(
                    scorer.layers[l_idx].mlp.register_forward_pre_hook(make_f_pre(l_idx))
                )
            scorer.model(input_ids=ids_f, use_cache=False, **_pkg.logits_to_keep_kwargs(scorer.model, 1))
        finally:
            for h in h_f_list:
                h.remove()

    embed_rec = float(torch.dot(h_embed, u_receptor).item())
    same_l_attn_rec = float(torch.dot(attn_delta_box[L], u_receptor).item())

    upstream_sublayers: List[UpstreamSublayerReceptorRow] = []
    all_upstream_neurons: List[UpstreamNeuronReceptorRecord] = []

    for l_idx in range(L):
        dh_a = attn_delta_box[l_idx]
        dh_m = mlp_delta_box[l_idx]

        a_rec = float(torch.dot(dh_a, u_receptor).item())
        m_rec = float(torch.dot(dh_m, u_receptor).item())
        tot_rec = a_rec + m_rec

        upstream_sublayers.append(
            _pkg.UpstreamSublayerReceptorRow(
                layer=l_idx,
                layer_type=scorer.layer_types[l_idx],
                attn_receptor_score=a_rec,
                mlp_receptor_score=m_rec,
                total_receptor_score=tot_rec,
                attn_gate_proj=float(torch.dot(dh_a, u_gate_oriented).item()),
                attn_up_proj=float(torch.dot(dh_a, u_up_oriented).item()),
                mlp_gate_proj=float(torch.dot(dh_m, u_gate_oriented).item()),
                mlp_up_proj=float(torch.dot(dh_m, u_up_oriented).item()),
                two_hop_logit_equiv=tot_rec * logit_scale,
            )
        )

        # Decompose layer `l_idx` MLP into individual SwiGLU columns along `u_receptor`
        x_in = mlp_post_norm_box[l_idx]
        mlp_mod = scorer.layers[l_idx].mlp
        w_gate = mlp_mod.gate_proj.weight.detach().float()
        w_up = mlp_mod.up_proj.weight.detach().float()
        w_down = mlp_mod.down_proj.weight.detach().float()

        act = _pkg.F.silu(w_gate @ x_in) * (w_up @ x_in)  # [d_ff]
        if l_idx in flow_mlp_post_norm:
            xf_in = flow_mlp_post_norm[l_idx]
            act_f = _pkg.F.silu(w_gate @ xf_in) * (w_up @ xf_in)
        else:
            act_f = torch.zeros_like(act)

        rec_loadings = w_down.T @ u_receptor  # [d_ff]
        gate_loadings = w_down.T @ u_gate_oriented  # [d_ff]
        up_loadings = w_down.T @ u_up_oriented  # [d_ff]
        dla_loadings = w_down.T @ u_dla  # [d_ff]

        rec_scores = act * rec_loadings
        diff_rec_scores = (act - act_f) * rec_loadings
        gate_scores = act * gate_loadings
        up_scores = act * up_loadings
        dla_scores = act * dla_loadings
        col_norms = torch.linalg.norm(w_down, dim=0)
        write_norms = torch.abs(act) * col_norms

        # Keep top positive and negative receptor contributors from each upstream layer
        k_pick = min(20, int(rec_scores.shape[0]))
        top_pos = torch.topk(rec_scores, k=k_pick).indices.tolist()
        top_diff = torch.topk(diff_rec_scores, k=k_pick).indices.tolist()
        top_gate = torch.topk(gate_scores, k=min(10, k_pick)).indices.tolist()
        top_up = torch.topk(up_scores, k=min(10, k_pick)).indices.tolist()

        for c_i in set(top_pos + top_diff + top_gate + top_up):
            act_v = float(act[c_i].item())
            col_norm_v = float(col_norms[c_i].item()) + 1e-12
            cos_rec = float((rec_loadings[c_i].item() * (1.0 if act_v >= 0.0 else -1.0)) / (col_norm_v * norm_u_rec))
            raw_t, plot_t = _pkg._decode_col_raw_and_plot_tokens(
                scorer, l_idx, int(c_i), act_v, w_down[:, c_i], raw_token_cache
            )
            r_score = float(rec_scores[c_i].item())
            all_upstream_neurons.append(
                _pkg.UpstreamNeuronReceptorRecord(
                    layer=l_idx,
                    layer_type=scorer.layer_types[l_idx],
                    col_idx=int(c_i),
                    neuron_label=f"L{l_idx:02d}.c{int(c_i):04d}",
                    receptor_score=r_score,
                    diff_receptor_score=float(diff_rec_scores[c_i].item()),
                    gate_contrib=float(gate_scores[c_i].item()),
                    up_contrib=float(up_scores[c_i].item()),
                    two_hop_logit_contrib=r_score * logit_scale,
                    direct_dla_score=float(dla_scores[c_i].item()),
                    activation=act_v,
                    write_norm_1024d=float(write_norms[c_i].item()),
                    cos_to_receptor=cos_rec,
                    top3_raw_tokens=raw_t,
                    top3_plot_tokens=plot_t,
                )
            )

    top_rec_neurons = sorted(
        all_upstream_neurons, key=lambda r: r.receptor_score, reverse=True
    )[:top_k_neurons]
    top_gate_neurons = sorted(
        all_upstream_neurons, key=lambda r: r.gate_contrib, reverse=True
    )[:top_k_neurons]
    top_up_neurons = sorted(
        all_upstream_neurons, key=lambda r: r.up_contrib, reverse=True
    )[:top_k_neurons]

    total_reconstructed = (
        embed_rec
        + same_l_attn_rec
        + sum(r.total_receptor_score for r in upstream_sublayers)
    )

    return _pkg.ReceptorAttributionReport(
        target_layer=L,
        target_col=c,
        target_label=f"L{L:02d}.c{c:04d}",
        token_pos=t,
        target_activation=act_L_c,
        target_gate_pre=g_val,
        target_up_pre=u_val,
        target_direct_dla=target_direct_dla,
        d_act_d_gate=d_act_d_g,
        d_act_d_up=d_act_d_u,
        orientation_sign=orient_sign,
        target_down_dla_Loading=down_dla_loading,
        embed_receptor_score=embed_rec,
        same_layer_attn_receptor_score=same_l_attn_rec,
        total_reconstructed_receptor_score=total_reconstructed,
        upstream_sublayers=upstream_sublayers,
        top_upstream_neurons=top_rec_neurons,
        top_upstream_gate_neurons=top_gate_neurons,
        top_upstream_up_neurons=top_up_neurons,
    )
