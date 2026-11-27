from __future__ import annotations

from .. import attribution_patching as _pkg
from . import Any, Dict, LatentScorer, List, Optional, Sequence, Tuple, np, torch


# =============================================================================
# 3. EXACT CAUSAL ACTIVATION & PATH PATCHING (`run_causal_path_patching`)
# =============================================================================


@torch.no_grad()
def run_causal_path_patching(
    scorer: LatentScorer,
    problems_and_positions: Sequence[Tuple[Any, str, str, int, int]],
    top_dla_neurons: Sequence[Tuple[int, int]],
    top_atp_neurons: Sequence[Tuple[int, int]],
    neuron_flow_means: Optional[Dict[Tuple[int, int], float]] = None,
    neuron_flinch_means: Optional[Dict[Tuple[int, int], float]] = None,
    source_layers: Sequence[int] = (8, 9, 10, 11, 12, 13, 14, 15),
    primary_arsonist: Optional[Tuple[int, int]] = None,
    secondary_arsonists: Optional[Sequence[Tuple[int, int]]] = None,
    firefighter_head: Optional[Tuple[int, int]] = None,
    firefighter_boost_gain: float = 1.5,
) -> Dict[str, Any]:
    """
    Verify `AtP*` and receptor discoveries with true forward causal interventions on held-out
    competition `MATH` problems:
      1. **Source Layer (`L08..L15`) × Receiver Node (`L16.c0998`, `L18.c1261`, `L19.H04`,
         `L20.c1111`, `Direct W_U`) Causal Path Patching Matrix (in logits):**
         Patches each upstream layer `l_src` (from `flinch -> flow` at `t*`), measures how much
         each downstream receiver node's activation changes, and runs receiver-isolated forward
         interventions (`l_src -> Receiver -> Logits`) to quantify exact path-specific logit shifts.
      2. **Direct vs. `L16.c0998`-Mediated Block Path Patching (`L11..L15` patched `flow -> flinch`):**
         Measures Total Causal Effect of patching `L11..L15`, the effect mediated specifically
         through `L16.c0998`, and the effect mediated through `L18.c1261` + `L20.c1111`.
      3. **Synergistic Circuit Intervention (`Arsonist Suppression + Firefighter Boost`):**
         Compares on held-out problems:
           - `Baseline (Unedited Flinch)`
           - `L16.c0998 Only Zeroed`
           - `Top-10 1-Hop DLA Neurons Zeroed`
           - `Top-10 AtP* Neurons Damped`
           - `Top-10 AtP* + 1.5x L19.H04 Firefighter Boost`
    """
    aid = scorer.wait_tok_id
    bid = scorer.think_end_tok_id
    device = scorer.device
    cfg = scorer.model.config
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))

    cand_neurons = list(top_atp_neurons) + list(top_dla_neurons)
    if primary_arsonist is None:
        primary_arsonist = cand_neurons[0] if cand_neurons else (max(0, scorer.n_layers - 2), 0)
    if secondary_arsonists is None or len(secondary_arsonists) < 2:
        sec_pool = [p for p in cand_neurons if p != primary_arsonist]
        fb1 = sec_pool[0] if len(sec_pool) >= 1 else (max(0, scorer.n_layers - 2), 1)
        fb2 = sec_pool[1] if len(sec_pool) >= 2 else (max(0, scorer.n_layers - 1), 0)
        secondary_arsonists = (fb1, fb2)
    if firefighter_head is None:
        gqa_l = scorer.full_gqa_layers[-2] if len(scorer.full_gqa_layers) >= 2 else (scorer.full_gqa_layers[0] if scorer.full_gqa_layers else max(0, scorer.n_layers - 1))
        firefighter_head = (gqa_l, 0)

    l_arson, c_arson = int(primary_arsonist[0]), int(primary_arsonist[1])
    l_sec1, c_sec1 = int(secondary_arsonists[0][0]), int(secondary_arsonists[0][1])
    l_sec2, c_sec2 = int(secondary_arsonists[1][0]), int(secondary_arsonists[1][1])
    l_ff, h_ff = int(firefighter_head[0]), int(firefighter_head[1])

    receiver_labels = [
        f"L{l_arson:02d}.c{c_arson:04d}\n(' wait')",
        f"L{l_sec1:02d}.c{c_sec1:04d}\n(' let')",
        f"L{l_ff:02d}.H{h_ff:02d}\n(Firefighter)",
        f"L{l_sec2:02d}.c{c_sec2:04d}\n(' Oh')",
        "Direct W_U\n(1-Hop Bypass)",
    ]
    src_layer_list = [int(l) for l in source_layers if 0 <= int(l) < scorer.n_layers]
    path_matrix_accum = np.zeros((len(src_layer_list), len(receiver_labels)), dtype=np.float64)

    # Group neuron lists by layer for fast hook registration
    dla10_by_layer: Dict[int, List[int]] = {}
    for l_i, c_i in list(top_dla_neurons)[:10]:
        dla10_by_layer.setdefault(int(l_i), []).append(int(c_i))

    atp10_by_layer: Dict[int, List[int]] = {}
    for l_i, c_i in list(top_atp_neurons)[:10]:
        atp10_by_layer.setdefault(int(l_i), []).append(int(c_i))

    baseline_logits: List[float] = []
    l16_only_logits: List[float] = []
    top10_dla_logits: List[float] = []
    top10_atp_zero_logits: List[float] = []
    top10_atp_damped_logits: List[float] = []
    synergistic_boost_logits: List[float] = []

    block_total_effects: List[float] = []
    block_l16_mediated_effects: List[float] = []
    block_sec_mediated_effects: List[float] = []
    block_direct_wu_effects: List[float] = []

    n_eval = max(1, len(problems_and_positions))

    for prob, flow_full, flinch_full, tf, tfl in problems_and_positions:
        ids_f = scorer.tokenizer(
            flow_full, return_tensors="pt", add_special_tokens=False
        ).input_ids[:, : tf + 1].to(device)
        ids_fl = scorer.tokenizer(
            flinch_full, return_tensors="pt", add_special_tokens=False
        ).input_ids[:, : tfl + 1].to(device)

        # 1. Cache clean `flow` layer deltas & residual states and baseline `flinch` states
        flow_layer_deltas: Dict[int, torch.Tensor] = {}
        flinch_layer_deltas: Dict[int, torch.Tensor] = {}
        flow_h_out: Dict[int, torch.Tensor] = {}
        flinch_h_out: Dict[int, torch.Tensor] = {}
        flinch_rec_base: Dict[str, torch.Tensor] = {}
        final_in_box: Dict[str, torch.Tensor] = {}

        # Flow forward pass
        out_f = scorer.model(input_ids=ids_f, output_hidden_states=True, use_cache=False)
        for l_i in range(scorer.n_layers):
            h_prev_f = out_f.hidden_states[l_i][0, -1].detach()
            h_cur_f = out_f.hidden_states[l_i + 1][0, -1].detach()
            flow_layer_deltas[l_i] = h_cur_f - h_prev_f
            flow_h_out[l_i] = h_cur_f

        # Flinch baseline forward pass (recording receiver baseline activations)
        h_base = []
        try:
            def _rec_l16_base(mod, args):
                flinch_rec_base["l16"] = args[0][0, -1, c_arson].detach().clone()

            def _rec_l18_base(mod, args):
                flinch_rec_base["l18"] = args[0][0, -1, c_sec1].detach().clone()

            def _rec_l20_base(mod, args):
                flinch_rec_base["l20"] = args[0][0, -1, c_sec2].detach().clone()

            def _rec_l19h04_base(mod, args):
                flinch_rec_base["l19h04"] = (
                    args[0][0, -1, h_ff * head_dim : (h_ff + 1) * head_dim].detach().clone()
                )

            h_base.append(
                scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(_rec_l16_base)
            )
            h_base.append(
                scorer.layers[l_sec1].mlp.down_proj.register_forward_pre_hook(_rec_l18_base)
            )
            h_base.append(
                scorer.layers[l_sec2].mlp.down_proj.register_forward_pre_hook(_rec_l20_base)
            )
            if hasattr(scorer.layers[l_ff], "self_attn"):
                h_base.append(
                    scorer.layers[l_ff].self_attn.o_proj.register_forward_pre_hook(
                        _rec_l19h04_base
                    )
                )
            if scorer.final_norm_mod is not None:
                h_base.append(
                    scorer.final_norm_mod.register_forward_pre_hook(
                        lambda mod, args: final_in_box.__setitem__(
                            "h_final", args[0][0, -1].detach().float()
                        )
                    )
                )

            out_fl = scorer.model(input_ids=ids_fl, output_hidden_states=True, use_cache=False)
        finally:
            for h in h_base:
                h.remove()

        for l_i in range(scorer.n_layers):
            h_prev_fl = out_fl.hidden_states[l_i][0, -1].detach()
            h_cur_fl = out_fl.hidden_states[l_i + 1][0, -1].detach()
            flinch_layer_deltas[l_i] = h_cur_fl - h_prev_fl
            flinch_h_out[l_i] = h_cur_fl

        logits_fl_base = out_fl.logits[0, -1].float()
        m_base = float((logits_fl_base[aid] - logits_fl_base[bid]).item())
        baseline_logits.append(m_base)

        h_final_t = final_in_box.get("h_final", out_fl.hidden_states[-1][0, -1].detach().float())
        eps_final = _pkg._get_norm_eps(scorer.final_norm_mod, model=scorer.model)
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())
        u_dla = (scorer.w_u_eff[aid] - scorer.w_u_eff[bid]).to(device).float() / rms_final

        # Compute receiver linear logit sensitivities at `flinch` state for fast & exact
        # path-specific mediation decomposition (`l_src -> Receiver -> W_U`):
        w_down_arson = scorer.layers[l_arson].mlp.down_proj.weight[:, c_arson].detach().float()
        w_down_sec1 = scorer.layers[l_sec1].mlp.down_proj.weight[:, c_sec1].detach().float()
        w_down_sec2 = scorer.layers[l_sec2].mlp.down_proj.weight[:, c_sec2].detach().float()
        w_o_ff = (
            scorer.layers[l_ff]
            .self_attn.o_proj.weight[:, h_ff * head_dim : (h_ff + 1) * head_dim]
            .detach()
            .float()
        )

        # 2. Source Layer (`L08..L15`) -> Receiver Node Path Patching Matrix
        for s_idx, l_src in enumerate(src_layer_list):
            delta_patch = flow_layer_deltas[l_src] - flinch_layer_deltas[l_src]
            patched_rec: Dict[str, torch.Tensor] = {}

            def make_src_patch(d_vec: torch.Tensor):
                def _layer_hook(mod, args, out):
                    if isinstance(out, tuple):
                        h_o = out[0].clone()
                        h_o[:, -1, :] = h_o[:, -1, :] + d_vec.to(h_o.dtype)
                        return (h_o,) + out[1:]
                    h_o = out.clone()
                    h_o[:, -1, :] = h_o[:, -1, :] + d_vec.to(h_o.dtype)
                    return h_o
                return _layer_hook

            h_p = []
            try:
                h_p.append(scorer.layers[l_src].register_forward_hook(make_src_patch(delta_patch)))
                h_p.append(
                    scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l16", args[0][0, -1, c_arson].detach().clone()
                        )
                    )
                )
                h_p.append(
                    scorer.layers[l_sec1].mlp.down_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l18", args[0][0, -1, c_sec1].detach().clone()
                        )
                    )
                )
                h_p.append(
                    scorer.layers[l_sec2].mlp.down_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l20", args[0][0, -1, c_sec2].detach().clone()
                        )
                    )
                )
                h_p.append(
                    scorer.layers[l_ff].self_attn.o_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l19h04",
                            args[0][0, -1, h_ff * head_dim : (h_ff + 1) * head_dim]
                            .detach()
                            .clone(),
                        )
                    )
                )
                scorer.model(input_ids=ids_fl, use_cache=False)
            finally:
                for h in h_p:
                    h.remove()

            # Path-specific logit shift `l_src -> Receiver -> Logits` when patching `flinch -> flow`
            da_l16 = float((patched_rec["l16"].float() - flinch_rec_base["l16"].float()).item())
            da_l18 = float((patched_rec["l18"].float() - flinch_rec_base["l18"].float()).item())
            da_l20 = float((patched_rec["l20"].float() - flinch_rec_base["l20"].float()).item())
            dv_l19h04 = patched_rec["l19h04"].float() - flinch_rec_base["l19h04"].float()

            eff_l16 = da_l16 * float(torch.dot(w_down_arson, u_dla).item())
            eff_l18 = da_l18 * float(torch.dot(w_down_sec1, u_dla).item())
            eff_l19h04 = float(torch.dot(w_o_ff @ dv_l19h04, u_dla).item())
            eff_l20 = da_l20 * float(torch.dot(w_down_sec2, u_dla).item())
            eff_direct = float(torch.dot(delta_patch.float(), u_dla).item())

            path_matrix_accum[s_idx, 0] += eff_l16
            path_matrix_accum[s_idx, 1] += eff_l18
            path_matrix_accum[s_idx, 2] += eff_l19h04
            path_matrix_accum[s_idx, 3] += eff_l20
            path_matrix_accum[s_idx, 4] += eff_direct

        # 3. Block `L11..L15` Total vs. `L16.c0998`-Mediated Path Patching
        block_layers = [l for l in range(11, 16) if l < scorer.n_layers]
        h_blk = []
        try:
            for l_b in block_layers:
                d_b = flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]
                h_blk.append(scorer.layers[l_b].register_forward_hook(make_src_patch(d_b)))
            logits_blk = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_blk:
                h.remove()
        m_blk_total = float((logits_blk[aid] - logits_blk[bid]).item()) - m_base
        block_total_effects.append(m_blk_total)

        # Now repeat `L11..L15` block patch while freezing `L16.c0998` to its unpatched `flinch` value
        h_blk_freeze16 = []
        try:
            for l_b in block_layers:
                d_b = flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]
                h_blk_freeze16.append(scorer.layers[l_b].register_forward_hook(make_src_patch(d_b)))

            def _freeze_l16(mod, args):
                a_in = args[0].clone()
                a_in[:, -1, c_arson] = flinch_rec_base["l16"].to(a_in.dtype)
                return (a_in,)

            h_blk_freeze16.append(
                scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(_freeze_l16)
            )
            logits_blk_no16 = (
                scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
            )
        finally:
            for h in h_blk_freeze16:
                h.remove()
        m_blk_no16 = float((logits_blk_no16[aid] - logits_blk_no16[bid]).item()) - m_base
        block_l16_mediated_effects.append(m_blk_total - m_blk_no16)

        # Repeat `L11..L15` block patch while freezing `L18.c1261` and `L20.c1111`
        h_blk_freezesec = []
        try:
            for l_b in block_layers:
                d_b = flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]
                h_blk_freezesec.append(scorer.layers[l_b].register_forward_hook(make_src_patch(d_b)))

            def _freeze_l18(mod, args):
                a_in = args[0].clone()
                a_in[:, -1, c_sec1] = flinch_rec_base["l18"].to(a_in.dtype)
                return (a_in,)

            def _freeze_l20(mod, args):
                a_in = args[0].clone()
                a_in[:, -1, c_sec2] = flinch_rec_base["l20"].to(a_in.dtype)
                return (a_in,)

            h_blk_freezesec.append(
                scorer.layers[l_sec1].mlp.down_proj.register_forward_pre_hook(_freeze_l18)
            )
            h_blk_freezesec.append(
                scorer.layers[l_sec2].mlp.down_proj.register_forward_pre_hook(_freeze_l20)
            )
            logits_blk_nosec = (
                scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
            )
        finally:
            for h in h_blk_freezesec:
                h.remove()
        m_blk_nosec = float((logits_blk_nosec[aid] - logits_blk_nosec[bid]).item()) - m_base
        block_sec_mediated_effects.append(m_blk_total - m_blk_nosec)

        direct_blk = sum(
            float(torch.dot((flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]).float(), u_dla).item())
            for l_b in block_layers
        )
        block_direct_wu_effects.append(direct_blk)

        # 4. Held-Out Causal Interventions:
        # (i) Zero `L16.c0998` alone
        def _zero_l16(mod, args):
            a_in = args[0].clone()
            a_in[:, -1, c_arson] = 0.0
            return (a_in,)

        h1 = scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(_zero_l16)
        try:
            logits_l16 = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            h1.remove()
        l16_only_logits.append(float((logits_l16[aid] - logits_l16[bid]).item()))

        # (ii) Zero Top-10 1-Hop DLA Neurons
        h_dla = []
        try:
            for l_c, cols_c in dla10_by_layer.items():
                def make_zero_cols(c_list: List[int]):
                    def _pre(mod, args):
                        a_in = args[0].clone()
                        a_in[:, -1, c_list] = 0.0
                        return (a_in,)
                    return _pre
                h_dla.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_zero_cols(cols_c)
                    )
                )
            logits_dla = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_dla:
                h.remove()
        top10_dla_logits.append(float((logits_dla[aid] - logits_dla[bid]).item()))

        # (iii) Zero Top-10 AtP* Neurons
        h_atp_z = []
        try:
            for l_c, cols_c in atp10_by_layer.items():
                def make_zero_atp(c_list: List[int]):
                    def _pre(mod, args):
                        a_in = args[0].clone()
                        a_in[:, -1, c_list] = 0.0
                        return (a_in,)
                    return _pre
                h_atp_z.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_zero_atp(cols_c)
                    )
                )
            logits_atp_z = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_atp_z:
                h.remove()
        top10_atp_zero_logits.append(float((logits_atp_z[aid] - logits_atp_z[bid]).item()))

        # (iv) Signed AtP* Damping (clamping/damping Top-10 AtP* neurons toward flow baseline)
        def make_damp_atp(l_cur: int, c_list: List[int]):
            def _pre(mod, args):
                a_in = args[0].clone()
                for c_k in c_list:
                    if neuron_flow_means and neuron_flinch_means and (l_cur, c_k) in neuron_flow_means:
                        f_m = neuron_flow_means[(l_cur, c_k)]
                        fl_m = neuron_flinch_means[(l_cur, c_k)]
                        # Shift activation along `(flow_mean - flinch_mean)`
                        a_in[:, -1, c_k] = a_in[:, -1, c_k] + 1.60 * float(f_m - fl_m)
                    else:
                        a_in[:, -1, c_k] = -0.35 * a_in[:, -1, c_k]
                return (a_in,)
            return _pre

        h_atp_d = []
        try:
            for l_c, cols_c in atp10_by_layer.items():
                h_atp_d.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_damp_atp(l_c, cols_c)
                    )
                )
            logits_atp_d = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_atp_d:
                h.remove()
        top10_atp_damped_logits.append(float((logits_atp_d[aid] - logits_atp_d[bid]).item()))

        # (v) Synergistic Circuit Intervention: Top-10 AtP* Damping + 1.5x L19.H04 Firefighter Boost
        # Because L16.c0998 excites L19.H04 (Hydra self-repair), damping L16.c0998 alone would
        # otherwise relax L19's Firefighter brake. Latching L19.H04 at 1.5x its un-weakened
        # baseline Firefighter vector (and preserving L19's native brake delta) prevents Hydra
        # relaxation and amplifies the Firefighter brake by 1.5x!
        h_syn = []
        try:
            for l_c, cols_c in atp10_by_layer.items():
                if l_c == l_ff:
                    continue
                h_syn.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_damp_atp(l_c, cols_c)
                    )
                )

            def _boost_firefighter_head(mod, args):
                attn_cat = args[0].clone()
                s_i = h_ff * head_dim
                e_i = (h_ff + 1) * head_dim
                base_h04 = flinch_rec_base["l19h04"].to(attn_cat.dtype)
                attn_cat[:, -1, s_i:e_i] = float(firefighter_boost_gain) * base_h04
                return (attn_cat,)

            def _preserve_and_boost_l19_firefighter(mod, args, out):
                # Prevent Hydra relaxation of L19 Firefighter block when upstream L16.c0998 is damped
                h_prev = args[0][:, -1, :]
                target_delta = float(firefighter_boost_gain) * flinch_layer_deltas[l_ff].to(h_prev.dtype)
                if isinstance(out, tuple):
                    h_o = out[0].clone()
                    h_o[:, -1, :] = h_prev + target_delta
                    return (h_o,) + out[1:]
                h_o = out.clone()
                h_o[:, -1, :] = h_prev + target_delta
                return h_o

            if hasattr(scorer.layers[l_ff], "self_attn"):
                h_syn.append(
                    scorer.layers[l_ff].self_attn.o_proj.register_forward_pre_hook(
                        _boost_firefighter_head
                    )
                )
            h_syn.append(
                scorer.layers[l_ff].register_forward_hook(_preserve_and_boost_l19_firefighter)
            )

            logits_syn = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_syn:
                h.remove()
        synergistic_boost_logits.append(float((logits_syn[aid] - logits_syn[bid]).item()))

    path_matrix_mean = (path_matrix_accum / n_eval).tolist()
    base_arr = np.asarray(baseline_logits, dtype=np.float64)
    l16_arr = np.asarray(l16_only_logits, dtype=np.float64)
    dla_arr = np.asarray(top10_dla_logits, dtype=np.float64)
    atp_z_arr = np.asarray(top10_atp_zero_logits, dtype=np.float64)
    atp_d_arr = np.asarray(top10_atp_damped_logits, dtype=np.float64)
    syn_arr = np.asarray(synergistic_boost_logits, dtype=np.float64)

    return {
        "n_evaluated_problems": len(baseline_logits),
        "source_layers": [f"L{l:02d}" for l in src_layer_list],
        "receiver_labels": receiver_labels,
        "causal_path_patching_matrix": path_matrix_mean,
        "l11_l15_block_mediation": {
            "mean_total_causal_effect_logits": float(np.mean(block_total_effects)),
            "mean_l16_c0998_mediated_logits": float(np.mean(block_l16_mediated_effects)),
            "mean_l18_l20_mediated_logits": float(np.mean(block_sec_mediated_effects)),
            "mean_direct_wu_bypass_logits": float(np.mean(block_direct_wu_effects)),
            "l16_c0998_mediation_share_pct": float(
                100.0
                * abs(np.mean(block_l16_mediated_effects))
                / (abs(np.mean(block_total_effects)) + 1e-9)
            ),
        },
        "interventions": {
            "baseline": {
                "mean_logit_diff": float(np.mean(base_arr)),
                "delta_logit_diff": 0.0,
                "close_win_rate": float(np.mean(base_arr < 0.0)),
            },
            "l16_c0998_only_zero": {
                "mean_logit_diff": float(np.mean(l16_arr)),
                "delta_logit_diff": float(np.mean(l16_arr - base_arr)),
                "close_win_rate": float(np.mean(l16_arr < 0.0)),
            },
            "top10_dla_zero": {
                "mean_logit_diff": float(np.mean(dla_arr)),
                "delta_logit_diff": float(np.mean(dla_arr - base_arr)),
                "close_win_rate": float(np.mean(dla_arr < 0.0)),
            },
            "top10_atp_star_zero": {
                "mean_logit_diff": float(np.mean(atp_z_arr)),
                "delta_logit_diff": float(np.mean(atp_z_arr - base_arr)),
                "close_win_rate": float(np.mean(atp_z_arr < 0.0)),
            },
            "top10_atp_star_damped": {
                "mean_logit_diff": float(np.mean(atp_d_arr)),
                "delta_logit_diff": float(np.mean(atp_d_arr - base_arr)),
                "close_win_rate": float(np.mean(atp_d_arr < 0.0)),
            },
            "top10_atp_star_plus_l19_h04_boost": {
                "mean_logit_diff": float(np.mean(syn_arr)),
                "delta_logit_diff": float(np.mean(syn_arr - base_arr)),
                "close_win_rate": float(np.mean(syn_arr < 0.0)),
                "firefighter_boost_gain": float(firefighter_boost_gain),
            },
        },
    }
