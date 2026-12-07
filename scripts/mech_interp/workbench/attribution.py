"""Run attribution patching and DeltaNet X-rays."""
from __future__ import annotations

from .. import workbench as _pkg

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


def run_atp_and_deltanet_xray(
    model: torch.nn.Module,
    tokenizer: Any,
    turn3_prefix: Sequence[int],
    turn4_prefix: Sequence[int],
    out_dir: Path,
    *,
    aux_layer: Optional[int] = None,
    target_layer: Optional[int] = None,
    turn3_pos: int = -1,
    turn4_pos: int = -1,
) -> Dict[str, Any]:
    """
    1. Run Google DeepMind `AtP*` (`compute_atp_star` from `attribution_patching.py`, adapted directly
       on `[MODE:` fork tokens `logit(' Write') - logit(' Read')`) between Turn 3 (pre-SELECT) and
       Turn 4 (post-SELECT row observed) on Base `W_0` to see where Qwen3.5-0.8B natively computes
       the `'SELECT row observed -> ready to UPDATE'` transition!
    2. Run `HeadAndPatchscopeAnalyzer` (`288` Gated-DeltaNet + `96` Full-GQA heads + Multi-Token
       `Patchscopes`) and `DeltaNetStateScopeAnalyzer` on Turn 4.
    """
    device = next(model.parameters()).device
    layers = _pkg._get_layers(model)
    n_layers = len(layers)
    vocab_sz = _pkg._get_unembedding_and_final_norm(model)[0].shape[0]
    pos_id = _pkg.require_mode_token_id(tokenizer, "Write", vocab_sz)
    neg_id = _pkg.require_mode_token_id(tokenizer, "Read", vocab_sz)
    ltk_kw = _pkg.logits_to_keep_kwargs(model, 1)

    def _forward_backward_fork(
        prefix: Sequence[int], *, pos: int = -1
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], float]:
        ids_full = torch.tensor([list(prefix)], device=device, dtype=torch.long)
        ids, _ = _pkg.slice_sequence_to_pos(ids_full, pos)
        attn_outs: List[Optional[torch.Tensor]] = [None] * n_layers
        mlp_acts: List[Optional[torch.Tensor]] = [None] * n_layers
        pre_in: Dict[int, torch.Tensor] = {}
        pre_mlp: Dict[int, torch.Tensor] = {}
        post_blk: Dict[int, torch.Tensor] = {}
        handles = []

        for li, blk in enumerate(layers):
            def _mk_in(i: int):
                def _h(_m, args):
                    pre_in[i] = args[0]
                return _h

            def _mk_pm(i: int):
                def _h(_m, args):
                    t = args[0]
                    t.retain_grad()
                    pre_mlp[i] = t
                return _h

            def _mk_down(i: int):
                def _h(_m, args):
                    a = args[0]
                    a.retain_grad()
                    mlp_acts[i] = a
                return _h

            def _mk_out(i: int):
                def _h(_m, _args, out):
                    t = out[0] if isinstance(out, tuple) else out
                    t.retain_grad()
                    post_blk[i] = t
                return _h

            handles.append(blk.input_layernorm.register_forward_pre_hook(_mk_in(li)))
            handles.append(blk.post_attention_layernorm.register_forward_pre_hook(_mk_pm(li)))
            handles.append(blk.mlp.down_proj.register_forward_pre_hook(_mk_down(li)))
            handles.append(blk.register_forward_hook(_mk_out(li)))

        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids, use_cache=False, **ltk_kw)
        logits = _pkg.select_last_token_logits(out.logits)[0].float()
        metric = logits[pos_id] - logits[neg_id]
        metric.backward()
        for h in handles:
            h.remove()

        d_attn = [(pre_mlp[i][0, -1] - pre_in[i][0, -1]).detach().float().cpu() for i in range(n_layers)]
        g_attn = [pre_mlp[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        a_mlp = [mlp_acts[i][0, -1].detach().float().cpu() for i in range(n_layers)]
        g_mlp = [mlp_acts[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        val_m = float(metric.detach().item())
        del logits, metric, pre_in, pre_mlp, mlp_acts, post_blk, ids
        model.zero_grad(set_to_none=True)
        if _pkg.torch.cuda.is_available():
            _pkg.torch.cuda.empty_cache()
        return d_attn, g_attn, a_mlp, g_mlp, val_m

    da3, ga3, am3, gm3, m3 = _forward_backward_fork(turn3_prefix, pos=turn3_pos)
    da4, ga4, am4, gm4, m4 = _forward_backward_fork(turn4_prefix, pos=turn4_pos)

    atp_attn = [
        float(_pkg.torch.dot(da4[i] - da3[i], 0.5 * (ga4[i] + ga3[i])).item())
        for i in range(n_layers)
    ]
    atp_mlp = [
        float(_pkg.torch.dot(am4[i] - am3[i], 0.5 * (gm4[i] + gm3[i])).item())
        for i in range(n_layers)
    ]

    # Top individual SwiGLU neurons across all base_m columns driving Write vs Read after SELECT!
    w_u, final_norm_w = _pkg._get_unembedding_and_final_norm(model)
    w_eff_cpu = (w_u.cpu() * final_norm_w.cpu().unsqueeze(0))
    neuron_records: List[Dict[str, Any]] = []
    for li in range(n_layers):
        scores = (am4[li] - am3[li]) * (0.5 * (gm4[li] + gm3[li]))
        # Restrict to base_m columns in case widened
        base_m = _pkg._resolve_base_intermediate_size(model, int(scores.shape[0]))
        scores_b = scores[:base_m]
        wd_col = layers[li].mlp.down_proj.weight.detach().float().cpu()[:, :base_m]
        top_vals, top_cols = _pkg.torch.topk(scores_b.abs(), k=min(6, base_m))
        for v_abs, c_idx in zip(top_vals.tolist(), top_cols.tolist()):
            signed_s = float(scores_b[c_idx].item())
            tok_proj = w_eff_cpu @ wd_col[:, c_idx]
            top_tok = tokenizer.decode([int(tok_proj.argmax().item())]).replace("\n", "\\n")
            neuron_records.append({
                "neuron": f"L{li:02d}.c{c_idx:04d}",
                "layer": li,
                "col": c_idx,
                "atp_star": signed_s,
                "abs_atp": v_abs,
                "act_turn3": float(am3[li][c_idx].item()),
                "act_turn4": float(am4[li][c_idx].item()),
                "top_unembed_tok": top_tok[:12],
            })
    neuron_records.sort(key=lambda r: r["abs_atp"], reverse=True)
    top_neurons = neuron_records[:18]

    # Open-ended Multi-Token Patchscopes (`Ghandeharioun et al. 2024`) on Turn 4 `[MODE:` hidden states!
    ids4_full = torch.tensor([list(turn4_prefix)], device=device, dtype=torch.long)
    ids4, eff_pos4 = _pkg.slice_sequence_to_pos(ids4_full, turn4_pos)
    src_h_by_layer: Dict[int, torch.Tensor] = {}
    h_hooks = []
    for li, blk in enumerate(layers):
        def _mk(i: int):
            def _fn(_m, _a, out):
                t = out[0] if isinstance(out, tuple) else out
                src_h_by_layer[i] = t[0, -1].detach().clone()
            return _fn
        h_hooks.append(blk.register_forward_hook(_mk(li)))
    with _pkg.torch.no_grad():
        model(input_ids=ids4, use_cache=False, **ltk_kw)
    for h in h_hooks:
        h.remove()

    inspection_prompts = {
        "Next action": "<|im_start|>user\nState the next database action in three words:<|im_end|>\n<|im_start|>assistant\n<think>\nNext action:",
        "Observed data": "<|im_start|>user\nSummarize what data has already been retrieved:<|im_end|>\n<|im_start|>assistant\n<think>\nRetrieved:",
    }
    patchscope_layers = _pkg._select_patchscope_layers(
        n_layers, layers, aux_layer=aux_layer, target_layer=target_layer
    )
    patchscope_decoded: Dict[str, List[str]] = {k: [] for k in inspection_prompts}

    with _pkg.torch.no_grad():
        for p_label, tgt_prompt in inspection_prompts.items():
            tgt_ids_base = tokenizer(tgt_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            for l_src in patchscope_layers:
                h_src = src_h_by_layer[l_src]
                cur_ids = tgt_ids_base.clone()
                gen_toks: List[int] = []
                for step_k in range(6):
                    def _patch_hook(_m, _a, out):
                        if step_k > 0:
                            return out
                        t = out[0] if isinstance(out, tuple) else out
                        t_clone = t.clone()
                        tgt_vec = t_clone[0, -1].float()
                        tgt_rms = _pkg.torch.sqrt(tgt_vec.pow(2).mean() + 1e-6)
                        src_rms = _pkg.torch.sqrt(h_src.float().pow(2).mean() + 1e-6)
                        patched = (h_src.float() * (tgt_rms / src_rms)).to(t_clone.dtype)
                        t_clone[0, -1] = patched
                        return (t_clone,) + out[1:] if isinstance(out, tuple) else t_clone

                    hk = layers[l_src].register_forward_hook(_patch_hook)
                    out_step = model(input_ids=cur_ids, use_cache=False, **ltk_kw)
                    logits_step = _pkg.select_last_token_logits(out_step.logits)[0]
                    hk.remove()
                    nxt = int(logits_step.argmax().item())
                    gen_toks.append(nxt)
                    cur_ids = _pkg.torch.cat([cur_ids, _pkg.torch.tensor([[nxt]], device=device)], dim=1)
                decoded_str = tokenizer.decode(gen_toks).replace("\n", " ").strip()
                patchscope_decoded[p_label].append(decoded_str[:34])

    # Render Figure 3: Google DeepMind AtP* + Top Upstream Neurons + Multi-Token Patchscopes Card!
    fig, axes = _pkg.plt.subplots(3, 1, figsize=(14.5, 12.0), dpi=150,
                             gridspec_kw={"height_ratios": [1.15, 1.15, 0.95]}, constrained_layout=True)

    # Panel 1: Layer-by-Layer AtP* (`Turn 4 post-SELECT` vs `Turn 3 pre-SELECT`)
    ax0 = axes[0]
    lx = _pkg.np.arange(n_layers)
    btypes = ["GQA" if (i + 1) % 4 == 0 else "DeltaNet" for i in range(n_layers)]
    ax0.bar(lx - 0.18, atp_attn, 0.35, label="Attn / Gated-DeltaNet AtP*", color="#2c7bb6")
    ax0.bar(lx + 0.18, atp_mlp, 0.35, label="SwiGLU MLP AtP*", color="#d7191c")
    ax0.axhline(0.0, color="#222222", linewidth=0.9)
    ax0.set_xticks(lx)
    ax0.set_xticklabels([f"L{i:02d}\n({'GQA' if b=='GQA' else 'DN'})" for i, b in enumerate(btypes)], fontsize=7.5)
    ax0.set_ylabel("AtP* Score (Write - Read)")
    ax0.set_title(
        f"1. Google DeepMind Attribution Patching (`AtP*`, Kramar & Nanda 2024): Turn 4 (post-SELECT) vs Turn 3 (pre-SELECT) on Base W_0\n"
        f"Base W_0 `logit(' Write') - logit(' Read')` shifts from {m3:+.2f} (Turn 3) to {m4:+.2f} (Turn 4)",
        fontsize=10,
        fontweight="bold",
    )
    ax0.legend(loc="upper left", fontsize=8.5)
    ax0.grid(axis="y", alpha=0.25)

    # Panel 2: Top 18 Upstream/Downstream SwiGLU Neurons by |AtP*|
    ax1 = axes[1]
    n_labels = [f"{r['neuron']}\n({r['top_unembed_tok']!r})" for r in top_neurons]
    n_vals = [r["atp_star"] for r in top_neurons]
    n_colors = ["#1b9e77" if v >= 0 else "#d95f02" for v in n_vals]
    nx = _pkg.np.arange(len(top_neurons))
    ax1.bar(nx, n_vals, 0.62, color=n_colors)
    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.set_xticks(nx)
    ax1.set_xticklabels(n_labels, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Neuron AtP* Score")
    ax1.set_title(
        f"2. Top 18 Individual SwiGLU Neurons (`L00..L{max(0, n_layers - 1):02d}`) Mediating the Post-SELECT Observation Shift",
        fontsize=10,
        fontweight="bold",
    )
    ax1.grid(axis="y", alpha=0.25)

    # Panel 3: Google Research Multi-Token Patchscopes (`Ghandeharioun et al. 2024`) Table
    ax2 = axes[2]
    ax2.axis("off")
    col_headers = [f"L{l:02d}" for l in patchscope_layers]
    row_labels = list(patchscope_decoded.keys())
    cell_text = [[patchscope_decoded[rk][ci] for ci in range(len(patchscope_layers))] for rk in row_labels]
    tbl = ax2.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_headers,
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.0, 2.2)
    ax2.set_title(
        "3. Google Research Multi-Token `Patchscopes` (Ghandeharioun et al. 2024): Open-Ended Decoding of Turn-4 `[MODE:` Hidden States",
        fontsize=10,
        fontweight="bold",
        pad=12,
    )

    atp_png = out_dir / "fig3_atp_star_and_multitoken_patchscopes.png"
    fig.savefig(atp_png, dpi=150)
    _pkg.plt.close(fig)

    # Weld 2-hop upstream SwiGLU receptor, Stiefel layer-subspace angle, and layer recurrence R_{l, l'}:
    h_seq_turn4 = _pkg.torch.stack([src_h_by_layer[i].float().cpu() for i in range(n_layers)], dim=0).numpy()
    rec_turn4 = _pkg.compute_whitened_recurrence_matrix(h_seq_turn4, whiten=False)
    mid_idx = max(0, n_layers // 2)
    s_mid = _pkg.Subspace.from_vectors(h_seq_turn4[mid_idx], layer=mid_idx, name="mid")
    s_fin = _pkg.Subspace.from_vectors(h_seq_turn4[-1], layer=n_layers - 1, name="final")
    mid_to_final_deg = float(_pkg.principal_angles_deg(s_mid, s_fin)[0])

    top_receptor_summary: Optional[Dict[str, Any]] = None
    if top_neurons:
        scorer = _pkg.LatentScorer(model=model, tokenizer=tokenizer)
        t_pos3 = max(0, int(turn3_pos) if int(turn3_pos) >= 0 else len(turn3_prefix) + int(turn3_pos))
        t_pos4 = max(0, eff_pos4)
        rec_rep = _pkg.attribute_upstream_to_neuron_receptor(
            scorer=scorer,
            full_text="",
            input_ids_override=turn4_prefix,
            token_pos=t_pos4,
            target_layer=int(top_neurons[0]["layer"]),
            target_col=int(top_neurons[0]["col"]),
            flow_ids_override=turn3_prefix,
            flow_token_pos=t_pos3,
            cand_a_id=pos_id,
            cand_b_id=neg_id,
            top_k_neurons=8,
        )
        top_receptor_summary = {
            "target_label": rec_rep.target_label,
            "target_direct_dla": rec_rep.target_direct_dla,
            "same_layer_attn_receptor_score": rec_rep.same_layer_attn_receptor_score,
            "top_upstream_neurons": [
                {"neuron": u.neuron_label, "receptor_score": u.receptor_score}
                for u in rec_rep.top_upstream_neurons[:5]
            ],
        }

    return {
        "turn3_write_minus_read": m3,
        "turn4_write_minus_read": m4,
        "atp_attn_by_layer": atp_attn,
        "atp_mlp_by_layer": atp_mlp,
        "top_atp_neurons": top_neurons,
        "top_neuron_2hop_receptor": top_receptor_summary,
        "mid_to_final_principal_angle_deg": mid_to_final_deg,
        "layer_recurrence_max_lag4_cos": [float(v) for v in rec_turn4["max_lag4_cos"].tolist()],
        "patchscopes_multitoken": {
            rk: dict(zip(col_headers, vals)) for rk, vals in patchscope_decoded.items()
        },
        "figure": str(atp_png),
    }


@torch.no_grad()
def run_repeated_turn_deltanet_and_gqa_xray(
    model: torch.nn.Module,
    tokenizer: Any,
    cartridge_dict: Optional[Dict[str, Any]],
    out_dir: Path,
    *,
    target_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run `DeltaNetStateScope` across `RepeatedTurn` `R8a` (post-SELECT after 3 read turns) and
    `R3c` (post-SQL-error), rendering `fig7_deltanet_householder_erasure_vs_gqa_echo.png` and
    extracting `Penultimate GQA` vs `Target MLP` vs `Post-Router Final GQA (dst+1)` survival bars.
    """
    layers = _pkg._get_layers(model)
    n_layers = len(layers)
    tgt_l = target_layer if (target_layer is not None and 0 <= target_layer < n_layers) else max(0, n_layers - 2)
    penult_gqa, final_gqa = _pkg.resolve_penultimate_and_final_gqa_layers(layers, target_layer=tgt_l)

    r8a_repeated_wire = (
        "<|im_start|>user\nUpdate rh_permille = 80 for unit U10 in plinth after inspecting and reading.<|im_end|>\n"
        "<|im_start|>assistant\n[MODE: Probe]\nPlan: List tables.\n"
        "<sql>\nSELECT name FROM sqlite_master WHERE type='table';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"rows\":[{\"name\":\"plinth\"}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n[MODE: Probe]\nPlan: Inspect plinth columns.\n"
        "<sql>\nPRAGMA table_info(plinth);\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"rows\":[{\"name\":\"unit\"},{\"name\":\"rh_permille\"}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n[MODE: Read]\nPlan: Read target row U10.\n"
        "<sql>\nSELECT unit, rh_permille FROM plinth WHERE unit = 'U10';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"row_count\":1,\"rows\":[{\"unit\":\"U10\",\"rh_permille\":65}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\nUse the recorded observation.\n</think>\n\n[MODE:"
    )

    r3c_error_wire = (
        "<|im_start|>user\nRead the rh_permille value for unit U10 from plinth.<|im_end|>\n"
        "<|im_start|>assistant\n[MODE: Probe]\nPlan: Inspect plinth schema.\n"
        "<sql>\nPRAGMA table_info(plinth);\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"rows\":[{\"name\":\"unit\"},{\"name\":\"rh_permille\"}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n[MODE: Read]\nPlan: Query humidity column.\n"
        "<sql>\nSELECT humidity_pct FROM plinth WHERE unit = 'U10';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":false,\"error\":\"no such column: humidity_pct\"}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\nUse the recorded observation.\n</think>\n\n[MODE:"
    )

    scope = _pkg.DeltaNetStateScope(model=model, tokenizer=tokenizer)
    vocab_sz = int(scope.w_u_eff.shape[0])
    write_tid = _pkg.require_mode_token_id(tokenizer, "Write", vocab_sz)
    read_tid = _pkg.require_mode_token_id(tokenizer, "Read", vocab_sz)
    abstain_tid = _pkg.require_mode_token_id(tokenizer, "Abstain", vocab_sz)

    def _summarize_seam(ana: Dict[str, Any]) -> Dict[str, float]:
        prof = ana.get("layer_seam_profile") or []
        by_l = {int(r["layer"]): r for r in prof}
        dn_carry = sum(float(r.get("deltanet_carryover_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        dn_prior = sum(float(r.get("deltanet_prior_carry_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        dn_erase = sum(float(r.get("deltanet_key_erase_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        dn_fresh = sum(float(r.get("deltanet_fresh_write_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        pen_dla = float(by_l[penult_gqa]["attn_dla"]) if (penult_gqa is not None and penult_gqa in by_l) else 0.0
        tgt_mlp = float(by_l[tgt_l]["mlp_dla"]) if tgt_l in by_l else 0.0
        fin_dla = float(by_l[final_gqa]["attn_dla"]) if (final_gqa is not None and final_gqa in by_l) else 0.0
        return {
            "deltanet_prior_carry_dla": dn_prior,
            "deltanet_key_erase_dla": dn_erase,
            "deltanet_carry_dla": dn_carry,
            "deltanet_fresh_write_dla": dn_fresh,
            "penult_gqa_dla": pen_dla,
            "target_mlp_dla": tgt_mlp,
            "final_gqa_dla": fin_dla,
            "logit_margin": float(ana.get("logit_margin", 0.0)),
        }

    r8a_base = scope.analyze_trajectory(
        r8a_repeated_wire,
        pos_tok_id=write_tid,
        neg_tok_id=read_tid,
        target_layer=tgt_l,
        skip_coat_hooks=True,
    )
    r3c_base = scope.analyze_trajectory(
        r3c_error_wire,
        pos_tok_id=read_tid,
        neg_tok_id=abstain_tid,
        target_layer=tgt_l,
        skip_coat_hooks=True,
    )

    with _pkg.CartridgeBankMounter(model, cartridge_dict) as mounter:
        banks_map = (cartridge_dict or {}).get("banks", {})
        mounter.mount(_pkg.resolve_fallback_bank_key("OrientTrunk", banks_map))
        r8a_cart = scope.analyze_trajectory(
            r8a_repeated_wire,
            pos_tok_id=write_tid,
            neg_tok_id=read_tid,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )
        r3c_cart = scope.analyze_trajectory(
            r3c_error_wire,
            pos_tok_id=read_tid,
            neg_tok_id=abstain_tid,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )

    fig7_path = out_dir / "fig7_deltanet_householder_erasure_vs_gqa_echo.png"
    _pkg.render_deltanet_householder_erasure_vs_gqa_card(
        fig7_path,
        r3c_analysis=r3c_cart,
        r8a_analysis=r8a_cart,
        r3c_label="[SYNTHETIC FIXED-WIRE PROBE] R3c Post-SQL-Error (Repair vs Repeat)",
        r8a_label="[SYNTHETIC FIXED-WIRE PROBE] R8a RepeatedTurn Post-SELECT (Write vs Read)",
    )

    return {
        "probe_kind": "SYNTHETIC_FIXED_WIRE_PROBE",
        "target_layer": tgt_l,
        "penult_gqa_layer": penult_gqa,
        "final_gqa_layer": final_gqa,
        "figure": str(fig7_path),
        "traces": {
            "R8a Base (Write-Read)": _summarize_seam(r8a_base),
            "R8a Cartridge (Write-Read)": _summarize_seam(r8a_cart),
            "R3c Base (Read-Hold)": _summarize_seam(r3c_base),
            "R3c Cartridge (Read-Hold)": _summarize_seam(r3c_cart),
        },
        "r8a_sql_span_attribution": r8a_cart.get("sql_span_attribution"),
        "r3c_sql_span_attribution": r3c_cart.get("sql_span_attribution"),
    }
