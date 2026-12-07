"""Branch attribution, cursor dark-atlas measurements, and the sibling overview plate."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg
from .harvest import comparison_labels

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..scopes.dark_atlas_scope import DarkAtlasBundle, PlatosKeyMap
from .span_forward import BranchWireSpan, _analysis_bank, _resolve_token_spans


@torch.no_grad()
def _capture_cursor_pre_mlp_states(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: Sequence[BranchWireSpan],
    manifest: Optional[Dict[str, Any]],
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Capture `[n_layers]` cursor pre-MLP residuals + final-layer post-MLP cursor hidden state."""
    device = next(model.parameters()).device
    layers = _pkg._get_layers(model)
    n_layers = len(layers)
    token_spans = _pkg._resolve_token_spans(tokenizer, "", spans, max_tokens=0)

    pre_mlp_box: Dict[int, torch.Tensor] = {}
    final_box: Dict[int, torch.Tensor] = {}

    def _cap_pre(li: int):
        def _hk(_mod, args):
            pre_mlp_box[li] = args[0][0, -1].detach().float().cpu()
        return _hk

    def _cap_out(_mod, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        final_box[0] = hidden[0, -1].detach().float().cpu()

    with _pkg.CartridgeBankMounter(model, manifest) as mounter, _pkg.ExitStack() as cleanup:
        for li, blk in enumerate(layers):
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(_cap_pre(li)).remove)
        if n_layers > 0:
            cleanup.callback(layers[n_layers - 1].register_forward_hook(_cap_out).remove)
        past = None
        active = None
        ltk_kw = _pkg.logits_to_keep_kwargs(model, 1)
        for req_bank, _, ids in token_spans:
            bank = _pkg._analysis_bank(req_bank, manifest)
            if manifest and bank != active:
                mounter.mount(bank)
                active = bank
            out = model(
                input_ids=_pkg.torch.tensor([ids], device=device),
                cache=past,
                use_cache=True,
                **ltk_kw,
            )
            past = out.cache

    return [pre_mlp_box[i] for i in range(n_layers)], final_box[0]


@torch.no_grad()
def _build_pair_dark_atlas_profile(
    model: torch.nn.Module,
    model_id: str,
    atlas_bundle: DarkAtlasBundle,
    key_map: Optional[PlatosKeyMap],
    w_u_cpu: torch.Tensor,
    final_norm_w_cpu: torch.Tensor,
    precomputed_v_top: torch.Tensor,
    *,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    active_bank: str,
    h_pass_pre_mlp: Optional[List[torch.Tensor]],
    h_fail_base_pre_mlp: Optional[List[torch.Tensor]],
    h_fail_cart_pre_mlp: List[torch.Tensor],
    h_fail_final: torch.Tensor,
    neuron_atp_res: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Decode a failure pair's `Pass - Fail` mid-layer residual delta and top misfiring `SwiGLU`
    input receptor vector against `atlas_bundle` inside `Omega_dark = ker(W_{U,top-k})`.
    """
    device = next(model.parameters()).device
    layers = _pkg._get_layers(model)
    n_layers = len(layers)
    d_recip = int(w_u_cpu.shape[1])
    base_m = int(layers[0].mlp.gate_proj.weight.shape[0]) if n_layers > 0 else 0
    probe_layer = atlas_bundle.resolve_probe_layer(model_id, n_layers)

    delta_layer = probe_layer
    if h_pass_pre_mlp is not None:
        delta_vec = h_pass_pre_mlp[probe_layer] - h_fail_cart_pre_mlp[probe_layer]
        delta_kind = "pass_minus_fail"
    else:
        delta_vec = None
        delta_kind = "fail_cursor_centered"
        if h_fail_base_pre_mlp is not None and manifest is not None:
            cand_probe = h_fail_base_pre_mlp[probe_layer] - h_fail_cart_pre_mlp[probe_layer]
            if float(_pkg.torch.linalg.norm(cand_probe).item()) > 1e-7:
                delta_vec = cand_probe
                delta_kind = "base_minus_cartridge"
            else:
                diffs_by_l = [
                    (li, h_fail_base_pre_mlp[li] - h_fail_cart_pre_mlp[li]) for li in range(n_layers)
                ]
                best_l, best_d = max(diffs_by_l, key=lambda kv: float(_pkg.torch.linalg.norm(kv[1]).item()))
                if float(_pkg.torch.linalg.norm(best_d).item()) > 1e-7:
                    delta_layer = best_l
                    delta_vec = best_d
                    delta_kind = "base_minus_cartridge"
        if delta_vec is None:
            mu_ref = (
                key_map.mu_recip.detach().cpu().float()
                if key_map is not None
                else _pkg.torch.zeros(d_recip, dtype=_pkg.torch.float32)
            )
            delta_vec = h_fail_cart_pre_mlp[probe_layer] - mu_ref
            delta_kind = "fail_cursor_centered"

    delta_scores = _pkg.decode_vector_against_rotated_atlas(
        delta_vec,
        atlas_bundle.axes,
        key_map=key_map,
        w_u_recip=w_u_cpu,
        dark_top_k=atlas_bundle.dark_top_k,
        final_norm_weight=final_norm_w_cpu,
        precomputed_v_top=precomputed_v_top,
    )
    delta_summary = _pkg.summarize_dark_atlas_scores(delta_scores)
    delta_summary["delta_kind"] = delta_kind
    delta_summary["layer"] = int(delta_layer)

    lm_inner = _pkg._unwrap_language_model(model)
    final_norm_mod = getattr(lm_inner, "norm", None) or getattr(model, "norm", None)
    eps_final = _pkg._get_norm_eps(final_norm_mod, model=model)
    final_rms = float(_pkg.torch.sqrt(h_fail_final.float().pow(2).mean() + eps_final).item())
    u_dla = ((w_u_cpu[pos_tok_id].float() - w_u_cpu[neg_tok_id].float()) * final_norm_w_cpu.float()) / max(
        final_rms, 1e-6
    )

    with _pkg.CartridgeBankMounter(model, manifest) as mounter:
        if manifest:
            bank_key = _pkg._analysis_bank(active_bank, manifest)
            mounter.mount(bank_key)

        if neuron_atp_res is not None and neuron_atp_res.get("top_atp_neurons"):
            cands = list(neuron_atp_res["top_atp_neurons"])
            neg_cands = [r for r in cands if float(r["atp_star"]) < -1e-6]
            chosen = min(neg_cands, key=lambda r: float(r["atp_star"])) if neg_cands else cands[0]
            rec_l = int(chosen["layer"])
            rec_c = int(chosen["col"])
            rec_lbl = str(chosen["neuron"])
            attr_src = "neuron_atp"
            attr_val = float(chosen["atp_star"])
        else:
            ref_pre_mlp = (
                h_pass_pre_mlp
                if h_pass_pre_mlp is not None
                else (h_fail_base_pre_mlp if h_fail_base_pre_mlp is not None else h_fail_cart_pre_mlp)
            )
            best_rec: Optional[Tuple[float, float, int, int, str]] = None
            for li in range(n_layers):
                gamma_li = _pkg._get_norm_multiplier(
                    layers[li].post_attention_layernorm, d_recip, device, model=model
                ).cpu().float()
                eps_li = _pkg._get_norm_eps(layers[li].post_attention_layernorm, model=model)
                wg_li = layers[li].mlp.gate_proj.weight.detach().float().cpu()
                wu_li = layers[li].mlp.up_proj.weight.detach().float().cpu()
                wd_li = layers[li].mlp.down_proj.weight.detach().float().cpu()

                xf = _pkg.apply_exact_rmsnorm(h_fail_cart_pre_mlp[li], gamma_li, eps_li)
                af = _pkg.torch.nn.functional.silu(wg_li @ xf) * (wu_li @ xf)
                if ref_pre_mlp is h_fail_cart_pre_mlp:
                    da = af
                else:
                    xr = _pkg.apply_exact_rmsnorm(ref_pre_mlp[li], gamma_li, eps_li)
                    ar = _pkg.torch.nn.functional.silu(wg_li @ xr) * (wu_li @ xr)
                    da = af - ar
                col_dla = da * (wd_li.T @ u_dla)
                if int(col_dla.numel()) == 0:
                    continue
                min_idx = int(col_dla.argmin().item())
                min_val = float(col_dla[min_idx].item())
                abs_idx = int(col_dla.abs().argmax().item())
                abs_val = float(col_dla[abs_idx].item())
                c_pick = min_idx if min_val < -1e-9 else abs_idx
                v_pick = min_val if min_val < -1e-9 else abs_val
                is_slot = base_m > 0 and c_pick >= base_m
                lbl_pick = (
                    f"L{li:02d}.SLOT#{c_pick - base_m:02d}" if is_slot else f"L{li:02d}.c{c_pick:04d}"
                )
                sort_key = v_pick if v_pick < 0.0 else (1e6 - abs(v_pick))
                cand_tup = (sort_key, v_pick, li, c_pick, lbl_pick)
                if best_rec is None or cand_tup[0] < best_rec[0]:
                    best_rec = cand_tup

            if best_rec is not None:
                _, attr_val, rec_l, rec_c, rec_lbl = best_rec
            else:
                rec_l, rec_c, rec_lbl, attr_val = max(0, n_layers - 2), 0, f"L{max(0, n_layers - 2):02d}.c0000", 0.0
            attr_src = "direct_mlp_dla"

        rec_l = min(max(0, rec_l), max(0, n_layers - 1))
        gamma_rec = _pkg._get_norm_multiplier(
            layers[rec_l].post_attention_layernorm, d_recip, device, model=model
        ).cpu().float()
        eps_rec = _pkg._get_norm_eps(layers[rec_l].post_attention_layernorm, model=model)
        x_mlp_rec = _pkg.apply_exact_rmsnorm(h_fail_cart_pre_mlp[rec_l], gamma_rec, eps_rec)
        m_width_l = int(layers[rec_l].mlp.gate_proj.weight.shape[0])
        rec_c_safe = min(max(0, rec_c), max(0, m_width_l - 1))
        wg_c = layers[rec_l].mlp.gate_proj.weight[rec_c_safe].detach().float().cpu()
        wu_c = layers[rec_l].mlp.up_proj.weight[rec_c_safe].detach().float().cpu()

        g_val = float(_pkg.torch.dot(wg_c, x_mlp_rec).item())
        u_val = float(_pkg.torch.dot(wu_c, x_mlp_rec).item())
        g_clamped = max(-60.0, min(60.0, g_val))
        sig_g = 1.0 / (1.0 + _pkg.math.exp(-g_clamped))
        silu_g = g_val * sig_g
        dsilu_g = sig_g * (1.0 + g_val * (1.0 - sig_g))
        u_gate = gamma_rec * wg_c
        u_up = gamma_rec * wu_c
        u_receptor = (dsilu_g * u_val) * u_gate + silu_g * u_up
        if float(_pkg.torch.linalg.norm(u_receptor).item()) <= 1e-12:
            u_receptor = u_gate

    rec_scores = _pkg.decode_vector_against_rotated_atlas(
        u_receptor,
        atlas_bundle.axes,
        key_map=key_map,
        w_u_recip=w_u_cpu,
        dark_top_k=atlas_bundle.dark_top_k,
        final_norm_weight=final_norm_w_cpu,
        precomputed_v_top=precomputed_v_top,
    )
    rec_summary = _pkg.summarize_dark_atlas_scores(rec_scores)
    rec_summary.update(
        {
            "neuron": rec_lbl,
            "layer": int(rec_l),
            "col": int(rec_c_safe),
            "attribution_source": attr_src,
            "attribution_score": round(float(attr_val), 6),
        }
    )

    return {
        "atlas_source": atlas_bundle.source_path,
        "donor_model_id": atlas_bundle.donor_model_id,
        "dark_top_k": int(atlas_bundle.dark_top_k),
        "probe_layer": int(probe_layer),
        "key_map_applied": key_map is not None,
        "pass_minus_fail_delta": delta_summary,
        "top_misfiring_receptor": rec_summary,
    }


def _compute_branch_forward_and_span_atp(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: Sequence[BranchWireSpan],
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    *,
    tail_tokens: int = 16,
    retain_cursor_states: bool = False,
) -> Dict[str, Any]:
    """
    Run incremental `CartridgeBankMounter` forward pass across `spans` to get `(Layer × Token)`
    Patchscopes + `Attn/DeltaNet` vs `MLP` `DLA`, PLUS 1-backward `AtP*` (`|grad ⊙ embed|`)
    attribution aggregated across semantic context-window regions (`Ancestor History`, `User Prompt`,
    `Probe Schema`, `<tool_response> Rows`, `Current Plan:`).
    """
    device = next(model.parameters()).device
    layers = _pkg._get_layers(model)
    w_u, final_norm_w = _pkg._get_unembedding_and_final_norm(model)
    w_u = w_u.to(device)
    final_norm_w = final_norm_w.to(device)

    token_spans = _resolve_token_spans(tokenizer, "", spans, max_tokens=0)
    all_ids = [token for _, _, ids in token_spans for token in ids]
    role_by_tok = [role for _, role, ids in token_spans for _ in ids]

    # 1. Exact incremental KV + bank-mounted Patchscopes & DLA:
    states: Dict[int, torch.Tensor] = {}
    pre_in_box: Dict[int, torch.Tensor] = {}
    pre_mlp_box: Dict[int, torch.Tensor] = {}

    def capture_tail(li: int):
        def hook(_mod, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            chunk = hidden[0, -tail_tokens:].detach().float()
            states[li] = (_pkg.torch.cat([states[li], chunk]) if li in states else chunk)[-tail_tokens:].clone()
        return hook

    def capture_final(box: Dict[int, torch.Tensor], li: int):
        def hook(_mod, args):
            box[li] = args[0][0, -1:].detach().float().clone()
        return hook

    with _pkg.torch.no_grad(), _pkg.CartridgeBankMounter(model, manifest) as mounter, _pkg.ExitStack() as cleanup:
        for li, blk in enumerate(layers):
            cleanup.callback(blk.input_layernorm.register_forward_pre_hook(capture_final(pre_in_box, li)).remove)
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(capture_final(pre_mlp_box, li)).remove)
            cleanup.callback(blk.register_forward_hook(capture_tail(li)).remove)
        past = None
        active = None
        ltk_kw = _pkg.logits_to_keep_kwargs(model, 1)
        for req_bank, _role, ids in token_spans:
            bank = _analysis_bank(req_bank, manifest)
            if manifest and bank != active:
                mounter.mount(bank)
                active = bank
            out = model(
                input_ids=_pkg.torch.tensor([ids], device=device),
                cache=past,
                use_cache=True,
                **ltk_kw,
            )
            past = out.cache
        out_logits = _pkg.select_last_token_logits(out.logits)[0].detach().float()

    ids_tail = all_ids[-tail_tokens:]
    tok_labels = [repr(tokenizer.decode([tid]))[1:-1][:10] for tid in ids_tail]
    n_layers = len(layers)
    n_tail = len(ids_tail)
    diff_grid = _pkg.np.zeros((n_layers, n_tail), dtype=_pkg.np.float32)
    top1_grid: List[List[str]] = []
    attn_deltas: List[torch.Tensor] = []
    mlp_deltas: List[torch.Tensor] = []

    lm_inner = _pkg._unwrap_language_model(model)
    final_norm_mod = getattr(lm_inner, "norm", None) or getattr(model, "norm", None)
    eps_final = _pkg._get_norm_eps(final_norm_mod, model=model)

    for l_idx in range(n_layers):
        h_seq = states[l_idx]
        rms = _pkg.torch.sqrt(h_seq.pow(2).mean(dim=-1, keepdim=True) + eps_final)
        logits_tail = ((h_seq / rms) * final_norm_w.unsqueeze(0)) @ w_u.T
        diff_grid[l_idx] = (logits_tail[:, pos_tok_id] - logits_tail[:, neg_tok_id]).cpu().numpy()
        top1_grid.append(
            [tokenizer.decode([int(t)]).replace("\n", "\\n")[:8] for t in logits_tail.argmax(dim=-1).tolist()]
        )
        attn_deltas.append(pre_mlp_box[l_idx][-1] - pre_in_box[l_idx][-1])
        mlp_deltas.append(h_seq[-1] - pre_mlp_box[l_idx][-1])

    h_final = states[n_layers - 1][-1]
    final_rms = float(_pkg.torch.sqrt(h_final.pow(2).mean() + eps_final).item())
    u_dla = ((w_u[pos_tok_id] - w_u[neg_tok_id]) * final_norm_w) / final_rms
    attn_dla = [float(_pkg.torch.dot(da, u_dla).item()) for da in attn_deltas]
    mlp_dla = [float(_pkg.torch.dot(dm, u_dla).item()) for dm in mlp_deltas]
    vocab_len = int(out_logits.shape[0])
    resolved_modes = _pkg.resolve_mode_token_ids(tokenizer, vocab_len)
    mode_logits = {
        m: float(out_logits[tid].item())
        for m, tid in resolved_modes.items()
        if 0 <= tid < vocab_len
    }
    if pos_tok_id not in resolved_modes.values() or neg_tok_id not in resolved_modes.values():
        pos_lbl = repr(tokenizer.decode([pos_tok_id]))[1:-1][:6] or f"t{pos_tok_id}"
        neg_lbl = repr(tokenizer.decode([neg_tok_id]))[1:-1][:6] or f"t{neg_tok_id}"
        mode_logits = {
            pos_lbl: float(out_logits[pos_tok_id].item()),
            neg_lbl: float(out_logits[neg_tok_id].item()),
        }
    elif not mode_logits:
        mode_logits = {m: 0.0 for m in ("Probe", "Read", "Ask", "Write", "Result", "Abstain")}

    # 2. First-order `AtP*` (`|grad ⊙ embed|`) over upstream context-window spans (bounded to last 2048 tokens):
    max_atp_toks = 2048
    atp_token_spans = _pkg._slice_tail_token_spans(token_spans, max_atp_toks)
    atp_ids = all_ids[-max_atp_toks:]
    atp_roles = role_by_tok[-max_atp_toks:]
    span_buckets = {
        "Ancestor Rooms": 0.0,
        "User Prompt": 0.0,
        "Schema Probe": 0.0,
        "DB Rows (<tool_response>)": 0.0,
        "Prior/Current Plan:": 0.0,
        "Other Framing": 0.0,
    }
    top_atp_tokens: List[Tuple[str, str, float]] = []
    try:
        emb_layer = model.get_input_embeddings()
        ltk_kw = _pkg.logits_to_keep_kwargs(model, 1)
        with _pkg.CartridgeBankMounter(model, manifest) as mounter:
            inp = _pkg.torch.tensor([atp_ids], device=device)
            embeds = emb_layer(inp).detach().clone().requires_grad_(True)
            if len(atp_token_spans) <= 1 or not manifest:
                if manifest and atp_token_spans:
                    _pkg._mount_bank_grad_safe(mounter, manifest, atp_token_spans[-1][0], None)
                out_g = model(inputs_embeds=embeds, use_cache=False, **ltk_kw)
            else:
                past_g = _pkg._make_grad_safe_dynamic_cache(model)
                active_g: Optional[str] = None
                offset_g = 0
                out_g = None
                for seg_i, (req_b, _rl, seg_ids) in enumerate(atp_token_spans):
                    seg_len = len(seg_ids)
                    active_g = _pkg._mount_bank_grad_safe(mounter, manifest, req_b, active_g)
                    out_step = model(
                        inputs_embeds=embeds[:, offset_g : offset_g + seg_len, :],
                        cache=past_g,
                        use_cache=True,
                        **ltk_kw,
                    )
                    if seg_i == 0 and getattr(out_step, "cache", None) is None:
                        out_g = _pkg._run_token_sliced_mlp_fallback(
                            model,
                            mounter,
                            manifest,
                            atp_token_spans,
                            inputs_embeds=embeds,
                            logits_to_keep=1,
                        )
                        break
                    past_g = _pkg._upgrade_cache_grad_safe(out_step.cache)
                    out_g = out_step
                    offset_g += seg_len
            last_logits_g = _pkg.select_last_token_logits(out_g.logits)[0].float()
            margin_obj = last_logits_g[pos_tok_id] - last_logits_g[neg_tok_id]
            margin_obj.backward()
            tok_scores = (embeds.grad[0].float() * embeds.detach()[0].float()).norm(dim=-1).cpu().numpy()
        tot_s = float(tok_scores.sum()) + 1e-8
        for idx_t, (sc, rl) in enumerate(zip(tok_scores, atp_roles)):
            frac = float(sc) / tot_s
            if rl.startswith("ancestor_room"):
                span_buckets["Ancestor Rooms"] += frac
            elif rl == "user_prompt":
                span_buckets["User Prompt"] += frac
            elif "probe_obs" in rl:
                span_buckets["Schema Probe"] += frac
            elif "read_obs" in rl or "write_obs" in rl:
                span_buckets["DB Rows (<tool_response>)"] += frac
            elif "plan" in rl:
                span_buckets["Prior/Current Plan:"] += frac
            else:
                span_buckets["Other Framing"] += frac
        top_idx = _pkg.np.argsort(-tok_scores)[:8]
        for ti in top_idx:
            top_atp_tokens.append(
                (repr(tokenizer.decode([atp_ids[int(ti)]]))[1:-1], atp_roles[int(ti)], float(tok_scores[int(ti)] / tot_s))
            )
        span_atp_error: Optional[str] = None
    except Exception as exc:
        import warnings

        span_atp_error = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"branch_tree_xray span AtP* backward failed ({span_atp_error})",
            RuntimeWarning,
            stacklevel=2,
        )
    model.zero_grad(set_to_none=True)

    mid_lo = min(max(0, n_layers // 2 - 2), max(0, n_layers - 1))
    mid_hi = max(mid_lo, min(max(0, n_layers - 2), n_layers // 2 + 2))
    mid_peak = float(diff_grid[mid_lo : mid_hi + 1, -1].max()) if n_layers > 0 else 0.0
    final_diff = float(diff_grid[-1, -1])

    out_payload: Dict[str, Any] = {
        "tok_labels": tok_labels,
        "diff_grid": diff_grid,
        "top1_grid": top1_grid,
        "attn_dla": attn_dla,
        "mlp_dla": mlp_dla,
        "mode_logits": mode_logits,
        "span_attribution": span_buckets,
        "top_atp_tokens": top_atp_tokens,
        "mid_layer_peak_margin": mid_peak,
        "final_layer_margin": final_diff,
        "mid_knew_late_overwrote": bool(mid_peak > 1.0 and final_diff < 0.0),
    }
    if span_atp_error is not None:
        out_payload["span_atp_error"] = span_atp_error
    if retain_cursor_states:
        out_payload["cursor_pre_mlp_by_layer"] = [
            pre_mlp_box[l_idx][-1].detach().float().cpu() for l_idx in range(n_layers)
        ]
        out_payload["cursor_final_h"] = h_final.detach().float().cpu()
    return out_payload


def render_sibling_branch_xray_card(
    pair_meta: Dict[str, Any],
    pass_cart: Optional[Dict[str, Any]],
    fail_base: Dict[str, Any],
    fail_cart: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render 3-col (`Sibling PASS` vs `FAIL Base` vs `FAIL Cartridge`) or 2-col (`FAIL Base` vs `FAIL Cartridge`) X-ray card."""
    pos_m = pair_meta["pos_mode"]
    neg_m = pair_meta["neg_mode"]
    reference_label, target_label, comparison_title = comparison_labels(pair_meta)
    has_reference = pass_cart is not None and pair_meta.get("pass_node_id") is not None
    if has_reference:
        assert pass_cart is not None
        arms = [
            (f"{reference_label} n={pair_meta['pass_node_id']} (Cartridge)", pass_cart),
            (f"{target_label} n={pair_meta['fail_node_id']} (Base W_0)", fail_base),
            (f"{target_label} n={pair_meta['fail_node_id']} (Cartridge)", fail_cart),
        ]
    else:
        arms = [
            (f"FAIL n={pair_meta['fail_node_id']} (Base W_0)", fail_base),
            (f"FAIL n={pair_meta['fail_node_id']} (Cartridge)", fail_cart),
        ]
    n_cols = len(arms)
    fig = _pkg.plt.figure(figsize=(7.0 * n_cols - 1.0, 14), dpi=150, constrained_layout=True)
    gs = fig.add_gridspec(3, n_cols, height_ratios=[2.3, 1.0, 0.95])

    for col_i, (title, g) in enumerate(arms):
        ax_hm = fig.add_subplot(gs[0, col_i])
        _pkg.sns.heatmap(
            g["diff_grid"],
            ax=ax_hm,
            cmap="RdBu_r",
            vmin=-12.0,
            vmax=12.0,
            annot=_pkg.np.array(g["top1_grid"], dtype=object),
            fmt="",
            annot_kws={"size": 6.2},
            cbar=(col_i == n_cols - 1),
            xticklabels=g["tok_labels"],
            yticklabels=[f"L{l:02d}" for l in range(g["diff_grid"].shape[0])],
        )
        ax_hm.invert_yaxis()
        ml = g["mode_logits"]
        winner = max(ml.items(), key=lambda kv: kv[1])[0]
        logits_line = " ".join(f"{k[:3]}={v:.1f}" for k, v in ml.items())
        ax_hm.set_title(f"{title}\n{logits_line} -> [{winner.upper()}]", fontsize=9.5, fontweight="bold")
        ax_hm.tick_params(axis="x", rotation=38, labelsize=7.5)
        ax_hm.tick_params(axis="y", labelsize=7.5)

        ax_dla = fig.add_subplot(gs[1, col_i])
        lx = _pkg.np.arange(len(g["attn_dla"]))
        ax_dla.bar(lx - 0.18, g["attn_dla"], 0.35, label="Attn / DeltaNet DLA", color="#2b83ba")
        ax_dla.bar(lx + 0.18, g["mlp_dla"], 0.35, label="SwiGLU MLP (+ΔW) DLA", color="#d7191c")
        ax_dla.axhline(0.0, color="#333333", linewidth=0.8)
        ax_dla.set_xticks(lx[::2])
        ax_dla.set_xticklabels([f"L{l:02d}" for l in lx[::2]], fontsize=7.5)
        ax_dla.set_ylabel(f"DLA ({pos_m} - {neg_m})")
        ax_dla.set_title(
            f"Sublayer DLA (mid_peak={g['mid_layer_peak_margin']:+.1f}, final={g['final_layer_margin']:+.1f})",
            fontsize=9,
        )
        if col_i == 0:
            ax_dla.legend(loc="upper left", fontsize=7.5)
        ax_dla.grid(axis="y", alpha=0.25)

        ax_sp = fig.add_subplot(gs[2, col_i])
        sp_items = list(g["span_attribution"].items())
        labels_s = [k for k, _ in sp_items]
        vals_s = [100.0 * v for _, v in sp_items]
        ax_sp.barh(labels_s, vals_s, color="#5e4fa2" if col_i < n_cols - 1 else "#f46d43")
        ax_sp.set_xlim(0, 100)
        ax_sp.set_xlabel("Upstream AtP* Saliency Share (%)")
        top_toks = ", ".join(f"{t}({100*w:.0f}%)" for t, _, w in g["top_atp_tokens"][:4])
        ax_sp.set_title(f"Context-Window Span Attribution\nTop: {top_toks}", fontsize=8.5)
        ax_sp.grid(axis="x", alpha=0.25)

    card_hdr = (
        f"{comparison_title}: {pair_meta['tree_id']}"
        if has_reference
        else f"2-Arm FAIL Base vs FAIL Cartridge X-Ray: {pair_meta['tree_id']}"
    )
    fig.suptitle(
        f"{card_hdr} (d={pair_meta['depth']}, parent={pair_meta['parent_node_id']}, "
        f"lineage={pair_meta['lineage']}) | Target={pos_m} vs Actual={neg_m}"
        + ("\n" + pair_meta["cartridge_header"] if "cartridge_header" in pair_meta else ""),
        fontsize=12,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    _pkg.plt.close(fig)
    return out_png
