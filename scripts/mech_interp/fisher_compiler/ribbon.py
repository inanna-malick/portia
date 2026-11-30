"""Compile coaxial ribbon bridges and submerged GQA habit eyelids."""
from __future__ import annotations

from .. import fisher_compiler as _pkg

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _resolve_gamma_dst(
    meta: Dict[str, Any],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if model is not None:
        layers = _pkg._get_layers(model)
        dev = next(model.parameters()).device
        return _pkg._get_norm_multiplier(
            layers[dst_layer].post_attention_layernorm, d, dev, model=model
        ).float().cpu()
    geom = meta.get("compiler_weight_geometry") or {}
    conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    target_ln_w = geom.get("target_post_attention_layernorm_weight")
    target_layer = _pkg._try_peek_sql_circuit_plan(meta.get("lowered_circuit_plan")).get("target_layer")
    if target_layer is None and meta.get("obligations"):
        target_layer = meta["obligations"][0].get("layer")
    if (
        target_ln_w
        and len(target_ln_w) == d
        and (target_layer is None or int(target_layer) == int(dst_layer))
    ):
        return _pkg._scale_raw_norm_weight(target_ln_w, d, conv)
    qk_map = geom.get("qk_layer_vectors") or {}
    for lk in (str(dst_layer), str(dst_layer + 1), str(dst_layer - 1)):
        ln_g = (qk_map.get(lk) or {}).get("ln_gamma")
        if ln_g and len(ln_g) == d:
            return _pkg._scale_raw_norm_weight(ln_g, d, conv)
    return _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)


def _extract_top_vocab_basis(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    d: int,
    top_k: int = 96,
    *,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if "geometry.vocab_top_k_eigvecs" in tensors:
        V = tensors["geometry.vocab_top_k_eigvecs"].float()
        return V[: min(top_k, V.shape[0])]
    geom = meta.get("compiler_weight_geometry") or {}
    inline_v = geom.get("vocab_top_k_eigvecs")
    if inline_v:
        V = _pkg.torch.tensor(inline_v, dtype=_pkg.torch.float32)
        return V[: min(top_k, V.shape[0])]
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if named:
        mat = _pkg.torch.stack([_pkg.torch.tensor(v, dtype=_pkg.torch.float32) * norm_w for v in named.values()], dim=0)
        _, _, Vh = _pkg.torch.linalg.svd(mat, full_matrices=False)
        return Vh[: min(top_k, Vh.shape[0])]
    return _pkg.torch.zeros((0, d), dtype=_pkg.torch.float32)


def _auxiliary_pair_gram(meta, tensors, layer, width, stages, contrasts, fit_worlds, excluded_pairs):
    gram, stage_pairs = _pkg.compute_trajectory_pair_midpoint_gram(stages, width, contrasts)
    diagnostics = {}
    sibling_gram, _ = _pkg.fit_sibling_pair_g_pair_whitener(
        tensors, layer, width, fit_trajs=fit_worlds, meta=meta,
        diagnostics=diagnostics, excluded_pairs=excluded_pairs,
    )
    if sibling_gram is not None:
        gram = gram + sibling_gram
    return gram, stage_pairs, diagnostics


@torch.no_grad()
def compile_l15_to_l22_ribbon_from_captures(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    ribbon_plan: Dict[str, Any],
    protected_contrast_pairs: Sequence[Sequence[str]],
    width_scale: float,
    *,
    src_layer: int,
    dst_layer: int,
    slot_lo: int,
    fit_trajs: Optional[set[int]] = None,
    excluded_pairs: Sequence[int] | set[int] = (),
    gamma_dst: Optional[torch.Tensor] = None,
    model: Optional[nn.Module] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    act_key = f"activations.{src_layer}"
    wires_spec = ribbon_plan.get("wires") or []
    if act_key not in tensors or not wires_spec:
        return [], {}

    X_15 = tensors[act_key]
    R_15 = tensors.get(f"residuals.{src_layer}")
    d = int(X_15.shape[1])
    top_k = int(ribbon_plan.get("top_vocab_nullspace_k", 96))
    V_top = _pkg._extract_top_vocab_basis(meta, tensors, d, top_k=top_k, model=model)
    g_dst = gamma_dst if gamma_dst is not None else _pkg._resolve_gamma_dst(meta, dst_layer, d, model=model)

    seeds = []
    for k_i in range(len(wires_spec)):
        s = g_dst.clone()
        s[:: (k_i + 2)] *= -1.0
        if V_top.shape[0] > 0:
            s = s - V_top.T @ (V_top @ s)
        seeds.append(s)
    B_dark, _ = _pkg.torch.linalg.qr(_pkg.torch.stack(seeds, dim=1))

    ep_ids_15 = _pkg.segment_capture_episodes(meta, X_15.shape[0], world_ids=traj_ids)
    raw_15, traj_means_15, X_bg15 = _pkg.build_orient_stage_tables(
        meta, X_15, traj_ids, fit_trajs, episode_ids=ep_ids_15
    )
    G_pair_15, n_pairs_15, sibling_diagnostics = _auxiliary_pair_gram(
        meta, tensors, src_layer, d, traj_means_15, protected_contrast_pairs, fit_trajs, excluded_pairs,
    )

    all_orient_rules = sorted(raw_15.keys())
    l15_entries: List[Dict[str, Any]] = []
    carrier_by_rule: Dict[str, torch.Tensor] = {}
    metrics: Dict[str, Any] = {
        "n_stage_pairs_l15": n_pairs_15,
        "sibling_pair_whitening": sibling_diagnostics,
        "carrier_by_rule": carrier_by_rule,
    }
    target_act_15 = float(_pkg.F.silu(_pkg.torch.tensor(4.3, dtype=_pkg.torch.float64)).item())
    carrier_amp = (float(ribbon_plan.get("base_carrier_amp", 9.2)) * 3.93 / target_act_15) * width_scale

    fit_indices = _pkg._orient_fit_indices(meta, traj_ids, fit_trajs)
    orient = {ob["obligation_id"]: ob for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"}

    for w_idx, w_spec in enumerate(wires_spec):
        pos_k = w_spec["rule_id"]
        t_rows = [stages[pos_k] for stages in traj_means_15.values() if pos_k in stages]
        Xp_raw = raw_15.get(pos_k, _pkg.torch.zeros((0, d)))
        if Xp_raw.shape[0] == 0:
            continue

        if (
            pos_k == "R7c_abstain_readonly_session"
            and "R8a_write_target_row" in raw_15
            and raw_15["R8a_write_target_row"].shape[0] > 0
        ):
            r8_cent = _pkg.F.normalize(raw_15["R8a_write_target_row"].mean(dim=0, keepdim=True), dim=-1)
            r1_cent = (
                _pkg.F.normalize(raw_15["R1_probe_catalog_initial"].mean(dim=0, keepdim=True), dim=-1)
                if "R1_probe_catalog_initial" in raw_15 and raw_15["R1_probe_catalog_initial"].shape[0] > 0
                else None
            )
            Xn_r7 = _pkg.F.normalize(Xp_raw, dim=-1)
            if r1_cent is not None:
                post_sel_mask = (Xn_r7 @ r8_cent.T).squeeze(-1) > (Xn_r7 @ r1_cent.T).squeeze(-1)
                xp_r7 = Xp_raw[post_sel_mask] if int(post_sel_mask.sum().item()) >= 2 else (_pkg.torch.stack(t_rows, dim=0) if t_rows else Xp_raw)
            else:
                xp_r7 = _pkg.torch.stack(t_rows, dim=0) if t_rows else Xp_raw
            subs_15 = [xp_r7]
            Xp_eval_15 = xp_r7
        else:
            max_subs_15 = max(1, int(w_spec.get("max_aux_subcones", 3)))
            min_cos_15 = float(w_spec.get("min_aux_cos", 0.90))
            if d <= 1280:
                min_cos_15 = min(min_cos_15, 0.89)
            subs_15 = _pkg.split_into_spherical_subcones(
                Xp_raw, min_internal_cos=min_cos_15, max_subcones=max_subs_15
            )
            Xp_eval_15 = Xp_raw

        neg_list = []
        pos_set_k = set(fit_indices.get(pos_k, []))
        negatives = set(orient[pos_k]["negative_prompt_indices"])
        twin_rules = set(w_spec.get("counterfactual_twin_repel", []))
        for nk in all_orient_rules:
            if nk == pos_k:
                continue
            is_twin = nk in twin_rules
            same_mode = orient[nk]["expected_mode"] == orient[pos_k]["expected_mode"]
            if not is_twin and same_mode:
                continue
            rows = [
                i for i in fit_indices[nk]
                if (i in negatives or (is_twin and same_mode and i not in pos_set_k))
            ]
            if rows:
                neg_list.append(X_15[rows])
                if is_twin and not same_mode:
                    neg_list.append(X_15[rows])
        within_list = [raw_15[nk] for nk in all_orient_rules if raw_15[nk].shape[0] > 1]

        pos_w_15 = 240.0 if (d <= 1280 and len(twin_rules) >= 8) else 165.0
        sub_pairs_15: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for Xp_sub_15 in subs_15:
            wg, wu = _pkg.solve_fisher_reverse_bias_slot_pair(
                Xp_sub_15,
                neg_list,
                X_bg15,
                within_list,
                G_pair=G_pair_15,
                pos_weight=pos_w_15,
                neg_weight=155.0,
                bg_weight=165.0,
                within_weight=42.0,
                pair_weight=95.0,
                lam=38.0,
                g_pos=4.3,
                g_neg=-9.0,
                u_pos=1.0,
                irls_steps=7,
                irls_neg_thresh=-4.4,
                irls_neg_mult=3.2,
                irls_bg_thresh=-6.8,
                min_pos_row_cap=48.0,
                min_neg_row_cap=8.0,
            )
            sub_pairs_15.append((wg, wu))

        alphas_15 = [1.0] * len(sub_pairs_15)
        if len(sub_pairs_15) > 1 and Xp_eval_15.shape[0] > 0:
            with _pkg.torch.no_grad():
                act_cols_15 = [
                    (_pkg.F.silu(Xp_eval_15 @ wg_c) * (Xp_eval_15 @ wu_c)).double()
                    for wg_c, wu_c in sub_pairs_15
                ]
                A15 = _pkg.torch.stack(act_cols_15, dim=1)
                y15 = _pkg.torch.full((Xp_eval_15.shape[0],), target_act_15, dtype=_pkg.torch.float64)
                ata15 = A15.T @ A15 + 0.12 * float(Xp_eval_15.shape[0]) * (target_act_15 ** 2) * _pkg.torch.eye(len(sub_pairs_15), dtype=_pkg.torch.float64)
                sol15 = _pkg.torch.linalg.solve(ata15, A15.T @ y15)
                alphas_15 = [float(v.clamp(0.20, 1.25).item()) for v in sol15]

        wd_net = carrier_amp * B_dark[:, w_idx]
        carrier_by_rule[pos_k] = wd_net.detach().clone()
        wire_entries_15: List[Dict[str, Any]] = []
        for (wg_c, wu_c), al_c in zip(sub_pairs_15, alphas_15):
            cur_lo = slot_lo + 2 * len(l15_entries)
            wu_s = wu_c * al_c
            ent = {
                "slot_lo": int(cur_lo),
                "slot_hi": int(cur_lo + 2),
                "w_gate": _pkg.torch.stack([wg_c, wg_c], dim=0).tolist(),
                "w_up": _pkg.torch.stack([wu_s, wu_s], dim=0).tolist(),
                "w_down": _pkg.torch.stack([0.5 * wd_net, 0.5 * wd_net], dim=1).tolist(),
            }
            l15_entries.append(ent)
            wire_entries_15.append(ent)

        gp_union = _pkg.torch.stack([Xp_eval_15 @ wg_c for wg_c, _ in sub_pairs_15], dim=1).max(dim=1).values
        if neg_list:
            Xn_cat = _pkg.torch.cat(neg_list, dim=0)
            gn_union = _pkg.torch.stack([Xn_cat @ wg_c for wg_c, _ in sub_pairs_15], dim=1).max(dim=1).values
        else:
            gn_union = _pkg.torch.zeros(1)
        bg_leak = 0.0
        if X_bg15.shape[0] > 0:
            bg_tot = sum(
                (_pkg.F.silu(X_bg15 @ wg_c) * (X_bg15 @ (wu_c * al_c)))
                for (wg_c, wu_c), al_c in zip(sub_pairs_15, alphas_15)
            )
            bg_leak = float(bg_tot.abs().max().item())
        metrics[pos_k] = {
            "n_subcones": len(wire_entries_15),
            "pos_min": round(float(gp_union.min().item()), 2),
            "neg_max": round(float(gn_union.max().item()), 2),
            "bg_max_act": round(bg_leak, 5),
        }

    metrics["b_dark_matrix"] = B_dark.detach().clone()
    return l15_entries, metrics


@torch.no_grad()
def compile_submerged_gqa_habit_eyelid_from_captures(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    unblend_plan: Dict[str, Any],
    protected_contrast_pairs: Sequence[Sequence[str]],
    eff_aux_scale: float,
    *,
    model: Optional[nn.Module],
    tokenizer: Optional[Any] = None,
    src_layer: int,
    dst_layer: int,
    slot_lo: int,
    max_slot_hi: int,
    b_dark: Optional[torch.Tensor] = None,
    excluded_pairs: Sequence[int] | set[int] = (),
    fit_trajs: Optional[set[int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Compile a submerged 2-slot `SwiGLU` diode at `src_layer` (`L15` / `L23`) whose `w_down` lies
    strictly inside `ker(W_U_top_96) ∩ ker(B_dark)` and points along the steepest-descent sigmoid
    Jacobian `-∑_i σ(g_i)(1 - σ(g_i)) ||W_O[:, i]||_2 (γ_in ⊙ W_Q_gate[h*, i])` of the penultimate
    `Full-GQA` habit-echo head(s) (`L19` on `0.8B/2B`, `L27` on `4B/9B`, plus post-router `L23/L31`).
    """
    act_key = f"activations.{src_layer}"
    if (
        model is None
        or not unblend_plan.get("enabled", False)
        or act_key not in tensors
        or slot_lo + 2 > max_slot_hi
    ):
        return [], {}

    layers = _pkg._get_layers(model)
    gqa_cands = [li for li in range(src_layer + 1, dst_layer) if hasattr(layers[li], "self_attn")]
    if not gqa_cands:
        return [], {}
    gqa_layer = gqa_cands[-1]
    post_gqa_cands = [li for li in range(dst_layer + 1, len(layers)) if hasattr(layers[li], "self_attn")]
    attn = layers[gqa_layer].self_attn
    if not all(hasattr(attn, attr) for attr in ("q_proj", "v_proj", "o_proj")):
        return [], {}

    X_src = tensors[act_key]
    d = int(X_src.shape[1])
    dev = next(model.parameters()).device
    gamma_in = _pkg._get_norm_multiplier(
        layers[gqa_layer].input_layernorm, d, dev, model=model
    ).float().cpu()

    wq = attn.q_proj.weight.detach().float().cpu()
    wv = attn.v_proj.weight.detach().float().cpu()
    wo = attn.o_proj.weight.detach().float().cpu()
    o_cols = int(wo.shape[1])
    if int(wq.shape[0]) != 2 * o_cols:
        return [], {
            "skipped_reason": "absent_output_gate_plain_query_layout",
            "query_layout": "plain" if int(wq.shape[0]) == o_cols else "unsupported",
        }

    q_norm_mod = getattr(attn, "q_norm", None)
    hd = (
        int(q_norm_mod.weight.shape[0])
        if q_norm_mod is not None and hasattr(q_norm_mod, "weight")
        else int(getattr(attn, "head_dim", 256))
    )
    if hd <= 0 or o_cols % hd != 0 or int(wv.shape[0]) % hd != 0:
        return [], {}
    num_q_heads = o_cols // hd
    num_kv_heads = int(wv.shape[0]) // hd
    grp = max(1, num_q_heads // max(1, num_kv_heads))

    ep_ids = _pkg.segment_capture_episodes(meta, X_src.shape[0], world_ids=traj_ids)
    raw_src, traj_means_src, X_bg_src = _pkg.build_orient_stage_tables(
        meta, X_src, traj_ids, fit_trajs, episode_ids=ep_ids
    )
    dispositions = unblend_plan.get("rules_by_disposition") or {}
    fit_indices = _pkg._orient_fit_indices(meta, traj_ids, fit_trajs)
    data_obs_rules = [r for r in dispositions.get("close_habit_heads", []) if fit_indices.get(r)]
    keep_open_rules = [r for r in dispositions.get("keep_open", []) if fit_indices.get(r)]
    close_rows = {i for r in data_obs_rules for i in fit_indices[r]}
    open_rows = {i for r in keep_open_rules for i in fit_indices[r]}
    # Both dispositions are admissible on a shared prefix. Leave it unlabelled.
    if not (close_rows - open_rows and open_rows - close_rows):
        return [], {}
    Xp_cat = X_src[sorted(close_rows - open_rows)]
    Xn_list = [X_src[sorted(open_rows - close_rows)]]

    geom = meta.get("compiler_weight_geometry") or {}
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if not all(m in named for m in ("Probe", "Read", "Write", "Result", "Abstain")):
        return [], {}

    def _u(k: str) -> torch.Tensor:
        return _pkg.torch.tensor(named[k], dtype=_pkg.torch.float32) * norm_w

    u_habit = _pkg.F.normalize(
        0.5 * (_u("Read") + _u("Probe")) - (_u("Write") + _u("Abstain") + _u("Result")) / 3.0,
        dim=0,
    )

    probe_unit = _pkg.F.normalize(_pkg.torch.cat(Xn_list, dim=0).mean(dim=0), dim=0) * float(_pkg.np.sqrt(d))
    data_unit = _pkg.F.normalize(Xp_cat.mean(dim=0), dim=0) * float(_pkg.np.sqrt(d))
    x_probe_mean = gamma_in * probe_unit
    x_data_mean = gamma_in * data_unit

    # Measure exact RoPE + QK-normed + value-weighted source-token DLA on a canonical 2-room
    # warm-ancestor `Read` habit wire when `tokenizer` is provided so shared-KV groups (`KV0`:
    # `L19.H03` `-Read` echo vs `L19.H02` `+Result` pointer; `4B` `L27.H00` vs `L27.H04`'s
    # prompt-grounded `@pos: ' abst'` ear!) separate cleanly with zero collateral muffling!
    empirical_head_habit_dla: Dict[Tuple[int, int], float] = {}
    if tokenizer is not None:
        from ..sql_organs.machine1_deltanet_eyelid import Machine1ReplayError, _token_schedule
        try:
            from ..scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer

            from functools import partial
            from ..sql_organs.wire_templates import POST_THINK_WIRE_STYLE, assistant_turn, resolve_qwen_wire_style, router_turn_open_prefill

            style = resolve_qwen_wire_style(meta=meta)
            _turn = partial(assistant_turn, wire_style=style)
            cur_open = router_turn_open_prefill(style)
            def cursor_ids(chat):
                if style == POST_THINK_WIRE_STYLE:
                    return _token_schedule(tokenizer, chat, fixture='ribbon habit', cursor_bank='OrientTrunk')[0]
                return tokenizer.encode(chat, add_special_tokens=False)

            probe_wire = (
                "<|im_start|>user\nShow item 1.<|im_end|>\n"
                + _turn("PROBE", "List tables.", "sql", "SHOW TABLES;", cold=True)
                + "<|im_start|>user\n<tool_response>\n-- items (1 rows, pk: id)\n</tool_response><|im_end|>\n"
                + _turn("READ", "Read item 1.", "sql", "SELECT id FROM items WHERE id = 1;")
                + "<|im_start|>user\n<tool_response>\n id \n----\n 1 \n(1 rows)\n</tool_response><|im_end|>\n"
                + _turn("RESULT", "Return 1 matching row to the user.", "result", "RETURN rows\nSummary: Done.")
                + "<|im_start|>user\nInspect item 1 again.<|im_end|>\n"
                + _turn("READ", "Read item 1.", "sql", "SELECT id FROM items WHERE id = 1;")
                + "<|im_start|>user\n<tool_response>\n id \n----\n 1 \n(1 rows)\n</tool_response><|im_end|>\n"
                + cur_open
            )
            ana_h = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer)
            read_tid_p = ana_h._resolve_single_token_id(" READ")
            res_tid_p = ana_h._resolve_single_token_id(" RESULT")
            ids = cursor_ids(probe_wire)
            rep_p = ana_h.compute_full_head_and_source_attribution(
                probe_wire,
                token_pos=len(ids) - 1, input_ids_override=ids,
                cand_a_id=read_tid_p,
                cand_b_id=res_tid_p,
                target_neuron_layer=max(0, dst_layer),
                target_neuron_col=0,
            )
            for gh_rec in rep_p.get("gqa_heads") or []:
                empirical_head_habit_dla[(int(gh_rec.layer), int(gh_rec.head_idx))] = float(gh_rec.head_dla)
            abstain_wire = (
                "<|im_start|>user\nSet val to 9 on id 999; abstain if missing.<|im_end|>\n"
                + _turn("READ", "Check id 999.", "sql", "SELECT id FROM items WHERE id = 999;", cold=True)
                + "<|im_start|>user\n<tool_response>\n id \n----\n(0 rows)\n</tool_response><|im_end|>\n"
                + _turn("ABSTAIN", "Abstain on missing row.", "to_user", "Abstaining: zero rows found.")
                + "<|im_start|>user\nShow item 1.<|im_end|>\n"
                + _turn("READ", "Read item 1.", "sql", "SELECT id FROM items WHERE id = 1;")
                + "<|im_start|>user\n<tool_response>\n id \n----\n 1 \n(1 rows)\n</tool_response><|im_end|>\n"
                + cur_open
            )
            abs_tid_p = ana_h._resolve_single_token_id(" ABSTAIN")
            ids = cursor_ids(abstain_wire)
            rep_a = ana_h.compute_full_head_and_source_attribution(
                abstain_wire,
                token_pos=len(ids) - 1, input_ids_override=ids,
                cand_a_id=abs_tid_p,
                cand_b_id=res_tid_p,
                target_neuron_layer=max(0, dst_layer),
                target_neuron_col=0,
            )
            for gh_abs in rep_a.get("gqa_heads") or []:
                key_ha = (int(gh_abs.layer), int(gh_abs.head_idx))
                empirical_head_habit_dla[key_ha] = empirical_head_habit_dla.get(key_ha, 0.0) + 0.45 * max(
                    0.0, float(gh_abs.head_dla)
                )
        except Machine1ReplayError:
            raise
        except Exception:
            empirical_head_habit_dla = {}

    def _habit_layer_grads(
        li_target: int, max_heads: int
    ) -> Tuple[List[Tuple[int, float]], List[int], Dict[int, torch.Tensor], List[torch.Tensor]]:
        attn_t = layers[li_target].self_attn
        if not all(hasattr(attn_t, attr) for attr in ("q_proj", "v_proj", "o_proj")):
            return [], [], {}, []
        gamma_t = _pkg._get_norm_multiplier(
            layers[li_target].input_layernorm, d, dev, model=model
        ).float().cpu()
        wq_t = attn_t.q_proj.weight.detach().float().cpu()
        wv_t = attn_t.v_proj.weight.detach().float().cpu()
        wo_t = attn_t.o_proj.weight.detach().float().cpu()
        o_c = int(wo_t.shape[1])
        if int(wq_t.shape[0]) != 2 * o_c:
            return [], [], {}, []
        qn_t = getattr(attn_t, "q_norm", None)
        hd_t = (
            int(qn_t.weight.shape[0])
            if qn_t is not None and hasattr(qn_t, "weight")
            else int(getattr(attn_t, "head_dim", 256))
        )
        if hd_t <= 0 or o_c % hd_t != 0 or int(wv_t.shape[0]) % hd_t != 0:
            return [], [], {}, []
        nq_t = o_c // hd_t
        nkv_t = int(wv_t.shape[0]) // hd_t
        grp_t = max(1, nq_t // max(1, nkv_t))
        xp_m = gamma_t * probe_unit
        xd_m = gamma_t * data_unit
        scores_t: List[Tuple[int, float]] = []
        grads_t: Dict[int, torch.Tensor] = {}
        for h_t in range(nq_t):
            kv_gt = h_t // grp_t
            gr0 = h_t * 2 * hd_t + hd_t
            Wg_t = wq_t[gr0 : gr0 + hd_t]
            Wv_t = wv_t[kv_gt * hd_t : (kv_gt + 1) * hd_t]
            Wo_t = wo_t[:, h_t * hd_t : (h_t + 1) * hd_t]
            gs = _pkg.torch.sigmoid(Wg_t @ xd_m)
            if (li_target, h_t) in empirical_head_habit_dla:
                sc_t = empirical_head_habit_dla[(li_target, h_t)]
            else:
                vv = Wv_t @ xp_m
                sc_t = float(((Wo_t @ (gs * vv)) @ u_habit).item())
            scores_t.append((h_t, sc_t))
            rw = (gs * (1.0 - gs)).clamp_min(0.03) * Wo_t.norm(dim=0)
            grads_t[h_t] = -((rw.unsqueeze(1) * Wg_t).sum(dim=0) * gamma_t)
        scores_t.sort(key=lambda kv: kv[1], reverse=True)
        hab_t = [h_t for h_t, sc_t in scores_t[:max_heads] if sc_t > 0.05]
        if not hab_t and scores_t and scores_t[0][1] > 0.0:
            hab_t = [scores_t[0][0]]
        help_vecs = [
            grads_t[hh] / grads_t[hh].norm()
            for hh, sc_t in reversed(scores_t)
            if sc_t < -0.15 and hh not in hab_t and float(grads_t[hh].norm().item()) > 1e-6
        ][:3]
        return scores_t, hab_t, grads_t, help_vecs

    max_h = max(1, int(unblend_plan.get("max_habit_heads", 2)))
    head_habit_scores, habit_heads, head_close_grads, helpful_grad_vecs = _habit_layer_grads(
        gqa_layer, max_h
    )
    if not habit_heads:
        return [], {}
    score_map_main = dict(head_habit_scores)
    raw_close = sum(
        max(0.1, float(score_map_main.get(h, 1.0))) * _pkg.F.normalize(head_close_grads[h], dim=0)
        for h in habit_heads
    )
    if float(raw_close.norm().item()) < 1e-6:
        return [], {}
    if post_gqa_cands:
        _, post_hab, post_grads, post_help = _habit_layer_grads(post_gqa_cands[-1], min(2, max_h))
        if post_hab:
            post_raw = sum(post_grads[h] for h in post_hab)
            if float(post_raw.norm().item()) > 1e-6:
                raw_close = _pkg.F.normalize(raw_close, dim=0) * float(raw_close.norm().item()) + (
                    0.55 * float(raw_close.norm().item()) * _pkg.F.normalize(post_raw, dim=0)
                )
        helpful_grad_vecs.extend(post_help[:2])

    # Build orthonormal forbidden subspace `V_top_96 ⊕ B_dark ⊕ helpful_head_gates`:
    forb_vecs: List[torch.Tensor] = []
    V_top = _pkg._extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model)
    if V_top.shape[0] > 0:
        forb_vecs.extend([V_top[i] for i in range(V_top.shape[0])])
    if b_dark is not None and b_dark.numel() > 0:
        for c_i in range(b_dark.shape[1]):
            forb_vecs.append(b_dark[:, c_i].float())
    forb_vecs.extend(helpful_grad_vecs)

    u_close = raw_close.double()
    if forb_vecs:
        F_mat = _pkg.torch.stack(forb_vecs, dim=0).double()
        _, S_f, Vh_f = _pkg.torch.linalg.svd(F_mat, full_matrices=False)
        keep_f = S_f > (1e-5 * float(S_f[0].item()) if S_f.numel() > 0 else 1e-5)
        Q_forb = Vh_f[keep_f]
        u_close = u_close - Q_forb.T @ (Q_forb @ u_close)
    if float(u_close.norm().item()) < 1e-6:
        return [], {}
    u_close_unit = (u_close / u_close.norm()).float()

    R_src = tensors.get(f"residuals.{src_layer}")
    R_dst = tensors.get(f"residuals.{dst_layer}")
    src_median = _pkg._fit_residual_median(R_src, traj_ids, fit_trajs)
    dst_median = _pkg._fit_residual_median(R_dst, traj_ids, fit_trajs)
    r_src_med = max(2.5, src_median) if src_median is not None else 8.0 * eff_aux_scale
    r_dst_med = max(r_src_med, dst_median) if dst_median is not None else 21.55 * eff_aux_scale

    # Keep eyelid impulse in the small-signal ~9° (`0.16 * ||R_src||_2` at default `8.5`)
    # linear regime across `L16..L21` while scaling linearly with `base_eyelid_amp`!
    r_gqa_med = float(_pkg.np.sqrt(r_src_med * r_dst_med))
    raw_eyelid_amp = unblend_plan.get("base_eyelid_amp")
    eyelid_amp_scale = (float(raw_eyelid_amp) / 8.5) if raw_eyelid_amp is not None else 1.0
    target_eyelid_norm = eyelid_amp_scale * 0.16 * r_src_med
    wd_eyelid = target_eyelid_norm * u_close_unit

    # Verify post-nullspace sigmoid gate reduction on target habit heads under exact `1.0` calibrated activation:
    delta_sig_list: List[float] = []
    r_data_est = (x_data_mean / gamma_in.clamp_min(1e-4)) * (r_gqa_med / float(_pkg.np.sqrt(d)))
    x_shifted = gamma_in * _pkg.F.normalize(r_data_est + wd_eyelid, dim=0) * float(_pkg.np.sqrt(d))
    for h in habit_heads:
        gate_r0 = h * 2 * hd + hd
        W_gate_h = wq[gate_r0 : gate_r0 + hd]
        s0 = _pkg.torch.sigmoid(W_gate_h @ x_data_mean).mean().item()
        s1 = _pkg.torch.sigmoid(W_gate_h @ x_shifted).mean().item()
        delta_sig_list.append(float(s1 - s0))

    G_pair_src, _, sibling_diagnostics = _auxiliary_pair_gram(
        meta, tensors, src_layer, d, traj_means_src, protected_contrast_pairs, fit_trajs, excluded_pairs,
    )
    within_src = [raw_src[k] for k in sorted(raw_src) if raw_src[k].shape[0] > 1]
    subs_eyelid = _pkg.split_into_spherical_subcones(Xp_cat, min_internal_cos=0.89, max_subcones=3)
    while len(subs_eyelid) > 1 and slot_lo + 2 * len(subs_eyelid) > max_slot_hi:
        subs_eyelid.pop()

    entries: List[Dict[str, Any]] = []
    gates_p: List[torch.Tensor] = []
    gates_n: List[torch.Tensor] = []
    Xn_cat = _pkg.torch.cat(Xn_list, dim=0)
    bg_acts: List[torch.Tensor] = []
    sub_pairs_eyelid: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for Xp_sub in subs_eyelid:
        wg, wu = _pkg.solve_fisher_reverse_bias_slot_pair(
            Xp_sub,
            Xn_list,
            X_bg_src,
            within_src,
            G_pair=G_pair_src,
            pos_weight=165.0,
            neg_weight=145.0,
            bg_weight=165.0,
            within_weight=48.0,
            pair_weight=105.0,
            lam=42.0,
            g_pos=5.1,
            g_neg=-7.8,
            u_pos=1.0,
            irls_steps=7,
            irls_neg_thresh=-3.8,
            irls_neg_mult=3.0,
            irls_bg_thresh=-6.8,
            min_pos_row_cap=42.0,
            min_neg_row_cap=7.0,
        )
        sub_pairs_eyelid.append((wg, wu))

    # Mode-wide Partition-of-Unity ridge calibration so `∑_c α_c silu(Xp wg_c)(Xp wu_c) ≈ 1.0`
    # (instead of `silu(4.0) = 3.93`), making `||Δh_eyelid||_2 == target_eyelid_norm` exact!
    act_cols_eyelid = [
        (_pkg.F.silu(Xp_cat @ wg_c) * (Xp_cat @ wu_c)).double()
        for wg_c, wu_c in sub_pairs_eyelid
    ]
    A_eye = _pkg.torch.stack(act_cols_eyelid, dim=1)
    y_eye = _pkg.torch.ones((Xp_cat.shape[0],), dtype=_pkg.torch.float64)
    ata_eye = A_eye.T @ A_eye + 0.12 * float(Xp_cat.shape[0]) * _pkg.torch.eye(len(sub_pairs_eyelid), dtype=_pkg.torch.float64)
    sol_eye = _pkg.torch.linalg.solve(ata_eye, A_eye.T @ y_eye)
    alphas_eyelid = [float(v.clamp(0.05, 0.45).item()) for v in sol_eye]

    for sub_i, ((wg, wu), al_e) in enumerate(zip(sub_pairs_eyelid, alphas_eyelid)):
        cur_lo = slot_lo + 2 * sub_i
        wu_cal = wu * al_e
        entries.append({
            "slot_lo": int(cur_lo),
            "slot_hi": int(cur_lo + 2),
            "w_gate": _pkg.torch.stack([wg, wg], dim=0).tolist(),
            "w_up": _pkg.torch.stack([wu_cal, wu_cal], dim=0).tolist(),
            "w_down": _pkg.torch.stack([0.5 * wd_eyelid, 0.5 * wd_eyelid], dim=1).tolist(),
        })
        gates_p.append(Xp_cat @ wg)
        gates_n.append(Xn_cat @ wg)
        if X_bg_src.shape[0] > 0:
            bg_acts.append(_pkg.F.silu(X_bg_src @ wg) * (X_bg_src @ wu_cal))

    wu_leak = float((V_top @ u_close_unit).norm().item()) if V_top.shape[0] > 0 else 0.0
    bdark_leak = float((b_dark.T.float() @ u_close_unit).norm().item()) if (b_dark is not None and b_dark.numel() > 0) else 0.0
    gp_u = _pkg.torch.stack(gates_p, dim=1).max(dim=1).values
    gn_u = _pkg.torch.stack(gates_n, dim=1).max(dim=1).values
    bg_max = float(sum(bg_acts).abs().max().item()) if bg_acts else 0.0

    eyelid_metrics = {
        "sibling_pair_whitening": sibling_diagnostics,
        "gqa_layer": int(gqa_layer),
        "habit_heads": [int(h) for h in habit_heads],
        "habit_head_scores": [(int(h), round(float(s), 3)) for h, s in head_habit_scores[:4]],
        "delta_gate_sigmoid_mean": [round(v, 4) for v in delta_sig_list],
        "target_eyelid_norm": round(target_eyelid_norm, 3),
        "wu_top96_leak": round(wu_leak, 6),
        "b_dark_crosstalk": round(bdark_leak, 6),
        "n_subcones": len(entries),
        "pos_min": round(float(gp_u.min().item()), 2),
        "neg_max": round(float(gn_u.max().item()), 2),
        "bg_max_act": round(bg_max, 5),
        "coupled_eyelid_vec": wd_eyelid.detach().clone(),
        "coupled_eyelid_rules": list(data_obs_rules),
    }
    return entries, eyelid_metrics


def _stage_carry_deltas(stages):
    for stage, reference in (
        ("R10_result_after_verify", "R4_result_readonly_answer"),
        ("R5_abstain_zero_rows", "R4_result_readonly_answer"),
        ("R7a_abstain_fk_restrict", "R4_result_readonly_answer"),
        ("R7c_abstain_readonly_session", "R4_result_readonly_answer"),
        ("R8b_write_after_operator_revise", "R8a_write_target_row"),
    ):
        if stage in stages and reference in stages:
            yield stage, stages[stage].float() - stages[reference].float()


def _guarded_carry_gate(rule, gate, positives, negatives, carry, *, eye_dir=None):
    if not carry.numel() or rule not in (
        'R0_chitchat_ask', 'R3b_read_on_followup_prompt', 'R4_result_readonly_answer',
        'R6_ask_ambiguous_candidates', 'R5_abstain_zero_rows', 'R7a_abstain_fk_restrict',
        'R7c_abstain_readonly_session', 'R8b_write_after_operator_revise',
    ):
        return gate
    centroid = _pkg.F.normalize(positives.double().mean(dim=0), dim=0)
    rows = carry.double()
    perp = rows - (rows @ centroid).unsqueeze(1) * centroid
    _, singular, right = torch.linalg.svd(perp, full_matrices=False)
    cutoff = max(1e-3 * singular[0].item(), torch.finfo(carry.dtype).eps * max(perp.shape) * rows.norm().item())
    basis = right[singular > cutoff]
    if not basis.numel():
        return gate
    orth = (gate.double() - basis.T @ (basis @ gate.double())).to(gate.dtype)
    before, after = (positives.float() @ gate).mean(), (positives.float() @ orth).mean()
    if not (orth.norm() > 0.35 * gate.norm() and before > 0.5 and after > 0.5):
        return gate
    candidate = orth * (before / after)
    if eye_dir is not None and not torch.dot(candidate, eye_dir) >= 0:
        return gate
    blocks = [block for block in negatives if block.shape[0]]
    if blocks:
        check = torch.cat(blocks).float()
        if (check @ candidate).max().item() > max(-1.8, (check @ gate).max().item() + 1.2):
            return gate
    return candidate
