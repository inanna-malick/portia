"""Measure and render post-router ribbon crossfire."""
from __future__ import annotations

from .. import workbench as _pkg

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


def _resolve_probe_token_id(
    tokenizer: Any, literal: str, default_qwen_id: int, vocab_size: int
) -> int:
    """Resolve `literal` to `default_qwen_id` on Qwen3.5 or fallback cleanly on small test vocabs."""
    if 0 <= default_qwen_id < vocab_size:
        try:
            if tokenizer.decode([default_qwen_id]) == literal:
                return int(default_qwen_id)
        except Exception:
            pass
    try:
        ids = tokenizer.encode(literal, add_special_tokens=False)
        if ids:
            distinct = next((int(t) for t in reversed(ids) if int(t) not in {32, 34}), int(ids[-1]))
            return min(max(0, distinct), vocab_size - 1)
    except Exception:
        pass
    return min(max(0, int(default_qwen_id)), vocab_size - 1)


@torch.no_grad()
def compute_ribbon_crossfire_and_tail_margins(
    cartridge_dict: Dict[str, Any],
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: List[int],
    target_trajs: set[int],
    *,
    model: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    """
    Pure-tensor Gate-1 cross-fire & tail-margin diagnostic (`0` forward passes):
      1. Propagates `aux_layer -> target_layer` Dark-Ribbon entries and measures cosine overlap
         + norm leakage from `Pre-SELECT` (`1x DESCRIBE`: `R1..R3`) onto `DataObserved` (`R4, R8..R10`).
      2. Computes the `R x R` asymmetric `q95(||Delta h_src(x_eval)||_2)` bleed matrix across rules.
      3. Computes `mean` vs `q05` vs `min` router margin per rule so worst-tail cross-fire is exposed.
    """
    banks = (cartridge_dict or {}).get("banks") or {}
    obligations = [
        ob for ob in (meta.get("obligations") or []) if ob.get("bank_name") == "OrientTrunk"
    ]
    if not obligations:
        return {
            "rule_ids": [],
            "bleed_q95_matrix": [],
            "max_cross_mode_bleed_l2": 0.0,
            "worst_cross_mode_pair": "",
            "ribbon_overlap": {"present": False, "max_ribbon_cos": 0.0, "q95_ribbon_cos": 0.0, "data_obs_ribbon_norm_q95": 0.0},
            "rule_margin_tails": {},
        }

    target_layer = int(obligations[0]["layer"])
    X_all = tensors[f"activations.{target_layer}"].float()
    n_rows, d = int(X_all.shape[0]), int(X_all.shape[1])
    R_dst = tensors.get(f"residuals.{target_layer}")
    R_dst_f = R_dst.float() if R_dst is not None and R_dst.shape == X_all.shape else None

    orient_layers = banks.get("OrientTrunk") or {}
    aux_entries = sorted(
        [
            (int(lk), list(ents))
            for lk, ents in orient_layers.items()
            if str(lk).isdigit() and int(lk) < target_layer and ents
        ],
        key=lambda kv: kv[0],
    )

    X_eval = X_all
    dh_ribbon = _pkg.torch.zeros((n_rows, d), dtype=_pkg.torch.float32)
    ribbon_applied = False
    for aux_l, ents_aux in aux_entries:
        X_aux = tensors.get(f"activations.{aux_l}")
        if X_aux is None or X_aux.shape != X_all.shape:
            continue
        wg_a = _pkg.torch.cat([_pkg.torch.tensor(e["w_gate"], dtype=_pkg.torch.float32) for e in ents_aux], dim=0)
        wu_a = _pkg.torch.cat([_pkg.torch.tensor(e["w_up"], dtype=_pkg.torch.float32) for e in ents_aux], dim=0)
        wd_a = _pkg.torch.cat([_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32) for e in ents_aux], dim=1)
        xa_f = X_aux.float()
        dh_ribbon = dh_ribbon + (_pkg.F.silu(xa_f @ wg_a.T) * (xa_f @ wu_a.T)) @ wd_a.T
        ribbon_applied = True

    if ribbon_applied and R_dst_f is not None:
        geom = meta.get("compiler_weight_geometry") or {}
        if "target_post_attn_norm_weight" in geom:
            gamma_dst = _pkg.torch.tensor(geom["target_post_attn_norm_weight"], dtype=_pkg.torch.float32)
        elif model is not None:
            layers_m = _pkg._get_layers(model)
            dev_m = next(model.parameters()).device
            gamma_dst = _pkg._get_norm_multiplier(
                layers_m[min(target_layer, len(layers_m) - 1)].post_attention_layernorm, d, dev_m
            ).cpu()
        else:
            gamma_dst = _pkg.torch.ones(d, dtype=_pkg.torch.float32)
        h_post_rib = R_dst_f + dh_ribbon
        rms_rib = h_post_rib.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        X_eval = (h_post_rib / rms_rib) * gamma_dst.unsqueeze(0)

    # Ribbon cosine overlap between Pre-SELECT (`R1..R3`) and DataObserved (`R4, R8..R10`)
    pre_idx: List[int] = []
    data_idx: List[int] = []
    eval_rows_by_rule: Dict[str, List[int]] = {}
    for ob in obligations:
        rid = ob["obligation_id"]
        g_rows = [i for i in ob.get("positive_prompt_indices", []) if not target_trajs or traj_ids[i] in target_trajs]
        if not g_rows:
            g_rows = list(ob.get("positive_prompt_indices", []))
        eval_rows_by_rule[rid] = g_rows
        if rid.startswith(("R1", "R2", "R3")):
            pre_idx.extend(g_rows)
        elif rid.startswith(("R4", "R8", "R9", "R10")):
            data_idx.extend(g_rows)

    ribbon_overlap = {
        "present": bool(ribbon_applied),
        "max_ribbon_cos": 0.0,
        "q95_ribbon_cos": 0.0,
        "data_obs_ribbon_norm_q95": 0.0,
    }
    if ribbon_applied and pre_idx and data_idx:
        rib_pre = dh_ribbon[sorted(set(pre_idx))]
        rib_dat = dh_ribbon[sorted(set(data_idx))]
        dat_norms = rib_dat.norm(dim=-1)
        ribbon_overlap["data_obs_ribbon_norm_q95"] = float(_pkg.np.quantile(dat_norms.numpy(), 0.95))
        pre_active = rib_pre[rib_pre.norm(dim=-1) > 1e-2]
        dat_active = rib_dat[dat_norms > 1e-2]
        if pre_active.shape[0] > 0 and dat_active.shape[0] > 0:
            cos_mat = _pkg.F.normalize(pre_active, dim=-1) @ _pkg.F.normalize(dat_active, dim=-1).T
            flat_cos = cos_mat.reshape(-1).numpy()
            ribbon_overlap["max_ribbon_cos"] = float(_pkg.np.max(flat_cos))
            ribbon_overlap["q95_ribbon_cos"] = float(_pkg.np.quantile(flat_cos, 0.95))

    # Group target_layer OrientTrunk entries per rule
    raw_tgt = sorted(
        (orient_layers.get(str(target_layer)) or []),
        key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])),
    )
    matched_by_rule: Dict[str, List[Dict[str, Any]]] = {ob["obligation_id"]: [] for ob in obligations}
    if raw_tgt:
        if any("obligation_id" in e for e in raw_tgt):
            for ob in obligations:
                rid = ob["obligation_id"]
                matched_by_rule[rid] = [e for e in raw_tgt if e.get("obligation_id") == rid]
        else:
            runs: List[List[Dict[str, Any]]] = []
            run_wds: List[torch.Tensor] = []
            for e in raw_tgt:
                w_u_dir = _pkg.F.normalize(_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32).sum(dim=1), dim=0)
                if not runs or float(_pkg.torch.dot(w_u_dir, run_wds[-1]).item()) < 0.9999:
                    runs.append([e])
                    run_wds.append(w_u_dir)
                else:
                    runs[-1].append(e)
            if len(runs) >= len(obligations):
                for ob, r_ents in zip(obligations, runs[: len(obligations)]):
                    matched_by_rule[ob["obligation_id"]] = r_ents
            else:
                for idx_e, e in enumerate(raw_tgt):
                    ob_t = obligations[min(idx_e, len(obligations) - 1)]
                    matched_by_rule[ob_t["obligation_id"]].append(e)

    rule_ids = [ob["obligation_id"] for ob in obligations]
    rule_modes = {ob["obligation_id"]: str(ob.get("expected_mode") or "") for ob in obligations}
    R_cnt = len(rule_ids)
    bleed_q95 = _pkg.np.zeros((R_cnt, R_cnt), dtype=_pkg.np.float64)

    compiled_tensors: Dict[str, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    for rid in rule_ids:
        ents = matched_by_rule.get(rid) or []
        if not ents:
            compiled_tensors[rid] = None
        else:
            wg = _pkg.torch.cat([_pkg.torch.tensor(e["w_gate"], dtype=_pkg.torch.float32) for e in ents], dim=0)
            wu = _pkg.torch.cat([_pkg.torch.tensor(e["w_up"], dtype=_pkg.torch.float32) for e in ents], dim=0)
            wd = _pkg.torch.cat([_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32) for e in ents], dim=1)
            compiled_tensors[rid] = (wg, wu, wd)

    max_cross_bleed = 0.0
    worst_pair = ""
    for s_i, src_rid in enumerate(rule_ids):
        pack = compiled_tensors[src_rid]
        if pack is None:
            continue
        wg_s, wu_s, wd_s = pack
        for e_j, eval_rid in enumerate(rule_ids):
            r_indices = eval_rows_by_rule[eval_rid]
            if not r_indices:
                continue
            X_sub = X_eval[r_indices]
            dh_sub = (_pkg.F.silu(X_sub @ wg_s.T) * (X_sub @ wu_s.T)) @ wd_s.T
            l2_vals = dh_sub.norm(dim=-1).numpy()
            q95_val = float(_pkg.np.quantile(l2_vals, 0.95))
            bleed_q95[s_i, e_j] = q95_val
            if s_i != e_j and rule_modes[src_rid] != rule_modes[eval_rid] and q95_val > max_cross_bleed:
                max_cross_bleed = q95_val
                worst_pair = f"{src_rid} -> {eval_rid}"

    # Mode readout directions for tail-margin (`mean` vs `q05` vs `min`)
    mode_vecs: Dict[str, torch.Tensor] = {}
    if model is not None:
        w_u_m, fn_m = _pkg._get_unembedding_and_final_norm(model)
        w_eff_m = (w_u_m.cpu() * fn_m.cpu().unsqueeze(0)).float()
        v_sz = int(w_eff_m.shape[0])
        for m_name, tid in _pkg.MODE_TOKEN_IDS_QWEN35.items():
            mode_vecs[m_name] = w_eff_m[min(tid, v_sz - 1)]
    else:
        for rid in rule_ids:
            m_name = rule_modes[rid]
            pack = compiled_tensors[rid]
            if m_name and pack is not None and m_name not in mode_vecs:
                mode_vecs[m_name] = _pkg.F.normalize(pack[2].sum(dim=1), dim=0)

    if raw_tgt:
        wg_bank = _pkg.torch.cat([_pkg.torch.tensor(e["w_gate"], dtype=_pkg.torch.float32) for e in raw_tgt], dim=0)
        wu_bank = _pkg.torch.cat([_pkg.torch.tensor(e["w_up"], dtype=_pkg.torch.float32) for e in raw_tgt], dim=0)
        wd_bank = _pkg.torch.cat([_pkg.torch.tensor(e["w_down"], dtype=_pkg.torch.float32) for e in raw_tgt], dim=1)
        all_packs = [(wg_bank, wu_bank, wd_bank)]
    else:
        all_packs = [p for p in compiled_tensors.values() if p is not None]
    rule_margin_tails: Dict[str, Dict[str, float]] = {}
    if all_packs and len(mode_vecs) >= 2:
        wg_all = _pkg.torch.cat([p[0] for p in all_packs], dim=0)
        wu_all = _pkg.torch.cat([p[1] for p in all_packs], dim=0)
        wd_all = _pkg.torch.cat([p[2] for p in all_packs], dim=1)
        for rid in rule_ids:
            r_indices = eval_rows_by_rule[rid]
            exp_m = rule_modes[rid]
            if not r_indices or exp_m not in mode_vecs:
                continue
            X_sub = X_eval[r_indices]
            dh_tot = (_pkg.F.silu(X_sub @ wg_all.T) * (X_sub @ wu_all.T)) @ wd_all.T
            if R_dst_f is not None:
                h_post = R_dst_f[r_indices] + dh_ribbon[r_indices] + dh_tot
                rms = h_post.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                h_for_logit = h_post / rms
            else:
                h_for_logit = dh_tot
            pos_scores = h_for_logit @ mode_vecs[exp_m]
            other_ms = [v for k, v in mode_vecs.items() if k != exp_m]
            neg_mat = h_for_logit @ _pkg.torch.stack(other_ms, dim=1)
            margins = (pos_scores - neg_mat.max(dim=1).values).numpy()
            rule_margin_tails[rid] = {
                "mean": float(_pkg.np.mean(margins)),
                "q05": float(_pkg.np.quantile(margins, 0.05)),
                "min": float(_pkg.np.min(margins)),
            }

    return {
        "rule_ids": rule_ids,
        "bleed_q95_matrix": bleed_q95.tolist(),
        "max_cross_mode_bleed_l2": max_cross_bleed,
        "worst_cross_mode_pair": worst_pair,
        "ribbon_overlap": ribbon_overlap,
        "rule_margin_tails": rule_margin_tails,
    }


def render_ribbon_crossfire_and_post_router_gqa_card(
    crossfire_data: Dict[str, Any],
    repeated_turn_gqa: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render `fig5_ribbon_crossfire_and_post_router_gqa.png`."""
    fig, axes = _pkg.plt.subplots(1, 2, figsize=(19.2, 8.6), dpi=160, constrained_layout=True)
    ax_l, ax_r = axes[0], axes[1]

    rids = crossfire_data.get("rule_ids") or []
    mat = _pkg.np.asarray(crossfire_data.get("bleed_q95_matrix") or [], dtype=_pkg.np.float64)
    if rids and mat.ndim == 2 and mat.shape[0] == len(rids):
        short_r = [r.split("_")[0] + ("_" + r.split("_")[1] if "_" in r else "") for r in rids]
        annot = _pkg.np.empty(mat.shape, dtype=object)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = float(mat[i, j])
                annot[i, j] = f"{v:.1f}" if v >= 1.5 else ""
        _pkg.sns.heatmap(
            mat,
            ax=ax_l,
            cmap="YlOrRd",
            vmin=0.0,
            vmax=max(float(_pkg.np.max(mat)), 10.0),
            annot=annot,
            fmt="",
            annot_kws={"size": 6.4, "weight": "bold"},
            xticklabels=short_r,
            yticklabels=short_r,
            cbar_kws={"label": "q95(||Delta h_src(x_eval)||_2)"},
            linewidths=0.3,
        )
        ax_l.tick_params(axis="x", rotation=45, labelsize=7.4)
        ax_l.tick_params(axis="y", rotation=0, labelsize=7.4)
        ax_l.set_xlabel("Evaluated Held-Out Rule State x_eval")
        ax_l.set_ylabel("Firing Source Rule Slot Pair r_src")
    else:
        ax_l.text(0.5, 0.5, "No OrientTrunk rules present", ha="center", va="center")

    rib = crossfire_data.get("ribbon_overlap") or {}
    tails = crossfire_data.get("rule_margin_tails") or {}
    worst_q05 = min((v["q05"] for v in tails.values()), default=0.0)
    worst_pair_short = crossfire_data.get("worst_cross_mode_pair") or "none"
    if " -> " in worst_pair_short:
        lhs_p, rhs_p = worst_pair_short.split(" -> ", 1)
        worst_pair_short = f"{lhs_p.split('_')[0]}->{rhs_p.split('_')[0]}"
    ax_l.set_title(
        f"A. Asymmetric Cross-Rule Bleed q95(||Delta h||_2) & Dark-Ribbon Overlap\n"
        f"Cross-Mode Max={crossfire_data.get('max_cross_mode_bleed_l2', 0.0):.1f} ({worst_pair_short}) | "
        f"Ribbon cos={rib.get('max_ribbon_cos', 0.0):.2f} | Worst q05={worst_q05:+.2f}",
        fontsize=9.0,
        fontweight="bold",
    )

    # Right Subplot: Penultimate GQA vs Target MLP vs Post-Router Final GQA (dst+1) Waterfall
    traces = (repeated_turn_gqa or {}).get("traces") or {}
    stage_keys = [
        ("deltanet_carry_dla", "DeltaNet\nCarryover"),
        ("penult_gqa_dla", f"Penult GQA\n(L{repeated_turn_gqa.get('penult_gqa_layer', '?')})"),
        ("target_mlp_dla", f"Target MLP\n(L{repeated_turn_gqa.get('target_layer', '?')})"),
        ("final_gqa_dla", f"Post-Router GQA\n(L{repeated_turn_gqa.get('final_gqa_layer', '?')})"),
        ("logit_margin", "Final Logit\nMargin"),
    ]
    if traces:
        x = _pkg.np.arange(len(stage_keys))
        series_list = list(traces.items())
        width = 0.80 / max(1, len(series_list))
        palette = ["#8c96c6", "#d95f02", "#74c476", "#1b9e77"]
        for s_i, (s_name, s_vals) in enumerate(series_list):
            offs = (s_i - (len(series_list) - 1) / 2.0) * width
            ys = [float(s_vals.get(k, 0.0)) for k, _ in stage_keys]
            ax_r.bar(
                x + offs,
                ys,
                width=width * 0.92,
                color=palette[s_i % len(palette)],
                edgecolor="#212529",
                label=s_name,
            )
        ax_r.axhline(0.0, color="#212529", linewidth=1.1)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels([lbl for _, lbl in stage_keys], fontsize=8.2)
        ax_r.set_ylabel("Direct Logit Attribution / Margin (Logits)")
        ax_r.legend(loc="best", fontsize=8.0)
        ax_r.grid(axis="y", alpha=0.25)
    else:
        ax_r.text(0.5, 0.5, "No RepeatedTurn GQA trace data", ha="center", va="center")

    ax_r.set_title(
        "B. [SYNTHETIC FIXED-WIRE PROBE] RepeatedTurn Conformity Echo Survival: Penult GQA vs. Target MLP vs. Final GQA\n"
        "Exposes Post-Router Final Full-GQA (`L23`/`L31`) Habit Subtraction Downstream of Cartridge!",
        fontsize=9.2,
        fontweight="bold",
    )
    ax_r.text(
        0.99,
        0.98,
        "[SYNTHETIC FIXED-WIRE PROBE]",
        transform=ax_r.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#8c2d04",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff7bc", "edgecolor": "#d95f02", "alpha": 0.90},
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    _pkg.plt.close(fig)
    return out_png
