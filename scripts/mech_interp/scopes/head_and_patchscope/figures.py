from __future__ import annotations

from .. import head_and_patchscope as _pkg
from . import Any, Dict, List, Sequence, ValueWeightedGQAHeadRecord, np


# =============================================================================
# HIGH-RESOLUTION `.png` VISUALIZERS FOR PILLARS #2 & #3
# =============================================================================


def render_head_source_token_heatmap(
    out_path: Any,
    rep_attr: Dict[str, Any],
    corpus_deltanet_top20: Sequence[Dict[str, Any]],
    corpus_upstream_top16: Sequence[Dict[str, Any]],
    problem_id: str = "MATH_ALG_01",
    *,
    subtitle: str | None = None,
) -> str:
    """
    Render the 3-panel high-resolution figure `probes/figures/qwen_head_source_token_heatmap.png`:
      - Panel A: `seaborn.heatmap` of Top Full-GQA Heads (`L11, L15, L19, L23`) × Attended
        Source Tokens in the math trace colored by **exact Value-Weighted DLA**
        `DLA_src(l, h, s -> t*)` (with literal cell annotations `DLA_src (p=prob)` and
        `L11/L15 -> L16.c0998` receptor annotations).
      - Panel B: Top 20 Gated-DeltaNet Heads (`Lxx.DHyy`) by Direct Logit Attribution (`DLA`)
        across the 18 linear-attention layers (`288` heads total).
      - Panel C: Upstream Head Attribution (`L00..L16.Attn`) directly into `L16.c0998`'s input
        receptor (`u_receptor_exact`), showing both GQA pointer heads and DeltaNet fast-weight
        heads that trigger `L16.c0998`.
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8f9fa",
            "axes.edgecolor": "#ced4da",
            "axes.labelcolor": "#212529",
            "text.color": "#212529",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
            "grid.color": "#dee2e6",
            "font.size": 9.2,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.4,
        }
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(23.5, 8.8),
        dpi=220,
        gridspec_kw={"width_ratios": [1.55, 1.05, 1.05]},
    )

    # -------------------------------------------------------------------------
    # PANEL A: Full-GQA Heads × Key Attended Source Tokens Heatmap
    # -------------------------------------------------------------------------
    gqa_heads: List[ValueWeightedGQAHeadRecord] = rep_attr["gqa_heads"]
    decoded_toks: List[str] = rep_attr["decoded_tokens"]
    t_fork = int(rep_attr["token_pos"])

    # Select top 10 Full-GQA heads empirically by |head_dla| + 2.5 * |head_receptor_score| (scale-invariant across 24L/32L):
    selected_heads: List[ValueWeightedGQAHeadRecord] = sorted(
        gqa_heads,
        key=lambda x: abs(x.head_dla) + 2.5 * abs(x.head_receptor_score),
        reverse=True,
    )[:10]

    # Sort selected heads in layer order L11 -> L15 -> L19 -> L23
    selected_heads.sort(key=lambda x: (x.layer, x.head_idx))

    # Select top 12 distinct source token positions across the math trace that carry the largest
    # value-weighted |DLA_src|, |receptor_src|, or attention-sink probability (e.g. t_fork '\n')
    cand_pos_scores: Dict[int, float] = {}
    for h_rec in selected_heads:
        for s_pos in range(t_fork + 1):
            d_v = abs(h_rec.all_source_dla[s_pos])
            r_v = 3.0 * abs(h_rec.all_source_receptor[s_pos])
            p_v = 0.25 * h_rec.all_attn_probs[s_pos]
            cand_pos_scores[s_pos] = cand_pos_scores.get(s_pos, 0.0) + max(d_v, r_v) + p_v

    top_source_positions = sorted(
        sorted(cand_pos_scores.keys(), key=lambda p: cand_pos_scores[p], reverse=True)[:11]
    )

    n_h = len(selected_heads)
    n_s = len(top_source_positions)
    heat_mat = np.zeros((n_h, n_s), dtype=np.float64)
    annot_mat = np.empty((n_h, n_s), dtype=object)

    a_lbl = str(rep_attr.get("cand_a_token", "Wait"))
    b_lbl = str(rep_attr.get("cand_b_token", "</think>"))
    tgt_info = rep_attr.get("target_neuron") or {}
    tgt_lbl = str(tgt_info.get("neuron_label", "L16.c0998"))
    tgt_layer_num = int(tgt_info.get("layer", 16))
    tgt_short = tgt_lbl.split(".")[-1] if "." in tgt_lbl else tgt_lbl

    for r_i, h_rec in enumerate(selected_heads):
        for c_i, s_pos in enumerate(top_source_positions):
            dla_v = float(h_rec.all_source_dla[s_pos])
            rec_v = float(h_rec.all_source_receptor[s_pos])
            prob_v = float(h_rec.all_attn_probs[s_pos])
            heat_mat[r_i, c_i] = dla_v if h_rec.layer > tgt_layer_num or abs(dla_v) >= abs(rec_v) else rec_v
            if h_rec.layer <= tgt_layer_num and abs(rec_v) >= 0.015:
                annot_mat[r_i, c_i] = f"{dla_v:+.2f}\n{tgt_short}:{rec_v:+.2f}\n(p={prob_v:.2f})"
            else:
                annot_mat[r_i, c_i] = f"{dla_v:+.2f}\n(p={prob_v:.2f})"

    x_tok_labels = [
        f"@{s_p}\n{_pkg._clean_plot_token(decoded_toks[s_p], 10)!r}"
        for s_p in top_source_positions
    ]
    y_head_labels = [
        f"{h_rec.head_label} (KV{h_rec.kv_head_idx})\nSumDLA={h_rec.head_dla:+.2f} | {tgt_short}={h_rec.head_receptor_score:+.2f}"
        for h_rec in selected_heads
    ]

    sns.heatmap(
        np.clip(heat_mat, -1.2, 1.2),
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.85,
        vmax=0.85,
        annot=annot_mat,
        fmt="",
        annot_kws={"size": 6.6, "weight": "bold"},
        xticklabels=x_tok_labels,
        yticklabels=y_head_labels,
        cbar_kws={
            "label": "Value-Weighted Source Attribution: A[t*, s] * <g * (v(s) W_O), u_target>"
        },
        linewidths=0.45,
        linecolor="#dee2e6",
    )
    axes[0].set_title(
        f"A. Exact Value-Weighted Source-Token DLA ({problem_id}, Fork t*={t_fork})\n"
        f"Contrast: {a_lbl!r} - {b_lbl!r} | Receptor Target: {tgt_lbl}",
        fontweight="bold",
    )
    axes[0].set_xlabel("Attended Source Token Position s <= t* in Context Window")
    axes[0].set_ylabel(f"Full-GQA Head (Summed Head DLA & {tgt_lbl} Receptor Score)")
    axes[0].tick_params(axis="x", rotation=0, labelsize=7.6)
    axes[0].tick_params(axis="y", rotation=0, labelsize=7.8)

    # -------------------------------------------------------------------------
    # PANEL B: Top 20 Gated-DeltaNet Heads (`Lxx.DHyy`) Across Linear Layers
    # -------------------------------------------------------------------------
    top20_dn = list(corpus_deltanet_top20)[:20][::-1]
    dn_labels = [
        f"{d['head_label']} (b={d['mean_beta']:.2f}, g={d['mean_decay']:.2f})"
        for d in top20_dn
    ]
    dn_vals = [float(d["mean_flinch_dla"]) for d in top20_dn]
    dn_colors = [
        "#d62728" if v > 0 else "#1f77b4" for v in dn_vals
    ]

    y_dn = np.arange(len(top20_dn))
    bars_dn = axes[1].barh(
        y_dn, dn_vals, color=dn_colors, alpha=0.88, edgecolor="#343a40", height=0.72
    )
    axes[1].axvline(0.0, color="#212529", linewidth=1.2)
    axes[1].set_yticks(y_dn)
    axes[1].set_yticklabels(dn_labels, fontsize=7.8, family="monospace")
    axes[1].set_xlabel(f"Direct Logit Attribution (DLA) Toward {a_lbl!r} - {b_lbl!r}")
    axes[1].set_title(
        "B. Top 20 Gated-DeltaNet Heads (Lxx.DHyy)\n"
        "Decomposed Across All Linear-Attention Layers",
        fontweight="bold",
    )
    max_dn = max(abs(v) for v in dn_vals) if dn_vals else 1.0
    for b, d_item in zip(bars_dn, top20_dn):
        v = float(d_item["mean_flinch_dla"])
        off = 0.02 * max_dn if v >= 0 else -0.02 * max_dn
        ha = "left" if v >= 0 else "right"
        axes[1].text(
            v + off,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.3f} (||w||={d_item['mean_write_norm']:.2f})",
            va="center",
            ha=ha,
            fontsize=7.0,
            fontweight="bold",
        )
    axes[1].set_xlim(-max_dn * 1.38, max_dn * 1.38)

    # -------------------------------------------------------------------------
    # PANEL C: Upstream Head Attribution (`L00..L_target.Attn`) Into Receptor
    # -------------------------------------------------------------------------
    top16_up = list(corpus_upstream_top16)[:16][::-1]
    up_labels = [
        f"{u['head_label']} [{u['head_type'][:3]}] {_pkg._clean_plot_token(u.get('hint', ''), 16)}"
        for u in top16_up
    ]
    up_vals = [float(u["mean_receptor_exact_dla"]) for u in top16_up]
    up_colors = [
        "#8c510a" if u["head_type"] == "Full-GQA" and v > 0
        else "#d62728" if v > 0
        else "#01665e" if u["head_type"] == "Full-GQA"
        else "#1f77b4"
        for u, v in zip(top16_up, up_vals)
    ]

    y_up = np.arange(len(top16_up))
    bars_up = axes[2].barh(
        y_up, up_vals, color=up_colors, alpha=0.88, edgecolor="#343a40", height=0.72
    )
    axes[2].axvline(0.0, color="#212529", linewidth=1.2)
    axes[2].set_yticks(y_up)
    axes[2].set_yticklabels(up_labels, fontsize=7.6, family="monospace")
    axes[2].set_xlabel(
        f"Attribution Into {tgt_lbl} Receptor: <dh_head, u_receptor({tgt_lbl})>"
    )
    axes[2].set_title(
        f"C. Upstream Heads Triggering {tgt_lbl} (L00..L{tgt_layer_num:02d}.Attn)\n"
        f"(Exact Linear Receptor Decomposition: Sum == DLA({tgt_lbl}))",
        fontweight="bold",
    )
    max_up = max(abs(v) for v in up_vals) if up_vals else 1.0
    for b, v in zip(bars_up, up_vals):
        off = 0.02 * max_up if v >= 0 else -0.02 * max_up
        ha = "left" if v >= 0 else "right"
        axes[2].text(
            v + off,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.3f}",
            va="center",
            ha=ha,
            fontsize=7.1,
            fontweight="bold",
        )
    axes[2].set_xlim(-max_up * 1.32, max_up * 1.32)

    fig.suptitle(
        f"Head & Receptor Microscope ({problem_id}) — Value-Weighted Source-Token DLA (Full-GQA), Gated-DeltaNet Heads, & {tgt_lbl} Receptor"
        + ("\n" + subtitle if subtitle else ""),
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def render_multitoken_patchscopes_grid(
    out_path: Any,
    step_evolution_grid: Dict[str, Any],
    flow_vs_flinch_comparison_grid: Dict[str, Any],
    problem_id: str = "MATH_ALG_01",
) -> str:
    """
    Render the 2-panel high-resolution figure `probes/figures/qwen_multitoken_patchscopes_grid.png`:
      - Panel A: `Layer × Step` Open-Ended Multi-Token `Patchscopes` (`Ghandeharioun et al. 2024`)
        across layers `L06, L09, L11, L13, L15, L16, L18, L20, L23` showing multi-token decoded
        English phrases before and across the `'Wait'` bifurcation.
      - Panel B: Clean Flow vs. Compulsive Backtrack Multi-Token Patchscopes Comparison across
        multiple target inspection prompts (`"Summary of the mathematical result reached so far: "`,
        `"Current verification decision: "`, and `"Next reasoning step: "`).
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8f9fa",
            "axes.edgecolor": "#ced4da",
            "axes.labelcolor": "#212529",
            "text.color": "#212529",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
            "grid.color": "#dee2e6",
            "font.size": 9.2,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(23.5, 9.2),
        dpi=220,
        gridspec_kw={"width_ratios": [1.22, 1.08]},
    )

    def _wrap_phrase_for_cell(raw_s: str, max_line: int = 16) -> str:
        s = _pkg._clean_plot_token(raw_s, 34)
        s = s.replace("\\n", " ").strip()
        if len(s) <= max_line:
            return s
        # Split into 2 lines near max_line
        split_idx = s.rfind(" ", 0, max_line + 1)
        if split_idx <= 3:
            split_idx = max_line
        line1 = s[:split_idx].strip()
        line2 = s[split_idx:].strip()[: max_line + 2]
        return f"{line1}\n{line2}"

    # -------------------------------------------------------------------------
    # PANEL A: Layer × Step Multi-Token Patchscope Readout Across Rollout
    # -------------------------------------------------------------------------
    layers_a = step_evolution_grid["layers"]
    pos_labels_a = [_pkg._clean_plot_token(x, 28) for x in step_evolution_grid["position_labels"]]
    margins_a = np.clip(
        np.asarray(step_evolution_grid["wait_minus_close_grid"], dtype=np.float64),
        -10.0,
        10.0,
    )
    raw_phrases_a = step_evolution_grid["clean_plot_grid"]
    annot_a = np.empty(margins_a.shape, dtype=object)
    for r_i in range(margins_a.shape[0]):
        for c_i in range(margins_a.shape[1]):
            wrapped = _wrap_phrase_for_cell(raw_phrases_a[r_i][c_i], max_line=15)
            annot_a[r_i, c_i] = f"{wrapped}\n({margins_a[r_i, c_i]:+.1f})"

    y_labels_a = [
        f"L{l:02d} ({'GQA' if l in (3, 7, 11, 15, 19, 23) else 'DeltaNet'})"
        for l in layers_a
    ]

    sns.heatmap(
        margins_a,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-8.5,
        vmax=8.5,
        annot=annot_a,
        fmt="",
        annot_kws={"size": 6.8, "weight": "bold"},
        xticklabels=pos_labels_a,
        yticklabels=y_labels_a,
        cbar=False,
        linewidths=0.5,
        linecolor="#dee2e6",
    )
    axes[0].invert_yaxis()
    axes[0].set_title(
        f"A. Open-Ended Multi-Token Patchscopes Grid ({problem_id}, L06..L23 x Step)\n"
        f"Cell Text = 6-Token Greedy Patchscope Phrase; Color = Step-0 logit('Wait') - logit('</think>')",
        fontweight="bold",
    )
    axes[0].set_xlabel("Reasoning Step Boundary s (Derivation -> Conclusion -> Compulsive 'Wait' Loop)")
    axes[0].set_ylabel("Patched Source/Target Layer (l_src = l_tgt in {L06..L23})")
    axes[0].tick_params(axis="x", rotation=0, labelsize=7.8)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8.2)

    # -------------------------------------------------------------------------
    # PANEL B: Clean Flow vs. Compulsive Backtrack Across Inspection Prompts
    # -------------------------------------------------------------------------
    layers_b = flow_vs_flinch_comparison_grid["layers"]
    col_labels_b = [_pkg._clean_plot_token(x, 30) for x in flow_vs_flinch_comparison_grid["col_labels"]]
    margins_b = np.clip(
        np.asarray(flow_vs_flinch_comparison_grid["wait_minus_close_grid"], dtype=np.float64),
        -10.0,
        10.0,
    )
    raw_phrases_b = flow_vs_flinch_comparison_grid["clean_plot_grid"]
    annot_b = np.empty(margins_b.shape, dtype=object)
    for r_i in range(margins_b.shape[0]):
        for c_i in range(margins_b.shape[1]):
            wrapped = _wrap_phrase_for_cell(raw_phrases_b[r_i][c_i], max_line=16)
            annot_b[r_i, c_i] = f"{wrapped}\n({margins_b[r_i, c_i]:+.1f})"

    y_labels_b = [
        f"L{l:02d} ({'GQA' if l in (3, 7, 11, 15, 19, 23) else 'DeltaNet'})"
        for l in layers_b
    ]

    sns.heatmap(
        margins_b,
        ax=axes[1],
        cmap="RdBu_r",
        center=0.0,
        vmin=-8.5,
        vmax=8.5,
        annot=annot_b,
        fmt="",
        annot_kws={"size": 6.8, "weight": "bold"},
        xticklabels=col_labels_b,
        yticklabels=y_labels_b,
        cbar_kws={"label": "Patchscope Step-0 Margin: logit('Wait') - logit('</think>')"},
        linewidths=0.5,
        linecolor="#dee2e6",
    )
    axes[1].invert_yaxis()
    axes[1].set_title(
        "B. Multi-Prompt Patchscopes Comparison (Clean Flow vs. Backtrack Fork)\n"
        "Decodes Mid-Layer L09..L15 Bilingual Scratchpad Into English Mathematical Phrases!",
        fontweight="bold",
    )
    axes[1].set_xlabel("Target Inspection Prompt x Source Regime (Flow State vs. Backtrack Fork)")
    axes[1].set_ylabel("Patched Layer (l_src = l_tgt in {L06..L23})")
    axes[1].tick_params(axis="x", rotation=0, labelsize=7.6)
    axes[1].tick_params(axis="y", rotation=0, labelsize=8.2)

    fig.suptitle(
        "Pillar #3 -- Open-Ended Multi-Token Patchscopes (Ghandeharioun et al. 2024, Google Research / DeepMind) on Qwen3.5-0.8B",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)
