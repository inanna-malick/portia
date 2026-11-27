from __future__ import annotations

from .. import attribution_patching as _pkg
from . import Any, Dict, Path, Sequence, np


# =============================================================================
# HIGH-RESOLUTION `.png` FIGURE RENDERERS FOR `AtP*` & CAUSAL PATH PATCHING
# =============================================================================


def render_atp_circuit_figures(
    figures_dir: Path,
    sublayer_atp_summary: Sequence[Dict[str, Any]],
    top_receptor_neurons: Sequence[Dict[str, Any]],
    top_indirect_atp_neurons: Sequence[Dict[str, Any]],
    causal_patch_results: Dict[str, Any],
) -> Dict[str, str]:
    """
    Generate the two high-resolution `.png` figures in `probes/figures/`:
      1. `probes/figures/qwen_atp_upstream_l16_c0998.png` — 3-panel figure:
         (A) Direct `DLA` vs. Multi-Hop `AtP*` across sublayers `L00..L23` (showing what `AtP*`
             sees in `L08..L15` that 1-hop `DLA` missed!),
         (B) Top 20 Upstream `L00..L15` Neurons writing into `L16.c0998`'s Gate/Up Receptor,
         (C) Top 20 Indirect `AtP*` Neurons (`L00..L15`).
      2. `probes/figures/qwen_causal_path_patching_matrix.png` — 2-panel figure:
         (A) Exact `Source Layer (L08..L15) × Receiver Node (L16.c0998, L18.c1261, L19.H04,
             L20.c1111, Direct W_U)` Causal Path Patching Matrix (in logits),
         (B) Held-out `MATH` causal intervention comparison (`Baseline` vs `L16.c0998 only`
             vs `Top-10 DLA` vs `Top-10 AtP*` vs `Top-10 AtP* + L19.H04 Firefighter Boost`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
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
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.5,
        }
    )

    out_paths: Dict[str, str] = {}

    # -------------------------------------------------------------------------
    # FIGURE 1: `qwen_atp_upstream_l16_c0998.png` (3 Panels)
    # -------------------------------------------------------------------------
    fig1_path = figures_dir / "qwen_atp_upstream_l16_c0998.png"
    fig, axes = plt.subplots(
        1, 3, figsize=(21.5, 8.2), dpi=220, gridspec_kw={"width_ratios": [1.10, 1.0, 1.0]}
    )

    # Panel A: Direct 1-Hop DLA vs. Multi-Hop AtP* Across Layers L00..L23
    layers_x = [f"L{int(r['layer']):02d}" for r in sublayer_atp_summary]
    y_idx = np.arange(len(layers_x))
    dla_vals = [float(r["mean_total_dla_diff"]) for r in sublayer_atp_summary]
    atp_vals = [float(r["mean_total_atp_star"]) for r in sublayer_atp_summary]

    bar_h = 0.38
    axes[0].barh(
        y_idx - bar_h / 2,
        dla_vals,
        height=bar_h,
        color="#6c757d",
        alpha=0.82,
        edgecolor="#212529",
        label="1-Hop Direct DLA Diff (Blind to Multi-Hop)",
    )
    axes[0].barh(
        y_idx + bar_h / 2,
        atp_vals,
        height=bar_h,
        color="#d62728",
        alpha=0.88,
        edgecolor="#212529",
        label="Multi-Hop Gradient AtP* (Direct + Indirect)",
    )
    axes[0].axhspan(7.5, 15.5, color="#fff3bf", alpha=0.45, label="Upstream Pre-Flinch Bridge (L08..L15)")
    axes[0].axvline(0.0, color="#212529", linewidth=1.1)
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(layers_x, fontsize=8.3, family="monospace")
    axes[0].set_xlabel("Attribution Score Toward logit('Wait') - logit('</think>')")
    axes[0].set_title(
        "A. 1-Hop Direct `DLA` vs. Multi-Hop `AtP*` Across Layers (`L00..L23`)\n"
        "(Yellow = `L08..L15` Upstream Tributaries Missed by 1-Hop `DLA`)",
        fontweight="bold",
    )
    axes[0].legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel B: Top 20 Upstream L00..L15 Neurons Writing into L16.c0998 Gate/Up Receptor
    rec20 = list(top_receptor_neurons)[:20][::-1]
    rec_labels = [
        f"{r['neuron_label']} ({_pkg._clean_plot_token(r['plot_token'])!r})"
        for r in rec20
    ]
    rec_gate = [float(r["mean_gate_contrib"]) for r in rec20]
    rec_up = [float(r["mean_up_contrib"]) for r in rec20]
    rec_tot = [float(r["mean_receptor_score"]) for r in rec20]
    y_rec = np.arange(len(rec20))

    bars_b = axes[1].barh(
        y_rec,
        rec_tot,
        color="#e67700",
        alpha=0.88,
        edgecolor="#212529",
        height=0.72,
        label="Total Linearized Receptor Push (da/dg*u_gate + da/du*u_up)",
    )
    axes[1].axvline(0.0, color="#212529", linewidth=1.1)
    axes[1].set_yticks(y_rec)
    axes[1].set_yticklabels(rec_labels, fontsize=8.0, family="monospace")
    axes[1].set_xlabel("2-Hop Receptor Sensitivity Into `L16.c0998` (`' wait'` Arsonist)")
    axes[1].set_title(
        "B. Top 20 Upstream `L00..L15` Neurons Feeding `L16.c0998` Receptor\n"
        "(Exact 2-Hop Gate + Up Projection Along $u_{\\text{receptor}}$)",
        fontweight="bold",
    )
    max_b = max([abs(v) for v in rec_tot] + [0.1])
    for b, v, g_v, u_v in zip(bars_b, rec_tot, rec_gate, rec_up):
        axes[1].text(
            v + 0.02 * max_b,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.2f} (G:{g_v:+.1f}/U:{u_v:+.1f})",
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold",
        )
    axes[1].set_xlim(0.0, max_b * 1.42)

    # Panel C: Top 20 Indirect Multi-Hop AtP* Neurons in L00..L15
    atp20 = list(top_indirect_atp_neurons)[:20][::-1]
    atp_labels = [
        f"{r['neuron_label']} ({_pkg._clean_plot_token(r['plot_token'])!r})"
        for r in atp20
    ]
    atp_tot = [float(r["mean_atp_star"]) for r in atp20]
    atp_dla = [float(r["mean_direct_dla_diff"]) for r in atp20]
    y_atp = np.arange(len(atp20))

    bars_c = axes[2].barh(
        y_atp,
        atp_tot,
        color="#c92a2a",
        alpha=0.88,
        edgecolor="#212529",
        height=0.68,
        label="Multi-Hop AtP* Score",
    )
    axes[2].barh(
        y_atp,
        atp_dla,
        color="#1864ab",
        alpha=0.75,
        edgecolor="#212529",
        height=0.34,
        label="1-Hop Direct DLA Diff",
    )
    axes[2].axvline(0.0, color="#212529", linewidth=1.1)
    axes[2].set_yticks(y_atp)
    axes[2].set_yticklabels(atp_labels, fontsize=8.0, family="monospace")
    axes[2].set_xlabel("Attribution Score: Multi-Hop `AtP*` (Red) vs. 1-Hop `DLA` (Blue)")
    axes[2].set_title(
        "C. Top 20 Upstream `L00..L15` Indirect `AtP*` Neurons\n"
        "(High Causal Effect on `'Wait'` Despite Near-Zero 1-Hop `DLA`)",
        fontweight="bold",
    )
    axes[2].legend(loc="lower right", fontsize=8.0, frameon=True)
    max_c = max([abs(v) for v in atp_tot + atp_dla] + [0.1])
    for b, v, d_v in zip(bars_c, atp_tot, atp_dla):
        axes[2].text(
            max(v, 0.0) + 0.02 * max_c,
            b.get_y() + b.get_height() / 2.0,
            f"AtP*:{v:+.2f} (DLA:{d_v:+.2f})",
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold",
        )
    axes[2].set_xlim(min(0.0, min(atp_dla) * 1.2), max_c * 1.48)

    fig.suptitle(
        "Google DeepMind Attribution Patching (`AtP*`) & 2-Hop Upstream Receptor Attribution Into `L16.c0998` (`Qwen/Qwen3.5-0.8B`, 36 `MATH` Problems)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["qwen_atp_upstream_l16_c0998"] = str(fig1_path)

    # -------------------------------------------------------------------------
    # FIGURE 2: `qwen_causal_path_patching_matrix.png` (2 Panels)
    # -------------------------------------------------------------------------
    fig2_path = figures_dir / "qwen_causal_path_patching_matrix.png"
    fig, axes = plt.subplots(
        1, 2, figsize=(18.5, 7.4), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel A: Source Layer (L08..L15) x Receiver Node Causal Path Patching Matrix
    mat = np.asarray(causal_patch_results["causal_path_patching_matrix"], dtype=np.float64)
    src_labels = [_pkg._clean_plot_token(s) for s in causal_patch_results["source_layers"]]
    rec_cols = [
        "\n".join(_pkg._clean_plot_token(line) for line in str(c).split("\n"))
        for c in causal_patch_results["receiver_labels"]
    ]

    sns.heatmap(
        mat,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        annot=True,
        fmt="+.3f",
        annot_kws={"size": 8.8, "weight": "bold"},
        xticklabels=rec_cols,
        yticklabels=src_labels,
        cbar_kws={
            "label": "Path-Specific Logit Shift $\\Delta(\\text{logit}_{\\text{Wait}} - \\text{logit}_{\\text{</think>}})$ (Flow $\\to$ Flinch)"
        },
        linewidths=0.6,
        linecolor="#dee2e6",
    )
    axes[0].invert_yaxis()
    med_info = causal_patch_results["l11_l15_block_mediation"]
    axes[0].set_title(
        "A. Causal Path Patching Matrix: `Source Layer (L08..L15)` $\\times$ `Receiver Node`\n"
        f"(`L11..L15` Block Total = {med_info['mean_total_causal_effect_logits']:+.2f} logits; "
        f"`L16.c0998`-Mediated = {med_info['mean_l16_c0998_mediated_logits']:+.2f} logits [{med_info['l16_c0998_mediation_share_pct']:.1f}%])",
        fontweight="bold",
    )
    axes[0].set_xlabel("Downstream Receiver Node $R$ (Mediated Path $L_{\\text{src}} \\to R \\to W_U$)")
    axes[0].set_ylabel("Patched Upstream Source Layer ($L08 \\to L15$)")
    axes[0].tick_params(axis="x", rotation=0, labelsize=8.4)
    axes[0].tick_params(axis="y", rotation=0, labelsize=9.0)

    # Panel B: Held-Out MATH Causal Intervention Comparison
    intervs = causal_patch_results["interventions"]
    cond_specs = [
        ("1. Baseline\n(Unedited)", intervs["baseline"], "#d62728"),
        ("2. L16.c0998\nOnly (#1)", intervs["l16_c0998_only_zero"], "#f08c00"),
        ("3. Top-10 DLA\n(1-Hop)", intervs["top10_dla_zero"], "#1971c2"),
        ("4. Top-10 AtP*\n(Multi-Hop)", intervs["top10_atp_star_damped"], "#0ca678"),
        (
            "5. Top-10 AtP* +\n1.5x L19.H04",
            intervs["top10_atp_star_plus_l19_h04_boost"],
            "#2b8a3e",
        ),
    ]
    c_names = [x[0] for x in cond_specs]
    c_means = [float(x[1]["mean_logit_diff"]) for x in cond_specs]
    c_deltas = [float(x[1]["delta_logit_diff"]) for x in cond_specs]
    c_wins = [100.0 * float(x[1]["close_win_rate"]) for x in cond_specs]
    c_colors = [x[2] for x in cond_specs]

    x_pos = np.arange(len(cond_specs))
    bars_int = axes[1].bar(
        x_pos, c_means, color=c_colors, alpha=0.88, edgecolor="#212529", width=0.56
    )
    axes[1].axhline(0.0, color="#212529", linewidth=1.3, linestyle="--", label="Decision Threshold (logit('Wait') = logit('</think>'))")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(c_names, fontsize=8.1, fontweight="bold")
    axes[1].set_ylabel("Mean Held-Out Margin: $\\text{logit}(\\text{'Wait'}) - \\text{logit}(\\text{'</think>'})$")
    axes[1].set_title(
        "B. Held-Out `MATH` Causal Intervention Comparison (`N = 18` Unseen Problems)\n"
        "(Negative Margin = Clean `</think>` Closure Beats `'Wait'` Backtrack Loop)",
        fontweight="bold",
    )
    axes[1].legend(loc="upper right", fontsize=8.2, frameon=True)

    y_span = max(c_means) - min(c_means + [0.0]) + 1.0
    for b, m_v, d_v, w_v in zip(bars_int, c_means, c_deltas, c_wins):
        y_txt = m_v + 0.03 * y_span if m_v >= 0 else m_v - 0.08 * y_span
        lbl = f"{m_v:+.2f}\n(Δ={d_v:+.2f})\nWin:{w_v:.0f}%"
        axes[1].text(
            b.get_x() + b.get_width() / 2.0,
            y_txt,
            lbl,
            ha="center",
            va="bottom" if m_v >= 0 else "top",
            fontsize=7.8,
            fontweight="bold",
        )
    axes[1].set_ylim(min(c_means + [-2.0]) - 0.25 * y_span, max(c_means) + 0.28 * y_span)

    fig.suptitle(
        "Exact Causal Path Patching (`L08..L15` $\\to$ Receivers) & Synergistic `AtP*` + `L19.H04` Firefighter Intervention (`Qwen/Qwen3.5-0.8B`)",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["qwen_causal_path_patching_matrix"] = str(fig2_path)

    return out_paths
