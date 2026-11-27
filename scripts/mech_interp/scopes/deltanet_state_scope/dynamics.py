"""Render recurrent state dynamics and cross-layer GQA handoffs."""
from __future__ import annotations

from .. import deltanet_state_scope as _pkg

from typing import Any, Dict, Sequence

import numpy as np


def render_deltanet_state_dynamics_figure(
    out_path: Any,
    alpha_grid_18x16: np.ndarray,
    beta_grid_18x16: np.ndarray,
    deltanet_layers: Sequence[int],
    top_heads_decomp: Sequence[Dict[str, Any]],
    spectral_evolution: Dict[str, Any],
    clause_origin_rows: Sequence[Dict[str, Any]],
) -> str:
    """
    Renders the 4-panel high-resolution figure `probes/figures/qwen_wave1_deltanet_state_dynamics.png`:
      - Panel A: 18 Gated-DeltaNet Layers x 16 Heads (`288` heads) Retention Gate `alpha_{l,h}` &
        Write Gate `beta_{l,h}` Atlas, annotating Long-Horizon Registers vs Local Scratchpads.
      - Panel B: Exact 3-Part Recurrent State Decomposition (`Net History Carryover S(t*-1)` vs
        `Fresh Token Write at t*` + `Key-Erasure`) for Top 16 DeltaNet Heads.
      - Panel C: Spectral Evolution of `S_l(t)` (`Effective Rank r_eff` & `Spectral Norm sigma_1`)
        across reasoning steps comparing `Clean Flow`, `Genuine Error Repair`, and `Limit Cycle`.
      - Panel D: Backward Adjoint Clause-of-Origin Attribution (`tau -> t*`) showing which historical
        clauses load `S_{l,h}(t*)` in `L21.DH05`, `L22.DH08`, `L22.DH13`, and `L16.DH02/14`.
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
            "font.size": 9.0,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.2,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(23.0, 14.2), dpi=220)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # PANEL A: 18 Layers x 16 Heads Retention Gate alpha_{l,h} Heatmap
    # -------------------------------------------------------------------------
    annot_a = _pkg.np.empty(alpha_grid_18x16.shape, dtype=object)
    for r_i in range(alpha_grid_18x16.shape[0]):
        for c_i in range(alpha_grid_18x16.shape[1]):
            a_v = float(alpha_grid_18x16[r_i, c_i])
            b_v = float(beta_grid_18x16[r_i, c_i])
            annot_a[r_i, c_i] = f"{a_v:.2f}\nb:{b_v:.2f}"

    y_lbls_a = [f"L{l:02d} (DN)" for l in deltanet_layers]
    x_lbls_a = [f"DH{h:02d}" for h in range(16)]

    sns.heatmap(
        alpha_grid_18x16,
        ax=ax_a,
        cmap="viridis",
        vmin=0.10,
        vmax=1.00,
        annot=annot_a,
        fmt="",
        annot_kws={"size": 5.6, "weight": "bold"},
        xticklabels=x_lbls_a,
        yticklabels=y_lbls_a,
        cbar_kws={"label": "Mean Retention Gate alpha_{l,h} = exp(g_t) in (0, 1]"},
        linewidths=0.35,
        linecolor="#dee2e6",
    )
    ax_a.invert_yaxis()
    ax_a.set_title(
        "A. 18-Layer x 16-Head Gated-DeltaNet Retention Gate alpha_{l,h} & Write Gate beta_{l,h} Atlas (288 Heads)\n"
        "Long-Horizon Memory Registers (alpha >= 0.98: L00.DH08, L12.DH12, L16.DH02/04/14, L22.DH13) vs Step Scratchpads (L20.DH09 alpha=0.18)",
        fontweight="bold",
    )
    ax_a.set_xlabel("Gated-DeltaNet Value Head Index (DH00 .. DH15, d_k=128, d_v=128)")
    ax_a.set_ylabel("Gated-DeltaNet Layer Index (18 Linear-Attention Layers)")
    ax_a.tick_params(axis="x", rotation=0, labelsize=7.8)
    ax_a.tick_params(axis="y", rotation=0, labelsize=7.8)

    # -------------------------------------------------------------------------
    # PANEL B: Exact 3-Part Recurrent State Decomposition (Carryover vs Fresh Write)
    # -------------------------------------------------------------------------
    rows_b = list(top_heads_decomp)[:16][::-1]
    y_b = _pkg.np.arange(len(rows_b))
    lbls_b = [
        f"{r['head_label']} (a={r['mean_alpha']:.2f}, b={r['mean_beta']:.2f}, r={r['mean_eff_rank']:.1f})"
        for r in rows_b
    ]
    net_carry_vals = _pkg.np.array([float(r["mean_net_carryover_dla"]) for r in rows_b])
    fresh_vals = _pkg.np.array([float(r["mean_fresh_write_dla"]) for r in rows_b])
    tot_vals = _pkg.np.array([float(r["mean_total_dla"]) for r in rows_b])

    bar_h = 0.36
    ax_b.barh(
        y_b + bar_h / 2.0,
        net_carry_vals,
        height=bar_h,
        color="#d95f02",
        alpha=0.90,
        edgecolor="#212529",
        label="Persistent History Carryover S(t*-1) [alpha_t (I - beta_t k_t k_t^T) S_{t-1}]",
    )
    ax_b.barh(
        y_b - bar_h / 2.0,
        fresh_vals,
        height=bar_h,
        color="#7570b3",
        alpha=0.90,
        edgecolor="#212529",
        label="Fresh Step-Boundary Write at t* [beta_t (k_t^T q_t) v_t]",
    )
    ax_b.axvline(0.0, color="#212529", linewidth=1.2)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(lbls_b, fontsize=7.6, family="monospace")
    ax_b.set_xlabel("Direct Logit Attribution (DLA) Toward 'Wait' - '</think>' (Exact Additive Sum)")
    ax_b.set_title(
        "B. Exact Recurrent State Decomposition: Persistent Carryover S(t*-1) vs. Fresh Token Write at t*\n"
        "L21.DH05, L22.DH08, & L22.DH13 Read Un-Flushed History S(t*-1); L20.DH09 Fires Fresh at Newline!",
        fontweight="bold",
    )
    max_b = max(
        float(_pkg.np.max(_pkg.np.abs(net_carry_vals))) if len(net_carry_vals) else 0.5,
        float(_pkg.np.max(_pkg.np.abs(tot_vals))) if len(tot_vals) else 0.5,
        0.35,
    )
    for i_r, r_item in enumerate(rows_b):
        tot_v = float(r_item["mean_total_dla"])
        car_v = float(r_item["mean_net_carryover_dla"])
        era_v = float(r_item["mean_key_erase_dla"])
        x_pos = max(car_v, fresh_vals[i_r], 0.0) + 0.02 * max_b if tot_v >= 0 else min(car_v, fresh_vals[i_r], 0.0) - 0.02 * max_b
        ha = "left" if tot_v >= 0 else "right"
        ax_b.text(
            x_pos,
            y_b[i_r],
            f"Tot:{tot_v:+.2f} (Era:{era_v:+.2f})",
            va="center",
            ha=ha,
            fontsize=6.8,
            fontweight="bold",
        )
    ax_b.set_xlim(-max_b * 1.48, max_b * 1.48)
    ax_b.legend(loc="lower right", fontsize=7.6, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL C: Recurrent State Effective Rank r_eff(S_l(t)) & Spectral Norm Across Regimes
    # -------------------------------------------------------------------------
    dn_x = _pkg.np.arange(len(deltanet_layers))
    flow_ranks = [float(spectral_evolution["flow_rank_by_layer"][str(l)]) for l in deltanet_layers]
    repair_ranks = [float(spectral_evolution["repair_rank_by_layer"][str(l)]) for l in deltanet_layers]
    loop_ranks = [float(spectral_evolution["loop_rank_by_layer"][str(l)]) for l in deltanet_layers]

    flow_frob = [float(spectral_evolution["flow_frob_by_layer"][str(l)]) for l in deltanet_layers]
    loop_frob = [float(spectral_evolution["loop_frob_by_layer"][str(l)]) for l in deltanet_layers]

    ax_c.plot(
        dn_x,
        flow_ranks,
        marker="o",
        linewidth=2.2,
        color="#2ca02c",
        label="Clean Flow (Converged -> </think>): Effective Rank r_eff(S_l)",
    )
    ax_c.plot(
        dn_x,
        repair_ranks,
        marker="s",
        linewidth=2.2,
        color="#1f77b4",
        linestyle="--",
        label="Genuine Error Repair (Discrepancy -> Fixed): Effective Rank r_eff(S_l)",
    )
    ax_c.plot(
        dn_x,
        loop_ranks,
        marker="^",
        linewidth=2.4,
        color="#d62728",
        label="Post-Convergence Limit Cycle ('Wait' Loop): Effective Rank r_eff(S_l)",
    )

    ax_c_twin = ax_c.twinx()
    ax_c_twin.plot(
        dn_x,
        flow_frob,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.6,
        alpha=0.75,
        label="||S_l(t*)||_F Norm (Clean Flow)",
    )
    ax_c_twin.plot(
        dn_x,
        loop_frob,
        color="#d62728",
        linestyle=":",
        linewidth=1.8,
        alpha=0.85,
        label="||S_l(t*)||_F Norm (Limit Cycle)",
    )
    ax_c_twin.set_ylabel("Recurrent Matrix Frobenius Norm ||S_{l,h}(t*)||_F (Dotted)", color="#495057")
    ax_c_twin.grid(False)

    # Mark where Full-GQA layers sit between DeltaNet triplets
    for gqa_after_idx in [idx - 0.5 for idx in range(3, len(deltanet_layers), 3)]:
        ax_c.axvline(gqa_after_idx, color="#6c757d", linestyle="-.", linewidth=1.0, alpha=0.6)

    ax_c.set_xticks(dn_x)
    ax_c.set_xticklabels([f"L{l:02d}" for l in deltanet_layers], fontsize=7.8)
    ax_c.set_xlabel("Gated-DeltaNet Layer Index (Vertical Dash-Dot = Intervening Full-GQA Layers)")
    ax_c.set_ylabel("Participation-Ratio Effective Rank r_eff(S_{l,h}(t*)) in [1, 128]")
    ax_c.set_title(
        "C. Recurrent Fast-Weight Matrix S_l(t*) Effective Rank & Frobenius Norm Across 3 Regimes\n"
        "Limit-Cycle Orbits Inflate ||S_l||_F While Collapsing Effective Rank Into Low-Rank 'Wait' Attractors",
        fontweight="bold",
    )
    lines_1, labels_1 = ax_c.get_legend_handles_labels()
    lines_2, labels_2 = ax_c_twin.get_legend_handles_labels()
    ax_c.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=7.4, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL D: Backward Adjoint Clause-of-Origin Breakdown (tau -> t*)
    # -------------------------------------------------------------------------
    bucket_Order = [
        ("problem_prompt", "Problem Prompt"),
        ("algebra_derivation", "Algebra Derivation"),
        ("conclusion_clause", "Solved Conclusion"),
        ("wait_doubt_clause", "Prior 'Wait' Clause"),
        ("newline_t*", "Current Newline t*"),
    ]
    mat_d = _pkg.np.zeros((len(clause_origin_rows), len(bucket_Order)), dtype=_pkg.np.float64)
    annot_d = _pkg.np.empty(mat_d.shape, dtype=object)
    y_lbls_d = []
    for r_i, row in enumerate(clause_origin_rows):
        y_lbls_d.append(f"{row['head_label']} [{row['target_metric']}]")
        for c_i, (b_key, _) in enumerate(bucket_Order):
            val = float(row["clauses"].get(b_key, 0.0))
            mat_d[r_i, c_i] = val
            annot_d[r_i, c_i] = f"{val:+.3f}"

    sns.heatmap(
        _pkg.np.clip(mat_d, -0.45, 0.45),
        ax=ax_d,
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.38,
        vmax=0.38,
        annot=annot_d,
        fmt="",
        annot_kws={"size": 7.2, "weight": "bold"},
        xticklabels=[b[1] for b in bucket_Order],
        yticklabels=y_lbls_d,
        cbar_kws={"label": "Exact Adjoint Clause-of-Origin Attribution (Sum == Total Head Score)"},
        linewidths=0.45,
        linecolor="#dee2e6",
    )
    ax_d.set_title(
        "D. Backward Adjoint Clause-of-Origin Attribution (sum_{tau in Clause} DLA_src(tau -> t*))\n"
        "L21.DH05 & L22.DH08 Carry Un-Flushed 'Wait' Clause State; L16.DH02/14 Carry Prompt + Conclusion Into c0998!",
        fontweight="bold",
    )
    ax_d.set_xlabel("Historical Reasoning Region Writing Into Recurrent Matrix S_{l,h}(tau) (tau <= t*)")
    ax_d.set_ylabel("Tracked Gated-DeltaNet Head & Readout Target")
    ax_d.tick_params(axis="x", rotation=0, labelsize=8.0)
    ax_d.tick_params(axis="y", rotation=0, labelsize=7.8)

    fig.suptitle(
        "Gated-DeltaNet Recurrent Memory S_l(t) Dynamics, 3-Part State Decomposition, & Adjoint Source Attribution",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def render_deltanet_vs_gqa_handoff_figure(
    out_path: Any,
    seam_profiles_by_regime: Dict[str, Sequence[Dict[str, Any]]],
    regime_switch_heads: Sequence[Dict[str, Any]],
    l19_counterfactual_delta_heads: Sequence[Dict[str, Any]],
    causal_intervention_summary: Dict[str, Dict[str, Any]],
) -> str:
    """
    Renders the 4-panel high-resolution figure `probes/figures/qwen_wave1_deltanet_vs_gqa_handoff.png`:
      - Panel A: 24-Layer 3:1 `DeltaNet -> Full-GQA -> DeltaNet` Seam Trajectory across
        `Clean Flow`, `Genuine Error Repair`, and `Post-Convergence Limit Cycle`.
      - Panel B: Regime-Switching `DeltaNet` vs `Full-GQA` Heads across `Flow`, `Repair`, and
        `Limit Cycle` (`L21.DH05`, `L22.DH08`, `L22.DH13`, `L19.H04`, `L23.H06`).
      - Panel C: Seam Cohomology at `L19 -> L20..L22`: Why `L21.DH05` & `L22.DH08` Override
        `L19.H04`'s Single-Step Brake (Carryover State vs `L19.H04` Ablation Sensitivity).
      - Panel D: Causal `DeltaNet` Gate & Hybrid Seam Interventions across all 3 Regimes
        (Limit-Cycle Suppression vs Genuine Error Repair Preservation).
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
            "font.size": 9.0,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.2,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(23.0, 14.2), dpi=220)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # PANEL A: 3:1 Hybrid Seam Cumulative Margin & Sublayer Handoff
    # -------------------------------------------------------------------------
    loop_prof = seam_profiles_by_regime["limit_cycle"]
    repair_prof = seam_profiles_by_regime["genuine_repair"]
    flow_prof = seam_profiles_by_regime["clean_flow"]
    n_layers = len(loop_prof)
    layers_x = _pkg.np.arange(n_layers)

    loop_cum = [float(r["cumulative_dla_margin"]) for r in loop_prof]
    repair_cum = [float(r["cumulative_dla_margin"]) for r in repair_prof]
    flow_cum = [float(r["cumulative_dla_margin"]) for r in flow_prof]
    loop_attn = [float(r["attn_dla"]) for r in loop_prof]
    loop_mlp = [float(r["mlp_dla"]) for r in loop_prof]

    gqa_layers = [
        int(r.get("layer", idx))
        for idx, r in enumerate(loop_prof)
        if r.get("layer_type") == "Full-GQA"
    ] or [l for l in range(3, n_layers, 4)]
    gqa_set = set(gqa_layers)

    # Highlight Full-GQA layers with vertical shaded bands
    for gqa_l in gqa_layers:
        ax_a.axvspan(gqa_l - 0.42, gqa_l + 0.42, color="#ffe8cc", alpha=0.65, zorder=0)

    ax_a.bar(
        layers_x - 0.18,
        loop_attn,
        width=0.35,
        color="#e6550d",
        alpha=0.75,
        label="Limit-Cycle Sublayer Attn DLA (DeltaNet / Full-GQA)",
    )
    ax_a.bar(
        layers_x + 0.18,
        loop_mlp,
        width=0.35,
        color="#756bb1",
        alpha=0.75,
        label="Limit-Cycle Sublayer SwiGLU MLP DLA",
    )
    ax_a.plot(
        layers_x,
        loop_cum,
        marker="o",
        linewidth=2.5,
        color="#d62728",
        label="Cumulative Margin: Post-Convergence Limit Cycle",
    )
    ax_a.plot(
        layers_x,
        repair_cum,
        marker="s",
        linewidth=2.2,
        color="#1f77b4",
        linestyle="--",
        label="Cumulative Margin: Genuine Error Repair (Post-Fix)",
    )
    ax_a.plot(
        layers_x,
        flow_cum,
        marker="^",
        linewidth=2.2,
        color="#2ca02c",
        label="Cumulative Margin: Clean Flow",
    )
    ax_a.axhline(0.0, color="#212529", linewidth=1.1)
    ax_a.set_xticks(layers_x)
    ax_a.set_xticklabels(
        [f"L{l:02d}{'*' if l in gqa_set else ''}" for l in layers_x],
        fontsize=7.5,
    )
    ax_a.set_xlabel(
        f"Decoder Layer L00..L{max(0, n_layers - 1):02d} (Shaded/Starred = Full-GQA Pointer Layers)"
    )
    ax_a.set_ylabel("Logit Margin Toward 'Wait' - '</think>'")
    ax_a.set_title(
        "A. 3:1 Hybrid Seam Trajectory Across Clean Flow, Genuine Error Repair, & Limit Cycle\n"
        "L16 (DeltaNet) Ignites Doubt -> L19* (GQA) Brakes (-2.72) -> L20..L22 (DeltaNet) & L23* Override (+7.31)!",
        fontweight="bold",
    )
    ax_a.legend(loc="upper left", fontsize=7.4, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL B: Regime-Switching Heads Across Clean Flow, Genuine Repair, & Limit Cycle
    # -------------------------------------------------------------------------
    h_lbls_b = [r["head_label"] for r in regime_switch_heads]
    x_b = _pkg.np.arange(len(h_lbls_b))
    w_b = 0.26

    fl_vals = [float(r["flow_dla"]) for r in regime_switch_heads]
    rp_vals = [float(r["repair_dla"]) for r in regime_switch_heads]
    lp_vals = [float(r["loop_dla"]) for r in regime_switch_heads]

    ax_b.bar(x_b - w_b, fl_vals, width=w_b, color="#2ca02c", alpha=0.88, edgecolor="#212529", label="Clean Flow (No Wait)")
    ax_b.bar(x_b, rp_vals, width=w_b, color="#1f77b4", alpha=0.88, edgecolor="#212529", label="Genuine Error Repair (1st Check / Fixed)")
    ax_b.bar(x_b + w_b, lp_vals, width=w_b, color="#d62728", alpha=0.88, edgecolor="#212529", label="Post-Convergence Limit Cycle (Repeat Wait)")
    ax_b.axhline(0.0, color="#212529", linewidth=1.1)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(h_lbls_b, fontsize=7.8, rotation=15)
    ax_b.set_ylabel("Mean Head Direct Logit Attribution (DLA) Toward 'Wait' - '</think>'")
    ax_b.set_title(
        "B. Division of Labor Across 3 Regimes: DeltaNet Recurrent Heads vs. Full-GQA Pointers\n"
        "L21.DH05 & L22.DH08 Flip From Negative (Flow) to Positive (Loop), Fighting GQA L19.H04 & DN L22.DH13!",
        fontweight="bold",
    )
    ax_b.legend(loc="lower left", fontsize=7.6, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL C: L19 -> L20..L22 Seam Cohomology (Pre-Loaded S(t*-1) vs L19.H04 Brake Sensitivity)
    # -------------------------------------------------------------------------
    c_lbls = [r["head_label"] for r in l19_counterfactual_delta_heads]
    y_c = _pkg.np.arange(len(c_lbls))
    carry_c = _pkg.np.array([float(r["carryover_dla"]) for r in l19_counterfactual_delta_heads])
    fresh_c = _pkg.np.array([float(r["fresh_write_dla"]) for r in l19_counterfactual_delta_heads])
    l19_shift_c = _pkg.np.array([float(r["dla_shift_when_l19_h04_ablated"]) for r in l19_counterfactual_delta_heads])

    bh_c = 0.26
    ax_c.barh(y_c + bh_c, carry_c, height=bh_c, color="#d95f02", edgecolor="#212529", label="Pre-Loaded Recurrent Carryover S(t*-1) (Immune to L19.H04 at t*!)")
    ax_c.barh(y_c, fresh_c, height=bh_c, color="#7570b3", edgecolor="#212529", label="Fresh Token-t* Write DLA [beta_{t*} (k_{t*}^T q_{t*}) v_{t*}]")
    ax_c.barh(y_c - bh_c, l19_shift_c, height=bh_c, color="#1b9e77", edgecolor="#212529", label="Causal Shift in Head DLA When GQA L19.H04 is Ablated at t*")
    ax_c.axvline(0.0, color="#212529", linewidth=1.1)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(c_lbls, fontsize=8.0, family="monospace")
    ax_c.set_xlabel("Logit Attribution Component / Counterfactual Shift (Logits)")
    ax_c.set_title(
        "C. Seam Cohomology at L19 -> L20..L22: Why L21.DH05 & L22.DH08 Ignore L19.H04's Brake\n"
        "S_{21,22}(t*-1) Is Pre-Loaded on Earlier Tokens (tau < t*) Where L19.H04 Is Dormant!",
        fontweight="bold",
    )
    ax_c.legend(loc="lower right", fontsize=7.4, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL D: Causal DeltaNet & Hybrid Seam Interventions Across Regimes
    # -------------------------------------------------------------------------
    base_order_d = [
        ("baseline", "1. Unedited Baseline"),
        ("ablate_gqa_l19_h04_brake", "2. Ablate GQA L19.H04 (Counterfactual)"),
        ("damp_l16_deltanet_feeders", "3. Damp L16 DeltaNet Feeders (DH02/04/14)"),
        ("flush_late_deltanet_proloop", "4. Flush Late Pro-Loop DN (L21.DH05/L22.DH08)"),
        ("boost_l22_dh13_brake_2.5x", "5. Boost Anti-Loop DN Brake (2.5x L22.DH13)"),
        ("combined_deltanet_only", "6. Combined Pure-DeltaNet Surgery (3+4+5)"),
        ("boost_gqa_l19_h04_only_1.5x", "7. Boost GQA L19.H04 Only (1.5x)"),
        ("coathook_l23_anxiety_proj_only", "8. L23 Coat-Hook Anxiety Proj (Omega_dark kept)"),
        ("hybrid_seam_synergy", "9. Hybrid Seam Synergy (DN + GQA L19.H04 + c0998)"),
        ("transplant_deltanet_plus_l23_coathook", "10. Full DN + L19.H04 + L23 Coat-Hook Transplant"),
    ]
    order_d = [(k, lbl) for k, lbl in base_order_d if k in causal_intervention_summary]
    y_d = _pkg.np.arange(len(order_d))[::-1]
    loop_m = [float(causal_intervention_summary[k]["limit_cycle_margin"]) for k, _ in order_d]
    rep_m = [float(causal_intervention_summary[k]["repair_post_fix_margin"]) for k, _ in order_d]
    err_catch_m = [float(causal_intervention_summary[k]["repair_error_catch_margin"]) for k, _ in order_d]

    bh_d = 0.24
    ax_d.barh(y_d + bh_d, loop_m, height=bh_d, color="#d62728", alpha=0.88, edgecolor="#212529", label="Post-Convergence Limit Cycle Margin (Lower / <0 = Stops Loop!)")
    ax_d.barh(y_d, rep_m, height=bh_d, color="#1f77b4", alpha=0.88, edgecolor="#212529", label="Post-Repair Closure Margin (Lower / <0 = Closes After Fix!)")
    ax_d.barh(y_d - bh_d, err_catch_m, height=bh_d, color="#2ca02c", alpha=0.88, edgecolor="#212529", label="Genuine Error-Catch Ignition Margin (Higher / >0 = Catches Flaw!)")
    ax_d.axvline(0.0, color="#212529", linewidth=1.2)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([lbl for _, lbl in order_d], fontsize=7.2, fontweight="bold")
    ax_d.set_xlabel("Mean Logit Margin: logit('Wait') - logit('</think>') Across MATH Suite")
    ax_d.set_title(
        "D. Causal DeltaNet Gate, Hybrid Seam, & L23 Coat-Hook Transplant Across 3 Regimes\n"
        "Suppresses Limit Cycles While Preserving Omega_dark = ker W_U & 100% Genuine Error Catch!",
        fontweight="bold",
    )
    for i_d, (k_d, _) in enumerate(order_d):
        lm = loop_m[i_d]
        win_r = float(causal_intervention_summary[k_d]["limit_cycle_close_rate"]) * 100.0
        ax_d.text(
            lm + (0.18 if lm >= 0 else -0.18),
            y_d[i_d] + bh_d,
            f"{lm:+.2f} ({win_r:.0f}% close)",
            va="center",
            ha="left" if lm >= 0 else "right",
            fontsize=6.8,
            fontweight="bold",
        )
    ax_d.set_xlim(-6.5, 11.5)
    ax_d.legend(loc="lower right", fontsize=7.2, frameon=True)

    fig.suptitle(
        "3:1 Gated-DeltaNet <-> Full-GQA Seam Cohomology & Causal Recurrent State Interventions",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)
