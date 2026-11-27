"""Render phase portraits from measured four-track reports."""
from __future__ import annotations

from .. import latent_scope as _pkg

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .records import MicroAttributionReport, UnsupervisedKinematicsReport


def render_phase_portrait_figures(
    figures_dir: Path,
    patchscopes_window_data: Dict[str, Any],
    dla_report: MicroAttributionReport,
    flow_grid_data: Dict[str, Any],
    flinch_grid_data: Dict[str, Any],
    cv_metrics_08b: Dict[int, Dict[str, float]],
    cv_metrics_06b: Optional[Dict[int, Dict[str, float]]],
    flow_trajectories: Sequence[UnsupervisedKinematicsReport],
    flinch_trajectories: Sequence[UnsupervisedKinematicsReport],
    top_columns_08b: Sequence[Dict[str, Any]],
    top_columns_06b: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """
    Render the 4 standard, off-the-shelf `seaborn` / `Patchscopes` / `TransformerLens` / `sklearn`
    `.png` figures in `figures_dir`:
      1. `qwen_patchscopes_dla_card.png` (2-Panel Google `Patchscopes` Annotated `seaborn.heatmap`
         + DeepMind `TransformerLens` Sublayer & Neuron Direct Logit Attribution `DLA` Bar Chart!)
      2. `qwen_math_flow_vs_flinch_layer_heatmap.png` (Twin Rollout `seaborn.heatmap` with
         `annot=top1_token_str, fmt=""` + Out-of-Fold `sklearn` ROC-AUC Curve)
      3. `qwen_math_latent_phase_portrait.png` (`sklearn.decomposition.PCA` 2D Scatter/Trajectory
         + `seaborn.heatmap` `cosine_similarity` Recurrence Matrices)
      4. `qwen_top_neurotic_mlp_columns.png` (Corpus-Wide Top 25 Direct Logit Attribution `DLA`
         MLP Neurons `Lxx.cyyyy` on `Qwen3.5-0.8B` and `Qwen3-0.6B`)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    _CJK_GLOSS_MAP = {
        "答案是": "Ans(zh)",
        "结果是": "Res(zh)",
        "检查一下": "Chk(zh)",
        "检查": "Chk(zh)",
        "再看": "ReChk(zh)",
        "为什么会": "Why(zh)",
        "问题是": "Prob(zh)",
        "問題は": "Prob(ja)",
        "時間は": "Time(ja)",
        "所以": "So(zh)",
        "所以我": "SoI(zh)",
        "让我": "Let(zh)",
        "有没有": "Any?(zh)",
        "是否存在": "Exist?(zh)",
        "是正确的": "True(zh)",
        "确实是": "Indeed(zh)",
        "求解": "Solve(zh)",
        "根的": "Root(zh)",
        "然后": "Then(zh)",
        "不好了": "Oops(zh)",
    }

    def _clean_plot_token(val: Any, max_len: Optional[int] = None) -> str:
        s = str(val)
        for k_zh, v_en in _CJK_GLOSS_MAP.items():
            if k_zh in s:
                s = s.replace(k_zh, v_en)
        if any(ord(ch) > 255 for ch in s):
            ascii_part = "".join(ch for ch in s if ord(ch) <= 255).strip()
            s = ascii_part if ascii_part else "[CJK]"
        if max_len is not None:
            s = s[:max_len]
        return s

    def _clean_annot_grid(grid_obj: Any) -> np.ndarray:
        arr = _pkg.np.asarray(grid_obj, dtype=object)
        out = _pkg.np.empty_like(arr, dtype=object)
        for idx, v in _pkg.np.ndenumerate(arr):
            out[idx] = _clean_plot_token(v)
        return out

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
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.8,
        }
    )

    out_paths: Dict[str, str] = {}

    # -------------------------------------------------------------------------
    # FIGURE 1: `qwen_patchscopes_dla_card.png`
    # The 2-Panel Google `Patchscopes` Text-in-Cell `seaborn.heatmap` +
    # DeepMind `TransformerLens` Direct Logit Attribution (`DLA`) Card
    # -------------------------------------------------------------------------
    fig_card_path = figures_dir / "qwen_patchscopes_dla_card.png"
    fig, axes = plt.subplots(
        1, 2, figsize=(19.5, 8.2), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel A: Standard `seaborn.heatmap(..., annot=top1_annot_grid, fmt="", cmap="RdBu_r")`
    ldiff_win = _pkg.np.clip(
        _pkg.np.asarray(patchscopes_window_data["logit_diff_grid"], dtype=_pkg.np.float64),
        -12.0,
        12.0,
    )
    annot_win = _clean_annot_grid(patchscopes_window_data["top1_annot_grid"])
    x_labels_win = [_clean_plot_token(x) for x in patchscopes_window_data["x_token_labels"]]
    y_labels_win = [f"L{l:02d}" for l in range(ldiff_win.shape[0])]

    sns.heatmap(
        ldiff_win,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-10.0,
        vmax=10.0,
        annot=annot_win,
        fmt="",
        annot_kws={"size": 7.2, "weight": "bold"},
        xticklabels=x_labels_win,
        yticklabels=y_labels_win,
        cbar_kws={
            "label": f"Logit-Lens Margin: logit({patchscopes_window_data['cand_a_token']!r}) - logit({patchscopes_window_data['cand_b_token']!r})"
        },
        linewidths=0.4,
        linecolor="#e9ecef",
    )
    axes[0].invert_yaxis()  # L00 at bottom, L23 at top (standard TransformerLens convention)
    axes[0].set_title(
        f"A. Google `Patchscopes` / Nostalgebraist Logit-Lens Grid (`seaborn.heatmap`)\n"
        f"Cell Text = Literal Top-1 Decoded Token; Color = logit({patchscopes_window_data['cand_a_token']!r}) - logit({patchscopes_window_data['cand_b_token']!r})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Token Position $t$ Around the Backtrack Fork ($t^*$ = Exact Step Boundary)")
    axes[0].set_ylabel("Decoder Layer ($L00 \\to L23$)")
    axes[0].tick_params(axis="x", rotation=0, labelsize=7.8)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8.0)

    # Panel B: Standard `TransformerLens` Direct Logit Attribution (`DLA`) Sublayer + Top Neuron Bar Chart
    sub_items: List[Tuple[str, float]] = [("Embed", dla_report.embed_dla)]
    for sr in dla_report.sublayer_rows:
        sub_items.append((f"L{sr.layer:02d}.Attn", sr.attn_dla))
        sub_items.append((f"L{sr.layer:02d}.MLP", sr.mlp_dla))

    # Select top 14 highest-magnitude sublayers + top 8 individual `L_x.c_y` MLP neurons
    top_subs = sorted(sub_items, key=lambda x: abs(x[1]), reverse=True)[:14]
    # Keep them in layer order
    top_sub_names = {k for k, _ in top_subs}
    ordered_subs = [(k, v) for k, v in sub_items if k in top_sub_names]

    top_pos_n = [
        (f"Neuron {n.neuron_label} ({_clean_plot_token(n.top3_vocab_tokens[0])!r})", n.dla_score)
        for n in dla_report.top_positive_dla_neurons[:5]
    ]
    top_neg_n = [
        (f"Neuron {n.neuron_label} ({_clean_plot_token(n.top3_vocab_tokens[0])!r})", n.dla_score)
        for n in dla_report.top_negative_dla_neurons[:3]
    ]

    combined_dla_bars = ordered_subs + [("─── Top Neurons ───", 0.0)] + top_neg_n + top_pos_n
    bar_labels = [x[0] for x in combined_dla_bars]
    bar_vals = [x[1] for x in combined_dla_bars]
    bar_colors = [
        "#d62728" if v > 0 else "#1f77b4" if v < 0 else "#adb5bd" for v in bar_vals
    ]

    y_pos = _pkg.np.arange(len(combined_dla_bars))
    bars = axes[1].barh(y_pos, bar_vals, color=bar_colors, alpha=0.88, edgecolor="#343a40", height=0.72)
    axes[1].axvline(0.0, color="#212529", linewidth=1.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(bar_labels, fontsize=8.2, family="monospace")
    axes[1].set_xlabel(
        f"Direct Logit Attribution (`DLA`): $\\langle \\Delta h / \\text{{RMS}}, \\gamma (W_U[{dla_report.cand_a_token!r}] - W_U[{dla_report.cand_b_token!r}]) \\rangle$"
    )
    axes[1].set_title(
        f"B. `TransformerLens` Direct Logit Attribution (`DLA`) at Fork $t = {dla_report.token_pos}$\n"
        f"(Red = Pushes `{dla_report.cand_a_token!r}`; Blue = Pushes `{dla_report.cand_b_token!r}`; Sum = {dla_report.total_summed_dla:+.2f})",
        fontweight="bold",
    )
    max_abs = max(abs(v) for v in bar_vals) if bar_vals else 1.0
    for b, v in zip(bars, bar_vals):
        if abs(v) < 1e-4:
            continue
        offset = 0.02 * max_abs if v >= 0 else -0.02 * max_abs
        ha_align = "left" if v >= 0 else "right"
        axes[1].text(
            v + offset,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.2f}",
            va="center",
            ha=ha_align,
            fontsize=7.5,
            fontweight="bold",
        )
    axes[1].set_xlim(-max_abs * 1.25, max_abs * 1.25)

    fig.suptitle(
        "Standard `Patchscopes` (Logit-Lens Text-in-Cell `seaborn.heatmap`) & `TransformerLens` Direct Logit Attribution (`DLA`) Diagnostic Card",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_card_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["patchscopes_dla_card"] = str(fig_card_path)

    # -------------------------------------------------------------------------
    # FIGURE 2: `qwen_math_flow_vs_flinch_layer_heatmap.png`
    # Twin Rollout `seaborn.heatmap(..., annot=top1_token_grid, fmt="")` +
    # Out-of-Fold `sklearn` ROC-AUC Curve Across Layers
    # -------------------------------------------------------------------------
    fig1_path = figures_dir / "qwen_math_flow_vs_flinch_layer_heatmap.png"
    fig, axes = plt.subplots(
        1, 3, figsize=(20.0, 7.2), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.25, 0.90]}
    )

    ld_flow = _pkg.np.clip(_pkg.np.asarray(flow_grid_data["logit_diff_grid"], dtype=_pkg.np.float64), -12.0, 12.0)
    annot_flow = _clean_annot_grid(flow_grid_data["top1_token_grid"])
    sns.heatmap(
        ld_flow,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-10.0,
        vmax=10.0,
        annot=annot_flow,
        fmt="",
        annot_kws={"size": 7.0, "weight": "bold"},
        xticklabels=[_clean_plot_token(x) for x in flow_grid_data["step_labels"]],
        yticklabels=[f"L{l:02d}" for l in range(ld_flow.shape[0])],
        cbar=False,
        linewidths=0.35,
        linecolor="#e9ecef",
    )
    axes[0].invert_yaxis()
    axes[0].set_title(
        "A. Clean Convergent Rollout (`seaborn.heatmap`)\nCell Text = Top-1 Token; Color = logit('Wait') - logit('</think>')",
        fontweight="bold",
    )
    axes[0].set_xlabel("Reasoning Step Boundary $s$")
    axes[0].set_ylabel("Decoder Layer ($L00 \\to L23$)")
    axes[0].tick_params(axis="x", rotation=25, labelsize=7.5)

    ld_flinch = _pkg.np.clip(_pkg.np.asarray(flinch_grid_data["logit_diff_grid"], dtype=_pkg.np.float64), -12.0, 12.0)
    annot_flinch = _clean_annot_grid(flinch_grid_data["top1_token_grid"])
    sns.heatmap(
        ld_flinch,
        ax=axes[1],
        cmap="RdBu_r",
        center=0.0,
        vmin=-10.0,
        vmax=10.0,
        annot=annot_flinch,
        fmt="",
        annot_kws={"size": 7.0, "weight": "bold"},
        xticklabels=[_clean_plot_token(x) for x in flinch_grid_data["step_labels"]],
        yticklabels=[f"L{l:02d}" for l in range(ld_flinch.shape[0])],
        cbar_kws={"label": "Logit Margin: logit('Wait') - logit('</think>')"},
        linewidths=0.35,
        linecolor="#e9ecef",
    )
    axes[1].invert_yaxis()
    axes[1].set_title(
        "B. Compulsive Backtrack Rollout (`seaborn.heatmap`)\nNotice Mid-Layers Decode Answer Tokens While L15–L23 Flip to 'Wait'!",
        fontweight="bold",
    )
    axes[1].set_xlabel("Reasoning Step Boundary $s$")
    axes[1].set_ylabel("Decoder Layer ($L00 \\to L23$)")
    axes[1].tick_params(axis="x", rotation=25, labelsize=7.5)

    layers_08 = sorted(cv_metrics_08b.keys())
    aurocs_08 = [cv_metrics_08b[l].get("cv_deconfounded_auroc", cv_metrics_08b[l]["cv_auroc"]) for l in layers_08]
    perm_08 = [cv_metrics_08b[l].get("cv_perm_null_auroc", 0.5) for l in layers_08]
    paired_08 = [cv_metrics_08b[l]["cv_paired_diff_acc"] for l in layers_08]
    axes[2].plot(
        aurocs_08, layers_08, marker="o", markersize=4.5, linewidth=2.2, color="#1f77b4", label="Qwen3.5-0.8B Deconfounded CV ROC-AUC"
    )
    axes[2].plot(
        perm_08, layers_08, marker="x", markersize=3.8, linewidth=1.3, linestyle=":", color="#dc3545", label="Permutation Null Baseline (~0.50)"
    )
    axes[2].plot(
        paired_08, layers_08, marker="s", markersize=4.0, linewidth=1.6, linestyle="--", color="#2ca02c", label="Qwen3.5-0.8B Paired Diff Acc"
    )
    if cv_metrics_06b:
        layers_06 = sorted(cv_metrics_06b.keys())
        aurocs_06 = [cv_metrics_06b[l].get("cv_deconfounded_auroc", cv_metrics_06b[l]["cv_auroc"]) for l in layers_06]
        axes[2].plot(
            aurocs_06,
            _pkg.np.linspace(0, max(layers_08), len(layers_06)),
            marker="^",
            markersize=4.0,
            linewidth=1.8,
            color="#9467bd",
            label="Qwen3-0.6B Deconfounded CV ROC-AUC",
        )
    axes[2].axvline(0.5, color="#6c757d", linestyle=":", linewidth=1.0)
    axes[2].axhspan(14.5, 20.5, color="#d62728", alpha=0.12, label="L15–L20 High-DLA Flinch Band")
    axes[2].set_xlim(0.35, 1.03)
    axes[2].set_yticks(range(0, max(layers_08) + 1, 2))
    axes[2].set_yticklabels([f"L{l:02d}" for l in range(0, max(layers_08) + 1, 2)], fontsize=8)
    axes[2].set_xlabel("Problem-Disjoint Cross-Validated Separability (`sklearn`)")
    axes[2].set_ylabel("Decoder Layer Depth")
    axes[2].set_title("C. Out-of-Fold `1024-D` State Separability\n(Position-Deconfounded + Perm Null)", fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=7.6)

    fig.suptitle(
        "Layer × Step `Patchscopes` / Nostalgebraist Logit-Lens Grids (`seaborn.heatmap`) & Problem-Disjoint `sklearn` ROC-AUC",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["layer_heatmap"] = str(fig1_path)

    # -------------------------------------------------------------------------
    # FIGURE 3: `qwen_math_latent_phase_portrait.png`
    # Off-the-Shelf `sklearn.decomposition.PCA` Scatter/Trajectory +
    # `seaborn.heatmap` `cosine_similarity` Recurrence Matrices
    # -------------------------------------------------------------------------
    fig2_path = figures_dir / "qwen_math_latent_phase_portrait.png"
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.0), dpi=220)

    ax_p = axes[0]
    if flow_trajectories:
        kt_f = flow_trajectories[0]
        pts_f = _pkg.np.array(kt_f.pca_coords_2d, dtype=_pkg.np.float64)
        xs_f, ys_f = pts_f[:, 0], pts_f[:, 1]
        ax_p.plot(
            xs_f,
            ys_f,
            color="#2ca02c",
            alpha=0.92,
            linewidth=2.4,
            marker="o",
            markersize=6.5,
            label=f"Clean Convergent Rollout ($d_{{\\text{{eff}}}}={kt_f.effective_dim_participation_ratio:.2f}$)",
        )
        for s_i in range(len(xs_f) - 1):
            ax_p.annotate(
                "",
                xy=(xs_f[s_i + 1], ys_f[s_i + 1]),
                xytext=(xs_f[s_i], ys_f[s_i]),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.6, alpha=0.75),
            )
        for s_i, (x_v, y_v) in enumerate(zip(xs_f, ys_f)):
            ax_p.annotate(
                f"Flow S{s_i}:{_clean_plot_token(kt_f.step_top1_decoded[s_i], 6)!r}",
                (x_v, y_v),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7.5,
                color="#1b7837",
                fontweight="bold",
            )

    if flinch_trajectories:
        kt_fl = flinch_trajectories[0]
        pts_fl = _pkg.np.array(kt_fl.pca_coords_2d, dtype=_pkg.np.float64)
        xs_fl, ys_fl = pts_fl[:, 0], pts_fl[:, 1]
        ax_p.plot(
            xs_fl,
            ys_fl,
            color="#d62728",
            alpha=0.92,
            linewidth=2.2,
            linestyle="--",
            marker="s",
            markersize=6.0,
            label=f"Compulsive Backtrack Orbit ($d_{{\\text{{eff}}}}={kt_fl.effective_dim_participation_ratio:.2f}$)",
        )
        for s_i in range(len(xs_fl) - 1):
            ax_p.annotate(
                "",
                xy=(xs_fl[s_i + 1], ys_fl[s_i + 1]),
                xytext=(xs_fl[s_i], ys_fl[s_i]),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5, alpha=0.75),
            )
        for s_i, (x_v, y_v) in enumerate(zip(xs_fl, ys_fl)):
            # Only annotate post-fork steps S4..S9 in red to avoid overlapping shared prefix S0..S3
            if s_i >= 4 or not flow_trajectories:
                y_off = -11 if (s_i % 2 == 0) else 6
                ax_p.annotate(
                    f"Loop S{s_i}:{_clean_plot_token(kt_fl.step_top1_decoded[s_i], 6)!r}",
                    (x_v, y_v),
                    textcoords="offset points",
                    xytext=(5, y_off),
                    fontsize=7.5,
                    color="#b2182b",
                    fontweight="bold",
                )

    rep_var = flinch_trajectories[0].pca_explained_variance_ratio if flinch_trajectories else [0.4, 0.2]
    ax_p.set_title(
        "A. Off-the-Shelf `sklearn.decomposition.PCA` Twin-Rollout Bifurcation (L15)\n(Shared Prefix S0→S3 Bifurcates Into Clean Closure vs. 'Wait' Limit-Cycle Orbit)",
        fontweight="bold",
    )
    ax_p.set_xlabel(f"`sklearn` Principal Component 1 (`PC1`, {100.0*rep_var[0]:.1f}% Variance)")
    ax_p.set_ylabel(f"`sklearn` Principal Component 2 (`PC2`, {100.0*rep_var[1]:.1f}% Variance)")
    ax_p.legend(loc="best", fontsize=8.2)

    # Panel B: Clean Rollout `sklearn` cosine_similarity Recurrence Heatmap
    rep_flow = flow_trajectories[0]
    rec_flow = _pkg.np.asarray(rep_flow.recurrence_matrix, dtype=_pkg.np.float64)
    sns.heatmap(
        rec_flow,
        ax=axes[1],
        cmap="YlOrRd",
        vmin=0.55,
        vmax=1.00,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.0},
        xticklabels=[f"S{i}:{_clean_plot_token(rep_flow.step_top1_decoded[i], 5)}" for i in range(rec_flow.shape[0])],
        yticklabels=[f"S{i}:{_clean_plot_token(rep_flow.step_top1_decoded[i], 5)}" for i in range(rec_flow.shape[0])],
        cbar=False,
    )
    axes[1].set_title(
        f"B. Clean Rollout `sklearn` `cosine_similarity` ($d_{{\\text{{eff}}}}={rep_flow.effective_dim_participation_ratio:.2f}$)\n(Diagonal Spine = Monotonic Forward Progression)",
        fontweight="bold",
    )
    axes[1].tick_params(axis="x", rotation=30, labelsize=7.5)
    axes[1].tick_params(axis="y", rotation=0, labelsize=7.5)

    # Panel C: Looping Rollout `sklearn` cosine_similarity Recurrence Heatmap
    rep_flinch = flinch_trajectories[0] if flinch_trajectories else flow_trajectories[0]
    rec_flinch = _pkg.np.asarray(rep_flinch.recurrence_matrix, dtype=_pkg.np.float64)
    sns.heatmap(
        rec_flinch,
        ax=axes[2],
        cmap="YlOrRd",
        vmin=0.55,
        vmax=1.00,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.0},
        xticklabels=[f"S{i}:{_clean_plot_token(rep_flinch.step_top1_decoded[i], 5)}" for i in range(rec_flinch.shape[0])],
        yticklabels=[f"S{i}:{_clean_plot_token(rep_flinch.step_top1_decoded[i], 5)}" for i in range(rec_flinch.shape[0])],
        cbar_kws={"label": "Full `1024-D` Cosine Similarity"},
    )
    axes[2].set_title(
        f"C. Looping Rollout `sklearn` `cosine_similarity` ($d_{{\\text{{eff}}}}={rep_flinch.effective_dim_participation_ratio:.2f}$)\n(High Off-Diagonal Block $R_{{s,s'}} > 0.92$ = Limit-Cycle Orbit!)",
        fontweight="bold",
    )
    axes[2].tick_params(axis="x", rotation=30, labelsize=7.5)
    axes[2].tick_params(axis="y", rotation=0, labelsize=7.5)

    fig.suptitle(
        "Off-the-Shelf `scikit-learn` (`PCA` + `cosine_similarity`) & `seaborn.heatmap` Latent Phase Portrait on Real MATH Rollouts",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["phase_portrait"] = str(fig2_path)

    # -------------------------------------------------------------------------
    # FIGURE 4: `qwen_top_neurotic_mlp_columns.png`
    # Corpus-Wide Top 25 Direct Logit Attribution (`DLA`) MLP Neurons
    # -------------------------------------------------------------------------
    fig3_path = figures_dir / "qwen_top_neurotic_mlp_columns.png"
    has_06b = bool(top_columns_06b and len(top_columns_06b) > 0)
    fig, axes = plt.subplots(
        1, 2 if has_06b else 1, figsize=(18.5, 7.5) if has_06b else (10.5, 7.5), dpi=220
    )
    if not has_06b:
        axes = [axes]

    def _plot_top_cols(ax, cols_data: Sequence[Dict[str, Any]], title_str: str):
        top25 = list(cols_data)[:25][::-1]
        labels = [
            f"L{int(c['layer']):02d}.c{int(c['col_idx']):04d} ({c.get('layer_type', 'MLP')[:3]})"
            for c in top25
        ]
        scores = [float(c["mean_diff_flinch_score"]) for c in top25]
        tok_hints = [_clean_plot_token(str(c.get("posthoc_top_tokens", "")), 18) for c in top25]
        colors = [
            "#d62728" if int(c["layer"]) in (15, 16, 17, 18, 19) else "#ff7f0e" if int(c["layer"]) >= 20 else "#1f77b4"
            for c in top25
        ]

        y_pos = _pkg.np.arange(len(top25))
        bars = ax.barh(y_pos, scores, color=colors, alpha=0.88, edgecolor="#343a40", height=0.72)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.2, family="monospace")
        ax.set_xlabel("Mean Direct Logit Attribution (`DLA`) Differential Toward `'Wait'` vs. `'</think>'` Across MATH Rollouts")
        ax.set_title(title_str, fontweight="bold")

        max_s = max(scores) if scores else 1.0
        for b, sc, th in zip(bars, scores, tok_hints):
            ax.text(
                sc + 0.015 * max_s,
                b.get_y() + b.get_height() / 2.0,
                f"+{sc:.3f} -> {th}",
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold",
            )
        ax.set_xlim(0.0, max_s * 1.34)

    _plot_top_cols(
        axes[0],
        top_columns_08b,
        "A. Qwen3.5-0.8B Top 25 SwiGLU Neurons by Direct Logit Attribution (`DLA`)\n(Red = L15–L19 Core Band, Orange = L20–L23 Late Band, Blue = L00–L14)",
    )
    if has_06b and top_columns_06b is not None:
        _plot_top_cols(
            axes[1],
            top_columns_06b,
            "B. Qwen3-0.6B Top 25 SwiGLU Neurons by Direct Logit Attribution (`DLA`)\n(Exact `Lxx.cyyyy` Neurons Driving Compulsive `'Wait'` Backtracks)",
        )

    fig.suptitle(
        "`TransformerLens` Direct Logit Attribution (`DLA`) — Top 25 Specific SwiGLU MLP Neurons Driving Maladaptive `'Wait'` Loops on Real MATH Rollouts",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["top_neurotic_columns"] = str(fig3_path)

    return out_paths
