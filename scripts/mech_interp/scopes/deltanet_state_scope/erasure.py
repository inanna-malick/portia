"""Render paired Householder key-erasure cards."""
from __future__ import annotations

from .. import deltanet_state_scope as _pkg

from typing import Any, Dict, List, Tuple


def render_deltanet_householder_erasure_vs_gqa_card(
    out_path: Any,
    r3c_analysis: Dict[str, Any],
    r8a_analysis: Dict[str, Any],
    *,
    r3c_label: str = "R3c Post-SQL-Error (Repair vs Repeat)",
    r8a_label: str = "R8a RepeatedTurn Post-SELECT (WRITE vs READ)",
    subtitle: str | None = None,
) -> str:
    """
    Render Gate-1 Card `fig7_deltanet_householder_erasure_vs_gqa_echo.png`:
      - Panel A: Yang et al. (ICLR 2025) 3-Term `Gated-DeltaNet` State Split
        (`Stale Carryover`, `Householder Key-Erasure`, `Fresh Observation Write`) on `R3c`.
      - Panel B: 3-Term `Gated-DeltaNet` State Split + Hybrid Cumulative Margin on `R8a`.
      - Panel C: Top Individual `DeltaNet` vs `Penultimate & Final Full-GQA` Heads (`L19/L23` or `L27/L31`).
      - Panel D: Exact Additive Wire-Span Attribution (`DeltaNet Adjoint` vs `Penult/Final Full-GQA`).
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(19.0, 11.8), dpi=160, constrained_layout=True)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    def _plot_3term_panel(ax: Any, analysis: Dict[str, Any], title: str) -> None:
        prof = list(analysis.get("layer_seam_profile") or [])
        dn_rows = [r for r in prof if r.get("layer_type") == "DeltaNet"]
        if not dn_rows:
            if not prof:
                ax.text(0.5, 0.5, "No layers present", ha="center", va="center")
                ax.set_title(title, fontweight="bold")
                return
            x = _pkg.np.arange(len(prof))
            w = 0.36
            attn_vals = [float(r.get("attn_dla", 0.0)) for r in prof]
            mlp_vals = [float(r.get("mlp_dla", 0.0)) for r in prof]
            ax.bar(x - w / 2.0, attn_vals, width=w, color="#2c7bb6", alpha=0.90, label="Full-GQA Attention DLA")
            ax.bar(x + w / 2.0, mlp_vals, width=w, color="#d7191c", alpha=0.90, label="SwiGLU MLP DLA")
            ax.axhline(0.0, color="#212529", linewidth=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels([f"L{int(r['layer']):02d}" for r in prof], fontsize=7.2, rotation=30)
            ax.set_ylabel("Pure-GQA Layer DLA")
            pen_l = analysis.get("penult_gqa_layer")
            fin_l = analysis.get("final_gqa_layer")
            margin = float(analysis.get("logit_margin", 0.0))
            ax.set_title(
                f"{title}\nPure-GQA Sublayer Write & Carryover DLA (0 DeltaNet Layers) | Margin={margin:+.2f} | PenultGQA=L{pen_l} FinalGQA=L{fin_l}",
                fontsize=9.2,
                fontweight="bold",
            )
            ax.legend(loc="best", fontsize=7.4)
            ax.grid(axis="y", alpha=0.25)
            return
        x = _pkg.np.arange(len(dn_rows))
        w = 0.26
        pri = [float(r.get("deltanet_prior_carry_dla", 0.0)) for r in dn_rows]
        era = [float(r.get("deltanet_key_erase_dla", 0.0)) for r in dn_rows]
        fre = [float(r.get("deltanet_fresh_write_dla", 0.0)) for r in dn_rows]
        max_err = max((float(r.get("deltanet_conservation_err", 0.0)) for r in dn_rows), default=0.0)

        ax.bar(x - w, pri, width=w, color="#d95f02", alpha=0.90, label="1. Stale Carryover (+alpha S_{t-1}^T q)")
        ax.bar(x, era, width=w, color="#1b9e77", alpha=0.90, label="2. Householder Key-Erasure (-alpha beta (k^T q)(S_{t-1}^T k))")
        ax.bar(x + w, fre, width=w, color="#7570b3", alpha=0.90, label="3. Fresh Write (+beta (k^T q) v)")
        ax.axhline(0.0, color="#212529", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{int(r['layer']):02d}" for r in dn_rows], fontsize=7.5, rotation=30)
        ax.set_ylabel("Layer DLA (Exact 3-Part Sum)")
        pen_l = analysis.get("penult_gqa_layer")
        fin_l = analysis.get("final_gqa_layer")
        margin = float(analysis.get("logit_margin", 0.0))
        ax.set_title(
            f"{title}\nMargin={margin:+.2f} | PenultGQA=L{pen_l} FinalGQA=L{fin_l} | max|err|={max_err:.1e}",
            fontsize=9.6,
            fontweight="bold",
        )
        ax.legend(loc="best", fontsize=7.4)
        ax.grid(axis="y", alpha=0.25)

    _plot_3term_panel(ax_a, r3c_analysis, f"A. {r3c_label}")
    _plot_3term_panel(ax_b, r8a_analysis, f"B. {r8a_label}")

    # Panel C: Top Individual Heads (DeltaNet + Penultimate & Final Full-GQA) on R8a & R3c
    combined_heads: List[Tuple[str, float, str]] = []
    for tag, ana in (("R8a", r8a_analysis), ("R3c", r3c_analysis)):
        pen_l = ana.get("penult_gqa_layer")
        fin_l = ana.get("final_gqa_layer")
        dn_sorted = sorted(
            ana.get("deltanet_heads") or [],
            key=lambda h: abs(float(getattr(h, "total_dla", 0.0))),
            reverse=True,
        )[:4]
        for dh in dn_sorted:
            lbl = (
                f"[{tag}] {dh.head_label} (DN P:{dh.prior_carry_dla:+.2f} "
                f"E:{dh.key_erase_dla:+.2f} F:{dh.fresh_write_dla:+.2f})"
            )
            combined_heads.append((lbl, float(dh.total_dla), "#d95f02"))
        gqa_rel = [
            gh
            for gh in (ana.get("gqa_heads") or [])
            if gh.layer in {pen_l, fin_l}
        ]
        gqa_sorted = sorted(gqa_rel, key=lambda h: abs(float(h.head_dla)), reverse=True)[:4]
        for gh in gqa_sorted:
            role = "FinalGQA" if gh.layer == fin_l else "PenultGQA"
            combined_heads.append(
                (f"[{tag}] {gh.head_label} ({role})", float(gh.head_dla), "#2b83ba")
            )

    if combined_heads:
        combined_heads = combined_heads[::-1]
        yc = _pkg.np.arange(len(combined_heads))
        ax_c.barh(
            yc,
            [v for _, v, _ in combined_heads],
            color=[c for _, _, c in combined_heads],
            alpha=0.88,
            edgecolor="#212529",
        )
        ax_c.axvline(0.0, color="#212529", linewidth=1.0)
        ax_c.set_yticks(yc)
        ax_c.set_yticklabels([lbl for lbl, _, _ in combined_heads], fontsize=7.4, family="monospace")
        ax_c.set_xlabel("Head Direct Logit Attribution (DLA)")
    else:
        ax_c.text(0.5, 0.5, "No head records captured", ha="center", va="center")
    ax_c.set_title(
        "C. Top DeltaNet Recurrent Heads vs. Penultimate & Post-Router Final Full-GQA Heads",
        fontsize=9.6,
        fontweight="bold",
    )
    ax_c.grid(axis="x", alpha=0.25)

    # Panel D: Exact Additive SQL-Agent Wire-Span Attribution Heatmap
    col_order = [
        ("user_prompt", "User Prompt"),
        ("ancestor_turns", "Ancestor Turns"),
        ("prev_sql_or_action", "Prev SQL / Action"),
        ("latest_tool_response", "Latest <tool_response>"),
        ("turn_open_prefix", "Turn-Open Prefix"),
    ]
    row_specs = [
        ("R3c DeltaNet (Adjoint)", (r3c_analysis.get("sql_span_attribution") or {}).get("deltanet_adjoint") or {}),
        (f"R3c Penult GQA (L{r3c_analysis.get('penult_gqa_layer')})", (r3c_analysis.get("sql_span_attribution") or {}).get("penult_gqa") or {}),
        (f"R3c Final GQA (L{r3c_analysis.get('final_gqa_layer')})", (r3c_analysis.get("sql_span_attribution") or {}).get("final_gqa") or {}),
        ("R8a DeltaNet (Adjoint)", (r8a_analysis.get("sql_span_attribution") or {}).get("deltanet_adjoint") or {}),
        (f"R8a Penult GQA (L{r8a_analysis.get('penult_gqa_layer')})", (r8a_analysis.get("sql_span_attribution") or {}).get("penult_gqa") or {}),
        (f"R8a Final GQA (L{r8a_analysis.get('final_gqa_layer')})", (r8a_analysis.get("sql_span_attribution") or {}).get("final_gqa") or {}),
    ]
    mat_d = _pkg.np.zeros((len(row_specs), len(col_order)), dtype=_pkg.np.float64)
    annot_d = _pkg.np.empty(mat_d.shape, dtype=object)
    for r_i, (_, span_map) in enumerate(row_specs):
        for c_i, (k_col, _) in enumerate(col_order):
            val = float(span_map.get(k_col, 0.0))
            mat_d[r_i, c_i] = val
            annot_d[r_i, c_i] = f"{val:+.2f}"

    vmax_d = max(float(_pkg.np.max(_pkg.np.abs(mat_d))), 0.5)
    sns.heatmap(
        mat_d,
        ax=ax_d,
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax_d,
        vmax=vmax_d,
        annot=annot_d,
        fmt="",
        annot_kws={"size": 7.8, "weight": "bold"},
        xticklabels=[lbl for _, lbl in col_order],
        yticklabels=[lbl for lbl, _ in row_specs],
        cbar_kws={"label": "Exact Source-Span DLA Sum"},
        linewidths=0.4,
    )
    ax_d.tick_params(axis="x", rotation=18, labelsize=8.0)
    ax_d.tick_params(axis="y", rotation=0, labelsize=8.0)
    ax_d.set_title(
        "D. Exact Wire-Span Origin: DeltaNet Adjoint Recurrence vs. Penult/Final Full-GQA Pointers",
        fontsize=9.6,
        fontweight="bold",
    )

    fig.suptitle(
        "Hybrid Gated-DeltaNet Householder Key-Erasure vs. Penultimate/Final Full-GQA Conformity Echo"
        + ("\n" + subtitle if subtitle else ""),
        fontsize=12.2,
        fontweight="bold",
    )
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    return str(out_p)
