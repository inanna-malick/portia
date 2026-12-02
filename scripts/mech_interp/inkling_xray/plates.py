"""Matplotlib renderer producing the `4`-card `(48 Visits x Token)` `.png` X-ray suite with
skeleton-true `Coda-Lens` (`30 * tanh(z/30)`), `mid_knew_late_overwrote` badges, `FirstUnforcedLocus`,
`4`-channel `MessageGate` (`[3, T, 4]` + `beta_3`), Per-Head Global-GQA (`8 Visits x H Heads`)
Source-Span `DLA_src` + 2-Hop `SoftcappedSwiGLU` Receptor (`Card 3`), and `5`-Tower `BlockAttnRes`
+ `L23` Post-Sink Clause Attention (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .provenance import CaptureIdentity, write_summary
from .lenses import (
    compute_block_attn_res_and_sink_lens,
    compute_loop_visit_drift_and_message_gate_lens,
    compute_moe_router_jaccard_and_atp_lens,
    compute_patchscopes_and_dla_lens,
)
from .sidecar_schema import Visit48SidecarBundle, load_visit48_sidecar


@dataclass(frozen=True, slots=True)
class Visit48XRayPlates:
    card1_patchscopes_dla_png: Path
    card2_loop_drift_gate_png: Path
    card3_moe_jaccard_atp_png: Path
    card4_block_attnres_sink_png: Path

    def as_list(self) -> list[Path]:
        return [
            self.card1_patchscopes_dla_png,
            self.card2_loop_drift_gate_png,
            self.card3_moe_jaccard_atp_png,
            self.card4_block_attnres_sink_png,
        ]


def _draw_loop_boundaries(ax: Any, visit_steps: tuple[int, ...]) -> None:
    step_to_y = {s: i for i, s in enumerate(visit_steps)}
    for boundary_step in (5, 17, 29, 41):
        if boundary_step in step_to_y and (boundary_step + 1) in step_to_y:
            ax.axhline(step_to_y[boundary_step] + 0.5, color="#ffffff", linestyle="--", linewidth=0.75, alpha=0.7)


def render_visit48_four_card_suite(
    bundle: Visit48SidecarBundle | Path | str,
    output_dir: Path | str,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | Path | str | None = None,
    sibling_fail_sidecar: Visit48SidecarBundle | Path | str | None = None,
    skeleton_path: Path | str | None = None,
    episode_id: str | None = None,
    turn_id: int | None = None,
    anchor_ids: Sequence[int] | None = None,
    source_identity: CaptureIdentity | None = None,
    relocation: str | None = None,
    counterfactual: str | None = None,
    grammar_spec: dict[str, Any] | str | None = None,
    ll_tokenizer: Any | None = None,
) -> Visit48XRayPlates:
    """Render all 4 `(48 Visits x Token)` `.png` plates into `output_dir`."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["text.parse_math"] = False
    import matplotlib.pyplot as plt
    import numpy as np

    loaded = (
        load_visit48_sidecar(
            bundle,
            anchor_ids=anchor_ids,
            episode_id=episode_id,
            turn_id=turn_id,
            skeleton_path=skeleton_path,
        )
        if isinstance(bundle, (Path, str))
        else bundle
    )
    sib_arg = sibling_fail_bundle if sibling_fail_bundle is not None else sibling_fail_sidecar
    sib_loaded = (
        load_visit48_sidecar(sib_arg, skeleton_path=skeleton_path)
        if isinstance(sib_arg, (Path, str))
        else sib_arg
    )

    measured = CaptureIdentity.read(loaded.metadata)
    source = source_identity or measured
    _, comparison = source.bind(measured, relocation, counterfactual)
    header = comparison["plot_header"]
    if sib_loaded is not None:
        sibling_source = CaptureIdentity.read(sib_loaded.metadata)
        if sibling_source.digest != measured.digest:
            raise ValueError("sibling sidecars use different cartridge weights")
        sibling_source.bind(sibling_source)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    l1 = compute_patchscopes_and_dla_lens(
        loaded,
        sibling_fail_bundle=sib_loaded,
        grammar_spec=grammar_spec,
        ll_tokenizer=ll_tokenizer,
    )
    l2 = compute_loop_visit_drift_and_message_gate_lens(loaded)
    l3 = compute_moe_router_jaccard_and_atp_lens(
        loaded,
        sibling_fail_bundle=sib_loaded,
        focus_token_index=int(l1["dla_token_index"]),
    )
    l4 = compute_block_attn_res_and_sink_lens(loaded)

    v_labels = l1["visit_labels"]
    t_labels = l1["token_labels"]
    n_visits = len(v_labels)
    n_toks = len(t_labels)
    y_stride = max(1, (n_visits + 15) // 16)
    x_stride = max(1, (n_toks + 11) // 12)
    y_ticks = np.arange(0, n_visits, y_stride)
    x_ticks = np.arange(0, n_toks, x_stride)

    # ── Card 1: Coda-Lens + FirstUnforcedLocus + `mid_knew_late_overwrote` + Sublayer DLA ──
    card1_path = out_dir / "card1_patchscopes_and_dla.png"
    fig1, (ax1a, ax1b) = plt.subplots(
        1,
        2,
        figsize=(15.5, 8.6),
        dpi=140,
        gridspec_kw={"width_ratios": [2.15, 1.0]},
        constrained_layout=True,
    )
    m_grid = l1["margin_diff_grid"] if l1["margin_diff_grid"] is not None else l1["margin_grid"]
    m_lim = max(float(np.percentile(np.abs(m_grid), 98)) if m_grid.size > 0 else 1.0, 1e-4)
    im1 = ax1a.imshow(m_grid, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-m_lim, vmax=m_lim)
    _draw_loop_boundaries(ax1a, loaded.visit_steps)
    if not l1.get("coda_available", True):
        ax1a.text(
            0.5,
            0.5,
            "Coda-Lens unavailable (skeleton required)",
            transform=ax1a.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f1f5f9", "edgecolor": "#94a3b8", "alpha": 0.92},
        )

    div_loc = int(l1["divergence_locus"])
    first_unf = int(l1["first_unforced_locus"])
    b_choice = l1["b_choice_indices"]
    mkl_indices = l1["mid_knew_late_overwrote_indices"]
    if 0 < len(b_choice) < n_toks:
        ax1a.scatter(
            b_choice,
            np.full(len(b_choice), max(0.25, n_visits - 0.65)),
            marker="v",
            s=22,
            color="#facc15",
            edgecolors="#111827",
            linewidths=0.5,
            label=f"B_choice ({len(b_choice)}/{n_toks} unforced)",
            zorder=4,
        )
    if mkl_indices:
        ax1a.scatter(
            mkl_indices,
            np.full(len(mkl_indices), max(0.35, n_visits - 1.55)),
            marker="D",
            s=36,
            color="#ec4899",
            edgecolors="#ffffff",
            linewidths=0.7,
            label=f"mid_knew_late_overwrote (n={len(mkl_indices)})",
            zorder=5,
        )
    marker_idx = div_loc if div_loc >= 0 else first_unf
    if 0 <= marker_idx < n_toks:
        marker_label = (
            f"FirstUnforcedDivergence (t={marker_idx})"
            if div_loc >= 0
            else f"FirstUnforcedLocus (t={marker_idx})"
        )
        ax1a.axvline(marker_idx, color="#f59e0b", linestyle="-.", linewidth=1.6, label=marker_label)
    if ax1a.get_legend_handles_labels()[0]:
        ax1a.legend(loc="lower left", fontsize=7.5, framealpha=0.90)

    ax1a.set_yticks(y_ticks)
    ax1a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7.5)
    ax1a.set_xticks(x_ticks)
    ax1a.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7.5)
    mode_tag = "Pass - Fail Margin" if l1["margin_diff_grid"] is not None else "Top-1 Margin"
    ax1a.set_title(
        f"Card 1A: Coda-Lens {mode_tag} [{loaded.coda_lens_mode}] ({loaded.model_id})",
        fontsize=9.2,
        fontweight="bold",
    )
    fig1.colorbar(im1, ax=ax1a, fraction=0.032, pad=0.02)

    vy = np.arange(n_visits)
    dla_col = int(l1["dla_token_index"])
    dla_tok_lbl = t_labels[dla_col] if 0 <= dla_col < n_toks else "last"
    ax1b.barh(vy - 0.18, l1["focus_token_dla_attn"], height=0.35, label="Attn + ShortConv DLA", color="#2c7bb6")
    ax1b.barh(vy + 0.18, l1["focus_token_dla_mlp"], height=0.35, label="MoE + PostConv DLA", color="#d7191c")
    ax1b.axvline(0.0, color="#333333", linewidth=0.85)
    ax1b.set_yticks(y_ticks)
    ax1b.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7.5)
    ax1b.set_xlabel("Direct Logit Attribution", fontsize=8)
    ax1b.set_title(f"Card 1B: Sublayer DLA @ [{dla_tok_lbl}]", fontsize=9.2, fontweight="bold")
    ax1b.legend(loc="lower right", fontsize=7.5)
    ax1b.grid(axis="x", alpha=0.25)
    fig1.suptitle(header, fontsize=10)
    fig1.savefig(card1_path)
    plt.close(fig1)

    # ── Card 2: Stepwise Drift + 4-Channel MessageGate [3, T, 4] + Cross-Loop beta_3 ──
    card2_path = out_dir / "card2_loop_visit_drift_and_message_gate.png"
    fig2, ((ax2a, ax2b), (ax2c, ax2d)) = plt.subplots(
        2,
        2,
        figsize=(15.5, 9.5),
        dpi=140,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
        constrained_layout=True,
    )
    im2a = ax2a.imshow(l2["step_cosine_drift"], aspect="auto", origin="lower", cmap="magma")
    _draw_loop_boundaries(ax2a, loaded.visit_steps)
    ax2a.set_yticks(y_ticks)
    ax2a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax2a.set_xticks(x_ticks)
    ax2a.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7)
    pa01, pa12 = float(l2["pass_principal_angles_deg"][0]), float(l2["pass_principal_angles_deg"][1])
    ax2a.set_title(
        f"Card 2A: Stepwise Drift (1 - cos) | Stiefel Pass Angles {pa01:.1f} / {pa12:.1f} deg",
        fontsize=9.0,
        fontweight="bold",
    )
    fig2.colorbar(im2a, ax=ax2a, fraction=0.032, pad=0.02)

    im2b = ax2b.imshow(l2["msg_gate_total_norm"], aspect="auto", origin="lower", cmap="viridis")
    _draw_loop_boundaries(ax2b, loaded.visit_steps)
    ax2b.set_yticks(y_ticks)
    ax2b.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax2b.set_xticks(x_ticks)
    ax2b.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7)
    ax2b.set_title("Card 2B: 4-Channel MessageGate Total L2 Norm (v18..v41)", fontsize=9.2, fontweight="bold")
    fig2.colorbar(im2b, ax=ax2b, fraction=0.032, pad=0.02)

    loop3_flat = l2["msg_gate_loop3"].transpose(0, 2, 1).reshape(-1, n_toks)  # [12, T]
    loop3_labels = [
        f"P{p}:{ch}"
        for p in range(l2["msg_gate_loop3"].shape[0])
        for ch in ("Q", "K", "V", "MLP")
    ]
    im2c = ax2c.imshow(loop3_flat, aspect="auto", origin="lower", cmap="YlOrRd")
    ax2c.set_yticks(np.arange(len(loop3_labels)))
    ax2c.set_yticklabels(loop3_labels, fontsize=7)
    ax2c.set_xticks(x_ticks)
    ax2c.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7)
    ax2c.set_title("Card 2C: Loop-Pass [3, T, 4] {Q, K, V, MLP} MessageGate Norms", fontsize=9.2, fontweight="bold")
    fig2.colorbar(im2c, ax=ax2c, fraction=0.032, pad=0.02)

    beta3_mean = l2["msg_beta3_mean_over_tokens"]  # [V, 4]
    im2d = ax2d.imshow(beta3_mean, aspect="auto", origin="lower", cmap="PuBuGn", vmin=0.0, vmax=1.0)
    _draw_loop_boundaries(ax2d, loaded.visit_steps)
    ax2d.set_yticks(y_ticks)
    ax2d.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax2d.set_xticks(np.arange(4))
    ax2d.set_xticklabels(["Q_msg", "K_msg", "V_msg", "MLP_msg"], fontsize=8)
    ax2d.set_title("Card 2D: Cross-Loop MessageAttnRes beta_3 Share (L17_prev vs L11_prev)", fontsize=9.2, fontweight="bold")
    fig2.colorbar(im2d, ax=ax2d, fraction=0.032, pad=0.02)
    fig2.suptitle(header, fontsize=10)
    fig2.savefig(card2_path)
    plt.close(fig2)

    # ── Card 3: MoE Jaccard + Visit AtP* + Per-Head Global-GQA DLA_src + 2-Hop Receptor ──
    card3_path = out_dir / "card3_moe_router_jaccard_and_atp.png"
    fig3, ((ax3a, ax3b), (ax3c, ax3d)) = plt.subplots(
        2,
        2,
        figsize=(16.5, 10.2),
        dpi=140,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
        constrained_layout=True,
    )
    cmap3a = plt.get_cmap("YlGnBu").with_extremes(bad="#e5e7eb")
    im3a = ax3a.imshow(l3["jaccard_grid"], aspect="auto", origin="lower", cmap=cmap3a, vmin=0.0, vmax=1.0)
    _draw_loop_boundaries(ax3a, loaded.visit_steps)
    ax3a.set_yticks(y_ticks)
    ax3a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax3a.set_xticks(x_ticks)
    ax3a.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7)
    ax3a.set_title(f"Card 3A: Top-k MoE Jaccard ({l3['comparison_mode']})", fontsize=9.2, fontweight="bold")
    fig3.colorbar(im3a, ax=ax3a, fraction=0.032, pad=0.02)

    atp_grid = l3["atp_visit_48"]
    atp_ref = atp_grid[1:] if atp_grid.shape[0] > 1 else atp_grid
    atp_lim = max(float(np.percentile(np.abs(atp_ref), 98)) if atp_ref.size > 0 else 1.0, 1e-6)
    im3b = ax3b.imshow(atp_grid, aspect="auto", origin="lower", cmap="coolwarm", vmin=-atp_lim, vmax=atp_lim)
    _draw_loop_boundaries(ax3b, loaded.visit_steps)
    ax3b.set_yticks(y_ticks)
    ax3b.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax3b.set_xticks(x_ticks)
    ax3b.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7)
    ax3b.set_title("Card 3B: 48-Visit Residual Attribution Patching (AtP*)", fontsize=9.2, fontweight="bold")
    fig3.colorbar(im3b, ax=ax3b, fraction=0.032, pad=0.02)

    if l3.get("attn_spans_available", True):
        hs_grid = l3["head_span_grid"]
        hs_lim = max(float(np.nanpercentile(np.abs(hs_grid), 98)) if hs_grid.size > 0 else 1.0, 1e-4)
        im3c = ax3c.imshow(hs_grid, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-hs_lim, vmax=hs_lim)
        h_rows = len(l3["head_row_labels"])
        h_stride = max(1, (h_rows + 15) // 16)
        hy_ticks = np.arange(0, h_rows, h_stride)
        ax3c.set_yticks(hy_ticks)
        ax3c.set_yticklabels([l3["head_row_labels"][i] for i in hy_ticks], fontsize=6.8)
        ax3c.set_xticks(np.arange(len(l3["span_names"])))
        ax3c.set_xticklabels(l3["span_names"], rotation=18, ha="right", fontsize=7.8)
        ax3c.set_title(
            f"Card 3C: Per-Head Global-GQA Source-Span DLA_src @ [{dla_tok_lbl}] (+Goal vs -CW2 Copy)",
            fontsize=9.0,
            fontweight="bold",
        )
        fig3.colorbar(im3c, ax=ax3c, fraction=0.032, pad=0.02)
    else:
        ax3c.set_facecolor("#f1f5f9")
        ax3c.set_xticks([])
        ax3c.set_yticks([])
        ax3c.text(
            0.5,
            0.5,
            "attention spans unavailable",
            transform=ax3c.transAxes,
            ha="center",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color="#475569",
        )
        ax3c.set_title(
            f"Card 3C: Per-Head Global-GQA Source-Span DLA_src @ [{dla_tok_lbl}]\n(attention spans unavailable)",
            fontsize=9.0,
            fontweight="bold",
        )

    rec_v = l3["focus_receptor_by_visit"]
    sc_atp = l3["sidecar_atp_by_visit"]
    ax3d.barh(vy - 0.17, rec_v, height=0.34, color="#ea580c", label="2-Hop SoftcappedSwiGLU Receptor")
    ax3d.barh(vy + 0.17, sc_atp, height=0.34, color="#7c3aed", alpha=0.85, label="Sidecar pass_scale AtP*")
    ax3d.axvline(0.0, color="#333333", linewidth=0.85)
    ax3d.set_yticks(y_ticks)
    ax3d.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax3d.set_xlabel("Upstream Receptor / Sidecar Attribution", fontsize=8)
    ax3d.set_title(
        f"Card 3D: 2-Hop SoftcappedSwiGLU + ShortConv Receptor @ [{dla_tok_lbl}]",
        fontsize=9.0,
        fontweight="bold",
    )
    ax3d.legend(loc="lower right", fontsize=7.5)
    ax3d.grid(axis="x", alpha=0.25)
    fig3.suptitle(header, fontsize=10)
    fig3.savefig(card3_path)
    plt.close(fig3)

    # ── Card 4: 5-Tower BlockAttnRes + Top-16 RMS Outliers + L23 Clause Attn & Sink ──
    card4_path = out_dir / "card4_block_attnres_and_l23_sink.png"
    fig4, ((ax4a, ax4b), (ax4c, ax4d)) = plt.subplots(
        2,
        2,
        figsize=(15.5, 9.5),
        dpi=140,
        gridspec_kw={"height_ratios": [1.25, 1.0]},
        constrained_layout=True,
    )
    im4a = ax4a.imshow(
        l4["block_alpha_mean_over_tokens"], aspect="auto", origin="lower", cmap="Blues", vmin=0.0, vmax=1.0
    )
    _draw_loop_boundaries(ax4a, loaded.visit_steps)
    if loaded.metadata.get("block_alpha_source") == "unavailable_no_skeleton":
        ax4a.text(
            0.5,
            0.5,
            "BlockAttnRes unavailable (skeleton required)",
            transform=ax4a.transAxes,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f1f5f9", "edgecolor": "#94a3b8", "alpha": 0.92},
        )
    ax4a.set_yticks(y_ticks)
    ax4a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax4a.set_xticks(np.arange(5))
    ax4a.set_xticklabels(["Blk0", "Blk1", "Blk2", "Blk3", "Partial"], fontsize=8)
    ax4a.set_title("Card 4A: 5-Tower BlockAttnRes Convex Mixing Weights", fontsize=9.2, fontweight="bold")
    fig4.colorbar(im4a, ax=ax4a, fraction=0.032, pad=0.02)

    out_coords = l4["outlier_rms_topk_coords"]
    out_rms_grid = l4["outlier_rms_by_visit"]
    im4b = ax4b.imshow(out_rms_grid, aspect="auto", origin="lower", cmap="plasma")
    _draw_loop_boundaries(ax4b, loaded.visit_steps)
    ax4b.set_yticks(y_ticks)
    ax4b.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    k_out = len(out_coords)
    out_ticks = np.arange(0, k_out, max(1, (k_out + 11) // 12))
    ax4b.set_xticks(out_ticks)
    ax4b.set_xticklabels([f"d{int(out_coords[i])}" for i in out_ticks], rotation=32, ha="right", fontsize=7)
    ax4b.set_title(f"Card 4B: Dynamic Top-{k_out} RMS Outlier Trajectories", fontsize=9.2, fontweight="bold")
    fig4.colorbar(im4b, ax=ax4b, fraction=0.032, pad=0.02)

    token_map = l4["l23_token_attn_mean"]
    span_map = l4["l23_span_mean"]
    if token_map is not None or span_map is not None:
        im4c = ax4c.imshow(token_map if token_map is not None else span_map,
                           aspect="auto", origin="lower", cmap="cividis", vmin=0.0, vmax=1.0)
        ax4c.set_yticks(x_ticks)
        ax4c.set_yticklabels([t_labels[i] for i in x_ticks], fontsize=7)
        if token_map is not None:
            ax4c.set_xticks(x_ticks)
            ax4c.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7)
            ax4c.set_xlabel("Key token")
            ax4c.set_title("Card 4C: L23 token attention")
        else:
            ax4c.set_xticks(range(4), ["Goal clause", "Previous edits", "Traceback", "Sink"], rotation=20)
            ax4c.set_title("Card 4C: L23 recorded span masses")
        fig4.colorbar(im4c, ax=ax4c, fraction=0.032, pad=0.02)
    else:
        ax4c.axis("off")
        ax4c.text(0.5, 0.5, "L23 attention unavailable", ha="center", transform=ax4c.transAxes)

    sink_mass = l4["l23_sink_by_head_token"]
    if sink_mass is not None:
        im4d = ax4d.imshow(sink_mass, aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=1.0)
        n_heads = sink_mass.shape[0]
        h_ticks = np.arange(0, n_heads, max(1, (n_heads + 15) // 16))
        ax4d.set_yticks(h_ticks)
        ax4d.set_yticklabels([f"H{h:02d}" for h in h_ticks], fontsize=7.5)
        ax4d.set_xticks(x_ticks)
        ax4d.set_xticklabels([t_labels[i] for i in x_ticks], rotation=32, ha="right", fontsize=7)
        ax4d.set_title("Card 4D: L23 sink mass by head")
        fig4.colorbar(im4d, ax=ax4d, fraction=0.032, pad=0.02)
    else:
        ax4d.axis("off")
        ax4d.text(0.5, 0.5, "L23 sink mass unavailable", ha="center", transform=ax4d.transAxes)
    fig4.suptitle(header, fontsize=10)
    fig4.savefig(card4_path)
    plt.close(fig4)

    write_summary(out_dir, comparison)
    return Visit48XRayPlates(
        card1_patchscopes_dla_png=card1_path,
        card2_loop_drift_gate_png=card2_path,
        card3_moe_jaccard_atp_png=card3_path,
        card4_block_attnres_sink_png=card4_path,
    )


render_inkling_visit48_plates = render_visit48_four_card_suite
