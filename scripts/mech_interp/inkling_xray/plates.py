"""Matplotlib renderer producing the `4`-card `(48 Visits x Token)` `.png` X-ray suite (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


def render_visit48_four_card_suite(
    bundle: Visit48SidecarBundle | Path | str,
    output_dir: Path | str,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | Path | str | None = None,
    sibling_fail_sidecar: Visit48SidecarBundle | Path | str | None = None,
) -> Visit48XRayPlates:
    """Render all 4 `(48 Visits x Token)` `.png` plates into `output_dir`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    loaded = load_visit48_sidecar(bundle) if isinstance(bundle, (Path, str)) else bundle
    sib_arg = sibling_fail_bundle if sibling_fail_bundle is not None else sibling_fail_sidecar
    sib_loaded = (
        load_visit48_sidecar(sib_arg)
        if isinstance(sib_arg, (Path, str))
        else sib_arg
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    l1 = compute_patchscopes_and_dla_lens(loaded)
    l2 = compute_loop_visit_drift_and_message_gate_lens(loaded)
    l3 = compute_moe_router_jaccard_and_atp_lens(loaded, sibling_fail_bundle=sib_loaded)
    l4 = compute_block_attn_res_and_sink_lens(loaded)

    v_labels = l1["visit_labels"]
    t_labels = l1["token_labels"]
    n_visits = len(v_labels)
    n_toks = len(t_labels)
    y_ticks = np.arange(0, n_visits, max(1, n_visits // 16))
    x_ticks = np.arange(0, n_toks, max(1, n_toks // 16))

    # Card 1: Patchscopes + DLA
    card1_path = out_dir / "card1_patchscopes_and_dla.png"
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(13.5, 8.0), dpi=130, gridspec_kw={"width_ratios": [2.2, 1.0]}, constrained_layout=True)
    im1 = ax1a.imshow(l1["margin_grid"], aspect="auto", origin="lower", cmap="RdBu_r")
    ax1a.set_yticks(y_ticks)
    ax1a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax1a.set_xticks(x_ticks)
    ax1a.set_xticklabels([t_labels[i] for i in x_ticks], rotation=35, ha="right", fontsize=7)
    ax1a.set_title(f"Card 1A: 48-Visit Coda Logit-Lens Top-1 Margin ({loaded.model_id})", fontsize=9.5, fontweight="bold")
    fig1.colorbar(im1, ax=ax1a, fraction=0.035)

    vy = np.arange(n_visits)
    ax1b.barh(vy - 0.18, l1["final_token_dla_attn"], height=0.35, label="Attn + ShortConv DLA", color="#2c7bb6")
    ax1b.barh(vy + 0.18, l1["final_token_dla_mlp"], height=0.35, label="MoE + PostConv DLA", color="#d7191c")
    ax1b.axvline(0.0, color="#333333", linewidth=0.8)
    ax1b.set_yticks(y_ticks)
    ax1b.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax1b.set_title("Card 1B: Final-Token Sublayer DLA", fontsize=9.5, fontweight="bold")
    ax1b.legend(loc="lower right", fontsize=7.5)
    fig1.savefig(card1_path)
    plt.close(fig1)

    # Card 2: Loop-Visit Drift + MessageGate
    card2_path = out_dir / "card2_loop_visit_drift_and_message_gate.png"
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(13.5, 8.0), dpi=130, constrained_layout=True)
    im2a = ax2a.imshow(l2["step_cosine_drift"], aspect="auto", origin="lower", cmap="magma")
    ax2a.set_yticks(y_ticks)
    ax2a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax2a.set_xticks(x_ticks)
    ax2a.set_xticklabels([t_labels[i] for i in x_ticks], rotation=35, ha="right", fontsize=7)
    ax2a.set_title("Card 2A: Stepwise Residual Cosine Drift (1 - cos)", fontsize=9.5, fontweight="bold")
    fig2.colorbar(im2a, ax=ax2a, fraction=0.035)

    im2b = ax2b.imshow(l2["msg_gate_total_norm"], aspect="auto", origin="lower", cmap="viridis")
    ax2b.set_yticks(y_ticks)
    ax2b.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax2b.set_xticks(x_ticks)
    ax2b.set_xticklabels([t_labels[i] for i in x_ticks], rotation=35, ha="right", fontsize=7)
    ax2b.set_title("Card 2B: 4-Channel MessageGate Injection Norm (v18..v41)", fontsize=9.5, fontweight="bold")
    fig2.colorbar(im2b, ax=ax2b, fraction=0.035)
    fig2.savefig(card2_path)
    plt.close(fig2)

    # Card 3: MoE Router Jaccard + AtP*
    card3_path = out_dir / "card3_moe_router_jaccard_and_atp.png"
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(13.5, 8.0), dpi=130, constrained_layout=True)
    cmap3a = plt.get_cmap("YlGnBu").with_extremes(bad="#e5e7eb")
    im3a = ax3a.imshow(l3["jaccard_grid"], aspect="auto", origin="lower", cmap=cmap3a, vmin=0.0, vmax=1.0)
    ax3a.set_yticks(y_ticks)
    ax3a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax3a.set_xticks(x_ticks)
    ax3a.set_xticklabels([t_labels[i] for i in x_ticks], rotation=35, ha="right", fontsize=7)
    ax3a.set_title(f"Card 3A: Top-k MoE Expert Jaccard ({l3['comparison_mode']})", fontsize=9.5, fontweight="bold")
    fig3.colorbar(im3a, ax=ax3a, fraction=0.035)

    atp_grid = l3["atp_visit_48"]
    atp_ref = atp_grid[1:] if atp_grid.shape[0] > 1 else atp_grid
    atp_lim = max(float(np.percentile(np.abs(atp_ref), 98)), 1e-6)
    im3b = ax3b.imshow(atp_grid, aspect="auto", origin="lower", cmap="coolwarm", vmin=-atp_lim, vmax=atp_lim)
    ax3b.set_yticks(y_ticks)
    ax3b.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax3b.set_xticks(x_ticks)
    ax3b.set_xticklabels([t_labels[i] for i in x_ticks], rotation=35, ha="right", fontsize=7)
    ax3b.set_title("Card 3B: 48-Visit Attribution Patching (AtP*)", fontsize=9.5, fontweight="bold")
    fig3.colorbar(im3b, ax=ax3b, fraction=0.035)
    fig3.savefig(card3_path)
    plt.close(fig3)

    # Card 4: 5-Tower BlockAttnRes + L23 Sink
    card4_path = out_dir / "card4_block_attnres_and_l23_sink.png"
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(13.5, 8.0), dpi=130, constrained_layout=True)
    im4a = ax4a.imshow(l4["block_alpha_mean_over_tokens"], aspect="auto", origin="lower", cmap="Blues", vmin=0.0, vmax=1.0)
    ax4a.set_yticks(y_ticks)
    ax4a.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax4a.set_xticks(np.arange(5))
    ax4a.set_xticklabels(["Blk0", "Blk1", "Blk2", "Blk3", "Partial"], fontsize=8)
    ax4a.set_title("Card 4A: 5-Tower BlockAttnRes Mean Mixing Weights", fontsize=9.5, fontweight="bold")
    fig4.colorbar(im4a, ax=ax4a, fraction=0.035)

    im4b = ax4b.imshow(l4["l23_sink_by_head_token"], aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=1.0)
    n_heads = int(l4["l23_sink_by_head_token"].shape[0])
    ax4b.set_yticks(np.arange(n_heads))
    ax4b.set_yticklabels([f"H{h:02d}" for h in range(n_heads)], fontsize=7.5)
    ax4b.set_xticks(x_ticks)
    ax4b.set_xticklabels([t_labels[i] for i in x_ticks], rotation=35, ha="right", fontsize=7)
    ax4b.set_title("Card 4B: L23 (v47) Per-Head Attention Sink Probability Mass", fontsize=9.5, fontweight="bold")
    fig4.colorbar(im4b, ax=ax4b, fraction=0.035)
    fig4.savefig(card4_path)
    plt.close(fig4)

    return Visit48XRayPlates(
        card1_patchscopes_dla_png=card1_path,
        card2_loop_drift_gate_png=card2_path,
        card3_moe_jaccard_atp_png=card3_path,
        card4_block_attnres_sink_png=card4_path,
    )


render_inkling_visit48_plates = render_visit48_four_card_suite
