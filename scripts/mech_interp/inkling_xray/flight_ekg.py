"""`5`-panel Episode-Horizon Activation EKG (`flight_ekg.png`) rendered in `< 1s` from a live `D1`
bundle (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`, `states.safetensors`) +
optional `turns_stream.jsonl` and `inkling_skeleton.safetensors` (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..scopes.subspace import compute_whitened_recurrence_matrix
from .lenses import (
    compute_block_attn_res_and_sink_lens,
    compute_loop_visit_drift_and_message_gate_lens,
    compute_patchscopes_and_dla_lens,
)
from .sidecar_schema import Visit48SidecarBundle, load_visit48_from_d1_bundle, load_visit48_sidecar


def _load_turn_posture_lookup(turns_jsonl_path: Path | None) -> dict[int, dict[str, Any]]:
    if turns_jsonl_path is None or not turns_jsonl_path.is_file():
        return {}
    by_turn: dict[int, dict[str, Any]] = {}
    for raw in turns_jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        t_val = rec.get("turn_id") if rec.get("turn_id") is not None else rec.get("global_step")
        if isinstance(t_val, int):
            by_turn[int(t_val)] = rec
    return by_turn


def render_episode_flight_ekg(
    bundle_or_dir: Visit48SidecarBundle | Path | str,
    out_png: Path | str | None = None,
    *,
    skeleton_path: Path | str | None = None,
    episode_id: str | None = None,
    turns_jsonl_path: Path | str | None = None,
    cartridge: str | None = None,
    clause_token_spans: list[tuple[int, int]] | None = None,
) -> Path:
    """Render the `5`-panel `(48 Visits x Turns t0..t_now)` Episode-Horizon Activation EKG (`flight_ekg.png`):
    1. `Pass 1 / Pass 2 / Pass 3 / Coda` opcode margin map w/ `mid_knew_late_overwrote` markers,
    2. `[T x T]` whitened `Visit-41` (`17@2`) recurrence matrix `R_{t, t'}` + lag-4 rut markers,
    3. `5`-tower `BlockAttnRes` + `4`-channel `MessageGate` episode trace,
    4. Copy-Head (`self_prev_edits` `CW-2`) vs Goal-Clause (`L23` post-sink) attention + `0.05` floor,
    5. Live `SLOT#k` / Top-1 MoE gate weight + `orient_entropy_nats` & actor posture bands."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["text.parse_math"] = False
    import matplotlib.pyplot as plt
    import numpy as np

    bundle_root: Path | None = None
    if isinstance(bundle_or_dir, Visit48SidecarBundle):
        bundle = bundle_or_dir
        src_dir = bundle.metadata.get("source_bundle_dir", "")
        if src_dir and Path(src_dir).is_dir():
            bundle_root = Path(src_dir)
    else:
        raw_p = Path(bundle_or_dir)
        if raw_p.is_dir() and ((raw_p / "bundle" / "current").is_symlink() or (raw_p / "bundle" / "anchors.parquet").is_file()):
            bundle_root = raw_p / "bundle"
        elif raw_p.is_dir() and ((raw_p / "current").is_symlink() or (raw_p / "anchors.parquet").is_file()):
            bundle_root = raw_p
        if bundle_root is not None:
            bundle = load_visit48_from_d1_bundle(
                bundle_root, episode_id=episode_id, skeleton_path=skeleton_path
            )
        else:
            bundle = load_visit48_sidecar(raw_p, episode_id=episode_id, skeleton_path=skeleton_path)

    if out_png is None:
        base_out = bundle_root.parent if (bundle_root is not None and bundle_root.name == "bundle") else (bundle_root or Path("."))
        target_png = Path(base_out) / "flight_ekg.png"
    else:
        target_png = Path(out_png)
    target_png.parent.mkdir(parents=True, exist_ok=True)

    if turns_jsonl_path is not None:
        t_jsonl = Path(turns_jsonl_path)
    elif bundle_root is not None:
        cand_a = bundle_root / "turns_stream.jsonl"
        cand_b = bundle_root.parent / "turns_stream.jsonl"
        t_jsonl = cand_a if cand_a.is_file() else (cand_b if cand_b.is_file() else None)
    else:
        t_jsonl = None
    turn_lookup = _load_turn_posture_lookup(t_jsonl)

    l1 = compute_patchscopes_and_dla_lens(bundle)
    l2 = compute_loop_visit_drift_and_message_gate_lens(bundle)
    l4 = compute_block_attn_res_and_sink_lens(bundle, clause_token_spans=clause_token_spans)

    v_labels = l1["visit_labels"]
    t_labels = l1["token_labels"]
    n_visits = len(v_labels)
    n_cols = len(t_labels)
    tx = np.arange(n_cols)
    x_stride = max(1, (n_cols + 13) // 14)
    x_ticks = np.arange(0, n_cols, x_stride)
    y_stride = max(1, (n_visits + 11) // 12)
    y_ticks = np.arange(0, n_visits, y_stride)

    # Pull per-anchor scalar metadata (`v41_cos`, `orient_entropy`, `bounced`, `posture`) when D1 `anchors.parquet` exists:
    anchor_meta_rows = bundle.anchor_rows
    span_mean = l4["l23_span_mean"]
    attn_harness = l4.get("l23_harness_mean")
    attn_spans_available = span_mean is not None
    if attn_spans_available:
        attn_goal, attn_cw2, attn_tb, attn_sink = [arr.copy() for arr in span_mean.T]
    elif turn_lookup:
        # Reconstruct Task Spec (`clauses 0..1`) vs Harness Boilerplate (`clauses 2+`) from `turns_stream.jsonl` when `> 2` clauses:
        goal_from_turns = np.full((n_cols,), np.nan, dtype=np.float32)
        harness_from_turns = np.full((n_cols,), np.nan, dtype=np.float32)
        for idx_c, a_row in enumerate(anchor_meta_rows[:n_cols]):
            t_no = int(a_row.get("turn_id") if a_row.get("turn_id") is not None else a_row.get("turn_seq", idx_c))
            cm = turn_lookup.get(t_no, {}).get("l23_clause_attn_mass")
            if isinstance(cm, list) and cm:
                goal_from_turns[idx_c] = float(sum(float(x) for x in cm[:2]))
                if len(cm) > 2:
                    harness_from_turns[idx_c] = float(sum(float(x) for x in cm[2:]))
        if np.isfinite(goal_from_turns).any():
            attn_spans_available = True
            attn_goal = goal_from_turns
            attn_cw2 = np.zeros((n_cols,), dtype=np.float32)
            attn_tb = np.zeros((n_cols,), dtype=np.float32)
            attn_sink = np.zeros((n_cols,), dtype=np.float32)
            if np.isfinite(harness_from_turns).any():
                attn_harness = harness_from_turns

    has_harness_split = attn_harness is not None and bool(np.isfinite(attn_harness).any())

    # Relative `clause_attn_drop` flare detection (`prev - cur >= 0.15 OR cur <= 0.45 * prev`):
    drop_indices: list[int] = []
    if attn_spans_available:
        for c_i in range(1, n_cols):
            prev_g, cur_g = float(attn_goal[c_i - 1]), float(attn_goal[c_i])
            if (
                np.isfinite(prev_g)
                and np.isfinite(cur_g)
                and prev_g > 0.05
                and ((prev_g - cur_g) >= 0.15 or cur_g <= 0.45 * prev_g or cur_g < 0.05)
            ):
                drop_indices.append(c_i)

    # Whitened Visit-41 recurrence matrix `R_{t, t'}` and lag-4 cosine (`B4`: NEVER substitute last visit when 41 is absent!):
    step_to_row = {s: idx for idx, s in enumerate(bundle.visit_steps)}
    v41_row: int | None = step_to_row.get(41)
    rec_mat: Any | None = None
    if v41_row is not None:
        v41_states = bundle.tensors["hidden_48"][v41_row].float().cpu().numpy()
        rec_info = compute_whitened_recurrence_matrix(v41_states, whiten=True)
        rec_mat = rec_info["recurrence"]
        lag4_cos = rec_info["max_lag4_cos"].copy().astype(np.float32)
    else:
        lag4_cos = np.full((n_cols,), np.nan, dtype=np.float32)

    deflated_indices: list[int] = []
    orient_ent = np.zeros((n_cols,), dtype=np.float32)
    posture_codes = np.zeros((n_cols,), dtype=np.int32)  # 0=clean, 1=dirty, 2=bounced, 3=deflated, 4=verified
    for idx_c, a_row in enumerate(anchor_meta_rows[:n_cols]):
        if a_row.get("v41_whitened_max_lag4_cos") is not None:
            lag4_cos[idx_c] = float(a_row["v41_whitened_max_lag4_cos"])
        if a_row.get("orient_entropy_nats") is not None:
            orient_ent[idx_c] = float(a_row["orient_entropy_nats"])
        t_no = int(a_row.get("turn_id") if a_row.get("turn_id") is not None else a_row.get("turn_seq", idx_c))
        t_rec = turn_lookup.get(t_no, {})
        if t_rec.get("deflation_spec_sha16") or str(a_row.get("anchor_kind")) == "k_div":
            deflated_indices.append(idx_c)
            posture_codes[idx_c] = 3
        elif bool(a_row.get("bounced")):
            posture_codes[idx_c] = 2
        elif str(t_rec.get("posture_after") or "").lower() == "dirty_unverified":
            posture_codes[idx_c] = 1
        elif a_row.get("h0_pass") is True:
            posture_codes[idx_c] = 4

    if v41_row is not None:
        tau_v41 = bundle.tensors["router_tau8_48"][v41_row].float().cpu().numpy()
        idx_v41 = bundle.tensors["router_topk_idx"][v41_row].cpu().numpy()
        valid_mask = idx_v41 >= 0
        has_valid = valid_mask.any(axis=-1)
        masked_tau = np.where(valid_mask, tau_v41, -np.inf)
        raw_top1 = np.where(has_valid, masked_tau.max(axis=-1), np.nan)
        if "router_observed" in bundle.tensors:
            v41_router_obs = bundle.tensors["router_observed"][v41_row].cpu().numpy().astype(bool) & has_valid
        else:
            v41_router_obs = has_valid
        top1_gate_w = np.where(v41_router_obs, raw_top1, np.nan).astype(np.float32)
        sidecar_gate = (
            bundle.tensors["sidecar_norm_48"][v41_row].float().cpu().numpy()
            if "sidecar_norm_48" in bundle.tensors
            else np.zeros((n_cols,), dtype=np.float32)
        )
    else:
        top1_gate_w = np.full((n_cols,), np.nan, dtype=np.float32)
        sidecar_gate = np.zeros((n_cols,), dtype=np.float32)

    # ── Render 5-Panel Episode Flight EKG Figure ──────────────────────────────────
    fig = plt.figure(figsize=(16.8, 13.8), dpi=145, constrained_layout=True)
    gs = fig.add_gridspec(4, 2, height_ratios=[1.45, 1.15, 1.0, 0.95], width_ratios=[1.55, 1.0])

    # Panel 1 (Top-Left): `(48 Visits x Turns/Anchors)` Opcode Margin Map + `mid_knew_late_overwrote`
    ax1 = fig.add_subplot(gs[0, 0])
    m_grid = l1["margin_grid"]
    m_lim = max(float(np.percentile(np.abs(m_grid), 98)) if m_grid.size > 0 else 1.0, 1e-4)
    im1 = ax1.imshow(m_grid, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-m_lim, vmax=m_lim)
    for b_step in (5, 17, 29, 41):
        if b_step in step_to_row and (b_step + 1) in step_to_row:
            ax1.axhline(step_to_row[b_step] + 0.5, color="#ffffff", linestyle="--", linewidth=0.8, alpha=0.75)
    mkl_idx = l1["mid_knew_late_overwrote_indices"]
    if mkl_idx:
        ax1.scatter(
            mkl_idx,
            np.full(len(mkl_idx), max(0.4, n_visits - 1.3)),
            marker="D",
            s=42,
            color="#ec4899",
            edgecolors="#ffffff",
            linewidths=0.8,
            label=f"mid_knew_late_overwrote ({len(mkl_idx)})",
            zorder=5,
        )
        ax1.legend(loc="lower left", fontsize=7.5, framealpha=0.90)
    ax1.set_yticks(y_ticks)
    ax1.set_yticklabels([v_labels[i] for i in y_ticks], fontsize=7)
    ax1.set_xticks(x_ticks)
    ax1.set_xticklabels([t_labels[i] for i in x_ticks], rotation=28, ha="right", fontsize=7)
    ax1.set_title(
        f"1. Episode Coda-Lens Map (Pass 1/2/3/Coda, {bundle.coda_lens_mode})",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.colorbar(im1, ax=ax1, fraction=0.030, pad=0.02)

    # Panel 2 (Top-Right): `[T x T]` Whitened `Visit-41` Recurrence Matrix R_{t, t'} + Lag-4 Rut Curve
    ax2 = fig.add_subplot(gs[0, 1])
    if rec_mat is not None:
        im2 = ax2.imshow(rec_mat, aspect="auto", origin="lower", cmap="coolwarm", vmin=-1.0, vmax=1.0)
        rut_idx = [i for i, v in enumerate(lag4_cos.tolist()) if np.isfinite(v) and v >= 0.85]
        if rut_idx:
            ax2.scatter(
                rut_idx,
                rut_idx,
                marker="o",
                s=38,
                facecolors="none",
                edgecolors="#facc15",
                linewidths=1.5,
                label=f"Rut cos>=0.85 ({len(rut_idx)})",
            )
        if deflated_indices:
            ax2.scatter(
                deflated_indices,
                deflated_indices,
                marker="*",
                s=65,
                color="#22c55e",
                edgecolors="#111827",
                linewidths=0.6,
                label=f"Deflated ({len(deflated_indices)})",
            )
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(loc="lower right", fontsize=7.2, framealpha=0.88)
        ax2.set_xticks(x_ticks)
        ax2.set_xticklabels([t_labels[i] for i in x_ticks], rotation=28, ha="right", fontsize=7)
        ax2.set_yticks(x_ticks)
        ax2.set_yticklabels([t_labels[i] for i in x_ticks], fontsize=7)
        finite_lags = lag4_cos[np.isfinite(lag4_cos)]
        max_rut = float(finite_lags.max()) if finite_lags.size > 0 else 0.0
        ax2.set_title(
            f"2. Whitened Visit-41 (17@2) Recurrence R[t, t'] (max lag4={max_rut:.3f})",
            fontsize=9.5,
            fontweight="bold",
        )
        fig.colorbar(im2, ax=ax2, fraction=0.035, pad=0.02)
    else:
        ax2.set_facecolor("#f1f5f9")
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.text(
            0.5,
            0.5,
            "Visit-41 (17@2) unavailable",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color="#475569",
        )
        ax2.set_title(
            "2. Whitened Visit-41 (17@2) Recurrence — Visit-41 unavailable",
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel 3 (Row 2, Full Width): `BlockAttnRes` 5-Tower + `MessageGate` {Q, K, V, MLP} Trace
    ax3 = fig.add_subplot(gs[1, :])
    blk_final = bundle.tensors["block_alpha"][-1].float().cpu().numpy()  # [T, 5]
    tower_colors = ("#93c5fd", "#60a5fa", "#3b82f6", "#1d4ed8", "#312e81")
    tower_names = ("T0(v_emb)", "T1(v05)", "T2(v35)", "T3(v41)", "T4(v47)")
    bottom = np.zeros((n_cols,), dtype=np.float32)
    for tw_i in range(5):
        vals = blk_final[:, tw_i]
        ax3.bar(tx, vals, bottom=bottom, width=0.68, color=tower_colors[tw_i], alpha=0.55, label=tower_names[tw_i])
        bottom = bottom + vals
    ax3.set_ylim(0.0, 1.08)
    ax3.set_ylabel("BlockAttnRes Alpha", fontsize=8.2)
    ax3_r = ax3.twinx()
    msg_p2 = l2["msg_gate_loop3"][-1]  # [T, 4]
    for ch_i, (ch_lbl, ch_col) in enumerate(
        (("Msg:Q", "#dc2626"), ("Msg:K", "#ea580c"), ("Msg:V", "#16a34a"), ("Msg:MLP", "#9333ea"))
    ):
        ax3_r.plot(tx, msg_p2[:, ch_i], marker="o", markersize=3.5, linewidth=1.5, color=ch_col, label=ch_lbl)
    ax3_r.set_ylabel("MessageGate Norm (Pass 2)", fontsize=8.2)
    ax3.set_xticks(x_ticks)
    ax3.set_xticklabels([t_labels[i] for i in x_ticks], rotation=20, ha="right", fontsize=7.5)
    ax3.set_title("3. 5-Tower BlockAttnRes Convex Mixing & 4-Channel MessageGate Episode Trace", fontsize=9.5, fontweight="bold")
    h_l, lbl_l = ax3.get_legend_handles_labels()
    h_r, lbl_r = ax3_r.get_legend_handles_labels()
    ax3.legend(h_l + h_r, lbl_l + lbl_r, loc="upper right", ncol=5, fontsize=7.2, framealpha=0.90)
    ax3.grid(axis="y", alpha=0.22)

    # Panel 4 (Row 3, Full Width): Copy-Head (`self_prev_edits` CW-2) vs Task-Spec / Harness-Boilerplate (`L23` v47) Attention
    ax4 = fig.add_subplot(gs[2, :])
    if attn_spans_available:
        goal_lbl = "Task Spec Mass (clauses 0..1)" if has_harness_split else "Goal-Clause Mass (L23 v47)"
        ax4.plot(tx, attn_goal, marker="o", linewidth=2.0, color="#0284c7", label=goal_lbl)
        if has_harness_split and attn_harness is not None:
            ax4.plot(tx, attn_harness, marker="D", linestyle="--", linewidth=1.6, color="#7c3aed", label="Harness Boilerplate (clauses 2+)")
        ax4.plot(tx, attn_cw2, marker="s", linewidth=1.8, color="#dc2626", label="Copy-Head PrevEdits (CW-2)")
        ax4.plot(tx, attn_tb, marker="^", linewidth=1.4, color="#d97706", label="Live Traceback")
        ax4.plot(tx, attn_sink, linestyle=":", linewidth=1.3, color="#6b7280", label="SinkProj Mass")
        ax4.axhline(0.05, color="#ef4444", linestyle="--", linewidth=1.1, label="Goal Floor (0.05)")
        if drop_indices:
            ax4.scatter(
                drop_indices,
                attn_goal[drop_indices],
                marker="v",
                s=58,
                color="#b91c1c",
                edgecolors="#ffffff",
                linewidths=0.8,
                zorder=5,
                label=f"clause_attn_drop ({len(drop_indices)})",
            )
        ax4.set_xticks(x_ticks)
        ax4.set_xticklabels([t_labels[i] for i in x_ticks], rotation=20, ha="right", fontsize=7.5)
        ax4.set_ylabel("Post-Sink Attention Mass", fontsize=8.2)
        finite_g = attn_goal[np.isfinite(attn_goal)]
        finite_cw = attn_cw2[np.isfinite(attn_cw2)]
        finite_hb = attn_harness[np.isfinite(attn_harness)] if (has_harness_split and attn_harness is not None) else np.array([], dtype=np.float32)
        peak_a4 = max(
            float(finite_g.max()) if finite_g.size > 0 else 0.1,
            float(finite_cw.max()) if finite_cw.size > 0 else 0.1,
            float(finite_hb.max()) if finite_hb.size > 0 else 0.1,
        )
        ax4.set_ylim(-0.02, max(1.02, peak_a4 + 0.1))
        ax4.set_title("4. L23 (v47) Goal-Clause Grounding vs Copy-Head Overwrite (CW-2) & Relative Drop Flares", fontsize=9.5, fontweight="bold")
        ax4.legend(loc="upper right", ncol=6, fontsize=7.3, framealpha=0.90)
        ax4.grid(axis="y", alpha=0.25)
    else:
        ax4.set_facecolor("#f1f5f9")
        ax4.set_xticks([])
        ax4.set_yticks([])
        ax4.text(
            0.5,
            0.5,
            "attention spans unavailable",
            transform=ax4.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#475569",
        )
        ax4.set_title(
            "4. L23 (v47) Goal-Clause Grounding vs Copy-Head Overwrite — attention spans unavailable",
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel 5 (Row 4, Full Width): Live `SLOT#k` / Router Gate + Whitened Lag-4 Rut + Actor Posture Swimlane
    ax5 = fig.add_subplot(gs[3, :])
    posture_palette = {
        0: ("#e2e8f0", "Clean"),
        1: ("#fef08a", "DirtyUnverified"),
        2: ("#fecaca", "Bounced"),
        3: ("#bbf7d0", "Deflated"),
        4: ("#bae6fd", "VerifiedDiff"),
    }
    seen_postures: set[int] = set()
    for c_i in range(n_cols):
        p_code = int(posture_codes[c_i])
        col_hex, p_lbl = posture_palette.get(p_code, ("#e2e8f0", "Clean"))
        ax5.axvspan(
            c_i - 0.45,
            c_i + 0.45,
            color=col_hex,
            alpha=0.42,
            label=f"Posture:{p_lbl}" if p_code not in seen_postures else None,
        )
        seen_postures.add(p_code)

    finite_top1 = top1_gate_w[np.isfinite(top1_gate_w)]
    finite_lag4 = lag4_cos[np.isfinite(lag4_cos)]
    if finite_top1.size > 0:
        ax5.plot(tx, top1_gate_w, marker="o", linewidth=1.8, color="#7c3aed", label="Visit-41 Top-1 Router Gate")
    else:
        ax5.plot([], [], linestyle=":", color="#94a3b8", label="Visit-41 router gates unavailable")
    if finite_lag4.size > 0:
        ax5.plot(tx, lag4_cos, marker="d", linewidth=1.6, color="#0f766e", label="Visit-41 Whitened Lag-4 Cos")
    else:
        ax5.plot([], [], linestyle=":", color="#64748b", label="Visit-41 lag-4 cos unavailable")
    if float(sidecar_gate.max(initial=0.0)) > 0.0:
        ax5.plot(tx, sidecar_gate, marker="*", linewidth=1.7, color="#db2777", label="SLOT#k Sidecar ||Delta||")
    ax5.axhline(0.85, color="#f59e0b", linestyle="--", linewidth=1.0, label="Rut Threshold (0.85)")
    ax5_r = ax5.twinx()
    ax5_r.plot(tx, orient_ent, linestyle="-.", linewidth=1.4, color="#334155", label="Orient Entropy (nats)")
    ax5_r.set_ylabel("Entropy (nats)", fontsize=8.2)
    ax5.set_xticks(x_ticks)
    ax5.set_xticklabels([t_labels[i] for i in x_ticks], rotation=20, ha="right", fontsize=7.5)
    ax5.set_ylabel("Gate / Cosine", fontsize=8.2)
    peak_a5 = max(
        float(finite_lag4.max()) if finite_lag4.size > 0 else 0.5,
        float(finite_top1.max()) if finite_top1.size > 0 else 0.5,
    )
    ax5.set_ylim(-0.02, max(1.22, peak_a5 + 0.24))
    ax5_r.set_ylim(0.0, max(3.0, float(orient_ent.max(initial=1.0)) * 1.28))
    ax5.set_title("5. Live SLOT#k / Router Gate Trace, Visit-41 Rut Monitor, & Actor Supervision Posture", fontsize=9.5, fontweight="bold")
    h5_l, l5_l = ax5.get_legend_handles_labels()
    h5_r, l5_r = ax5_r.get_legend_handles_labels()
    ax5.legend(h5_l + h5_r, l5_l + l5_r, loc="upper right", ncol=5, fontsize=7.0, framealpha=0.90)
    ax5.grid(axis="y", alpha=0.22)

    from .provenance import CaptureIdentity
    identity = CaptureIdentity.read(bundle.metadata)
    _, comparison = identity.bind(identity, cartridge)
    fig.suptitle(
        f"Portia Exo Episode Flight EKG — {bundle.model_id} ({n_cols} anchors x {n_visits} visits)\n{comparison['plot_header']}",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.savefig(target_png)
    plt.close(fig)
    return target_png


render_flight_episode_ekg_png = render_episode_flight_ekg
