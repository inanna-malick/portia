"""4-Panel Visual `.png` Cognitive Wire-Friction Flamegraph Card & Warning Synthesizer (`plates.py`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .. import wire_friction as _pkg


@dataclass
class WireFrictionWarning:
    severity: str  # "HIGH" | "MED"
    detector: str
    code: str
    episode_id: str
    span_id: str
    metric_value: float
    rank_score: float
    plain_diagnosis: str

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "detector": self.detector,
            "code": self.code,
            "episode_id": self.episode_id,
            "span_id": self.span_id,
            "metric_value": round(float(self.metric_value), 4),
            "plain_diagnosis": self.plain_diagnosis,
        }


def build_warnings_for_episode(
    episode_id: str,
    cache_thrash: Sequence[Any],
    swa_evictions: Sequence[Any],
    dead_weight: Sequence[Any],
    washout: Sequence[Any],
    motor_tax: Sequence[Any],
    causal_order: Sequence[Any],
) -> List[WireFrictionWarning]:
    """Synthesize and rank `HIGH | MED` compiler-style warnings across all 5 wire-friction detectors."""
    warnings: List[WireFrictionWarning] = []
    for ct in cache_thrash:
        if not ct.flagged_thrash:
            continue
        rho = float(ct.deltanet_thrash_ratio or 0.0)
        col_pct = 100.0 * float(ct.key_collision_density)
        is_high = (ct.deltanet_thrash_ratio is not None and rho >= _pkg.DEFAULT_THRASH_RATIO_HIGH) or (
            ct.key_collision_density >= _pkg.DEFAULT_KEY_COLLISION_HIGH
        )
        keys_preview = ", ".join(repr(k) for k in ct.top_colliding_tokens[:4]) or "repeated structural keys"
        dn_clause = f"DeltaNet Householder self-erasure ratio={rho:.2f}x and " if ct.deltanet_thrash_ratio is not None else ""
        warnings.append(WireFrictionWarning(
            severity="HIGH" if is_high else "MED",
            detector="cache_thrash",
            code="DELTANET_HOUSEHOLDER_THRASH" if ct.deltanet_thrash_ratio is not None else "REPEATED_KEY_COLLISION",
            episode_id=episode_id,
            span_id=ct.span_id,
            metric_value=rho if ct.deltanet_thrash_ratio is not None else col_pct,
            rank_score=(100.0 if is_high else 50.0) + rho * 5.0 + col_pct * 0.5,
            plain_diagnosis=(
                f"Span '{ct.label}' ({ct.num_tokens} tok) exhibits {dn_clause}{col_pct:.1f}% intra-span "
                f"repeated-key collisions ({keys_preview}); replace repeated JSON row-dicts with a header-once table."
            ),
        ))

    for swa in swa_evictions:
        if swa.top_blocker_blame < _pkg.DEFAULT_SWA_BLAME_TOKENS_WARN:
            continue
        is_high = swa.casualty_evicted_frac >= 0.5 and swa.casualty_global_gqa_share >= 0.15
        warnings.append(WireFrictionWarning(
            severity="HIGH" if is_high else "MED",
            detector="swa_eviction",
            code="SWA_EVICTION_CASUALTY",
            episode_id=episode_id,
            span_id=swa.top_blocker_span_id,
            metric_value=swa.top_blocker_blame,
            rank_score=(100.0 if is_high else 50.0) + swa.top_blocker_blame * 0.25,
            plain_diagnosis=(
                f"High-attention span '{swa.casualty_span_id}' ({100.0 * swa.casualty_global_gqa_share:.1f}% Global-GQA) "
                f"fell {swa.casualty_distance_tokens - swa.swa_window} tokens past SWA={swa.swa_window}; "
                f"top eviction culprit is '{swa.top_blocker_span_id}' (EvictionBlame={swa.top_blocker_blame:.1f})."
            ),
        ))

    for dw in dead_weight:
        if not dw.flagged_dead_weight:
            continue
        ratio = float(dw.effective_bloat_ratio)
        is_high = ratio >= _pkg.DEFAULT_BLOAT_RATIO_HIGH
        dead_preview = ", ".join(repr(k) for k in dw.top_dead_tokens[:4]) or "low-saliency boilerplate"
        share_rep = dw.dead_boilerplate_share_pct if dw.dead_boilerplate_bloat_ratio > dw.bloat_ratio else dw.token_share_pct
        warnings.append(WireFrictionWarning(
            severity="HIGH" if is_high else "MED",
            detector="dead_weight",
            code="DEAD_WEIGHT_WIRE_BLOAT",
            episode_id=episode_id,
            span_id=dw.span_id,
            metric_value=ratio,
            rank_score=(100.0 if is_high else 50.0) + min(ratio, 40.0),
            plain_diagnosis=(
                f"Span '{dw.label}' consumes {share_rep:.1f}% of episode wire tokens at near-zero causal saliency "
                f"(BloatRatio={ratio:.1f}x; dead tokens: {dead_preview}); compact to concise DDL + sample sketches."
            ),
        ))

    for wo in washout:
        if wo.classification == "MISSING_WIRE_AFFORDANCE":
            warnings.append(WireFrictionWarning(
                severity="HIGH",
                detector="washout",
                code="MISSING_WIRE_AFFORDANCE",
                episode_id=episode_id,
                span_id=wo.span_id,
                metric_value=wo.peak_margin,
                rank_score=115.0 - wo.peak_margin,
                plain_diagnosis=(
                    f"Decision cursor '{wo.span_id}' ({wo.target_token!r} vs {wo.foil_token!r}) never reached "
                    f"affordance threshold across layers 1..L (max m(l)={wo.peak_margin:.2f} < "
                    f"{_pkg.DEFAULT_WASHOUT_AFFORDANCE_FLOOR:.2f}); surface missing values/FKs on the wire."
                ),
            ))
        elif wo.classification == "LATE_CLUTTER_WASHOUT":
            is_high = wo.washout_drop >= _pkg.DEFAULT_WASHOUT_DROP_HIGH
            heads_txt = ", ".join(
                f"{h['head_label']}->{h['top_attended_span_id']}({h['head_dla']:+.2f})"
                for h in wo.overwriting_gqa_heads[:3]
            ) or "late GQA heads"
            warnings.append(WireFrictionWarning(
                severity="HIGH" if is_high else "MED",
                detector="washout",
                code="LATE_CLUTTER_WASHOUT",
                episode_id=episode_id,
                span_id=wo.span_id,
                metric_value=wo.washout_drop,
                rank_score=(105.0 if is_high else 55.0) + wo.washout_drop * 4.0,
                plain_diagnosis=(
                    f"Mid-layer d' washout at '{wo.span_id}': margin peaked at L{wo.peak_mid_layer} "
                    f"({wo.peak_mid_margin:+.2f}) then dropped {wo.washout_drop:.2f} logits to {wo.final_margin:+.2f} "
                    f"via overwriting GQA heads [{heads_txt}]."
                ),
            ))

    for mt in motor_tax:
        if not mt.flagged_motor_tax:
            continue
        metric = max(mt.syntax_token_pct, mt.syntax_nll_bits_pct)
        is_high = mt.syntax_token_pct >= 45.0 or mt.syntax_nll_bits_pct >= 50.0
        warnings.append(WireFrictionWarning(
            severity="HIGH" if is_high else "MED",
            detector="motor_tax",
            code="CURSIVE_MOTOR_TAX",
            episode_id=episode_id,
            span_id=mt.span_id,
            metric_value=metric,
            rank_score=(100.0 if is_high else 50.0) + metric * 0.4,
            plain_diagnosis=(
                f"Action span '{mt.label}' spends {mt.syntax_token_pct:.1f}% of tokens and "
                f"{mt.syntax_nll_bits_pct:.1f}% of NLL bits on escaping/delimiters "
                f"(peak syntax H={mt.peak_syntax_entropy_bits:.2f}b at {mt.peak_syntax_token!r}); "
                f"use a 1-token cursor commit or un-escaped block frame."
            ),
        ))

    for co in causal_order:
        if not co.flagged_causal_inversion:
            continue
        is_high = co.inversion_ratio >= _pkg.DEFAULT_CAUSAL_INVERSION_RATIO_HIGH
        warnings.append(WireFrictionWarning(
            severity="HIGH" if is_high else "MED",
            detector="causal_order",
            code="FRONT_LOADED_CAUSAL_INVERSION",
            episode_id=episode_id,
            span_id=co.span_id,
            metric_value=co.inversion_ratio,
            rank_score=(100.0 if is_high else 50.0) + co.inversion_ratio * 6.0,
            plain_diagnosis=(
                f"Front-loaded uncertainty inversion in '{co.label}': early semantic entropy "
                f"({co.early_semantic_entropy_bits:.2f}b, peak at {co.peak_early_token!r}) is "
                f"{co.inversion_ratio:.2f}x late semantic entropy ({co.late_semantic_entropy_bits:.2f}b); "
                f"emit scope/table headers before detail fields."
            ),
        ))

    warnings.sort(key=lambda w: (0 if w.severity == "HIGH" else 1, -w.rank_score))
    return warnings


def _short_label(raw: str, limit: int = 22) -> str:
    txt = str(raw or "").replace("\n", " ").strip()
    return txt if len(txt) <= limit else (txt[: limit - 1] + "…")


def render_wire_friction_flamegraph_card(report: Dict[str, Any], out_png: str | Path) -> Path:
    """Render the 4-panel Cognitive Wire-Friction Flamegraph Card + bottom compiler-warning ledger."""
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    episodes = report.get("episodes") or []
    ep = episodes[0] if episodes else {}
    warnings: List[Dict[str, Any]] = list(report.get("warnings") or [])
    arch = report.get("architecture") or {}
    summary = report.get("summary") or {}

    fig = plt.figure(figsize=(18.5, 11.8), dpi=165, facecolor="#F8FAFC")
    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.05, 1.05, 0.44],
        hspace=0.36, wspace=0.25, left=0.055, right=0.945, top=0.89, bottom=0.045,
    )
    n_high = int(summary.get("high_warning_count", 0))
    n_med = int(summary.get("med_warning_count", 0))
    status_str = f"WARNINGS: {n_high} HIGH, {n_med} MED" if (n_high + n_med) > 0 else "0 WARNINGS — CLEAN SYMPATHETIC WIRE"
    banner_color = "#B91C1C" if n_high > 0 else ("#B45309" if n_med > 0 else "#047857")
    topo = str(arch.get("topology", "unknown"))
    swa_lbl = f" | SWA={arch.get('swa_window')}" if arch.get("swa_window") else ""
    fig.suptitle(
        f"Cognitive Wire-Friction Profiler  |  Model: {report.get('model_id', 'unknown')} ({topo}{swa_lbl})  |  "
        f"Tokens: {summary.get('total_tokens', 0)}  |  [{status_str}]",
        fontsize=13.5, fontweight="bold", color=banner_color, y=0.958,
    )
    fig.text(
        0.5, 0.925,
        f"Transcript: {Path(str(report.get('transcript_path', 'in-memory'))).name}   "
        f"(Episodes profiled: {report.get('num_episodes_profiled', len(episodes))})",
        ha="center", va="center", fontsize=9.5, color="#475569",
    )

    # Panel 1: Dead-Weight Wire Bloat Flamegraph
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#FFFFFF")
    dw_rows: List[Dict[str, Any]] = list(ep.get("dead_weight") or [])
    if dw_rows:
        cursor_x = 0.0
        palette_kind = {"prompt": "#3B82F6", "observation": "#0EA5E9", "action": "#10B981", "context": "#6366F1", "terminal_commit": "#14B8A6"}
        for row in dw_rows:
            w_pct = max(0.4, float(row.get("token_share_pct", 0.0)))
            eff_bloat = float(row.get("effective_bloat_ratio", row.get("bloat_ratio", 0.0)))
            flagged = bool(row.get("flagged_dead_weight", False))
            base_c = "#DC2626" if flagged else palette_kind.get(str(row.get("kind", "")), "#64748B")
            ax1.add_patch(mpatches.Rectangle((cursor_x, 0.56), w_pct, 0.34, facecolor=base_c, edgecolor="#FFFFFF", linewidth=1.2, alpha=0.88 if flagged else 0.72))
            if w_pct >= 7.0:
                lbl_txt = f"{_short_label(row.get('label') or row.get('span_id'), 15)}\n{w_pct:.0f}% tok"
                if flagged:
                    lbl_txt += f"\nBLOAT {eff_bloat:.1f}x"
                ax1.text(cursor_x + w_pct * 0.5, 0.73, lbl_txt, ha="center", va="center", fontsize=7.6, fontweight="bold" if flagged else "normal", color="#FFFFFF")
            cursor_x += w_pct

        sal_total = sum(max(0.2, float(r.get("saliency_pct", 0.0))) for r in dw_rows if r.get("has_downstream_cursor", True))
        sal_scale = 100.0 / max(sal_total, 1e-6)
        sal_x = 0.0
        for row in dw_rows:
            if not row.get("has_downstream_cursor", True):
                continue
            raw_s = float(row.get("saliency_pct", 0.0))
            sw = max(0.2, raw_s) * sal_scale
            flagged = bool(row.get("flagged_dead_weight", False))
            ax1.add_patch(mpatches.Rectangle((sal_x, 0.12), sw, 0.32, facecolor="#FCA5A5" if flagged else "#0F766E", edgecolor="#FFFFFF", linewidth=1.2, alpha=0.85))
            if sw >= 8.0:
                ax1.text(sal_x + sw * 0.5, 0.28, f"{_short_label(row.get('label') or row.get('span_id'), 14)}\n{raw_s:.1f}% sal", ha="center", va="center", fontsize=7.4, color="#0F172A" if flagged else "#FFFFFF")
            sal_x += sw
        ax1.set_xlim(0.0, max(100.0, cursor_x))
        ax1.set_ylim(0.0, 1.02)
        ax1.set_yticks([0.28, 0.73])
        ax1.set_yticklabels(["Downstream\nSaliency %", "Wire Token\nBudget %"], fontsize=8.5, fontweight="bold")
        ax1.set_xlabel("Cumulative Share of Episode (%)", fontsize=8.5)
    else:
        ax1.text(0.5, 0.5, "No spans available", ha="center", va="center", fontsize=10)
    ax1.set_title("1. Dead-Weight Wire Bloat Flamegraph (Token Width vs. AtP* + Full-GQA Saliency)", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel 2: Working-Memory Cachegrind
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#FFFFFF")
    ct_rows: List[Dict[str, Any]] = list(ep.get("cache_thrash") or [])
    swa_rows: List[Dict[str, Any]] = list(ep.get("swa_evictions") or [])
    if ct_rows:
        x_idx = np.arange(len(ct_rows))
        width = 0.36
        has_dn = any(r.get("deltanet_thrash_ratio") is not None for r in ct_rows)
        rhos = [float(r.get("deltanet_thrash_ratio") or 0.0) for r in ct_rows]
        cols_pct = [100.0 * float(r.get("key_collision_density", 0.0)) for r in ct_rows]
        bar_colors = ["#DC2626" if r.get("flagged_thrash") else "#2563EB" for r in ct_rows]
        if has_dn:
            bars1 = ax2.bar(x_idx - width / 2, rhos, width=width, color=bar_colors, alpha=0.88, label="DeltaNet Self-Erasure ρ_thrash")
            ax2.axhline(_pkg.DEFAULT_THRASH_RATIO_WARN, color="#DC2626", linestyle="--", linewidth=1.1, label=f"Thrash Warn ({_pkg.DEFAULT_THRASH_RATIO_WARN:.1f}x)")
            ax2.set_ylabel("DeltaNet Self-Erasure Ratio (ρ_thrash)", fontsize=8.5, color="#1E3A8A")
            for b, val in zip(bars1, rhos):
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{val:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax2_r = ax2.twinx()
            bars2 = ax2_r.bar(x_idx + width / 2, cols_pct, width=width, color="#F59E0B", alpha=0.78, label="Repeated-Key Collision % (cos>0.85)")
            ax2_r.axhline(100.0 * _pkg.DEFAULT_KEY_COLLISION_WARN, color="#D97706", linestyle=":", linewidth=1.1)
            ax2_r.set_ylabel("Intra-Span Key Collision (%)", fontsize=8.5, color="#B45309")
            ax2_r.set_ylim(0.0, max(100.0, max(cols_pct, default=0.0) * 1.18))
            for b, val in zip(bars2, cols_pct):
                ax2_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.3, color="#92400E")
        else:
            bars2 = ax2.bar(x_idx, cols_pct, width=0.48, color=bar_colors, alpha=0.85)
            ax2.axhline(100.0 * _pkg.DEFAULT_KEY_COLLISION_WARN, color="#DC2626", linestyle="--", linewidth=1.1, label=f"Key-Collision Warn ({100.0 * _pkg.DEFAULT_KEY_COLLISION_WARN:.0f}%)")
            ax2.set_ylabel("Intra-Span Key Collision (%)", fontsize=8.5)
            ax2.set_ylim(0.0, max(100.0, max(cols_pct, default=0.0) * 1.18))
            for b, val in zip(bars2, cols_pct):
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels([_short_label(r.get("label") or r.get("span_id"), 16) for r in ct_rows], rotation=14, ha="right", fontsize=8.0)
        if swa_rows:
            top_swa = swa_rows[0]
            ax2.text(0.02, 0.93, f"SWA Eviction: '{top_swa['casualty_span_id']}' blinded (dist={top_swa['casualty_distance_tokens']} > W={top_swa['swa_window']}; blocker='{top_swa['top_blocker_span_id']}' blame={top_swa['top_blocker_blame']:.1f})", transform=ax2.transAxes, fontsize=7.6, va="top", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#DC2626"})
        ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.85)
    else:
        ax2.text(0.5, 0.5, "No observation spans to profile", ha="center", va="center", fontsize=10)
    ax2.set_title("2. Working-Memory Cachegrind (DeltaNet Self-Erasure & Key Collision / SWA)", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel 3: Layerwise Decision Margin m(l)
    ax3 = fig.add_subplot(gs[1, 0], facecolor="#FFFFFF")
    wo_rows: List[Dict[str, Any]] = list(ep.get("washout") or [])
    if wo_rows:
        curve_colors = ["#0F766E", "#2563EB", "#7C3AED", "#DB2777"]
        max_L = max((len(r.get("layer_margins") or []) for r in wo_rows), default=1)
        ax3.axhspan(-8.0, _pkg.DEFAULT_WASHOUT_AFFORDANCE_FLOOR, color="#FEE2E2", alpha=0.35, label=f"Missing Affordance (< {_pkg.DEFAULT_WASHOUT_AFFORDANCE_FLOOR:.1f})")
        ax3.axhline(0.0, color="#64748B", linewidth=0.9)
        for idx_c, r in enumerate(wo_rows[:4]):
            margins = r.get("layer_margins") or []
            if not margins:
                continue
            xs = np.arange(1, len(margins) + 1)
            cls = str(r.get("classification", "CLEAN_RESOLUTION"))
            c_line = "#DC2626" if cls != "CLEAN_RESOLUTION" else curve_colors[idx_c % len(curve_colors)]
            lbl = f"{_short_label(r.get('span_id'), 12)} [{r.get('target_token')!r} vs {r.get('foil_token')!r}] -> {cls}"
            ax3.plot(xs, margins, marker="o", markersize=3.5, linewidth=2.0, color=c_line, label=lbl)
            if cls == "LATE_CLUTTER_WASHOUT":
                heads_str = ", ".join(f"{h['head_label']}->{_short_label(h['top_attended_span_id'], 14)}({h['head_dla']:+.2f})" for h in (r.get("overwriting_gqa_heads") or [])[:3])
                y_off = margins[-1] - (1.8 + 2.2 * idx_c)
                ax3.annotate(f"Drop -{r.get('washout_drop', 0.0):.2f} logits\n{heads_str}", xy=(len(margins), margins[-1]), xytext=(max(1.5, len(margins) * 0.24), y_off), arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.1}, fontsize=7.2, color="#991B1B", bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"})
        ax3.set_xlim(1, max(2, max_L))
        ax3.set_xlabel("Decoder Layer l (1 .. L)", fontsize=8.5)
        ax3.set_ylabel("Logit-Lens Margin m(l) [logits]", fontsize=8.5)
        ax3.legend(loc="best", fontsize=7.3, framealpha=0.88)
    else:
        ax3.text(0.5, 0.5, "No decision cursors evaluated", ha="center", va="center", fontsize=10)
    ax3.set_title("3. Mid-Layer d' Washout vs. Missing-Wire-Affordance Classifier", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax3.grid(True, linestyle=":", alpha=0.45)

    # Panel 4: Cursive Motor Tax & Causal-Order Entropy Skyline
    ax4 = fig.add_subplot(gs[1, 1], facecolor="#FFFFFF")
    mt_rows: List[Dict[str, Any]] = list(ep.get("motor_tax") or [])
    co_rows: List[Dict[str, Any]] = list(ep.get("causal_order") or [])
    if mt_rows:
        focus_mt = max(mt_rows, key=lambda r: (1 if r.get("flagged_motor_tax") else 0, float(r.get("syntax_tokens", 0)), float(r.get("num_tokens", 0))))
        ents = list(focus_mt.get("token_entropy_bits") or [])
        is_syn = list(focus_mt.get("token_is_syntax") or [])
        if ents:
            xs = np.arange(len(ents))
            ax4.bar(xs, ents, width=0.82, color=["#DC2626" if s else "#0D9488" for s in is_syn], alpha=0.86)
            ax4.set_xlabel(f"Generated Token Offset in '{focus_mt.get('label') or focus_mt.get('span_id')}' (Red = Structural/Escape {focus_mt.get('syntax_token_pct', 0.0):.1f}% tok / {focus_mt.get('syntax_nll_bits_pct', 0.0):.1f}% NLL bits; Teal = Semantic)", fontsize=8.0)
            ax4.set_ylabel("Token Uncertainty H(t) [bits]", fontsize=8.5)
            matching_co = next((c for c in co_rows if c.get("span_id") == focus_mt.get("span_id")), None)
            if matching_co and int(matching_co.get("num_semantic_tokens", 0)) >= 2:
                half_x = len(ents) / 2.0
                e_early = float(matching_co.get("early_semantic_entropy_bits", 0.0))
                e_late = float(matching_co.get("late_semantic_entropy_bits", 0.0))
                inv_r = float(matching_co.get("inversion_ratio", 1.0))
                ax4.plot([0, half_x], [e_early, e_early], color="#7C3AED", linestyle="--", linewidth=1.8, label=f"Early Sem H={e_early:.2f}b")
                ax4.plot([half_x, max(1, len(ents) - 1)], [e_late, e_late], color="#1D4ED8", linestyle="-.", linewidth=1.8, label=f"Late Sem H={e_late:.2f}b (Inversion={inv_r:.2f}x)")
                ax4.legend(loc="upper right", fontsize=7.5, framealpha=0.88)
        else:
            ax4.text(0.5, 0.5, "Empty action span", ha="center", va="center", fontsize=10)
    else:
        ax4.text(0.5, 0.5, "No generated action spans profiled", ha="center", va="center", fontsize=10)
    ax4.set_title("4. Cursive Motor-Formatting Tax & Front-Loaded Causal-Order Entropy", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax4.grid(axis="y", linestyle=":", alpha=0.45)

    # Bottom Ledger
    ax_leg = fig.add_subplot(gs[2, :], facecolor="#0F172A" if warnings else "#ECFDF5")
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])
    for spine in ax_leg.spines.values():
        spine.set_edgecolor(banner_color)
        spine.set_linewidth(1.4)
    if warnings:
        lines = [_short_label(f"[{w['severity']}] #{idx_w} ({w['detector']} :: {w['span_id']}, val={w['metric_value']:.2f}): {w['plain_diagnosis']}", 168) for idx_w, w in enumerate(warnings[:5], 1)]
        if len(warnings) > 5:
            lines.append(f"... +{len(warnings) - 5} additional warning(s) in wire_friction_report.json")
        ax_leg.text(0.012, 0.5, "\n".join(lines), ha="left", va="center", fontsize=7.8, family="monospace", color="#F8FAFC")
    else:
        ax_leg.text(0.5, 0.5, "CLEAN WIRE PASS (0 FRICTION WARNINGS): Header-once observations, compact high-saliency context, un-washed decision margins, and zero cursive re-transcription tax.", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#065F46")

    fig.savefig(out_path, dpi=165)
    plt.close(fig)
    return out_path
