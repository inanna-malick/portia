"""DeltaNet erasure and BPE payload-divergence plates."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg
from portia_schemas.sql_modes import mode_token_piece
from .harvest import comparison_labels

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch

from .lineage import BranchWireSpan
from .span_forward import _checkpoint_pieces
from worker_common.utf8_stream import IncrementalUtf8Decoder


def render_sibling_deltanet_erasure_card(
    model: torch.nn.Module,
    tokenizer: Any,
    model_id: str,
    pair_meta: Dict[str, Any],
    pass_wire_text: Optional[str],
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    active_bank: str = "OrientTrunk",
    pass_spans: Optional[Sequence[BranchWireSpan]] = None,
    fail_spans: Optional[Sequence[BranchWireSpan]] = None,
) -> Dict[str, Any]:
    """
    Lens 4 (`deltanet_erasure`):
      Unrolls exact fp32 Yang et al. 3-term `Gated-DeltaNet` recurrence (`Stale Carryover` vs
      `Householder Key-Erasure` vs `Fresh Write`) + `Penult/Final Full-GQA` handoff with incremental
      per-span `CartridgeBankMounter` switching (`use_cache=True` up to cursor)!
    """
    layers = _pkg._get_layers(model)
    tgt_l = max(0, len(layers) - 2)
    reference_label, target_label, _ = comparison_labels(pair_meta)
    has_reference = pass_wire_text is not None and pair_meta.get("pass_node_id") is not None
    fail_tok_spans = _pkg._resolve_token_spans(
        tokenizer, fail_wire_text, fail_spans, max_tokens=1280, cursor_bank=active_bank
    )
    if not _pkg.has_gated_deltanet_layers(model):
        def cropped(spans):
            return [_pkg.BranchWireSpan(b, b, tokenizer.decode(ids) if r == "env_socket" else "", r, tuple(ids))
                    for b, r, ids in spans]
        f_spans_obj = cropped(fail_tok_spans)
        if has_reference and pass_wire_text is not None:
            p_tok_s = _pkg._resolve_token_spans(tokenizer, pass_wire_text, pass_spans, max_tokens=1280, cursor_bank=active_bank)
            p_spans_obj = cropped(p_tok_s)
            pass_res = _pkg._compute_branch_forward_and_span_atp(model, tokenizer, p_spans_obj, pos_tok_id, neg_tok_id, manifest)
        else:
            pass_res = _pkg._compute_branch_forward_and_span_atp(model, tokenizer, f_spans_obj, pos_tok_id, neg_tok_id, None)
        fail_res = _pkg._compute_branch_forward_and_span_atp(model, tokenizer, f_spans_obj, pos_tok_id, neg_tok_id, manifest)

        fig, (ax_note, ax_gqa) = _pkg.plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=150, constrained_layout=True)
        ax_note.axis("off")
        ax_note.text(
            0.5,
            0.5,
            f"{_pkg.PURE_FULL_GQA_ANNOTATION}\n\n"
            f"Model: {model_id} ({len(layers)} Full-GQA layers)\n"
            "DeltaNet-only 3-term recurrent & Householder erasure panels skipped.\n"
            f"Pass/Base margin={pass_res['final_layer_margin']:+.2f} | Fail margin={fail_res['final_layer_margin']:+.2f}",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f0f4f8", "edgecolor": "#2b83ba"},
        )
        lx = _pkg.np.arange(len(fail_res["attn_dla"]))
        ax_gqa.bar(lx - 0.18, fail_res["attn_dla"], 0.35, label="Full-GQA Attn DLA", color="#2b83ba")
        ax_gqa.bar(lx + 0.18, fail_res["mlp_dla"], 0.35, label="SwiGLU MLP (+ΔW) DLA", color="#d7191c")
        ax_gqa.axhline(0.0, color="#222222", linewidth=0.9)
        ax_gqa.set_xticks(lx[::2])
        ax_gqa.set_xticklabels([f"L{l:02d}" for l in lx[::2]], fontsize=7.5)
        ax_gqa.set_ylabel(f"DLA ({pair_meta['pos_mode']} - {pair_meta['neg_mode']})")
        ax_gqa.set_title(f"{_pkg.PURE_FULL_GQA_ANNOTATION} — Sublayer DLA", fontsize=9.5, fontweight="bold")
        ax_gqa.legend(loc="upper left", fontsize=8.0)
        ax_gqa.grid(axis="y", alpha=0.25)
        fig.suptitle(
            f"Lens 4: {_pkg.PURE_FULL_GQA_ANNOTATION} | {pair_meta['tree_id']} n={pair_meta['fail_node_id']}"
            + ("\n" + pair_meta["cartridge_header"] if "cartridge_header" in pair_meta else ""),
            fontsize=11.0,
            fontweight="bold",
        )
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150)
        _pkg.plt.close(fig)
        return {
            "figure": str(out_png),
            "skipped_deltanet_panels": True,
            "architecture_topology": "pure_gqa",
            "architecture_annotation": _pkg.PURE_FULL_GQA_ANNOTATION,
            "deltanet_layer_count": 0,
            "full_gqa_layer_count": len(layers),
            "pass_logit_margin": float(pass_res["final_layer_margin"]),
            "fail_logit_margin": float(fail_res["final_layer_margin"]),
            "fail_sql_span_attribution": None,
        }

    from ..scopes.deltanet_state_scope import DeltaNetStateScope, render_deltanet_householder_erasure_vs_gqa_card
    fail_ids_trunc = [tid for _, _, s_ids in fail_tok_spans for tid in s_ids]
    fail_txt = tokenizer.decode(fail_ids_trunc) if fail_ids_trunc else _pkg._truncate_wire_text_by_tokens(tokenizer, fail_wire_text, max_tokens=1280)
    if has_reference and pass_wire_text is not None:
        pass_tok_spans = _pkg._resolve_token_spans(
            tokenizer, pass_wire_text, pass_spans, max_tokens=1280, cursor_bank=active_bank
        )
        pass_ids_trunc = [tid for _, _, s_ids in pass_tok_spans for tid in s_ids]
        pass_txt = tokenizer.decode(pass_ids_trunc) if pass_ids_trunc else _pkg._truncate_wire_text_by_tokens(tokenizer, pass_wire_text, max_tokens=1280)
    else:
        pass_tok_spans = fail_tok_spans
        pass_ids_trunc = fail_ids_trunc
        pass_txt = fail_txt

    with _pkg.torch.no_grad(), _pkg.CartridgeBankMounter(model, manifest) as mounter:
        if has_reference:
            proxy_pass = _pkg._IncrementalSpanScheduledModelProxy(model, mounter, manifest, pass_tok_spans)
            scope_pass = DeltaNetStateScope(model=proxy_pass, tokenizer=tokenizer, model_name=model_id)
        else:
            if manifest is not None:
                mounter.mount_stock_w0()
            proxy_pass = _pkg._IncrementalSpanScheduledModelProxy(model, mounter, None, pass_tok_spans)
            scope_pass = DeltaNetStateScope(model=proxy_pass, tokenizer=tokenizer, model_name=model_id)
        pass_ana = scope_pass.analyze_trajectory(
            pass_txt,
            pos_tok_id=pos_tok_id,
            neg_tok_id=neg_tok_id,
            target_layer=tgt_l,
            skip_coat_hooks=True,
            input_ids_override=pass_ids_trunc,
        )
        proxy_fail = _pkg._IncrementalSpanScheduledModelProxy(model, mounter, manifest, fail_tok_spans)
        scope_fail = DeltaNetStateScope(model=proxy_fail, tokenizer=tokenizer, model_name=model_id)
        fail_ana = scope_fail.analyze_trajectory(
            fail_txt,
            pos_tok_id=pos_tok_id,
            neg_tok_id=neg_tok_id,
            target_layer=tgt_l,
            skip_coat_hooks=True,
            input_ids_override=fail_ids_trunc,
        )

    r3c_lbl = (
        f"{reference_label} n={pair_meta['pass_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
        if has_reference
        else f"FAIL Base W_0 n={pair_meta['fail_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
    )
    r8a_lbl = (
        f"{target_label} n={pair_meta['fail_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
        if has_reference
        else f"FAIL Cartridge n={pair_meta['fail_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
    )
    render_deltanet_householder_erasure_vs_gqa_card(
        out_png,
        r3c_analysis=pass_ana,
        r8a_analysis=fail_ana,
        r3c_label=r3c_lbl,
        r8a_label=r8a_lbl,
        subtitle=pair_meta.get("cartridge_header"),
    )
    return {
        "figure": str(out_png),
        "pass_logit_margin": float(pass_ana.get("logit_margin", 0.0)),
        "fail_logit_margin": float(fail_ana.get("logit_margin", 0.0)),
        "fail_sql_span_attribution": fail_ana.get("sql_span_attribution"),
    }


def _align_ref_to_observed_whitespace(obs_payload: str, ref_payload: str) -> str:
    """
    Preserve `obs_payload`'s exact multi-line/indentation prefix up to the first non-whitespace
    semantic divergence against `ref_payload` so BPE LCP lands on semantic SQL tokens (`COALESCE`
    vs `SUM`) rather than benign `' \\n    '` vs `' '` formatting differences.
    """
    i_obs = 0
    i_ref = 0
    n_obs = len(obs_payload)
    n_ref = len(ref_payload)
    open_delims = ",("
    close_delims = ")"
    while i_obs < n_obs and i_ref < n_ref:
        obs_ws = obs_payload[i_obs].isspace()
        ref_ws = ref_payload[i_ref].isspace()
        if obs_ws and ref_ws:
            while i_obs < n_obs and obs_payload[i_obs].isspace():
                i_obs += 1
            while i_ref < n_ref and ref_payload[i_ref].isspace():
                i_ref += 1
        elif obs_ws and ((i_obs > 0 and obs_payload[i_obs - 1] in open_delims) or ref_payload[i_ref] in close_delims):
            while i_obs < n_obs and obs_payload[i_obs].isspace():
                i_obs += 1
        elif ref_ws and ((i_ref > 0 and ref_payload[i_ref - 1] in open_delims) or obs_payload[i_obs] in close_delims):
            while i_ref < n_ref and ref_payload[i_ref].isspace():
                i_ref += 1
        elif obs_payload[i_obs] == ref_payload[i_ref]:
            i_obs += 1
            i_ref += 1
        else:
            break
    if i_obs == n_obs and i_ref == n_ref:
        return obs_payload
    return obs_payload[:i_obs] + ref_payload[i_ref:]


def _recorded_payload_prefix(node, index, mode, observed, tokenizer):
    """Locate the actual first payload token and preserve straddled relay-bank boundaries."""
    turn = node["depth"] + index
    spans = []
    label_seen = False
    for raw in node["rollout"]["spans"]:
        relay = raw["kind"].get("AssistantRelaySpan", {})
        if relay.get("turn_index") != turn:
            continue
        phase = relay["phase"]
        label_seen |= phase == "ModeLabel"
        if label_seen:
            spans.append(BranchWireSpan(raw["requested_bank"], raw["resolved_bank"], raw["text"],
                                        "div_" + phase, tuple(raw["token_ids"]), phase))
    _pkg._resolve_token_spans(tokenizer, "", spans, max_tokens=0)
    wire = "".join(s.text for s in spans)
    opener = "\n" + _pkg.MODE_ROUTE_TAGS[mode][0] + "\n"
    before, found, payload = wire.partition(opener)
    if not found or not payload.startswith(observed):
        return None
    start = len((before + opener).encode())
    end = start + len(observed.encode())
    piece = _checkpoint_pieces(tokenizer)
    edges = [0]
    tokens = [t for span in spans for t in span.token_ids]
    for t in tokens:
        edges.append(edges[-1] + len(piece(t)))
    if start not in edges or end not in edges:
        # Comparing separately tokenized candidate payloads needs a physical body boundary.
        return None
    lo, hi = edges.index(start), edges.index(end)
    return tokens[lo:hi], lo, spans


def reconstruct_payload_bpe_divergence_spans(
    episode: Dict[str, Any],
    node_id: int,
    failure_pkt: Optional[Dict[str, Any]],
    tokenizer: Any,
) -> Optional[Dict[str, Any]]:
    """
    Lens 5 (`payload_divergence`):
      Locate the exact BPE Longest Common Prefix (`LCP`) inside `<sql>` / `<to_user>` where the
      node's observed payload diverged from `reference_sql` (or polarity-safe refusal stem), and
      reconstruct the 4-span wire stopping right BEFORE the diverging token!
    """
    nodes_by_id = {int(n["node_id"]): n for n in episode.get("nodes", [])}
    node = nodes_by_id[node_id]
    turns = node.get("turns") or []
    ref_sql_list = (failure_pkt or {}).get("reference_sql") or []

    chosen_turn_idx: Optional[int] = None
    canon_mode: str = "Read"
    plan_txt: str = ""
    obs_payload: str = ""
    ref_payload: str = ""

    if ref_sql_list:
        ref_writes = [
            str(s).strip()
            for s in ref_sql_list
            if str(s).strip().upper().startswith(("INSERT", "UPDATE", "DELETE"))
        ]
        if ref_writes:
            cand_ref_w = ref_writes[-1]
            for idx_t in range(len(turns) - 1, -1, -1):
                m_c, pay = _pkg._extract_turn_mode_and_payload(turns[idx_t]["action"])
                if m_c == "Write" and pay.strip():
                    obs_w = pay.strip()
                    if _pkg._align_ref_to_observed_whitespace(obs_w, cand_ref_w) != obs_w:
                        chosen_turn_idx = idx_t
                        canon_mode = "Write"
                        plan_txt = turns[idx_t].get("plan", "")
                        obs_payload = obs_w
                        ref_payload = cand_ref_w
                        break
        if chosen_turn_idx is None:
            ref_reads = [
                str(s).strip()
                for s in ref_sql_list
                if not str(s).strip().upper().startswith(("INSERT", "UPDATE", "DELETE"))
            ]
            ref_payload = ref_reads[0] if (ref_writes and ref_reads) else str(ref_sql_list[-1]).strip()
            want_write = ref_payload.upper().lstrip().startswith(("INSERT", "UPDATE", "DELETE"))
            for idx_t in range(len(turns) - 1, -1, -1):
                m_c, pay = _pkg._extract_turn_mode_and_payload(turns[idx_t]["action"])
                if (want_write and m_c == "Write") or (not want_write and m_c == "Read"):
                    chosen_turn_idx = idx_t
                    canon_mode = m_c
                    plan_txt = turns[idx_t].get("plan", "")
                    obs_payload = pay.strip()
                    break
        if chosen_turn_idx is None and failure_pkt and failure_pkt.get("abort_diagnostic"):
            ab = failure_pkt["abort_diagnostic"]
            in_m = _pkg.MODE_CANONICAL.get(str(ab.get("in_flight_mode", "Read")).lower(), "Read")
            if in_m in ("Read", "Write") and ab.get("partial_payload"):
                chosen_turn_idx = len(turns)
                canon_mode = in_m
                plan_txt = str(ab.get("in_flight_plan", ""))
                obs_payload = str(ab.get("partial_payload", "")).strip()

    if chosen_turn_idx is None and turns:
        last_m, last_pay = _pkg._extract_turn_mode_and_payload(turns[-1]["action"])
        if last_m == "Abstain":
            chosen_turn_idx = len(turns) - 1
            canon_mode = "Abstain"
            plan_txt = turns[-1].get("plan", "")
            obs_payload = last_pay
            ref_payload = "The " if not last_pay.startswith("The ") else "Cannot proceed because "

    if chosen_turn_idx is None or not ref_payload or not obs_payload or obs_payload == ref_payload:
        return None

    aligned_ref_payload = (
        _pkg._align_ref_to_observed_whitespace(obs_payload, ref_payload)
        if canon_mode in ("Read", "Write", "Probe")
        else ref_payload
    )
    if obs_payload == aligned_ref_payload:
        return None

    ref_ids = tokenizer.encode(aligned_ref_payload, add_special_tokens=False)
    base_rec = _pkg.reconstruct_node_lineage_spans(episode, node_id, stop_before_turn=chosen_turn_idx)
    recorded = None
    if base_rec["wire_provenance"] == "recorded_rollout":
        recorded = _recorded_payload_prefix(node, chosen_turn_idx, canon_mode, obs_payload, tokenizer)
        if recorded is None:
            return None
    obs_ids = recorded[0] if recorded else tokenizer.encode(obs_payload, add_special_tokens=False)
    lcp_len = 0
    while lcp_len < len(ref_ids) and lcp_len < len(obs_ids) and ref_ids[lcp_len] == obs_ids[lcp_len]:
        lcp_len += 1
    if lcp_len >= len(ref_ids) or lcp_len >= len(obs_ids):
        return None

    pos_tid = int(ref_ids[lcp_len])
    neg_tid = int(obs_ids[lcp_len])
    if recorded:
        piece = _checkpoint_pieces(tokenizer)
        lcp_text = IncrementalUtf8Decoder().decode(b"".join(map(piece, obs_ids[:lcp_len])))
    else:
        lcp_text = tokenizer.decode(obs_ids[:lcp_len]) if lcp_len > 0 else ""

    wire_style = base_rec["wire_style"]
    open_tag, _ = _pkg.MODE_ROUTE_TAGS[canon_mode]
    spans = list(base_rec["spans"])
    if recorded:
        remaining = recorded[1] + lcp_len
        decoder = IncrementalUtf8Decoder()
        phase = None
        for span in recorded[2]:
            if remaining == 0:
                break
            if span.recorded_phase != phase:
                decoder.reset()
            phase = span.recorded_phase
            ids = span.token_ids[:remaining]
            text = decoder.decode(b"".join(map(piece, ids)))
            spans.append(span._replace(text=text, token_ids=ids))
            remaining -= len(ids)
        spans[-1] = spans[-1]._replace(span_role="payload_divergence_cursor")
    elif wire_style == "post_think_direct":
        spans.extend(
            [
                _pkg.BranchWireSpan("OrientTrunk", "OrientTrunk", f"{mode_token_piece(canon_mode)}]", "div_orient"),
                _pkg.BranchWireSpan(
                    f"ModePayload:{canon_mode}",
                    f"ModePayload:{canon_mode}",
                    f"\n{open_tag}\n{lcp_text}",
                    "payload_divergence_cursor",
                ),
            ]
        )
    else:
        clean_plan = plan_txt.rstrip("\r\n")
        plan_sep = "" if not clean_plan else " "
        spans.extend(
            [
                _pkg.BranchWireSpan("OrientTrunk", "OrientTrunk", f"{mode_token_piece(canon_mode)}]", "div_orient"),
                _pkg.BranchWireSpan(f"ModePlan:{canon_mode}", f"ModePlan:{canon_mode}", f"\nPlan:{plan_sep}{clean_plan}\n", "div_plan"),
                _pkg.BranchWireSpan(
                    f"ModePayload:{canon_mode}",
                    f"ModePayload:{canon_mode}",
                    f"</think>\n{open_tag}\n{lcp_text}",
                    "payload_divergence_cursor",
                ),
            ]
        )
    return {
        "turn_index": chosen_turn_idx,
        "canon_mode": canon_mode,
        "lcp_bpe_tokens": lcp_len,
        "lcp_prefix_text": lcp_text,
        "ref_payload": ref_payload,
        "obs_payload": obs_payload,
        "pos_tok_id": pos_tid,
        "neg_tok_id": neg_tid,
        "pos_tok_str": repr(tokenizer.decode([pos_tid]))[1:-1],
        "neg_tok_str": repr(tokenizer.decode([neg_tid]))[1:-1],
        "spans": spans,
    }


def render_payload_bpe_divergence_card(
    model: torch.nn.Module,
    tokenizer: Any,
    pair_meta: Dict[str, Any],
    div_spec: Dict[str, Any],
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
) -> Dict[str, Any]:
    """Render 2x2 Mid-Payload BPE-Divergence Cursor X-Ray (`Base W_0` vs `Mounted ModePayload Cartridge`)."""
    pos_tid = div_spec["pos_tok_id"]
    neg_tid = div_spec["neg_tok_id"]
    pos_lbl = div_spec["pos_tok_str"]
    neg_lbl = div_spec["neg_tok_str"]
    base_res = _pkg._compute_branch_forward_and_span_atp(model, tokenizer, div_spec["spans"], pos_tid, neg_tid, None)
    cart_res = _pkg._compute_branch_forward_and_span_atp(model, tokenizer, div_spec["spans"], pos_tid, neg_tid, manifest)

    fig = _pkg.plt.figure(figsize=(18.5, 11.5), dpi=155, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.85, 1.0])

    for col_i, (lbl, g) in enumerate((("Base W_0 at BPE Divergence", base_res), ("Mounted Cartridge at BPE Divergence", cart_res))):
        ax_hm = fig.add_subplot(gs[0, col_i])
        _pkg.sns.heatmap(
            g["diff_grid"],
            ax=ax_hm,
            cmap="RdBu_r",
            vmin=-10.0,
            vmax=10.0,
            annot=_pkg.np.array(g["top1_grid"], dtype=object),
            fmt="",
            annot_kws={"size": 6.4},
            cbar=(col_i == 1),
            xticklabels=g["tok_labels"],
            yticklabels=[f"L{l:02d}" for l in range(g["diff_grid"].shape[0])],
        )
        ax_hm.invert_yaxis()
        ax_hm.set_title(
            f"{lbl} (Bank: ModePayload:{div_spec['canon_mode']})\n"
            f"logit({pos_lbl!r}) - logit({neg_lbl!r}) = {g['final_layer_margin']:+.2f} (mid_peak={g['mid_layer_peak_margin']:+.2f})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_hm.tick_params(axis="x", rotation=35, labelsize=7.5)

    ax_dla = fig.add_subplot(gs[1, 0])
    lx = _pkg.np.arange(len(cart_res["attn_dla"]))
    ax_dla.bar(lx - 0.18, cart_res["attn_dla"], 0.35, label="Attn / DeltaNet DLA", color="#2b83ba")
    ax_dla.bar(lx + 0.18, cart_res["mlp_dla"], 0.35, label="SwiGLU MLP (+ΔW) DLA", color="#d7191c")
    ax_dla.axhline(0.0, color="#222222", linewidth=0.9)
    ax_dla.set_xticks(lx[::2])
    ax_dla.set_xticklabels([f"L{l:02d}" for l in lx[::2]], fontsize=7.5)
    ax_dla.set_ylabel(f"DLA ({pos_lbl!r} - {neg_lbl!r})")
    ax_dla.set_title("Sublayer DLA at Exact BPE Divergence Cursor", fontsize=9.5, fontweight="bold")
    ax_dla.legend(loc="upper left", fontsize=8)
    ax_dla.grid(axis="y", alpha=0.25)

    ax_sp = fig.add_subplot(gs[1, 1])
    sp_items = list(cart_res["span_attribution"].items())
    ax_sp.barh([k for k, _ in sp_items], [100.0 * v for _, v in sp_items], color="#f46d43")
    ax_sp.set_xlim(0, 100)
    ax_sp.set_xlabel("Upstream AtP* Saliency Share (%)")
    top_toks = ", ".join(f"{t}({100*w:.0f}%)" for t, _, w in cart_res["top_atp_tokens"][:5])
    ax_sp.set_title(f"Did Reference Key Survive in KV? Top AtP* Tokens: {top_toks}", fontsize=9.0, fontweight="bold")
    ax_sp.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Mid-Payload BPE-Divergence X-Ray: {pair_meta['tree_id']} n={pair_meta['fail_node_id']} (Turn {div_spec['turn_index']}, "
        f"LCP={div_spec['lcp_bpe_tokens']} BPE toks) | Ref={pos_lbl!r} vs Obs={neg_lbl!r}"
        + ("\n" + pair_meta["cartridge_header"] if "cartridge_header" in pair_meta else ""),
        fontsize=11.5,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=155)
    _pkg.plt.close(fig)
    return {
        "figure": str(out_png),
        "turn_index": div_spec["turn_index"],
        "canon_mode": div_spec["canon_mode"],
        "lcp_bpe_tokens": div_spec["lcp_bpe_tokens"],
        "lcp_prefix_preview": div_spec["lcp_prefix_text"][-80:],
        "ref_token": pos_lbl,
        "obs_token": neg_lbl,
        "base_final_margin": base_res["final_layer_margin"],
        "cart_final_margin": cart_res["final_layer_margin"],
        "cart_mid_peak_margin": cart_res["mid_layer_peak_margin"],
        "span_attribution": cart_res["span_attribution"],
        "top_atp_tokens": cart_res["top_atp_tokens"],
    }
