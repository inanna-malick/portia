"""
`scripts/mech_interp/branch_tree_xray.py` — First-Class `ScenarioBranchTree` Context-Window
Spot-Checker & Differential Adjacent-Sibling / Iso-Context Multi-Scale Activation X-Ray Engine.

Reads `portia-lab nursery --out-json eval_*.json` (`ProceduralTreeSweepReport`) directly:
  1. Verifies `ungraded == 0` and spot-checks `lineage == "unbroken"` multi-room `d = 0 -> 1 -> 2`
     context windows, reconstructing the exact 4-span `RelayMachine` wire (`replay.rs:23-88`).
  2. Auto-discovers `ΔPrefix = 0` adjacent `Pass vs Fail` sibling branch pairs (children sharing the
     identical `d = 0` or `d = 1` ancestor prefix) and cross-scale divergences (`0.8B ⋈ 2B ⋈ 4B`
     on the identical `(tree_id, node_id)` context window).
  3. Replays the exact `[t_0, t_e)` `CartridgeBankMounter` schedule in PyTorch and renders 4-panel
     differential `.png` X-ray cards:
       - Panel A/B: `(Layer × Token)` `Patchscopes + DLA` heatmaps on `Sibling Pass` vs `Sibling Fail`
         (`Base W_0` and `Mounted Cartridge`) with all 6 mode logits & top-1 decoded tokens.
       - Panel C: Sublayer `Attn/DeltaNet` vs `SwiGLU MLP` Direct Logit Attribution (`DLA`) across layers.
       - Panel D: Upstream Context-Window Span Attribution (`AtP*` gradient-×-input saliency across
         `Ancestor Rooms`, `Current User Prompt`, `Schema DESCRIBE`, `<tool_response> Rows`, `Plan:`).
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import types
from types import SimpleNamespace
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from ..frontier_db import (
    MODE_CANONICAL,
    _extract_turn_mode_and_payload,
    _infer_expected_vs_observed_modes,
    _is_pass_verdict,
    _is_failed_verdict,
    _verdict_tier,
    records_stock_nursery_run,
)
from ..model_hooks import (
    CartridgeBankMounter,
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
    apply_exact_rmsnorm,
    load_qwen_for_mech_interp,
    logits_to_keep_kwargs,
    model_supports_logits_to_keep,
    select_last_token_logits,
    slice_sequence_to_pos,
)
from ..scopes.dark_atlas_scope import (
    DarkAtlasBundle,
    PlatosKeyMap,
    compute_wu_topk_basis,
    decode_vector_against_rotated_atlas,
    load_dark_atlas_bundle,
    summarize_dark_atlas_scores,
)
from worker_common.banks import canonical_manifest_bank, resolve_fallback_bank_key

from .divergence_plates import (
    _align_ref_to_observed_whitespace,
    reconstruct_payload_bpe_divergence_spans,
    render_payload_bpe_divergence_card,
    render_sibling_deltanet_erasure_card,
)
from .harvest import (
    _extract_category_arm_fields,
    _extract_stop_token_from_reason,
    _infer_category_targets,
    _infer_category_targets_and_cursor,
    pair_cartridge_source,
    resolve_replay_cartridge,
    _load_xray_eval_source_impl,
    _normalize_category_model_family,
    _resolve_epoch_cartridge_path,
    discover_differential_branch_pairs,
    load_xray_eval_source,
)
from .lineage import (
    MissingTurnFraming,
    ALL_XRAY_LENSES,
    MISSING_FAILURE_PROMPT_TOKENS_MSG,
    MODE_ROUTE_TAGS,
    POST_THINK_MODE_OPEN_FRAMING,
    POST_THINK_TURN_OPEN_PREFILL,
    PURE_FULL_GQA_ANNOTATION,
    _MissingCapturedPromptTokensError,
    _is_terminal_yield_turn,
    emit_settled_turn_wire_spans,
    has_gated_deltanet_layers,
    parse_requested_lenses,
    reconstruct_node_lineage_spans,
    spot_check_eval_report_context_windows,
)
from .overview import (
    _build_pair_dark_atlas_profile,
    _capture_cursor_pre_mlp_states,
    _compute_branch_forward_and_span_atp,
    render_sibling_branch_xray_card,
)
from .receptor_plates import (
    _CATEGORY_DOMAINS,
    _CATEGORY_NEXT_ACTION_PATCHSCOPE_PROMPT,
    _CATEGORY_OBSERVED_STATE_PATCHSCOPE_PROMPT,
    _SQL_NEXT_ACTION_PATCHSCOPE_PROMPT,
    _SQL_OBSERVED_STATE_PATCHSCOPE_PROMPT,
    _is_category_pair_meta,
    _truncate_wire_text_by_tokens,
    render_head_and_receptor_microscope_card,
    render_neuron_atp_and_multitoken_patchscopes_card,
)
from portia_schemas.sql_modes import resolve_mode_token_ids

from .span_forward import (
    BranchWireSpan,
    resolve_target_token_id,
    _analysis_bank,
    _IncrementalSpanScheduledModelProxy,
    _TURN_BLOCK_RE,
    _make_grad_safe_dynamic_cache,
    _mount_bank_grad_safe,
    _resolve_token_spans,
    _run_token_sliced_mlp_fallback,
    _segment_wire_text_into_spans,
    _slice_tail_token_spans,
    _upgrade_cache_grad_safe,
)


def run_branch_xray_cli(args: Any) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lenses = parse_requested_lenses(getattr(args, "lenses", "overview"))
    atlas_pt_raw = str(getattr(args, "atlas_pt", "") or "").strip()
    atlas_bundle: Optional[DarkAtlasBundle] = (
        load_dark_atlas_bundle(atlas_pt_raw) if atlas_pt_raw else None
    )

    default_model_id: Optional[str] = None
    default_cart_path: Optional[str] = None
    recorded_stock = False
    if getattr(args, "db", "") and getattr(args, "where", ""):
        from ..frontier_db import select_xray_pairs_from_frontier_where

        pairs = select_xray_pairs_from_frontier_where(args.db, args.where, top_k=args.top_k)
        if not pairs:
            out_empty: Dict[str, Any] = {"where": args.where, "lenses": lenses, "groups": [], "pairs": [],
                                         "comparison": "No matching rooms were analyzed."}
            if atlas_bundle is not None:
                out_empty["atlas_pt"] = atlas_bundle.source_path
            (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_empty, indent=2), encoding="utf-8")
            print(f"[branch-xray] 0 rooms matched SQL WHERE: {args.where}", flush=True)
            return out_empty
        spot = {"source": "frontier_sqlite", "db": str(args.db), "where": args.where, "matched": len(pairs)}
    else:
        if getattr(args, "spot_check_only", False):
            report = _load_xray_eval_source_impl(args.eval_json, fail_closed_capture=False)
        else:
            report = load_xray_eval_source(args.eval_json)
        spot = spot_check_eval_report_context_windows(report)
        (out_dir / "context_window_spotcheck.json").write_text(json.dumps(spot, indent=2), encoding="utf-8")
        print(
            f"[branch-xray] Context-window spot-check ok={spot['spot_check_ok']} "
            f"anomalies={len(spot['anomalies'])} by_depth={spot['by_depth']}",
            flush=True,
        )
        if args.spot_check_only:
            return {"spot_check": spot, "pairs": []}
        default_model_id = report.get("model_id")
        default_cart_path = report.get("cartridge_path")
        recorded_stock = report.get("recorded_stock", False) or records_stock_nursery_run(report)

        if args.episode is not None and args.fail_node is not None:
            ep_match = next(e for e in report["episodes"] if int(e["episode_index"]) == int(args.episode))
            fc = next(n for n in ep_match["nodes"] if int(n["node_id"]) == int(args.fail_node))
            pkt = next(
                (p for p in report.get("retained_failures", []) if p["tree_id"] == ep_match["tree_id"] and int(p["node_id"]) == int(args.fail_node)),
                None,
            )
            if fc.get("node_kind") == "category_arm":
                pos_m = str(fc.get("category_pos_target") or "The")
                neg_m = str(fc.get("category_neg_target") or "I")
                fork_t: Optional[int] = 0
            else:
                pos_m, neg_m, fork_t = _infer_expected_vs_observed_modes(fc, pkt)
            if getattr(args, "turn_idx", None) is not None:
                fork_t = int(args.turn_idx)
            if getattr(args, "pos_mode", ""):
                pos_m = str(args.pos_mode)
            if getattr(args, "neg_mode", ""):
                neg_m = str(args.neg_mode)
            pairs = [
                {
                    "pair_kind": "explicit",
                    "is_category": fc.get("node_kind") == "category_arm",
                    **(
                        {"domain": str(fc.get("task_kind") or "category")}
                        if fc.get("node_kind") == "category_arm"
                        else {}
                    ),
                    "episode": ep_match,
                    "failure_pkt": pkt,
                    "tree_id": ep_match["tree_id"],
                    "episode_index": ep_match["episode_index"],
                    "parent_node_id": fc.get("parent_node_id"),
                    "pass_node_id": int(args.pass_node) if args.pass_node is not None else None,
                    "fail_node_id": int(args.fail_node),
                    "depth": int(fc.get("depth", 0)),
                    "lineage": fc.get("lineage"),
                    "pos_mode": pos_m,
                    "neg_mode": neg_m,
                    "fail_fork_turn": fork_t,
                    "fail_verdict": fc.get("verdict"),
                    "active_bank": fc.get("active_bank") or report.get("active_bank"),
                    **pair_cartridge_source(report, ep_match, fc),
                    "k_div": fc.get("k_div", 0),
                    "raw_stop_token_id": fc.get("raw_stop_token_id"),
                    "decision_cursor_pos": fc.get("decision_cursor_pos"),
                }
            ]
        else:
            pairs = discover_differential_branch_pairs(report, top_k=args.top_k)

    if not pairs:
        out_empty = {
            "spot_check": spot,
            "model_id": getattr(args, "model", None) or default_model_id or "Qwen/Qwen3-0.6B",
            "comparison": "No matching rooms were analyzed.",
            "groups": [],
            "lenses": lenses,
            "pairs": [],
        }
        if atlas_bundle is not None:
            out_empty["atlas_pt"] = atlas_bundle.source_path
        (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_empty, indent=2), encoding="utf-8")
        return out_empty

    # Resolve every recorded identity before model loading or figure publication. A reused
    # path in two archived runs can denote different bytes, even on the same checkpoint.
    grouped_pairs = {}
    raw_relocation = getattr(args, "cartridge", None)
    explicit_none_cartridge = (
        isinstance(raw_relocation, str) and raw_relocation.strip().lower() == "none"
    )
    relocation = None if explicit_none_cartridge else (raw_relocation or None)
    counterfactual = getattr(args, "counterfactual_cartridge", None) or None
    for idx, pm in enumerate(pairs):
        eff_model_id = (
            getattr(args, "model", None)
            or pm.get("model_id")
            or default_model_id
            or "Qwen/Qwen3.5-0.8B-Base"
        )
        identity = (
            pm.get("cartridge_path", default_cart_path),
            pm.get("cartridge_sha256"),
            pm.get("recorded_stock", recorded_stock),
        )
        grouped_pairs.setdefault((str(eff_model_id), identity), []).append((idx, pm))

    groups = []
    for (model_id, identity), items in grouped_pairs.items():
        rec_path, rec_sha, rec_stock = identity
        if explicit_none_cartridge and counterfactual is None:
            has_recorded_cartridge = rec_sha is not None or (
                rec_path is not None
                and str(rec_path).strip().lower() not in ("", "none", "stock")
            )
            if has_recorded_cartridge:
                manifest, replay = resolve_replay_cartridge(
                    rec_path, rec_sha, rec_stock, None, "none"
                )
            else:
                manifest, replay = resolve_replay_cartridge(
                    rec_path, rec_sha, True, None, None
                )
        else:
            manifest, replay = resolve_replay_cartridge(*identity, relocation, counterfactual)
        groups.append((model_id, manifest, replay, items))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    indexed_records: List[Tuple[int, Dict[str, Any]]] = []
    loaded_model_id: Optional[str] = None
    model: Optional[torch.nn.Module] = None
    tokenizer: Any = None
    n_layers_model = 0

    for grp_model_id, manifest, replay, grp_items in groups:
        grp_cart_path = replay.analyzed_path
        if loaded_model_id != grp_model_id or model is None:
            if model is not None:
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            model, tokenizer, _ = load_qwen_for_mech_interp(grp_model_id, device=device)
            loaded_model_id = grp_model_id
            n_layers_model = len(_get_layers(model))
        w_u_m, final_norm_w_m = _get_unembedding_and_final_norm(model)
        vocab_len_model = int(w_u_m.shape[0])
        w_u_cpu = w_u_m.detach().cpu().float()
        final_norm_w_cpu = final_norm_w_m.detach().cpu().float()
        atlas_key_map_m: Optional[PlatosKeyMap] = None
        atlas_v_top_m: Optional[torch.Tensor] = None
        if atlas_bundle is not None:
            atlas_key_map_m = atlas_bundle.resolve_key_map(grp_model_id, int(w_u_cpu.shape[1]))
            atlas_v_top_m = compute_wu_topk_basis(
                w_u_cpu,
                top_k=atlas_bundle.dark_top_k,
                final_norm_weight=final_norm_w_cpu,
            )
        cat_banks = list((manifest or {}).get("banks", {}).keys())
        default_cat_bank = cat_banks[0] if len(cat_banks) == 1 else ("OrientTrunk" if "OrientTrunk" in cat_banks else "Base")

        def _hydrate_category_rec(
            rec_d: Optional[Dict[str, Any]], *, fallback_bank: Optional[str] = None
        ) -> Optional[Dict[str, Any]]:
            if rec_d is None or rec_d.get("node_kind") != "category_arm":
                return rec_d
            rec_bank = str(rec_d.get("active_bank") or fallback_bank or default_cat_bank)
            hyd_spans: List[BranchWireSpan] = []
            for sp in rec_d["spans"]:
                if not sp.token_ids:
                    raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)
                txt_h = sp.text or tokenizer.decode(list(sp.token_ids))
                hyd_spans.append(BranchWireSpan(rec_bank, rec_bank, txt_h, sp.span_role, sp.token_ids))
            rec_d["spans"] = hyd_spans
            rec_d["active_bank"] = rec_bank
            rec_d["full_wire_text"] = "".join(s.text for s in hyd_spans)
            return rec_d

        for idx, pm in grp_items:
            pm = dict(pm, cartridge_header=replay.plot_header())
            ep = pm["episode"]
            pass_nid = pm.get("pass_node_id")
            pair_fb_bank = pm.get("active_bank")
            try:
                rec_pass = _hydrate_category_rec(
                    reconstruct_node_lineage_spans(ep, int(pass_nid)) if pass_nid is not None else None,
                    fallback_bank=pair_fb_bank,
                )
                rec_fail = _hydrate_category_rec(
                    reconstruct_node_lineage_spans(ep, pm["fail_node_id"], stop_before_turn=pm["fail_fork_turn"]),
                    fallback_bank=pair_fb_bank,
                )
            except MissingTurnFraming as exc:
                indexed_records.append((idx, {"model_id": grp_model_id, "cartridge_path": grp_cart_path,
                                              "cartridge_provenance": asdict(replay),
                                              "tree_id": pm["tree_id"], "pass_node_id": pass_nid,
                                              "fail_node_id": pm["fail_node_id"], "figures": {},
                                              "unavailable": str(exc)}))
                continue
            assert rec_fail is not None
            is_cat = rec_fail.get("node_kind") == "category_arm"
            if not is_cat:
                pm = dict(pm, wire_provenance={
                    label: rec["wire_provenance"] for label, rec in (("pass", rec_pass), ("fail", rec_fail)) if rec
                })
                # Check every recorded byte before a lens may crop its input to the tail.
                for rec in (rec_pass, rec_fail):
                    if rec:
                        _resolve_token_spans(tokenizer, "", rec["spans"], max_tokens=0)
            if is_cat and not pm.get("is_category"):
                pm = dict(
                    pm,
                    is_category=True,
                    domain=pm.get("domain") or rec_fail.get("task_kind") or "category",
                )
            pos_tid = resolve_target_token_id(
                tokenizer, pm["pos_mode"], vocab_len_model, cursor_is_mode_fork=not is_cat
            )
            neg_tid = resolve_target_token_id(
                tokenizer, pm["neg_mode"], vocab_len_model, cursor_is_mode_fork=not is_cat
            )
            if pos_tid == neg_tid:
                neg_tid = (pos_tid + 1) % max(1, vocab_len_model)
            if str(pm["pos_mode"]).startswith("tok:"):
                pm = dict(pm, pos_mode=repr(tokenizer.decode([pos_tid]))[1:-1] or f"tok_{pos_tid}")
            if str(pm["neg_mode"]).startswith("tok:"):
                pm = dict(pm, neg_mode=repr(tokenizer.decode([neg_tid]))[1:-1] or f"tok_{neg_tid}")
            active_b_pair = str(rec_fail.get("active_bank") or default_cat_bank) if is_cat else "OrientTrunk"
            pass_tag = f"n{pass_nid}" if pass_nid is not None else "nopass"
            stem = f"branch_xray_{idx:02d}_{pm['tree_id']}_{pass_tag}_vs_n{pm['fail_node_id']}"

            rec_summary: Dict[str, Any] = {
                "model_id": grp_model_id,
                "cartridge_path": grp_cart_path,
                "cartridge_provenance": asdict(replay),
                "active_bank": active_b_pair,
                "tree_id": pm["tree_id"],
                "episode_index": pm["episode_index"],
                "pair_kind": pm["pair_kind"],
                "parent_node_id": pm["parent_node_id"],
                "pass_node_id": pass_nid,
                "fail_node_id": pm["fail_node_id"],
                "depth": pm["depth"],
                "lineage": pm["lineage"],
                "pos_mode": pm["pos_mode"],
                "neg_mode": pm["neg_mode"],
                "k_div": rec_fail.get("k_div", pm.get("k_div", 0)),
                "raw_stop_token_id": rec_fail.get("raw_stop_token_id", pm.get("raw_stop_token_id")),
                "decision_cursor_pos": rec_fail.get("decision_cursor_pos", pm.get("decision_cursor_pos")),
                "figures": {},
            }
            if not is_cat:
                rec_summary["wire_provenance"] = pm["wire_provenance"]

            pass_cart: Optional[Dict[str, Any]] = None
            fail_base: Optional[Dict[str, Any]] = None
            fail_cart: Optional[Dict[str, Any]] = None
            c2_res: Optional[Dict[str, Any]] = None
            keep_cursor = atlas_bundle is not None

            if "overview" in lenses:
                pass_cart = (
                    _compute_branch_forward_and_span_atp(
                        model,
                        tokenizer,
                        rec_pass["spans"],
                        pos_tid,
                        neg_tid,
                        manifest,
                        retain_cursor_states=keep_cursor,
                    )
                    if rec_pass is not None
                    else None
                )
                fail_base = _compute_branch_forward_and_span_atp(
                    model,
                    tokenizer,
                    rec_fail["spans"],
                    pos_tid,
                    neg_tid,
                    None,
                    retain_cursor_states=keep_cursor,
                )
                fail_cart = _compute_branch_forward_and_span_atp(
                    model,
                    tokenizer,
                    rec_fail["spans"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    retain_cursor_states=keep_cursor,
                )
                png_path = out_dir / f"{stem}.png"
                render_sibling_branch_xray_card(pm, pass_cart, fail_base, fail_cart, png_path)
                print(f"[branch-xray] Rendered Lens 1 (overview): {png_path}", flush=True)
                rec_summary["figure"] = str(png_path)
                rec_summary["figures"]["overview"] = str(png_path)
                rec_summary["fail_mid_knew_late_overwrote"] = fail_cart["mid_knew_late_overwrote"]
                rec_summary["fail_mid_layer_peak_margin"] = fail_cart["mid_layer_peak_margin"]
                rec_summary["fail_final_layer_margin"] = fail_cart["final_layer_margin"]
                rec_summary["fail_span_attribution"] = fail_cart["span_attribution"]
                rec_summary["fail_top_atp_tokens"] = fail_cart["top_atp_tokens"]

            top_n_layer = max(0, n_layers_model - 2)
            top_n_col = 0
            top_n_lbl = None

            if "neuron_atp" in lenses:
                c2_png = out_dir / f"{stem}_card2_neuron_atp_patchscopes.png"
                c2_res = render_neuron_atp_and_multitoken_patchscopes_card(
                    model,
                    tokenizer,
                    pm,
                    rec_pass["full_wire_text"] if rec_pass is not None else None,
                    rec_fail["full_wire_text"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    c2_png,
                    active_bank=active_b_pair,
                    pass_spans=rec_pass["spans"] if rec_pass is not None else None,
                    fail_spans=rec_fail["spans"],
                )
                print(f"[branch-xray] Rendered Lens 2 (neuron_atp): {c2_png}", flush=True)
                rec_summary["figures"]["neuron_atp"] = str(c2_png)
                rec_summary["neuron_atp"] = c2_res
                top_n_layer = c2_res["top_neuron_layer"]
                top_n_col = c2_res["top_neuron_col"]
                top_n_lbl = c2_res["top_neuron_label"]

            if "head_heatmap" in lenses:
                c3_png = out_dir / f"{stem}_card3_head_receptors.png"
                c3_res = render_head_and_receptor_microscope_card(
                    model,
                    tokenizer,
                    grp_model_id,
                    pm,
                    rec_fail["full_wire_text"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    c3_png,
                    target_neuron_layer=top_n_layer,
                    target_neuron_col=top_n_col,
                    target_neuron_label=top_n_lbl,
                    active_bank=active_b_pair,
                    fail_spans=rec_fail["spans"],
                )
                print(f"[branch-xray] Rendered Lens 3 (head_heatmap): {c3_png}", flush=True)
                rec_summary["figures"]["head_heatmap"] = str(c3_png)
                rec_summary["head_heatmap"] = c3_res

            if "deltanet_erasure" in lenses:
                c4_png = out_dir / f"{stem}_card4_deltanet_erasure.png"
                c4_res = render_sibling_deltanet_erasure_card(
                    model,
                    tokenizer,
                    grp_model_id,
                    pm,
                    rec_pass["full_wire_text"] if rec_pass is not None else None,
                    rec_fail["full_wire_text"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    c4_png,
                    active_bank=active_b_pair,
                    pass_spans=rec_pass["spans"] if rec_pass is not None else None,
                    fail_spans=rec_fail["spans"],
                )
                print(f"[branch-xray] Rendered Lens 4 (deltanet_erasure): {c4_png}", flush=True)
                rec_summary["figures"]["deltanet_erasure"] = str(c4_png)
                rec_summary["deltanet_erasure"] = c4_res

            if "payload_divergence" in lenses:
                div_spec = reconstruct_payload_bpe_divergence_spans(
                    ep, pm["fail_node_id"], pm.get("failure_pkt"), tokenizer
                )
                if div_spec is not None:
                    c5_png = out_dir / f"{stem}_card5_payload_divergence.png"
                    c5_res = render_payload_bpe_divergence_card(model, tokenizer, pm, div_spec, manifest, c5_png)
                    print(f"[branch-xray] Rendered Lens 5 (payload_divergence): {c5_png}", flush=True)
                    rec_summary["figures"]["payload_divergence"] = str(c5_png)
                    rec_summary["payload_divergence"] = c5_res

                    pay_bank = f"ModePayload:{div_spec['canon_mode']}"
                    div_fail_spans = list(div_spec["spans"])
                    div_fail_txt = "".join(sp.text for sp in div_fail_spans)
                    pass_div = (
                        reconstruct_payload_bpe_divergence_spans(ep, int(pass_nid), None, tokenizer)
                        if pass_nid is not None
                        else None
                    )
                    div_pass_spans = (
                        list(pass_div["spans"])
                        if pass_div is not None
                        else (list(rec_pass["spans"]) if rec_pass is not None else None)
                    )
                    div_pass_txt = (
                        "".join(sp.text for sp in div_pass_spans)
                        if div_pass_spans is not None
                        else None
                    )
                    div_pm = dict(pm)
                    div_pm["pos_mode"] = div_spec["pos_tok_str"]
                    div_pm["neg_mode"] = div_spec["neg_tok_str"]

                    p_top_l = max(0, n_layers_model - 2)
                    p_top_c = 0
                    p_top_lbl = None
                    if "neuron_atp" in lenses:
                        c6_png = out_dir / f"{stem}_card6_payload_neuron_atp.png"
                        c6_res = render_neuron_atp_and_multitoken_patchscopes_card(
                            model,
                            tokenizer,
                            div_pm,
                            div_pass_txt,
                            div_fail_txt,
                            div_spec["pos_tok_id"],
                            div_spec["neg_tok_id"],
                            manifest,
                            c6_png,
                            active_bank=pay_bank,
                            pass_spans=div_pass_spans,
                            fail_spans=div_fail_spans,
                        )
                        print(f"[branch-xray] Rendered Lens 6 (payload_neuron_atp): {c6_png}", flush=True)
                        rec_summary["figures"]["payload_neuron_atp"] = str(c6_png)
                        rec_summary["payload_neuron_atp"] = c6_res
                        p_top_l = c6_res["top_neuron_layer"]
                        p_top_c = c6_res["top_neuron_col"]
                        p_top_lbl = c6_res["top_neuron_label"]

                    if "head_heatmap" in lenses:
                        c7_png = out_dir / f"{stem}_card7_payload_head_receptors.png"
                        c7_res = render_head_and_receptor_microscope_card(
                            model,
                            tokenizer,
                            grp_model_id,
                            div_pm,
                            div_fail_txt,
                            div_spec["pos_tok_id"],
                            div_spec["neg_tok_id"],
                            manifest,
                            c7_png,
                            target_neuron_layer=p_top_l,
                            target_neuron_col=p_top_c,
                            target_neuron_label=p_top_lbl,
                            active_bank=pay_bank,
                            fail_spans=div_fail_spans,
                        )
                        print(f"[branch-xray] Rendered Lens 7 (payload_head_receptors): {c7_png}", flush=True)
                        rec_summary["figures"]["payload_head_receptors"] = str(c7_png)
                        rec_summary["payload_head_receptors"] = c7_res

                    if "deltanet_erasure" in lenses:
                        c8_png = out_dir / f"{stem}_card8_payload_deltanet.png"
                        c8_res = render_sibling_deltanet_erasure_card(
                            model,
                            tokenizer,
                            grp_model_id,
                            div_pm,
                            div_pass_txt,
                            div_fail_txt,
                            div_spec["pos_tok_id"],
                            div_spec["neg_tok_id"],
                            manifest,
                            c8_png,
                            active_bank=pay_bank,
                            pass_spans=div_pass_spans,
                            fail_spans=div_fail_spans,
                        )
                        print(f"[branch-xray] Rendered Lens 8 (payload_deltanet): {c8_png}", flush=True)
                        rec_summary["figures"]["payload_deltanet"] = str(c8_png)
                        rec_summary["payload_deltanet"] = c8_res

            if atlas_bundle is not None:
                assert atlas_v_top_m is not None
                if fail_cart is not None and "cursor_pre_mlp_by_layer" in fail_cart:
                    h_pass_pre = pass_cart["cursor_pre_mlp_by_layer"] if pass_cart is not None else None
                    h_fail_base_pre = fail_base["cursor_pre_mlp_by_layer"] if fail_base is not None else None
                    h_fail_cart_pre = fail_cart["cursor_pre_mlp_by_layer"]
                    h_fail_fin = fail_cart["cursor_final_h"]
                else:
                    h_pass_pre = (
                        _capture_cursor_pre_mlp_states(model, tokenizer, rec_pass["spans"], manifest)[0]
                        if rec_pass is not None
                        else None
                    )
                    h_fail_base_pre = (
                        _capture_cursor_pre_mlp_states(model, tokenizer, rec_fail["spans"], None)[0]
                        if manifest is not None
                        else None
                    )
                    h_fail_cart_pre, h_fail_fin = _capture_cursor_pre_mlp_states(
                        model, tokenizer, rec_fail["spans"], manifest
                    )
                rec_summary["dark_atlas_profile"] = _build_pair_dark_atlas_profile(
                    model,
                    grp_model_id,
                    atlas_bundle,
                    atlas_key_map_m,
                    w_u_cpu,
                    final_norm_w_cpu,
                    atlas_v_top_m,
                    pos_tok_id=pos_tid,
                    neg_tok_id=neg_tid,
                    manifest=manifest,
                    active_bank=active_b_pair,
                    h_pass_pre_mlp=h_pass_pre,
                    h_fail_base_pre_mlp=h_fail_base_pre,
                    h_fail_cart_pre_mlp=h_fail_cart_pre,
                    h_fail_final=h_fail_fin,
                    neuron_atp_res=c2_res,
                )

            indexed_records.append((idx, rec_summary))

    indexed_records.sort(key=lambda pair_r: pair_r[0])
    rendered_records = [r for _, r in indexed_records]
    out_manifest: Dict[str, Any] = {
        "spot_check": spot,
        "model_id": groups[0][0] if len(groups) == 1 else "multi_scale_grouped",
        "cartridge": groups[0][2].analyzed_path if len(groups) == 1 else "multi_scale_grouped",
        "groups": [
            {"model_id": model_id, "cartridge": replay.analyzed_path, "cartridge_provenance": asdict(replay), "count": len(items)}
            for model_id, _, replay, items in groups
        ],
        "lenses": lenses,
        "pairs": rendered_records,
    }
    if atlas_bundle is not None:
        out_manifest["atlas_pt"] = atlas_bundle.source_path
    (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    return out_manifest
