#!/usr/bin/env python3
"""Mechanistic interpretability plots from captured states, traces and compiled cartridges."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from mech_interp import (
    CartridgeBankMounter,
    DeltaNetStateScope,
    HeadAndPatchscopeAnalyzer,
    LatentScorer,
    Subspace,
    attribute_upstream_to_neuron_receptor,
    compute_atp_star,
    compute_whitened_recurrence_matrix,
    evaluate_existing_cartridge_on_split,
    find_dormant_slots,
    load_capture_bundle,
    load_qwen_for_mech_interp,
    principal_angles_deg,
    probe_gqa_source_span_competition,
    render_deltanet_householder_erasure_vs_gqa_card,
    render_fisher_vs_conic_diagnostics_figure,
    render_multitoken_patchscopes_grid,
    resolve_penultimate_and_final_gqa_layers,
    segment_capture_trajectories,
)
from worker_common.banks import canonical_manifest_bank, resolve_fallback_bank_key
from portia_schemas import CartridgeManifestHeader
from portia_schemas._json import Field, read_json_object
from portia_schemas.sql_modes import require_mode_token_id
from mech_interp.model_hooks import (
    _get_layers,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
    logits_to_keep_kwargs,
    model_supports_logits_to_keep,
    select_last_token_logits,
    slice_sequence_to_pos,
)

from .attribution import run_atp_and_deltanet_xray, run_repeated_turn_deltanet_and_gqa_xray
from .payload import (
    compute_payload_and_plan_cursor_silence,
    probe_result_and_abstain_cursor_shadowing,
    render_payload_cursor_shadowing_and_silence_card,
)
from .ribbon import (
    compute_ribbon_crossfire_and_tail_margins,
    render_ribbon_crossfire_and_post_router_gqa_card,
)
from .trace import (
    RecordedForward,
    _resolve_base_intermediate_size,
    _select_patchscope_layers,
    compute_layer_by_token_patchscope_grid,
    reconstruct_turn_prefixes_from_trace_jsonl,
    render_3way_patchscope_and_dla_card,
    select_recorded_write_turn,
)


def _xray_worlds(meta, trajectories, selected):
    """Recover the capture producer's split by joining evidence row indices to physical trajectories."""
    recorded = {}
    for rows in Field(meta).get("fit_evidence", {}).get("stages", {}).obj().values():
        for row in Field(rows).items():
            index = row.get("row").uint(len(trajectories) - 1)
            disposition = row.get("fold").one_of({"fit", "guard"})
            trajectory = trajectories[index]
            if recorded.setdefault(trajectory, disposition) != disposition:
                raise ValueError(f"trajectory {trajectory} has conflicting recorded folds")
    if selected:
        chosen = set(selected)
        if chosen - set(trajectories) or any(recorded.get(i) == "fit" for i in chosen):
            raise ValueError("requested diagnostic trajectories are absent or recorded as fit")
        return chosen, "operator_selected"
    guard = {i for i, fold in recorded.items() if fold == "guard"}
    if not guard:
        raise ValueError("no recorded guard trajectories; supply --guard-world for an explicit diagnostic selection")
    return guard, "producer_guard"


def cmd_xray(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta, tensors = load_capture_bundle(args.captures)
    layer = int(next(ob["layer"] for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"))
    X_all = tensors[f"activations.{layer}"]
    traj_ids = segment_capture_trajectories(meta, len(X_all))
    guard_split, selection = _xray_worlds(meta, traj_ids, args.guard_world)
    arms = {}
    for label, path in (("Baseline", args.baseline_cartridge), ("Comparison", args.comparison_cartridge), ("Candidate",args.cartridge)):
        if path:
            manifest = read_json_object(path)
            CartridgeManifestHeader.from_dict(manifest)
            receipt = manifest.get("compilation")
            if receipt and receipt["capture_sha256"] != meta.get("_opened_capture_bytes_sha256") and selection == "producer_guard":
                raise ValueError(f"{label} was fitted on different capture bytes; select explicit diagnostic trajectories")
            arms[label] = manifest
    model_id = args.model or meta.get("model_family")
    if not model_id:
        raise ValueError("capture lacks its checkpoint family; supply --model")
    model, tokenizer, _ = load_qwen_for_mech_interp(model_id, device="cuda" if torch.cuda.is_available() else "cpu")
    diagnostics = {label:evaluate_existing_cartridge_on_split(manifest, meta, X_all, traj_ids, guard_split,
                                                               tensors=tensors, model=model)
                   for label,manifest in arms.items()}
    candidate = arms["Candidate"]
    render_fisher_vs_conic_diagnostics_figure(diagnostics.get("Baseline"),diagnostics.get("Comparison"),
                                              diagnostics["Candidate"],out_dir / "fig1_guard_margins.png",
                                              cv_label="Candidate",baseline_label="Baseline",comparison_label="Comparison")
    crossfire = compute_ribbon_crossfire_and_tail_margins(candidate, meta, tensors, traj_ids, guard_split, model=model, tokenizer=tokenizer)
    silence = compute_payload_and_plan_cursor_silence(candidate, meta, tensors, traj_ids, guard_split)
    shadow = probe_result_and_abstain_cursor_shadowing(model, tokenizer, candidate, target_layer=layer, capture_meta=meta)
    repeated = run_repeated_turn_deltanet_and_gqa_xray(model, tokenizer, candidate, out_dir, target_layer=layer)
    render_ribbon_crossfire_and_post_router_gqa_card(crossfire, repeated, out_dir / "fig5_ribbon_crossfire_and_post_router_gqa.png")
    render_payload_cursor_shadowing_and_silence_card(silence, shadow, out_dir / "fig6_payload_cursor_shadowing_and_interior_silence.png")
    summary = dict(trajectories=len(set(traj_ids)), selection=selection, selected_trajectories=sorted(guard_split),
                   diagnostics=diagnostics, ribbon_crossfire=crossfire, payload_cursor_silence=silence,
                   cursor_shadowing_probe=shadow, repeated_turn_deltanet_vs_gqa=repeated)
    if args.trace_jsonl:
        turns = reconstruct_turn_prefixes_from_trace_jsonl(args.trace_jsonl)
        write_turn, reason = select_recorded_write_turn(turns)
        write_turn_idx = write_turn["turn_index"] if write_turn is not None else None
        fig2 = out_dir / "fig2_turn4_patchscopes_logit_lens_3way.png"
        if reason:
            summary["turn4_replay"] = {"status": "unavailable", "cause": reason, "turn_index": write_turn_idx}
            fig, ax = plt.subplots(figsize=(7, 2))
            ax.axis("off")
            ax.text(0.5, 0.5, f"Write replay unavailable\n{reason}", ha="center", va="center")
            fig.savefig(fig2)
            plt.close(fig)
            print(f"[mech-interp] Write replay unavailable: {reason}")
        else:
            history = write_turn["replay_spans"]
            grids = {}
            vocab_sz = model.get_output_embeddings().weight.shape[0]
            write_id = require_mode_token_id(tokenizer, "Write", vocab_sz)
            read_id = require_mode_token_id(tokenizer, "Read", vocab_sz)
            for arm, manifest in [("Base W_0", None), *arms.items()]:
                with CartridgeBankMounter(model, manifest) as mounter:
                    grids[arm] = compute_layer_by_token_patchscope_grid(
                        model, tokenizer, history, write_id, read_id, mounter,
                    )
            render_3way_patchscope_and_dla_card(grids, "Write", "Read", fig2)
            summary["turn4_replay"] = {"status": "recorded", "turn_index": write_turn_idx, "forward_count": len(history)}
            summary["turn4_mode_logits"] = {arm: grid["mode_logits"] for arm, grid in grids.items()}
            if write_turn_idx >= 1:
                summary["dormant_slots_top12"] = find_dormant_slots(model, fit_states=X_all[:512], layer_idx=layer, count=12)
                previous = turns[write_turn_idx - 1]["replay_spans"]
                if previous is None:
                    summary["atp_and_patchscopes"] = {
                        "status": "unavailable", "cause": "Base attribution needs two recorded prefixes",
                    }
                else:
                    aux_l_opt = next((int(lk) for lk in candidate["banks"].get("OrientTrunk", {}) if int(lk) < layer), None)
                    before, after = ([tid for forward in prefix for tid in forward.token_ids]
                                     for prefix in (previous, history))
                    summary["atp_and_patchscopes"] = run_atp_and_deltanet_xray(
                        model, tokenizer, before, after, out_dir, aux_layer=aux_l_opt, target_layer=layer,
                    )
    (out_dir / "xray_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")



def cmd_wire_friction(args: argparse.Namespace) -> Dict[str, Any]:
    from mech_interp.wire_friction import run_wire_friction_cli
    return run_wire_friction_cli(args)


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "wire-friction":
        from mech_interp.wire_friction import build_wire_friction_argparser
        wf_args = build_wire_friction_argparser().parse_args(sys.argv[2:])
        cmd_wire_friction(wf_args)
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "index-runs":
        from mech_interp.frontier_db import index_eval_report_into_db

        ix = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py index-runs",
            description="Index ScenarioBranchTree eval_*.json + Roguelite tags into frontier.sqlite",
        )
        ix.add_argument("--db", required=True, help="Output SQLite path (e.g. frontier.sqlite)")
        ix.add_argument("--round", required=True, help="Round tag (e.g. r4a, r5a)")
        ix.add_argument("--bank-json", help="Exact sealed source or an explicitly selected archived bank")
        ix.add_argument(
            "--run",
            action="append",
            required=True,
            help="SCALE:EVAL_JSON[:FAILURES_JSONL] (repeatable across 08b, 2b, 4b)",
        )
        ix_args = ix.parse_args(sys.argv[2:])
        for r_spec in ix_args.run:
            parts = r_spec.split(":")
            scale_t, ev_p = parts[0], parts[1]
            fl_p = parts[2] if len(parts) >= 3 else None
            res = index_eval_report_into_db(
                ix_args.db,
                round_tag=ix_args.round,
                scale_tag=scale_t,
                eval_json_path=ev_p,
                failures_jsonl_path=fl_p,
                bank_json_path=ix_args.bank_json,
                default_bank_dir=Path("artifacts/nursery_bank"),
            )
            print(f"[frontier-db] Indexed {res['run_id']} ({res['rooms_indexed']} rooms) -> {res['db_path']}")
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "query-frontier":
        from mech_interp.frontier_db import query_frontier_sql

        qf = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py query-frontier",
            description="Run read-only SQL analytics over Roguelite & failure tags in frontier.sqlite",
        )
        qf.add_argument("--db", required=True)
        qf.add_argument("--sql", required=True)
        qf_args = qf.parse_args(sys.argv[2:])
        rows = query_frontier_sql(qf_args.db, qf_args.sql)
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "visit48-xray":
        from inkling_lab.bundle_io import (
            GENERATION_MANIFEST_FILENAME,
            VerifiedBundleGeneration,
            resolve_and_verify_bundle_generation,
        )
        from mech_interp.inkling_xray import (
            load_visit48_sidecar,
            render_card5_gate1_diode_router_wake,
            render_visit48_four_card_suite,
        )
        from mech_interp.inkling_xray.gate1_card import InsufficientGate1LabelsError

        vx = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py visit48-xray",
            description="Render the 4-card (48 Visits x Token) Inkling2Loop .png X-ray suite (+ optional Card 5 Gate-1 audit) from a sidecar or D1 bundle",
        )
        vx.add_argument("--sidecar", required=True, help="Path to portia-inkling-visit48-v1 .safetensors sidecar or D1 bundle dir")
        vx.add_argument("--bundle-dir", default="", help="Optional D1 bundle directory for Card 5 Gate-1 audit (pinned once across Cards 1-5)")
        vx.add_argument("--sibling-fail-sidecar", default="", help="Optional sibling FAIL sidecar or D1 bundle dir for MoE Jaccard / divergence comparison")
        vx.add_argument("--skeleton", default="", help="Optional inkling_skeleton.safetensors path for exact norm + 30*tanh(z/30) Coda-Lens & MessageGate")
        vx.add_argument("--episode-id", default="", help="Optional episode/task ID filter when --sidecar points to a D1 bundle")
        vx.add_argument("--turn-id", type=int, default=None, help="Optional turn index filter when --sidecar points to a D1 bundle")
        vx.add_argument("--anchor-ids", default="", help="Optional comma-separated anchor IDs when --sidecar points to a D1 bundle")
        vx.add_argument("--include-gate1", action="store_true", help="Also render card5_gate1_diode_router_wake.png")
        identity_group = vx.add_mutually_exclusive_group()
        identity_group.add_argument("--cartridge", help="Relocated byte-identical source manifest")
        identity_group.add_argument("--counterfactual-cartridge", metavar="PATH|none", help="Cartridge used for the measured counterfactual forward")
        source_group = vx.add_mutually_exclusive_group()
        source_group.add_argument("--recorded-sidecar", help="Original sidecar for an independent same-prefix comparison")
        source_group.add_argument("--flight-state", help="Flight state supplying the source cartridge for a replay capture")
        vx.add_argument("--out-dir", required=True, help="Output directory for the .png X-ray cards")
        vx_args = vx.parse_args(sys.argv[2:])
        parsed_aids = (
            [int(x.strip()) for x in vx_args.anchor_ids.split(",") if x.strip()]
            if vx_args.anchor_ids
            else None
        )
        sk_arg = Path(vx_args.skeleton) if vx_args.skeleton else None
        ep_arg = vx_args.episode_id or None

        sc_path = Path(vx_args.sidecar)

        def _detect_d1_root(cand: Path) -> Path | None:
            if cand.is_dir() and (
                (cand / "current").is_symlink()
                or (cand / "anchors.parquet").is_file()
                or (cand / GENERATION_MANIFEST_FILENAME).is_file()
            ):
                return cand
            if cand.is_file() and cand.name in ("anchors.parquet", "states.safetensors"):
                parent = cand.parent
                if (
                    (parent / "current").is_symlink()
                    or (parent / "anchors.parquet").is_file()
                    or (parent / GENERATION_MANIFEST_FILENAME).is_file()
                ):
                    return parent
            return None

        sc_d1_root = _detect_d1_root(sc_path)
        standalone_turn_sidecar = sc_d1_root is None
        pinned_sidecar_gen: VerifiedBundleGeneration | None = (
            resolve_and_verify_bundle_generation(sc_d1_root)
            if sc_d1_root is not None
            else None
        )
        if vx_args.bundle_dir.strip():
            explicit_bdir = Path(vx_args.bundle_dir.strip())
            if (
                pinned_sidecar_gen is not None
                and explicit_bdir.resolve() in (
                    pinned_sidecar_gen.logical_bundle_dir.resolve(),
                    pinned_sidecar_gen.pinned_dir.resolve(),
                )
            ):
                pinned_gate1_gen: VerifiedBundleGeneration | None = pinned_sidecar_gen
            else:
                pinned_gate1_gen = resolve_and_verify_bundle_generation(explicit_bdir)
        else:
            pinned_gate1_gen = pinned_sidecar_gen

        bundle = load_visit48_sidecar(
            pinned_sidecar_gen if pinned_sidecar_gen is not None else sc_path,
            anchor_ids=parsed_aids,
            episode_id=ep_arg,
            turn_id=vx_args.turn_id,
            skeleton_path=sk_arg,
        )
        sib = (
            load_visit48_sidecar(Path(vx_args.sibling_fail_sidecar), skeleton_path=sk_arg)
            if vx_args.sibling_fail_sidecar
            else None
        )
        out_p = Path(vx_args.out_dir)
        from mech_interp.inkling_xray.provenance import CaptureIdentity, verify_flight_cursor, verify_same_cursor
        measured = CaptureIdentity.read(bundle.metadata)
        source = measured
        if vx_args.recorded_sidecar:
            original = load_visit48_sidecar(Path(vx_args.recorded_sidecar))
            verify_same_cursor(original, bundle)
            source = CaptureIdentity.read(original.metadata)
        elif vx_args.flight_state:
            state = json.loads(Path(vx_args.flight_state).read_bytes())
            if vx_args.counterfactual_cartridge is not None:
                verify_flight_cursor(state, vx_args.turn_id, bundle)
            source = CaptureIdentity.read(state)
        elif vx_args.counterfactual_cartridge is not None:
            raise ValueError("counterfactual comparison requires --recorded-sidecar or a flight replay")
        manifest, comparison = source.bind(measured, vx_args.cartridge, vx_args.counterfactual_cartridge)
        plates = render_visit48_four_card_suite(
            bundle,
            out_p,
            source_identity=source, relocation=vx_args.cartridge, counterfactual=vx_args.counterfactual_cartridge,
            sibling_fail_bundle=sib,
            skeleton_path=sk_arg,
        )
        card_list = [
            str(plates.card1_patchscopes_dla_png),
            str(plates.card2_loop_drift_gate_png),
            str(plates.card3_moe_jaccard_atp_png),
            str(plates.card4_block_attnres_sink_png),
        ]
        gate1_metrics: dict[str, Any] | None = None
        if vx_args.include_gate1 or vx_args.cartridge:
            if pinned_gate1_gen is None and standalone_turn_sidecar and not vx_args.include_gate1:
                gate1_metrics = {
                    "skipped": True,
                    "status": "skipped_no_d1_bundle",
                    "reason": "standalone turn sidecar rendered without --bundle-dir D1 contrast bundle",
                }
            else:
                try:
                    gate1_metrics = render_card5_gate1_diode_router_wake(
                        out_p / "card5_gate1_diode_router_wake.png",
                        bundle_dir=pinned_gate1_gen,
                        skeleton_path=sk_arg,
                        cartridge_manifest=(vx_args.counterfactual_cartridge or vx_args.cartridge or source.path) if manifest is not None else None,
                        provenance_header=comparison["plot_header"],
                    )
                    card_list.append(str(gate1_metrics["figure"]))
                except InsufficientGate1LabelsError as exc:
                    if standalone_turn_sidecar or not vx_args.include_gate1:
                        gate1_metrics = {
                            "skipped": True,
                            "status": "skipped_insufficient_d1_labels",
                            "reason": str(exc),
                            "pinned_bundle_dir": (
                                str(pinned_gate1_gen.pinned_dir)
                                if pinned_gate1_gen is not None
                                else None
                            ),
                        }
                    else:
                        raise
        print(
            json.dumps(
                {
                    **comparison,
                    "schema_version": bundle.schema_version,
                    "coda_lens_mode": bundle.coda_lens_mode,
                    "model_id": bundle.model_id,
                    "num_tokens": len(bundle.token_ids),
                    "num_visit_steps": len(bundle.visit_steps),
                    "first_unforced_locus": bundle.first_unforced_locus,
                    "mid_knew_late_overwrote_count": int(
                        bundle.metadata.get("mid_knew_late_overwrote_count", "0")
                    ),
                    "cards": card_list,
                    "gate1": gate1_metrics,
                },
                indent=2,
            )
        )
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "flight-ekg":
        from mech_interp.inkling_xray import render_episode_flight_ekg

        fe = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py flight-ekg",
            description="Render the 5-panel Episode-Horizon Activation EKG (flight_ekg.png) from a live D1 bundle",
        )
        fe.add_argument("--bundle-dir", required=True, help="Path to D1 bundle directory or Flight run_dir")
        fe.add_argument("--out-png", default="", help="Output .png path (defaults to <run_dir>/flight_ekg.png)")
        fe.add_argument("--turns-jsonl", default="", help="Optional turns_stream.jsonl path for actor posture bands")
        fe.add_argument("--skeleton", default="", help="Optional inkling_skeleton.safetensors path")
        fe.add_argument("--episode-id", default="", help="Optional episode/task ID filter")
        fe.add_argument("--cartridge", help="Relocated manifest of the recorded flight")
        fe_args = fe.parse_args(sys.argv[2:])
        png_path = render_episode_flight_ekg(
            Path(fe_args.bundle_dir),
            out_png=Path(fe_args.out_png) if fe_args.out_png else None,
            skeleton_path=Path(fe_args.skeleton) if fe_args.skeleton else None,
            episode_id=fe_args.episode_id or None,
            cartridge=fe_args.cartridge,
            turns_jsonl_path=Path(fe_args.turns_jsonl) if fe_args.turns_jsonl else None,
        )
        print(json.dumps({"flight_ekg_png": str(png_path)}, indent=2))
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "gate1-card":
        from mech_interp.inkling_xray import render_card5_gate1_diode_router_wake

        g1 = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py gate1-card",
            description="Render Card 5 (card5_gate1_diode_router_wake.png) Gate-1 stop-the-line cartridge audit",
        )
        g1.add_argument("--out-png", required=True, help="Output .png path")
        g1.add_argument("--bundle-dir", default="", help="Optional D1 bundle dir for X_bg / X_sib_fail / X_sib_pass")
        g1.add_argument("--skeleton", default="", help="Optional inkling_skeleton.safetensors path")
        g1.add_argument("--cartridge", default="", help="Optional WireSiteCartridgeManifestJson path")
        g1_args = g1.parse_args(sys.argv[2:])
        res = render_card5_gate1_diode_router_wake(
            Path(g1_args.out_png),
            bundle_dir=Path(g1_args.bundle_dir) if g1_args.bundle_dir else None,
            skeleton_path=Path(g1_args.skeleton) if g1_args.skeleton else None,
            cartridge_manifest=Path(g1_args.cartridge) if g1_args.cartridge else None,
        )
        print(json.dumps(res, indent=2))
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "branch-xray":
        from mech_interp.branch_tree_xray import run_branch_xray_cli

        bx = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py branch-xray",
            description="Spot-check ScenarioBranchTree context windows and render ΔPrefix=0 adjacent-sibling .png X-rays",
        )
        bx.add_argument("--eval-json", default="", help="Path to portia-lab nursery --out-json eval_*.json")
        bx.add_argument("--db", default="", help="Optional frontier.sqlite path for SQL-predicate X-ray selection")
        bx.add_argument("--where", default="", help="SQL WHERE filter over room_runs r (e.g. \"r.scale_tag='2b' AND r.tags_csv LIKE '%%warm_abstain_echo%%'\")")
        bx.add_argument("--model", default="", help="Checkpoint ID (defaults to report['model_id'])")
        cartridge = bx.add_mutually_exclusive_group()
        cartridge.add_argument(
            "--cartridge",
            metavar="PATH|none",
            help="Location of the recorded cartridge (relocated bytes must match its SHA-256), or 'none' for stock/unsteered",
        )
        cartridge.add_argument("--counterfactual-cartridge", metavar="PATH|none", help="Analyze these substitute weights and label the figures counterfactual")
        bx.add_argument("--out-dir", required=True, help="Output directory for .png X-rays & spotcheck JSON")
        bx.add_argument(
            "--lenses",
            default="overview",
            help="Comma-separated .png lenses or 'all': overview,neuron_atp,head_heatmap,deltanet_erasure,payload_divergence",
        )
        bx.add_argument("--top-k", type=int, default=4, help="Number of Pass-vs-Fail pairs to render")
        bx.add_argument("--episode", type=int, default=None, help="Explicit episode_index override")
        bx.add_argument("--pass-node", type=int, default=None, help="Explicit passing sibling node_id")
        bx.add_argument("--fail-node", type=int, default=None, help="Explicit failing sibling node_id")
        bx.add_argument("--turn-idx", type=int, default=None, help="Explicit turn index override on fail_node (e.g. 0 for Turn-0 Probe vs Read)")
        bx.add_argument("--pos-mode", default="", help="Explicit target Mode override (Probe|Read|Write|Ask|Result|Abstain)")
        bx.add_argument("--neg-mode", default="", help="Explicit competitor Mode override")
        bx.add_argument(
            "--atlas-pt",
            default="",
            help="Optional Plato's Key Dark-Space Atlas bundle (.pt/.safetensors) attaching dark_atlas_profile per failure",
        )
        bx.add_argument("--spot-check-only", action="store_true", help="Run fast CPU context-window & lineage audit only")
        parsed_bx = bx.parse_args(sys.argv[2:])
        if parsed_bx.cartridge is not None and parsed_bx.cartridge.strip().lower() == "none":
            parsed_bx.cartridge = "none"
        if not parsed_bx.eval_json and not (parsed_bx.db and parsed_bx.where):
            bx.error("Supply either --eval-json OR (--db <frontier.sqlite> --where <SQL predicate>)")
        run_branch_xray_cli(parsed_bx)
        return

    parser = argparse.ArgumentParser(description="Render diagnostics from captured states and compiled cartridges")
    parser.add_argument("command", choices=("xray",))
    parser.add_argument("--captures", required=True, help="Recorded SQL capture JSON")
    parser.add_argument("--cartridge", required=True, help="Compiled candidate manifest")
    parser.add_argument("--baseline-cartridge", help="Optional compiled baseline manifest")
    parser.add_argument("--comparison-cartridge", help="Optional second compiled control")
    parser.add_argument("--guard-world", type=int, action="append", help="Explicit diagnostic trajectory ID")
    parser.add_argument("--trace-jsonl", help="Recorded turn prefixes for the trace X-rays")
    parser.add_argument("--model", help="Checkpoint for the measured capture")
    parser.add_argument("--out-dir", required=True, help="Directory for figures and xray_summary.json")
    cmd_xray(parser.parse_args())
