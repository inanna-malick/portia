#!/usr/bin/env python3
"""
`scripts/portia_mech_interp_workbench.py` — Live `weight-space-lab` Mechanistic Interpretability,
Visual `.png` X-Ray Suite, & Python Fisher `G_pair` Cartridge Compiler for Portia (`wt-sqlx-multi-db`).

Subcommands:
  1. `xray`    — Reconstruct exact ChatML wire prefixes from a `--trace-jsonl` file (or live prompt),
                 run Google DeepMind `AtP*` (`attribution_patching.py`), Google Research `Patchscopes`
                 + `TransformerLens` `DLA` (`latent_scope.py`), `288`-head `Gated-DeltaNet` + `GQA`
                 source-token attribution (`head_and_patchscope.py`), and `DeltaNet` carryover scope
                 (`deltanet_state_scope.py`), saving high-DPI `.png` figures + JSON telemetry.
  2. `compile` — Compile a `WireCartridgeManifestJson` in Python (~1s) from `captures_*.json` using
                 `weight-space-lab`'s Fisher Within-Rule + Trajectory-Midpoint (`G_pair`) solver,
                 plus optional held-out trajectory `guard` cross-validation & `.png` margin plots.
"""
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
    compile_fisher_cartridge_from_captures,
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
from mech_interp.fisher_compiler import OracleFitPolicy
from mech_interp.fisher_compiler.capture import require_compilable_capture, resolve_lowered_circuit_plan
from mech_interp.model_hooks import (
    _get_layers,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
)

from .attribution import run_atp_and_deltanet_xray, run_repeated_turn_deltanet_and_gqa_xray
from .payload import (
    compute_payload_and_plan_cursor_silence,
    probe_result_and_abstain_cursor_shadowing,
    render_payload_cursor_shadowing_and_silence_card,
)
from .ribbon import (
    _resolve_probe_token_id,
    compute_ribbon_crossfire_and_tail_margins,
    render_ribbon_crossfire_and_post_router_gqa_card,
)
from .trace import (
    MODE_TOKEN_IDS_QWEN35,
    RecordedForward,
    _resolve_base_intermediate_size,
    _select_patchscope_layers,
    compute_layer_by_token_patchscope_grid,
    reconstruct_turn_prefixes_from_trace_jsonl,
    render_3way_patchscope_and_dla_card,
)


def cmd_compile_and_xray(args: argparse.Namespace) -> None:
    oracle_fit = OracleFitPolicy.from_args(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, tensors = load_capture_bundle(args.captures)
    require_compilable_capture(meta)
    layer = int(meta["obligations"][0]["layer"])
    X_all = tensors[f"activations.{layer}"]
    traj_ids = segment_capture_trajectories(meta, X_all.shape[0])
    worlds = set(traj_ids)
    n_trajs = len(worlds)
    fit_split = {world for world in worlds if world % 2 == 0}
    guard_split = worlds - fit_split
    print(f"[mech-interp] Segmented {X_all.shape[0]} rows into {n_trajs} trajectories (fit={len(fit_split)}, guard={len(guard_split)})")

    model, tokenizer, _ = load_qwen_for_mech_interp(args.model, device="cuda" if torch.cuda.is_available() else "cpu")

    plan_path_opt = args.circuit_plan or None
    capture_bundle = (meta, tensors)
    if plan_path_opt:
        selected = resolve_lowered_circuit_plan(Path(args.captures), meta, plan_path_opt)
        meta = dict(meta, lowered_circuit_plan=selected)

    # 1. Cross-validated comparison: Conic vs Single-Cone Fisher vs v3 (Sub-Cone + Paired-Stems + L15->L22 Coaxial)
    conic_dict = json.loads(Path(args.conic_cartridge).read_text(encoding="utf-8"))
    conic_guard = evaluate_existing_cartridge_on_split(
        conic_dict, meta, X_all, traj_ids, guard_split, tensors=tensors, model=model
    )

    fisher_k1_cv = compile_fisher_cartridge_from_captures(
        args.captures,
        oracle_fit=oracle_fit,
        circuit_plan_path=plan_path_opt,
        prefer_fresh_rust_plan=plan_path_opt is None,
        preloaded_bundle=capture_bundle,
        enable_coaxial_l15_bridge=False,
        enable_subcone_splitting=False,
        include_mode_plan=args.include_mode_plan,
        pair_weight=0.0,
        fit_trajs=fit_split,
        guard_trajs=guard_split,
    )
    fisher_v3_cv = compile_fisher_cartridge_from_captures(
        args.captures,
        oracle_fit=oracle_fit,
        circuit_plan_path=plan_path_opt,
        prefer_fresh_rust_plan=plan_path_opt is None,
        preloaded_bundle=capture_bundle,
        model=None if args.fast_cv else model,
        tokenizer=None if args.fast_cv else tokenizer,
        router_only=args.fast_cv,
        enable_subcone_splitting=True,
        include_mode_plan=args.include_mode_plan,
        pair_weight=args.pair_weight,
        orient_beta=args.orient_beta,
        payload_beta=args.payload_beta,
        fit_trajs=fit_split,
        guard_trajs=guard_split,
        train_domain_indices=[0, 2, 4, 6],
    )

    cv_label = ("Router-only Fisher CV (no auxiliary bridge)" if args.fast_cv else
                "Fisher CV with auxiliary bridge" if fisher_v3_cv["bridge_fitted"] else
                "Fisher CV (auxiliary bridge unavailable)")
    print(f"[mech-interp] {cv_label}")
    fig1 = render_fisher_vs_conic_diagnostics_figure(
        conic_guard,
        fisher_k1_cv["diagnostics"],
        fisher_v3_cv["diagnostics"],
        out_dir / "fig1_fisher_vs_conic_guard_margins.png",
        cv_label=cv_label,
    )
    print(f"[mech-interp] Wrote {fig1}")

    # 2. Full-data wsp_lab v3 (Sub-Cone + 8 CalibrationTrain Paired Stems + L15->L22 Coaxial) cartridge!
    full_fisher_path = Path(args.out_cartridge)
    full_res = compile_fisher_cartridge_from_captures(
        args.captures,
        oracle_fit=oracle_fit,
        out_cartridge_path=full_fisher_path,
        circuit_plan_path=plan_path_opt,
        prefer_fresh_rust_plan=plan_path_opt is None,
        preloaded_bundle=capture_bundle,
        model=model,
        tokenizer=tokenizer,
        enable_coaxial_l15_bridge=True,
        enable_subcone_splitting=True,
        include_mode_plan=args.include_mode_plan,
        pair_weight=args.pair_weight,
        orient_beta=args.orient_beta,
        payload_beta=args.payload_beta,
    )
    print(
        f"[mech-interp] Compiled wsp_lab v3 cartridge -> {full_fisher_path} "
        f"(orient_slots_used={full_res['orient_slots_used']}, stage_pairs={full_res['n_stage_pairs_whitened']}, "
        f"l15_bridge={full_res['coaxial_l15_metrics']}, banks={sorted(full_res['manifest']['banks'].keys())})"
    )

    summary = {
        **({"oracle_fit_support": {"cv": fisher_v3_cv["oracle_fit_support"], "full": full_res["oracle_fit_support"]}}
           if "oracle_fit_support" in fisher_v3_cv else {}),
        "n_trajectories": n_trajs,
        "orient_slots_used": full_res["orient_slots_used"],
        "n_stage_pairs_whitened": full_res["n_stage_pairs_whitened"],
        "coaxial_l15_metrics": full_res["coaxial_l15_metrics"],
        "guard_cv": {"label": cv_label, "router_only": args.fast_cv,
                     "bridge_fitted": fisher_v3_cv["bridge_fitted"]},
        "guard_r8a_write": {
            "conic": conic_guard.get("R8a_write_target_row"),
            "fisher_k1": fisher_k1_cv["diagnostics"].get("R8a_write_target_row"),
            "fisher_v3": fisher_v3_cv["diagnostics"].get("R8a_write_target_row"),
        },
    }
    # 3. Gate-1 Multi-Scale X-Ray Cards (`fig5`, `fig6`, `fig7` — never substitute in-sample `full_res` as CV!)
    cv_eval_manifest = fisher_v3_cv["manifest"]
    crossfire_diag = compute_ribbon_crossfire_and_tail_margins(
        cv_eval_manifest,
        meta,
        tensors,
        traj_ids,
        guard_split,
        model=model,
    )
    crossfire_diag["manifest_provenance"] = (
        "cv_fold_router_only" if args.fast_cv else "cv_fold_full"
    )
    if args.fast_cv:
        silence_diag = {
            "rows": [],
            "kv_parity_ceiling": 0.02,
            "max_compiled_interior_act": 0.0,
            "skipped_fast_cv": True,
            "manifest_provenance": "skipped_fast_cv",
            "title_tag": "[SKIPPED UNDER --fast-cv — NOT FITTED IN CV]",
        }
        in_sample_silence_diag = compute_payload_and_plan_cursor_silence(
            full_res["manifest"],
            meta,
            tensors,
            traj_ids,
            guard_split,
        )
        in_sample_silence_diag["manifest_provenance"] = "in_sample_full_fit_not_cv"
        in_sample_silence_diag["title_tag"] = "[IN-SAMPLE FULL FIT — NOT CV]"
    else:
        silence_diag = compute_payload_and_plan_cursor_silence(
            cv_eval_manifest,
            meta,
            tensors,
            traj_ids,
            guard_split,
        )
        silence_diag["manifest_provenance"] = "cv_fold_full"
        in_sample_silence_diag = None
    shadowing_diag = {'skipped': 'ModePayload banks omitted under --fast-cv.'} if args.fast_cv else probe_result_and_abstain_cursor_shadowing(
        model,
        tokenizer,
        cv_eval_manifest,
        target_layer=layer,
        capture_meta=meta,
    )
    repeated_dn_gqa = run_repeated_turn_deltanet_and_gqa_xray(
        model,
        tokenizer,
        full_res["manifest"],
        out_dir,
        target_layer=layer,
    )
    fig5 = render_ribbon_crossfire_and_post_router_gqa_card(
        crossfire_diag,
        repeated_dn_gqa,
        out_dir / "fig5_ribbon_crossfire_and_post_router_gqa.png",
    )
    fig6 = render_payload_cursor_shadowing_and_silence_card(
        silence_diag,
        shadowing_diag,
        out_dir / "fig6_payload_cursor_shadowing_and_interior_silence.png",
    )
    print(f"[mech-interp] Wrote {fig5}, {fig6}, and {repeated_dn_gqa['figure']}")
    summary["ribbon_crossfire"] = crossfire_diag
    summary["payload_cursor_silence"] = silence_diag
    if in_sample_silence_diag is not None:
        summary["payload_cursor_silence_in_sample_full_fit_not_cv"] = in_sample_silence_diag
    summary["cursor_shadowing_probe"] = shadowing_diag
    summary["repeated_turn_deltanet_vs_gqa"] = repeated_dn_gqa

    if args.trace_jsonl:
        turns = reconstruct_turn_prefixes_from_trace_jsonl(args.trace_jsonl)
        write_turn_idx = next(
            (idx for idx, t in enumerate(turns) if idx >= 1 and "[MODE: WRITE]" in t.get("turn_text", "")),
            3,
        )
        reason = turns[write_turn_idx]["unavailable"] if len(turns) > write_turn_idx else "Trace ends before post-SELECT WRITE turn"
        fig2 = out_dir / "fig2_turn4_patchscopes_logit_lens_3way.png"
        if reason:
            summary["turn4_replay"] = {"status": "unavailable", "cause": reason, "turn_index": write_turn_idx}
            fig, ax = plt.subplots(figsize=(7, 2))
            ax.axis("off")
            ax.text(0.5, 0.5, f"Post-SELECT replay unavailable\n{reason}", ha="center", va="center")
            fig.savefig(fig2)
            plt.close(fig)
            print(f"[mech-interp] Post-SELECT replay unavailable: {reason}")
        else:
            history = turns[write_turn_idx]["replay_spans"]
            grids = {}
            arms = [("Base W_0", None), ("Rust Conic", conic_dict), ("Fisher", full_res["manifest"])]
            for arm, manifest in arms:
                with CartridgeBankMounter(model, manifest) as mounter:
                    grids[arm] = compute_layer_by_token_patchscope_grid(
                        model, tokenizer, history, MODE_TOKEN_IDS_QWEN35["Write"],
                        MODE_TOKEN_IDS_QWEN35["Read"], mounter,
                    )
            render_3way_patchscope_and_dla_card(grids, "WRITE", "READ", fig2)
            summary["turn4_replay"] = {"status": "recorded", "turn_index": write_turn_idx, "forward_count": len(history)}
            summary["turn4_mode_logits"] = {arm: grid["mode_logits"] for arm, grid in grids.items()}
        if len(turns) > write_turn_idx and write_turn_idx >= 1:
            summary["dormant_slots_top12"] = find_dormant_slots(model, fit_states=X_all[:512], layer_idx=layer, count=12)
            aux_l_opt = None
            for lk in full_res["manifest"]["banks"].get("OrientTrunk", {}):
                if int(lk) < layer:
                    aux_l_opt = int(lk)
                    break
            summary["atp_and_patchscopes"] = run_atp_and_deltanet_xray(
                model,
                tokenizer,
                turns[write_turn_idx - 1]["mode_fork_prefix"],
                turns[write_turn_idx]["mode_fork_prefix"],
                out_dir,
                aux_layer=aux_l_opt,
                target_layer=layer,
            )
    (out_dir / "xray_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")



def cmd_wire_friction(args: argparse.Namespace) -> Dict[str, Any]:
    from mech_interp.wire_friction import run_wire_friction_cli
    return run_wire_friction_cli(args)


def main() -> None:
    if sys.argv[1:2] == ["placement-writer"]:
        from .placement.writer import main as placement_writer
        placement_writer(sys.argv[2:])
        return
    if sys.argv[1:2] == ["placement-pilot"]:
        from .placement import main as placement_pilot
        placement_pilot(sys.argv[2:])
        return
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
        vx.add_argument("--cartridge", default="", help="Optional WireSiteCartridgeManifestJson path for Card 5 Gate-1 audit")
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
        plates = render_visit48_four_card_suite(
            bundle,
            out_p,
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
                        cartridge_manifest=vx_args.cartridge or None,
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
        fe_args = fe.parse_args(sys.argv[2:])
        png_path = render_episode_flight_ekg(
            Path(fe_args.bundle_dir),
            out_png=Path(fe_args.out_png) if fe_args.out_png else None,
            skeleton_path=Path(fe_args.skeleton) if fe_args.skeleton else None,
            episode_id=fe_args.episode_id or None,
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
        bx.add_argument("--cartridge", default="", help="Cartridge JSON path (defaults to report['cartridge_path'])")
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
        if not parsed_bx.eval_json and not (parsed_bx.db and parsed_bx.where):
            bx.error("Supply either --eval-json OR (--db <frontier.sqlite> --where <SQL predicate>)")
        run_branch_xray_cli(parsed_bx)
        return

    argv = sys.argv[2:] if (len(sys.argv) >= 2 and sys.argv[1] == "compile") else sys.argv[1:]
    p = argparse.ArgumentParser(description="Portia weight-space-lab Mech-Interp & Fisher Compiler Workbench")
    OracleFitPolicy.add_arguments(p)
    p.add_argument("--captures", required=True, help="Path to captures_*.json")
    p.add_argument("--circuit-plan", default="", help="Optional Rust LoweredSqlCircuitPlan JSON path (decoupled from portia-cli binary)")
    p.add_argument("--conic-cartridge", required=True, help="Existing Rust Clarabel cartridge JSON for comparison")
    p.add_argument("--out-cartridge", required=True, help="Output path for Python Fisher+G_pair cartridge JSON")
    p.add_argument("--trace-jsonl", default="", help="Optional portia-cli --trace-jsonl file for live GPU X-rays")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    p.add_argument("--out-dir", required=True, help="Directory for .png visualizations & xray_summary.json")
    p.add_argument("--pair-weight", type=float, default=350.0)
    p.add_argument("--orient-beta", type=float, default=None)
    p.add_argument("--payload-beta", type=float, default=None)
    p.add_argument("--include-mode-plan", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fast-cv", action="store_true", help="Run router-only guard CV without the L15-to-L22 (auxiliary-to-target) bridge. The full-data compilation still includes the bridge.")
    args = p.parse_args(argv)
    cmd_compile_and_xray(args)
