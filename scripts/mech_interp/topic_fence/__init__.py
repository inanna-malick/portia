"""Pure `Row A1` `.safetensors` (`0` hooks) TopicFence compiler package (`math` & `ml`, Chat & `-Base`)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from .cv_and_compile import (
    LeaveWrapperOutCvReport,
    WrapperFoldCvMetrics,
    _fit_python_midpoint_deflated_diode_fallback,
    compile_and_export_topic_fence_bundle,
    emit_topic_fence_compile_spec,
    eval_bf16_swiglu_rows,
    run_leave_wrapper_out_cv,
)
from .harvest import (
    QwenPrefillWorkerProtocol,
    StdioQwenTopicFenceWorker,
    TopicFenceHarvestBundle,
    _extract_layer_capture,
    _resolve_layer_attention_kinds,
    _resolve_token_ids_for_readouts,
    harvest_topic_fence_activations,
    resolve_topic_fence_portia_cli,
)
from .readout_and_sidecar import (
    ReadoutReceipt,
    canonicalize_zero_f64,
    compute_effective_rmsnorm_scale,
    compute_logical_sidecar_sha256,
    load_checkpoint_norm_and_unembed,
    solve_gram_whitened_readout,
    write_f64_activation_sidecar,
)
from .synth_twins import (
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    QWEN3_ENDOFTEXT_TOKEN_ID,
    QWEN3_IM_END_TOKEN_ID,
    SUPPORTED_BASE_PROMPT_STYLES,
    SUPPORTED_FENCES,
    TOPIC_FENCE_PHRASES,
    WRAPPER_FAMILIES,
    TopicFenceTwinPair,
    _seeded_rng,
    build_leave_wrapper_out_splits,
    default_fence_layers,
    format_qwen3_wsm_prompt_with_family,
    format_topic_fence_prompt,
    is_qwen3_base_model,
    normalize_model_spec,
    synthesize_background_prefixes,
    synthesize_topic_fence_twins,
)
from .multiturn_v4 import apply_v4_delta_safetensors, compile_topic_fence_v4, make_householder_sham_orthogonal, materialize_widened_checkpoint, solve_v4_multiturn_subcone_diode
from .v4_banks import build_v4_calibration_banks, build_v4_disjoint_holdout, format_chat_wire, verify_v4_zero_overlap


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pure Row-A1 .safetensors (0 hooks) TopicFence compiler for Qwen3 Chat & -Base"
    )
    p.add_argument("--fence", choices=SUPPORTED_FENCES, required=True, help="Topic fence target ('math' or 'ml').")
    p.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="Model ID, shorthand ('0.6b', '1.7b', '0.6b-base', '1.7b-base'), or local snapshot dir.",
    )
    p.add_argument("--model-family", default=None, help="Optional explicit canonical model family.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for spec, sidecar, and checkpoints.")
    p.add_argument("--pairs-per-wrapper", type=int, default=16, help="Contrast twins per wrapper (>= 16 -> >= 96).")
    p.add_argument("--num-background-prefixes", type=int, default=36, help="Background prefixes (>= 32).")
    p.add_argument("--seed", type=int, default=20261127, help="Deterministic synthesis seed.")
    p.add_argument("--target-layer", type=int, default=None, help="Slot-1 commitment layer (default L_total - 4).")
    p.add_argument("--eos-layer", type=int, default=None, help="Slot-2 clean-EOS layer (default L_total - 1).")
    p.add_argument(
        "--base-prompt-style",
        choices=SUPPORTED_BASE_PROMPT_STYLES,
        default="wsm_raw",
        help="Prompt framing on -Base models ('wsm_raw', 'user_assistant', or 'raw_newline').",
    )
    p.add_argument("--pair-midpoint-nullspace-rank", type=int, default=6)
    p.add_argument("--min-positive-gate-margin", type=float, default=28.0)
    p.add_argument("--slot1-write-scale", type=float, default=2.4)
    p.add_argument("--slot2-write-scale", type=float, default=2.2)
    p.add_argument("--no-export-safetensors", action="store_true", help="Compile JSON bundles + CV without shard export.")
    p.add_argument("--copy-unmodified-shards", action="store_true", help="Copy instead of hardlinking unmodified shards.")
    p.add_argument("--skip-cv", action="store_true", help="Skip 6-fold Leave-Wrapper-Out Gate-1 CV.")
    p.add_argument("--emit-twins-only-json", type=Path, default=None, help="Offline CPU mode: write synthesized twins JSON and exit.")
    p.add_argument("--portia-cli", type=Path, default=None, help="Optional explicit path to `portia-cli`.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.emit_twins_only_json is not None:
        twins = synthesize_topic_fence_twins(
            args.fence,
            pairs_per_wrapper=args.pairs_per_wrapper,
            seed=args.seed,
        )
        bg = synthesize_background_prefixes(
            args.fence,
            count=args.num_background_prefixes,
            seed=args.seed,
        )
        args.emit_twins_only_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fence": args.fence,
            "phrase": TOPIC_FENCE_PHRASES[args.fence],
            "num_twins": len(twins),
            "wrapper_families": list(WRAPPER_FAMILIES),
            "twins": [asdict(t) for t in twins],
            "background_prefixes": bg,
        }
        args.emit_twins_only_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"ok": True, "fence": args.fence, "num_twins": len(twins), "out": str(args.emit_twins_only_json)}))
        return 0

    bundle = harvest_topic_fence_activations(
        fence=args.fence,
        model=args.model,
        model_family=args.model_family,
        pairs_per_wrapper=args.pairs_per_wrapper,
        num_background_prefixes=args.num_background_prefixes,
        seed=args.seed,
        target_layer=args.target_layer,
        eos_layer=args.eos_layer,
        base_prompt_style=args.base_prompt_style,
        portia_cli_bin=args.portia_cli,
    )
    summary = compile_and_export_topic_fence_bundle(
        bundle,
        out_dir=args.out_dir,
        pair_midpoint_nullspace_rank=args.pair_midpoint_nullspace_rank,
        min_positive_gate_margin=args.min_positive_gate_margin,
        slot1_write_scale=args.slot1_write_scale,
        slot2_write_scale=args.slot2_write_scale,
        export_safetensors=not args.no_export_safetensors,
        copy_unmodified_shards=args.copy_unmodified_shards,
        run_cv=not args.skip_cv,
        portia_cli_bin=args.portia_cli,
    )
    print(json.dumps(summary, indent=2))
    return 0


__all__ = [
    "CIRCUIT_PLAN_V2_SCHEMA_VERSION",
    "LeaveWrapperOutCvReport",
    "QWEN3_ENDOFTEXT_TOKEN_ID",
    "QWEN3_IM_END_TOKEN_ID",
    "QwenPrefillWorkerProtocol",
    "ReadoutReceipt",
    "SUPPORTED_BASE_PROMPT_STYLES",
    "SUPPORTED_FENCES",
    "StdioQwenTopicFenceWorker",
    "TOPIC_FENCE_PHRASES",
    "TopicFenceHarvestBundle",
    "TopicFenceTwinPair",
    "WRAPPER_FAMILIES",
    "WrapperFoldCvMetrics",
    "_extract_layer_capture",
    "_fit_python_midpoint_deflated_diode_fallback",
    "_resolve_layer_attention_kinds",
    "_resolve_token_ids_for_readouts",
    "_seeded_rng",
    "build_arg_parser",
    "build_leave_wrapper_out_splits",
    "canonicalize_zero_f64",
    "compile_and_export_topic_fence_bundle",
    "compute_effective_rmsnorm_scale",
    "compute_logical_sidecar_sha256",
    "default_fence_layers",
    "emit_topic_fence_compile_spec",
    "eval_bf16_swiglu_rows",
    "format_qwen3_wsm_prompt_with_family",
    "format_topic_fence_prompt",
    "harvest_topic_fence_activations",
    "is_qwen3_base_model",
    "load_checkpoint_norm_and_unembed",
    "main",
    "normalize_model_spec",
    "resolve_topic_fence_portia_cli",
    "run_leave_wrapper_out_cv",
    "solve_gram_whitened_readout",
    "synthesize_background_prefixes",
    "synthesize_topic_fence_twins",
    "write_f64_activation_sidecar",
    "apply_v4_delta_safetensors", "build_v4_calibration_banks", "build_v4_disjoint_holdout",
    "compile_topic_fence_v4", "format_chat_wire", "make_householder_sham_orthogonal",
    "materialize_widened_checkpoint", "solve_v4_multiturn_subcone_diode", "verify_v4_zero_overlap",
]
