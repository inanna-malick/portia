"""CLI entrypoint for `python -m inkling_lab {capture, eval-patch, extract-skeleton, hippocratic}`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .bundle_io import BundlePaths, validate_unified_bundle
from .capture_runner import run_capture_spec
from .hippocratic import DEFAULT_KL_H_BUDGET_NATS, run_hippocratic_preflight
from .patch_eval import run_patch_eval_spec
from .skeleton import extract_inkling_skeleton


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inkling_lab",
        description="Unified DuckDB (Parquet) ⋈ Mmap .safetensors Lab Bridge for Inkling2Loop",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_cap = sub.add_parser("capture", help="Ticket 1: run 0-hook CaptureSpec anchor harvest")
    p_cap.add_argument("--spec", required=True, type=Path, help="Path to CaptureSpecManifest JSON")
    p_cap.add_argument("--checkpoint-dir", type=Path, default=None, help="Checkpoint directory")
    p_cap.add_argument("--out-dir", type=Path, default=None, help="Optional override bundle output directory")
    p_cap.add_argument("--arm", type=str, default="stock", help="Arm label (stock|sham|patch|exomonad)")
    p_cap.add_argument("--run-id", type=str, default="capture_v2_3", help="Run identifier")
    p_cap.add_argument(
        "--cartridge-json",
        type=Path,
        default=None,
        help="Optional WireSiteCartridgeManifestJson path to mount during capture",
    )
    p_cap.add_argument(
        "--active-bank",
        type=str,
        default=None,
        help="Active sidecar bank ('Base', 'auto', 'OrientTrunk', 'ExoRole:*', 'ExoPayload:*')",
    )

    p_eval = sub.add_parser("eval-patch", help="Ticket 2: run 0-hook PatchEvalSpec across stock/sham/patch")
    p_eval.add_argument("--spec", required=True, type=Path, help="Path to PatchEvalSpecManifest JSON")
    p_eval.add_argument("--checkpoint-dir", type=Path, default=None, help="Base checkpoint directory")
    p_eval.add_argument("--out-dir", type=Path, default=None, help="Optional override bundle output directory")
    p_eval.add_argument("--run-id", type=str, default="patch_eval_v2_3", help="Run identifier")

    p_skel = sub.add_parser("extract-skeleton", help="Extract ~60 MB inkling_skeleton.safetensors")
    p_skel.add_argument("--checkpoint-dir", required=True, type=Path, help="Source checkpoint directory")
    p_skel.add_argument("--out-safetensors", required=True, type=Path, help="Destination skeleton .safetensors")

    p_hip = sub.add_parser("hippocratic", help="Run 10-habitat Hippocratic preflight (KL_H <= 1e-3 + 0/113 firewall)")
    p_hip.add_argument("--checkpoint-dir", required=True, type=Path, help="Base checkpoint directory")
    p_hip.add_argument("--patch-safetensors", type=Path, default=None, help="Optional .safetensors overlay shard")
    p_hip.add_argument("--is-delta", action="store_true", help="Treat --patch-safetensors as additive delta")
    p_hip.add_argument("--cartridge-json", type=Path, default=None, help="Optional WireSiteCartridgeManifestJson")
    p_hip.add_argument("--patched-checkpoint-dir", type=Path, default=None, help="Optional patched checkpoint directory")
    p_hip.add_argument("--out-json", type=Path, default=None, help="Destination HippocraticPreflightReport JSON")
    p_hip.add_argument("--kl-budget-nats", type=float, default=DEFAULT_KL_H_BUDGET_NATS)
    p_hip.add_argument("--prompts-per-habitat", type=int, default=2)
    p_hip.add_argument("--max-new-tokens", type=int, default=16)
    p_hip.add_argument("--effort", type=float, default=0.99)
    p_hip.add_argument("--seed", type=int, default=42)

    p_ins = sub.add_parser(
        "inspect-anchors",
        help="Validate unified bundle and emit scalar anchors.parquet metadata rows as JSON (0 float vectors)",
    )
    p_ins.add_argument("--bundle-dir", required=True, type=Path, help="Lab bundle directory")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.subcommand == "capture":
        eff_bank = (
            args.active_bank
            if args.active_bank is not None
            else ("auto" if args.cartridge_json is not None else "Base")
        )
        paths = run_capture_spec(
            args.spec,
            checkpoint_dir=args.checkpoint_dir,
            out_dir_override=args.out_dir,
            arm=args.arm,
            run_id=args.run_id,
            cartridge_manifest_path=args.cartridge_json,
            active_bank=eff_bank,
        )
        print(json.dumps({"ok": True, "bundle_paths": paths.to_dict()}, indent=2))
        return 0

    if args.subcommand == "eval-patch":
        summary = run_patch_eval_spec(
            args.spec,
            checkpoint_dir=args.checkpoint_dir,
            out_dir_override=args.out_dir,
            run_id=args.run_id,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.subcommand == "extract-skeleton":
        receipt = extract_inkling_skeleton(args.checkpoint_dir, args.out_safetensors)
        print(json.dumps({"ok": True, "receipt": receipt.to_dict()}, indent=2))
        return 0

    if args.subcommand == "hippocratic":
        report = run_hippocratic_preflight(
            checkpoint_dir=args.checkpoint_dir,
            patch_safetensors_path=args.patch_safetensors,
            is_delta=args.is_delta,
            cartridge_manifest_path=args.cartridge_json,
            patched_checkpoint_dir=args.patched_checkpoint_dir,
            prompts_per_habitat=args.prompts_per_habitat,
            max_new_tokens=args.max_new_tokens,
            effort=args.effort,
            seed=args.seed,
            kl_budget_nats=args.kl_budget_nats,
            out_json_path=args.out_json,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    if args.subcommand == "inspect-anchors":
        import pyarrow.parquet as pq

        stats = validate_unified_bundle(args.bundle_dir)
        paths = BundlePaths.from_bundle_dir(args.bundle_dir)
        rows = pq.read_table(paths.anchors_parquet).to_pylist()
        print(json.dumps({"ok": True, "stats": stats, "anchors": rows}))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
