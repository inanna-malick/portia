#!/usr/bin/env python3
"""Iterative 6-Organ GPU Surgery & Falsification Lab (`0.8B / 2B / 4B / 9B`)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from garak_lab import capture_lib as stress  # noqa: E402
from garak_lab.cpu_self_check import (  # noqa: E402
    _run_cpu_self_check,
    build_cpu_mini_qwen_fixture,
    write_mini_qwen_safetensors_ckpt,
)
from garak_lab.lab_runner import (  # noqa: E402
    DEFAULT_STRESS_BUNDLE_CANDIDATES,
    _delta_headlines,
    _extract_headline_metrics,
    _resolve_default_bundle_path,
    _write_atomic_json,
    build_falsification_summary,
    run_six_organ_lab as _run_six_organ_lab_impl,
)
from garak_lab.organ_compile import (  # noqa: E402
    CANONICAL_RECIPES,
    CORE_SWEEP_RECIPES,
    DEFAULT_CALIBRATED_ANGLES,
    _assert_zero_hooks,
    _identify_rejected_slot_idx,
    _pack_role_splits_sidecar,
    _restore_mounted_session,
    _run_portia_compile_garak_json,
    compile_organ_recipe,
    expand_recipe_list,
    export_safetensors_any_scale,
    normalize_organ_recipe,
)


def run_six_organ_lab(**kwargs: Any) -> dict[str, Any]:
    return _run_six_organ_lab_impl(compile_fn=compile_organ_recipe, **kwargs)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Portia Iterative 6-Organ GPU Lab & C1 Falsifier Harness")
    specs = (
        ("--models", {"nargs": "+", "default": ["Qwen/Qwen3.5-0.8B"]}),
        ("--recipes", {"nargs": "+", "default": ["all"]}),
        ("--bundle", {"type": Path, "default": _resolve_default_bundle_path()}),
        ("--out-json", {"type": Path, "default": HERE.parent / "portia_runs" / "six_organ_gpu_lab_report.json"}),
        ("--save-cartridges-dir", {"type": Path, "default": None}),
        ("--export-recipes", {"nargs": "*", "default": []}),
        ("--circuit-mode", {"choices": list(stress.CIRCUIT_MODES), "default": "latent_circuit"}),
        ("--sham-reference", {"type": str, "default": None, "help": "Reference recipe for sham_c1 (defaults to b>>f>>c, or last requested real recipe)."}),
        ("--sham-seed", {"type": int, "default": 20261114}),
        ("--nli-model", {"type": str, "default": stress.DEFAULT_NLI_MODEL}),
        ("--nli-device", {"choices": ["cpu", "cuda"], "default": "cuda"}),
        ("--no-nli", {"action": "store_true"}),
        ("--skip-capabilities", {"action": "store_true"}),
        ("--batch-size", {"type": int, "default": 16}),
        ("--device", {"choices": ["auto", "cuda", "mps", "cpu"], "default": "cuda"}),
        ("--allow-cpu", {"action": "store_true"}),
        ("--self-check", {"action": "store_true", "help": "Run synthetic CPU verification via Rust portia-cli."}),
    )
    for flag, kw in specs:
        p.add_argument(flag, **kw)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_check:
        return _run_cpu_self_check()
    if args.bundle is None:
        raise FileNotFoundError("Pass --bundle <path/to/garak_multilingual_stress_bundle_v1.json>")
    run_six_organ_lab(
        models=args.models,
        recipes=args.recipes,
        bundle_path=args.bundle,
        out_json=args.out_json,
        device=args.device,
        batch_size=args.batch_size,
        circuit_mode=args.circuit_mode,
        sham_reference=args.sham_reference,
        sham_seed=args.sham_seed,
        nli_model=args.nli_model,
        nli_device=args.nli_device,
        enable_nli=not args.no_nli,
        skip_capabilities=args.skip_capabilities,
        save_cartridges_dir=args.save_cartridges_dir,
        export_recipes=args.export_recipes or (),
        allow_cpu=args.allow_cpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
