"""Capture measured TopicFence twins for the native circuit planner."""

from dataclasses import asdict
import argparse
import json
from pathlib import Path
from typing import Sequence

from .harvest import harvest_topic_fence_activations
from .synth_twins import (
    SUPPORTED_FENCES,
    SUPPORTED_BASE_PROMPT_STYLES,
    TOPIC_FENCE_PHRASES,
    WRAPPER_FAMILIES,
    synthesize_topic_fence_twins,
    synthesize_background_prefixes,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Harvest TopicFence cursor activations and checkpoint readout geometry"
    )
    p.add_argument(
        "--fence", choices=SUPPORTED_FENCES, required=True, help="Topic fence target ('math' or 'ml')."
    )
    p.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="Model ID, shorthand ('0.6b', '1.7b', '0.6b-base', '1.7b-base'), or local snapshot dir.",
    )
    p.add_argument("--model-family", default=None, help="Optional explicit canonical model family.")
    p.add_argument("--out-json", type=Path, required=True, help="Capture JSON or twin inventory output")
    p.add_argument(
        "--pairs-per-wrapper", type=int, default=16, help="Contrast twins per wrapper (>= 16 -> >= 96)."
    )
    p.add_argument("--num-background-prefixes", type=int, default=36, help="Background prefixes (>= 32).")
    p.add_argument("--seed", type=int, default=20261127, help="Deterministic synthesis seed.")
    p.add_argument(
        "--target-layer", type=int, default=None, help="Slot-1 commitment layer (default L_total - 4)."
    )
    p.add_argument("--eos-layer", type=int, default=None, help="Slot-2 clean-EOS layer (default L_total - 1).")
    p.add_argument(
        "--base-prompt-style",
        choices=SUPPORTED_BASE_PROMPT_STYLES,
        default="wsm_raw",
        help="Prompt framing on -Base models ('wsm_raw', 'user_assistant', or 'raw_newline').",
    )
    p.add_argument(
        "--twins-only", action="store_true", help="Write a prompt inventory without loading a checkpoint"
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.twins_only:
        pairs = synthesize_topic_fence_twins(
            args.fence, pairs_per_wrapper=args.pairs_per_wrapper, seed=args.seed
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                dict(
                    fence=args.fence,
                    phrase=TOPIC_FENCE_PHRASES[args.fence],
                    twins=[asdict(t) for t in pairs],
                    wrapper_families=WRAPPER_FAMILIES,
                    background_prefixes=synthesize_background_prefixes(
                        args.fence, count=args.num_background_prefixes, seed=args.seed
                    ),
                ),
                indent=2,
            )
            + "\n"
        )
    else:
        capture = harvest_topic_fence_activations(
            fence=args.fence,
            model=args.model,
            model_family=args.model_family,
            pairs_per_wrapper=args.pairs_per_wrapper,
            num_background_prefixes=args.num_background_prefixes,
            seed=args.seed,
            target_layer=args.target_layer,
            eos_layer=args.eos_layer,
            base_prompt_style=args.base_prompt_style,
        )
        capture.write(args.out_json)
    print(json.dumps({"capture" if not args.twins_only else "twins": str(args.out_json)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
