"""Execute one Rust-bound fit request and write its numerical result."""

import argparse
from pathlib import Path

from .worker import fit_request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=Path)
    mode.add_argument("--stage-forward", type=Path, help="measure a Rust-projected physical stage")
    parser.add_argument("--response", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--placement-capture", type=Path, help="physical observations for a Rust placement request"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args()
    if args.stage_forward is not None:
        if args.placement_capture is not None:
            parser.error("--placement-capture requires --request")
        from .stage_forward import measure_stage

        measure_stage(args.stage_forward, args.response, checkpoint_path=args.checkpoint, device=args.device)
        return
    if args.placement_capture is not None:
        from .placement import measure_placement

        measure_placement(
            args.request,
            args.response,
            args.placement_capture,
            device=args.device,
            checkpoint_path=args.checkpoint,
        )
        return
    fit_request(args.request, args.response, checkpoint_path=args.checkpoint, device=args.device)


if __name__ == "__main__":
    main()
