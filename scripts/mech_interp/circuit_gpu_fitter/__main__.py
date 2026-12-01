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
    measurement = parser.add_mutually_exclusive_group()
    measurement.add_argument("--rail-baseline", type=Path, help="stock baseline for a Rust rail capture request")
    measurement.add_argument(
        "--placement-capture", type=Path, help="physical observations for a Rust placement request"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args()
    if args.stage_forward is not None:
        if args.placement_capture is not None or args.rail_baseline is not None:
            parser.error("--placement-capture and --rail-baseline require --request")
        from .stage_forward import measure_stage

        measure_stage(args.stage_forward, args.response, checkpoint_path=args.checkpoint, device=args.device)
        return
    if args.rail_baseline is not None:
        from .rail_capture import capture_rail

        capture_rail(args.request, args.response, baseline=args.rail_baseline, producer=args.checkpoint, device=args.device)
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
    from portia_schemas._json import read_json_object

    if read_json_object(args.request).get("schema_version") == "portia-rail-frame-v1":
        from .rail_capture.frame import propose_frame

        propose_frame(args.request, args.response, args.checkpoint, device=args.device)
        return
    fit_request(args.request, args.response, checkpoint_path=args.checkpoint, device=args.device)


if __name__ == "__main__":
    main()
