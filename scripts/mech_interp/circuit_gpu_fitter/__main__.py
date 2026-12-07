"""Run Rust-issued numerical fits and physical stage measurements."""

import argparse
from contextlib import redirect_stdout
from functools import partial
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from portia_schemas._json import Field, parse_json
from .wire import members
from .worker import ResidentCheckpoint, fit_request


def serve_stages(checkpoint, device, frames, acknowledgments):
    from .stage_forward import measure_stage
    from .stage_forward.micro_probe import run_micro_probe_rpc

    checkpoint = checkpoint.resolve(strict=True)
    resident = ResidentCheckpoint()
    operations = {"stage_forward": measure_stage, "fit": fit_request,
                  "placement_probe": partial(measure_stage, placement_probe=True),
                  "micro_probe": run_micro_probe_rpc}
    for line in frames:
        frame = Field(parse_json(line, "stage worker stdin"))
        members(frame, {"op", "request", "response"})
        operation = frame.get("op").one_of(operations)
        request = Path(frame.get("request").text())
        response = Path(frame.get("response").text())
        if not request.is_absolute() or not response.is_absolute():
            raise ValueError("a stage worker frame requires absolute request and response paths")
        with redirect_stdout(sys.stderr):
            receipt = operations[operation](request, response, checkpoint_path=checkpoint, device=device, resident=resident)
        print(json.dumps({"request_sha256": receipt["request_sha256"]}), file=acknowledgments, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=Path)
    mode.add_argument("--stage-forward", type=Path, help="measure a Rust-projected physical stage")
    mode.add_argument("--stdio", action="store_true", help="serve serial fit and forward requests on a resident checkpoint")
    parser.add_argument("--response", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    measurement = parser.add_mutually_exclusive_group()
    measurement.add_argument("--rail-baseline", type=Path, help="stock baseline for a Rust rail capture request")
    measurement.add_argument(
        "--placement-capture", type=Path, help="physical observations for a Rust placement request"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args()
    if args.stdio:
        if args.response is not None or args.rail_baseline is not None or args.placement_capture is not None:
            parser.error("--stdio takes request and response paths from stdin")
        if args.checkpoint is None or args.device is None:
            parser.error("--stdio requires --checkpoint and --device")
        serve_stages(args.checkpoint, args.device, sys.stdin, sys.stdout)
        return
    if args.response is None:
        parser.error("--request and --stage-forward require --response")
    if args.stage_forward is not None:
        if args.placement_capture is not None or args.rail_baseline is not None:
            parser.error("measurement flags require --request")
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
