#!/usr/bin/env python3
"""Dumb-tensor `48`-visit `Inkling2Loop` PyTorch + `llguidance` JSON-over-stdio worker (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from inkling_worker import (  # noqa: E402
    InklingStdioWorker,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
    run_self_test,
)

__all__ = [
    "InklingStdioWorker",
    "LiveInkling2LoopEngine",
    "handle_inkling_worker_request",
    "main",
    "run_self_test",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Portia Inkling2Loop 48-visit dumb-tensor PyTorch + llguidance stdio worker"
    )
    parser.add_argument(
        "--model-path",
        "--model",
        dest="model_path",
        default="thinkingmachines/Inkling-2-Mini",
    )
    parser.add_argument("--cartridge-json", "--cartridge", dest="cartridge_json", default=None)
    parser.add_argument("--model-family", dest="model_family", default=None)
    parser.add_argument("--device", dest="device", default=None)
    parser.add_argument("--allow-cartridge-model-mismatch", action="store_true")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic miniature 48-visit Inkling2Loop worker self-test.",
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    engine = LiveInkling2LoopEngine(
        args.model_path,
        args.cartridge_json,
        model_family=args.model_family,
        allow_cartridge_model_mismatch=args.allow_cartridge_model_mismatch,
        device=args.device,
    )
    for raw_line in sys.stdin:
        if not (line := raw_line.strip()):
            continue
        try:
            resp = handle_inkling_worker_request(engine, json.loads(line))
        except Exception as exc:  # noqa: BLE001
            resp = {"status": "error", "message": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
