#!/usr/bin/env python3
"""Dumb-tensor `48`-visit `Inkling2Loop` PyTorch + `llguidance` JSON-over-stdio / `FastAPI` HTTP worker."""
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
    run_inkling_http_daemon,
    run_self_test,
)

__all__ = [
    "InklingStdioWorker",
    "LiveInkling2LoopEngine",
    "handle_inkling_worker_request",
    "main",
    "parse_warmup_batches",
    "run_inkling_http_daemon",
    "run_self_test",
]


def parse_warmup_batches(raw: str | None, *, is_cuda: bool) -> list[int]:
    """Parse comma-separated `--warmup-batches` (`'1,2,4'` default on CUDA, `''` on CPU)."""
    effective = raw if raw is not None else ("1,2,4" if is_cuda else "")
    text = effective.strip()
    if not text or text.lower() in ("0", "none", "off", "false"):
        return []
    out: list[int] = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 1:
            raise ValueError(f"Invalid warmup batch size {val}; expected positive integers")
        out.append(val)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Portia Inkling2Loop 48-visit dumb-tensor PyTorch + llguidance stdio/HTTP worker"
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
    parser.add_argument("--allow-unpatched-exo-isa", action="store_true")
    parser.add_argument(
        "--blob-dir",
        dest="blob_dir",
        default=os.environ.get("PORTIA_BLOB_DIR", "/tmp/portia_blobs"),
        help="Directory for content-addressable SHA-256 /blobs store (default: $PORTIA_BLOB_DIR or /tmp/portia_blobs).",
    )
    parser.add_argument(
        "--idle-shutdown-secs",
        dest="idle_shutdown_secs",
        type=float,
        default=0.0,
        help="Dead-man idle shutdown timeout in seconds when HTTP daemon has zero active requests (0 = disabled).",
    )
    parser.add_argument(
        "--max-wall-secs",
        dest="max_wall_secs",
        type=float,
        default=0.0,
        help="Dead-man maximum wall-clock lifetime in seconds before clean HTTP shutdown (0 = disabled).",
    )
    parser.add_argument(
        "--warmup-batches",
        dest="warmup_batches",
        default=None,
        help="Comma-separated StepBatcher warmup batch sizes before HTTP bind (default: '1,2,4' on CUDA, '' on CPU).",
    )
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="Run newline-delimited JSON-over-stdio mode (default when --http-port is omitted).",
    )
    parser.add_argument(
        "--http-port",
        dest="http_port",
        type=int,
        default=None,
        help="Run resident FastAPI + uvicorn HTTP worker RPC + /blobs + /lab daemon on <PORT> (e.g. 18880).",
    )
    parser.add_argument(
        "--http-host",
        dest="http_host",
        default="127.0.0.1",
        help="Bind host for --http-port daemon (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic miniature 48-visit Inkling2Loop worker self-test.",
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    if args.stdio and args.http_port is not None:
        parser.error("--stdio and --http-port are mutually exclusive")
    engine = LiveInkling2LoopEngine(
        args.model_path,
        args.cartridge_json,
        model_family=args.model_family,
        allow_cartridge_model_mismatch=args.allow_cartridge_model_mismatch,
        allow_unpatched_exo_isa=True if args.allow_unpatched_exo_isa else None,
        device=args.device,
        blob_dir=args.blob_dir,
    )
    if args.http_port is not None:
        is_cuda = str(getattr(engine.device, "type", engine.device)).startswith("cuda")
        batches = parse_warmup_batches(args.warmup_batches, is_cuda=is_cuda)
        if batches:
            engine.warmup_cuda_step_batcher(batches)
        return run_inkling_http_daemon(
            engine,
            host=args.http_host,
            port=args.http_port,
            blob_dir=args.blob_dir,
            idle_shutdown_secs=args.idle_shutdown_secs,
            max_wall_secs=args.max_wall_secs,
        )
    try:
        while raw_line := sys.stdin.readline():
            if not (line := raw_line.strip()):
                continue
            try:
                resp = handle_inkling_worker_request(engine, json.loads(line))
            except Exception as exc:  # noqa: BLE001
                resp = {"status": "error", "message": str(exc)}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        engine.close()
        sys.stdout.flush()
        sys.stderr.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
