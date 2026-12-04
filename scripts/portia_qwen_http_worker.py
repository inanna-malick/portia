#!/usr/bin/env python3
"""Serve a resident Qwen checkpoint over HTTP."""
import argparse

from qwen_worker.engine import LiveQwen35Engine
from qwen_worker.http_daemon import serve_http_daemon
from qwen_worker.self_test import run_self_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", "--model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--cartridge-json", "--cartridge")
    parser.add_argument("--model-family")
    parser.add_argument("--device")
    parser.add_argument("--allow-cartridge-model-mismatch", action="store_true")
    parser.add_argument("--http-host", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=18881)
    parser.add_argument("--blob-dir")
    parser.add_argument("--idle-shutdown-secs", type=float, default=0.0)
    parser.add_argument("--max-wall-secs", type=float, default=0.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    engine = LiveQwen35Engine(args.model_path, args.cartridge_json, model_family=args.model_family,
                              allow_cartridge_model_mismatch=args.allow_cartridge_model_mismatch,
                              device=args.device, resident_fingerprint=True)
    try:
        return serve_http_daemon(engine, host=args.http_host, port=args.http_port, blob_dir=args.blob_dir,
                                 idle_shutdown_secs=args.idle_shutdown_secs, max_wall_secs=args.max_wall_secs)
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
