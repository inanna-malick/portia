#!/usr/bin/env python3
"""Measure named-slot Qwen decode throughput on a resident checkpoint.

Run inside the project Python environment, for example:
  python scripts/bench_qwen_frontier.py --model-path /path/to/checkpoint --tokens 32
Set PORTIA_DEVICE=cpu and PORTIA_DTYPE=float32 for a miniature CPU fixture.
The JSON receipt compares 16 equal fresh prefixes at widths 1, 8, and 16.
Each measurement times decode after model loading, warmup, and prefix prefill.
"""
from __future__ import annotations

import argparse
import json
import time

from qwen_worker.engine import LiveQwen35Engine
from qwen_worker.protocol import handle_worker_request


def checked(engine, request, expected):
    result = handle_worker_request(engine, request)
    if result.get("status") != "frontier_slot_batch":
        raise RuntimeError(f"unexpected batch response: {result!r}")
    outcomes = result.get("outcomes", [])
    if len(outcomes) != len(request["requests"]):
        raise RuntimeError("batch omitted lane responses")
    for outcome in outcomes:
        response = outcome.get("response") or {}
        if response.get("status") != expected:
            raise RuntimeError(f"lane {outcome.get('kv_slot')} failed: {response!r}")
    return result


def sync(engine):
    if engine.device.type == "cuda":
        engine.torch.cuda.synchronize(engine.device)
    elif engine.device.type == "mps":
        engine.torch.mps.synchronize()


def prefill(engine, names, prefix):
    checked(engine, {"op": "frontier_slot_batch", "requests": [
        {"op": "prefill", "kv_slot": name, "reset_kv": True,
         "bank": "Base", "token_batches": [prefix]} for name in names
    ]}, "prefilled")


def run(engine, names, tokens, width):
    total, max_width = 0, 0
    sync(engine)
    started = time.perf_counter()
    for offset in range(0, len(names), width):
        batch = names[offset:offset + width]
        result = checked(engine, {"op": "generate_raw_tokens_slots_batch", "requests": [
            {"kv_slot": name, "prefix_slot_id": name, "bank": "Base",
             "max_new_tokens": tokens, "stop_token_ids": [], "temperature": 0.0}
            for name in batch
        ]}, "generated_raw_tokens")
        max_width = max(max_width, result["actual_max_batch_size_by_operation"]["raw"])
        for outcome in result["outcomes"]:
            count = len(outcome["response"]["emitted_token_ids"])
            if count != tokens:
                raise RuntimeError(f"expected {tokens} generated tokens, got {count}: {outcome!r}")
            total += count
    sync(engine)
    elapsed = time.perf_counter() - started
    if width > 1 and max_width <= 1:
        raise RuntimeError("batched request did not execute a multi-lane model forward")
    return {"requested_batch_size": width, "actual_max_batch_size": max_width,
            "generated_tokens": total, "elapsed_seconds": elapsed,
            "total_tokens_per_sec": total / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-family")
    parser.add_argument("--cartridge-json")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--prefix", default="A database query begins:")
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("--tokens must be at least 2 to measure decode forwards")
    engine = LiveQwen35Engine(args.model_path, args.cartridge_json, model_family=args.model_family)
    try:
        prefix = engine.tokenizer.encode(args.prefix, add_special_tokens=False)
        if not prefix:
            raise ValueError("prefix must encode to at least one token")
        names = [f"frontier-bench-{i}" for i in range(16)]
        prefill(engine, names, prefix)
        run(engine, names, 2, 16)  # warm kernels and allocator outside measurements
        results = []
        for width in (1, 8, 16):
            prefill(engine, names, prefix)
            results.append(run(engine, names, args.tokens, width))
        receipt = {"model_path": args.model_path, "device": str(engine.device),
                   "dtype": str(engine.load_dtype), "model_hidden_size": engine.d_model,
                   "model_intermediate_size": engine.base_intermediate_size, "prefix_tokens": len(prefix),
                   "tokens_per_slot": args.tokens, "slots": len(names), "results": results}
        print(json.dumps(receipt, indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
