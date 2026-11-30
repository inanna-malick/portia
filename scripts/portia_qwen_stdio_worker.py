#!/usr/bin/env python3
"""Dumb-tensor PyTorch + `llguidance` JSON-over-stdio worker for `portia-runtime` / `portia-cli`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen_worker.engine import LiveQwen35Engine, QwenStdioWorker  # noqa: E402
from qwen_worker.kv_slot import _KvSlotState, _new_utf8_decoder, _normalize_kv_slot_id  # noqa: E402
from qwen_worker.protocol import (  # noqa: E402
    _attach_capture_fields,
    _resolve_capture_layers,
    handle_worker_request,
)
from qwen_worker.self_test import run_self_test  # noqa: E402
from worker_common.banks import (  # noqa: E402
    _canonicalize_mode_token,
    _load_explicit_cartridge_file,
    canonical_manifest_bank,
    cartridge_family,
    normalize_bank_key,
    resolve_fallback_bank_key,
    validate_mlp_bundle_tensors as validate_bundle_tensors,
)
from worker_common.checkpoint import (  # noqa: E402
    _load_causal_lm_checked,
    _load_checkpoint_local_first,
    _resolve_hf_hub_cache_root,
    _resolve_hf_repo_cache,
    _resolve_startup_load_dtype,
    _set_hf_download_progress,
    _verify_pretrained_loading_info,
    unwrap_text_backbone as _unwrap_language_model,
)
from worker_common.grammar import (  # noqa: E402
    _grammar_to_lark,
    _is_unconstrained_grammar_spec,
    llguidance,
)

__all__ = [
    "LiveQwen35Engine",
    "QwenStdioWorker",
    "canonical_manifest_bank",
    "cartridge_family",
    "handle_worker_request",
    "llguidance",
    "main",
    "normalize_bank_key",
    "resolve_fallback_bank_key",
    "run_self_test",
    "validate_bundle_tensors",
]


def main() -> int:
    p = argparse.ArgumentParser(description="Portia Qwen3.5 dumb-tensor PyTorch + llguidance stdio worker")
    p.add_argument("--model-path", "--model", dest="model_path", default="Qwen/Qwen3.5-0.8B-Base")
    p.add_argument("--cartridge-json", "--cartridge", dest="cartridge_json", default=None)
    p.add_argument("--model-family", default=None)
    p.add_argument("--allow-cartridge-model-mismatch", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Run deterministic dumb-tensor worker self-test.")
    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    engine = LiveQwen35Engine(
        args.model_path,
        args.cartridge_json,
        model_family=args.model_family,
        allow_cartridge_model_mismatch=args.allow_cartridge_model_mismatch,
    )
    for raw_line in sys.stdin:
        if not (line := raw_line.strip()):
            continue
        try:
            resp = handle_worker_request(engine, json.loads(line))
        except Exception as exc:  # noqa: BLE001
            poisoned = engine._worker_poisoned
            message = f"worker_poisoned: {engine._worker_poison_reason}" if poisoned else str(exc)
            resp = {
                "status": "error",
                "message": message,
                "error_kind": "worker_poisoned" if poisoned else "request_error",
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
