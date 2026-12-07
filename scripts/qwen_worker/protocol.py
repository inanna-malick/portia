"""Transport-independent JSON request dispatch for `LiveQwen35Engine`."""
from __future__ import annotations

import os
from typing import Any

from .batched_raw import generate_raw_tokens_batch_qwen
from .engine import LiveQwen35Engine
from .kv_slot import _normalize_kv_slot_id
from .siblings import (
    generate_deflated_siblings_qwen,
    generate_raw_tokens_qwen,
    inspect_bf16_forward_qwen,
    verify_causal_fork_swap_qwen,
)


def _resolve_capture_layers(req: dict[str, Any]) -> tuple[list[int], bool]:
    layers = list(dict.fromkeys(int(layer) for layer in req.get("capture_layers", [])))
    return layers, bool(req.get("capture_residual", False))


_CANONICAL_PROVENANCE_SCALAR_DEFAULTS: tuple[tuple[str, Any], ...] = (
    ("requested_model", ""),
    ("resolved_model_family", None),
    ("cartridge_model_family", None),
    ("cartridge_sha256", None),
    ("cartridge_path", None),
    ("model_mismatch_override", False),
    ("cartridge_mounted", False),
    ("actual_model_loaded", True),
    ("checkpoint_revision", None),
    ("resolved_model_path", None),
    ("device", None),
    ("dtype", None),
)


def _sanitize_wire_provenance(engine: Any, raw_prov: dict[str, Any], hello_payload: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, default in _CANONICAL_PROVENANCE_SCALAR_DEFAULTS:
        if key in raw_prov:
            out[key] = raw_prov[key]
        else:
            out[key] = default
    if not out["requested_model"]:
        out["requested_model"] = str(
            raw_prov.get("requested_model_id")
            or getattr(engine, "requested_model", "")
            or ""
        )
    if out["resolved_model_family"] is None:
        out["resolved_model_family"] = (
            (hello_payload or {}).get("canonical_model_family")
            or raw_prov.get("resolved_model_id")
            or getattr(engine, "model_family", None)
        )
    if out["resolved_model_path"] is None and raw_prov.get("resolved_local_path") is not None:
        out["resolved_model_path"] = str(raw_prov["resolved_local_path"])
    if out["device"] is None and getattr(engine, "device", None) is not None:
        out["device"] = str(engine.device)
    if out["dtype"] is None and getattr(engine, "load_dtype", None) is not None:
        out["dtype"] = str(engine.load_dtype)
    out["requested_model"] = str(out["requested_model"])
    out["model_mismatch_override"] = bool(out["model_mismatch_override"])
    out["cartridge_mounted"] = bool(out["cartridge_mounted"])
    out["actual_model_loaded"] = bool(out["actual_model_loaded"])
    out["checkpoint_load_count"] = getattr(engine, "checkpoint_load_count", raw_prov.get("checkpoint_load_count", 1))
    if "qwen_thinking_tokens" in raw_prov:
        out["qwen_thinking_tokens"] = raw_prov["qwen_thinking_tokens"]
    if "effective_tokenizer_sha256" in raw_prov:
        out["effective_tokenizer_sha256"] = raw_prov["effective_tokenizer_sha256"]
    if (numeric_sha := getattr(engine, "numerical_backend_sha256", None)) is not None:
        out["numerical_backend_sha256"] = numeric_sha
    if raw_prov.get("bank_release") is not None:
        out["bank_release"] = raw_prov["bank_release"]
    compat = raw_prov.get("compatibility_key")
    if isinstance(compat, dict):
        out["compatibility_key"] = compat
    if isinstance(hello_payload, dict):
        out["measured_hello"] = hello_payload
    return out


def effective_tokenizer_chunk(data: bytes, offset: int) -> dict[str, Any]:
    """Return a bounded part of the HF export without assuming a shared filesystem."""
    if type(offset) is not int or not 0 <= offset < len(data):
        raise ValueError("invalid effective tokenizer chunk offset")
    return {"status": "effective_tokenizer_chunk", "total_bytes": len(data),
            "hex": data[offset:offset + 512 * 1024].hex()}


def handle_worker_request(engine: LiveQwen35Engine, req: dict[str, Any]) -> dict[str, Any]:
    op = req.get("op")
    # Three newline-family candidates can outrank the first sentence continuation.
    plan_fork = op == "sample_token" and req.get("phase") == "PlanBody"
    top_k = int(req.get("top_k_competitors", 4 if plan_fork else 2))
    slot_id = _normalize_kv_slot_id(req.get("kv_slot"))
    top_fn = getattr(engine, "top_competitor_token_ids", lambda _k: [])
    if op in ("runtime_metadata", "hello"):
        hello_fn = getattr(engine, "ensure_measured_hello", None)
        raw_prov = dict(getattr(engine, "runtime_provenance", {}) or {})
        hello_payload = hello_fn() if callable(hello_fn) else raw_prov.get("measured_hello")
        prov = _sanitize_wire_provenance(engine, raw_prov, hello_payload)
        exec_ready = bool(not getattr(engine, "_worker_poisoned", False) and prov.get("actual_model_loaded", True))
        response = {
            "status": "runtime_metadata",
            "worker_pid": os.getpid(),
            "executable_ready": exec_ready,
            "provenance": prov,
            "available_banks": (
                sorted(engine._steered_bank_keys())
                if hasattr(engine, "_steered_bank_keys")
                else sorted(b for b in getattr(engine, "cartridges", {}).keys() if b != "Base")
            ),
        }
        if "frontier_slot_batch" in (hello_payload or {}).get("capabilities", ()):
            from .frontier import recommended_width

            response["frontier_max_batch_size"] = recommended_width(engine)
        if op == "runtime_metadata":
            include = req.get("include_installed_substrate", False)
            if type(include) is not bool:
                raise ValueError("include_installed_substrate must be a boolean")
            if include:
                response["installed_substrate"] = engine.measured_installed_substrate()
        return response
    if getattr(engine, "_worker_poisoned", False):
        raise RuntimeError(
            f"worker_poisoned: {getattr(engine, '_worker_poison_reason', 'unrecoverable bank mount failure')}"
        )
    if op == "effective_tokenizer_chunk":
        return effective_tokenizer_chunk(engine.effective_tokenizer_bytes, req["offset"])
    if op == "reload_cartridge":
        return engine.reload_cartridge(
            req.get("cartridge_path"),
            expected_sha256=req.get("expected_sha256"),
            expected_recurrent_shutter_sha256=req.get("expected_recurrent_shutter_sha256"),
        )
    if op in ("frontier_slot_batch", "generate_raw_tokens_slots_batch"):
        from .frontier import run_frontier_batch

        return run_frontier_batch(engine, req, _resolve_capture_layers)
    if op == "generate_deflated_siblings":
        return generate_deflated_siblings_qwen(engine, req)
    if op == "generate_raw_tokens":
        return generate_raw_tokens_qwen(engine, req)
    if op == "generate_raw_tokens_batch":
        return generate_raw_tokens_batch_qwen(engine, req)
    if op == "inspect_bf16_forward":
        return inspect_bf16_forward_qwen(engine, req)
    if op == "verify_causal_fork_swap":
        return verify_causal_fork_swap_qwen(engine, req)
    if op == "clone_kv_slot":
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is None or not str(raw_dst).strip():
            raise ValueError("clone_kv_slot requires a non-empty dst_kv_slot")
        src_id = _normalize_kv_slot_id(req.get("src_kv_slot"))
        dst_id = _normalize_kv_slot_id(raw_dst)
        clone_role_fn = getattr(engine, "clone_kv_slot_with_role", None)
        if callable(clone_role_fn):
            return clone_role_fn(
                src_id,
                dst_id,
                dst_role_bank=req.get("dst_role_bank"),
                reprefill_spans=req.get("reprefill_spans"),
            )
        clone_fn = getattr(engine, "clone_kv_slot", None)
        existed = bool(clone_fn(src_id, dst_id)) if callable(clone_fn) else False
        return {
            "status": "kv_slot_cloned",
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": existed,
            "reprefilled": False,
            "seq_len": 0,
        }
    if op == "drop_kv_slots_prefix":
        return {"status": "dropped_kv_slots", "dropped_slots": engine.drop_kv_slots_prefix(req.get("prefix", ""))}
    if op == "drop_kv_slot":
        drop_fn = getattr(engine, "drop_kv_slot", None)
        existed = bool(drop_fn(slot_id)) if callable(drop_fn) else False
        return {"status": "kv_slot_dropped", "kv_slot": slot_id, "existed": existed}
    if op in ("reset_session", "reset_task_state", "begin_task", "prefill", "sample_token", "consume_token"):
        select_fn = getattr(engine, "select_kv_slot", None)
        if callable(select_fn):
            select_fn(slot_id)
    if op in ("reset_session", "reset_task_state", "begin_task"):
        (engine.reset_session if op == "reset_session" else engine.reset_task_execution_state)()
        return {"status": "prefilled", "token_ids": []}
    if op == "prefill":
        layers, cap_res = _resolve_capture_layers(req)
        tids, captured = engine.capture_layers_during(
            layers,
            cap_res,
            lambda: engine.prefill(
                req.get("bank", "Base"),
                req.get("pen", "HarnessPen"),
                req.get("text", ""),
                reset_kv=bool(req.get("reset_kv", False)),
                token_batches=req.get("token_batches"),
            ),
        )
        if req.get("grammar_spec") is not None:
            engine.mount_grammar_cartridge(req.get("grammar_spec"))
        resp: dict[str, Any] = {"status": "prefilled", "token_ids": tids}
        if top_ids := top_fn(top_k):
            resp["top_token_ids"] = top_ids
        if captured:
            resp["captured_layers"] = captured
        return resp
    if op == "sample_token":
        layers, cap_res = _resolve_capture_layers(req)
        sampling = req.get("thinking_sampling") or req
        tid, piece = engine.sample_token(
            req.get("bank", "Base"),
            req.get("pen", "PayloadPen"),
            req.get("phase", "PayloadBody"),
            req.get("allowed_token_ids"),
            req.get("grammar_spec"),
            temperature=sampling.get("temperature"),
            top_p=sampling.get("top_p"),
            min_p=sampling.get("min_p"),
            seed=sampling.get("seed"),
            capture_layers=layers,
            capture_residual=cap_res,
        )
        top_ids = top_fn(top_k)
        resp = {
            "status": "sampled_token",
            "token_id": int(tid),
            "token_piece": str(piece),
            "token_ids": list(getattr(engine, "_last_step_token_ids", [int(tid)])),
        }
        if top_ids:
            resp["top_token_ids"] = top_ids
        if layers:
            cached = getattr(engine, "_last_captured_layers", {})
            sampled_cap = {
                str(l): {
                    "pre_mlp": cached[str(l)]["pre_mlp"],
                    **({"residual": cached[str(l)]["residual"]} if cap_res and "residual" in cached[str(l)] else {}),
                }
                for l in layers
                if str(l) in cached
            }
            if sampled_cap:
                resp["captured_layers"] = sampled_cap
        return resp
    if op == "consume_token":
        cid = int(req["token_id"])
        layers, cap_res = _resolve_capture_layers(req)
        _, captured = engine.capture_layers_during(
            layers, cap_res, lambda: engine.consume_token(req.get("bank", "Base"), cid)
        )
        resp = {"status": "consumed_token", "token_ids": [cid]}
        if top_ids := top_fn(top_k):
            resp["top_token_ids"] = top_ids
        if captured:
            resp["captured_layers"] = captured
        return resp
    return {"status": "unknown_op", "op": "" if op is None else str(op)}
