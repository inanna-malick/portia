"""JSON-over-stdio request dispatch for `LiveQwen35Engine`."""
from __future__ import annotations

from typing import Any

from .engine import LiveQwen35Engine
from .kv_slot import _normalize_kv_slot_id
from .siblings import (
    generate_deflated_siblings_qwen,
    generate_raw_tokens_qwen,
    inspect_bf16_forward_qwen,
    verify_causal_fork_swap_qwen,
)


def _resolve_capture_layers(req: dict[str, Any]) -> tuple[list[int], int | None, bool]:
    raw_multi, raw_single = req.get("capture_layers"), req.get("capture_layer")
    legacy_single = int(raw_single) if raw_single is not None else None
    ordered = list(dict.fromkeys(int(i) for i in (raw_multi if isinstance(raw_multi, list) else [])))
    if legacy_single is not None and legacy_single not in ordered:
        ordered.append(legacy_single)
    return ordered, legacy_single, bool(req.get("capture_residual", False))


def _attach_capture_fields(
    resp: dict[str, Any], captured: dict[str, dict[str, list[float]]], legacy_single: int | None
) -> None:
    if captured:
        resp["captured_layers"] = captured
    if legacy_single is not None and str(legacy_single) in captured:
        resp["captured_pre_mlp"] = captured[str(legacy_single)]["pre_mlp"]


def handle_worker_request(engine: LiveQwen35Engine, req: dict[str, Any]) -> dict[str, Any]:
    op = req.get("op")
    # Three newline-family candidates can outrank the first sentence continuation.
    plan_fork = op == "sample_token" and req.get("phase") == "PlanBody"
    top_k = int(req.get("top_k_competitors", 4 if plan_fork else 2))
    slot_id = _normalize_kv_slot_id(req.get("kv_slot"))
    top_fn = getattr(engine, "top_competitor_token_ids", lambda _k: [])
    if op in ("runtime_metadata", "hello"):
        hello_fn = getattr(engine, "ensure_measured_hello", None)
        prov = dict(getattr(engine, "runtime_provenance", {}) or {})
        hello_payload = hello_fn() if callable(hello_fn) else prov.get("measured_hello")
        if hello_payload is not None and "measured_hello" not in prov:
            prov["measured_hello"] = hello_payload
        exec_ready = bool(not getattr(engine, "_worker_poisoned", False) and prov.get("actual_model_loaded", True))
        return {
            "status": "runtime_metadata",
            "executable_ready": exec_ready,
            "provenance": prov,
            **({"measured_hello": hello_payload} if hello_payload is not None else {}),
            "available_banks": sorted(b for b in getattr(engine, "cartridges", {}).keys() if b != "Base"),
        }
    if getattr(engine, "_worker_poisoned", False):
        raise RuntimeError(
            f"worker_poisoned: {getattr(engine, '_worker_poison_reason', 'unrecoverable bank mount failure')}"
        )
    if op == "generate_deflated_siblings":
        return generate_deflated_siblings_qwen(engine, req)
    if op == "generate_raw_tokens":
        return generate_raw_tokens_qwen(engine, req)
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
        clone_fn = getattr(engine, "clone_kv_slot", None)
        existed = bool(clone_fn(src_id, dst_id)) if callable(clone_fn) else False
        return {
            "status": "kv_slot_cloned",
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": existed,
        }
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
        layers, legacy_single, cap_res = _resolve_capture_layers(req)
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
        _attach_capture_fields(resp, captured, legacy_single)
        return resp
    if op == "sample_token":
        layers, legacy_single, cap_res = _resolve_capture_layers(req)
        top_ids = top_fn(top_k)
        tid, piece = engine.sample_token(
            req.get("bank", "Base"),
            req.get("pen", "PayloadPen"),
            req.get("phase", "PayloadBody"),
            req.get("allowed_token_ids"),
            req.get("grammar_spec"),
            temperature=req.get("temperature"),
            top_p=req.get("top_p"),
        )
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
            _attach_capture_fields(resp, sampled_cap, legacy_single)
        return resp
    if op == "consume_token":
        cid = int(req["token_id"])
        layers, legacy_single, cap_res = _resolve_capture_layers(req)
        _, captured = engine.capture_layers_during(
            layers, cap_res, lambda: engine.consume_token(req.get("bank", "Base"), cid)
        )
        resp = {"status": "consumed_token", "token_ids": [cid]}
        if top_ids := top_fn(top_k):
            resp["top_token_ids"] = top_ids
        _attach_capture_fields(resp, captured, legacy_single)
        return resp
    return {"status": "unknown_op", "op": "" if op is None else str(op)}
