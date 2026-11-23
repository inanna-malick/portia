"""JSON-line protocol dispatcher for `portia_inkling_stdio_worker.py` (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

from typing import Any

from qwen_worker.kv_slot import _normalize_kv_slot_id

from .engine import (
    TOK_CONTENT_IMAGE,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_CONTENT_TOOL_ERROR,
    TOK_CONTENT_XML,
    TOK_END_MESSAGE,
    TOK_IMAGE_PLACEHOLDER,
    TOK_INVOKE_TOOL_JSON,
    TOK_INVOKE_TOOL_TEXT,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    _parse_site_coord_item,
)


def _resolve_capture_args(req: dict[str, Any]) -> tuple[list[int], int | None, list[Any], bool]:
    raw_layers = req.get("capture_layers")
    raw_single = req.get("capture_layer")
    legacy_single = int(raw_single) if raw_single is not None else None
    layers = list(dict.fromkeys(int(i) for i in (raw_layers if isinstance(raw_layers, list) else [])))
    if legacy_single is not None and legacy_single not in layers:
        layers.append(legacy_single)
    raw_sites = req.get("capture_sites")
    sites = [_parse_site_coord_item(s) for s in (raw_sites if isinstance(raw_sites, list) else [])]
    return layers, legacy_single, sites, bool(req.get("capture_residual", False))


def _attach_captures(
    resp: dict[str, Any],
    cap_layers: dict[str, dict[str, list[float]]],
    cap_sites: dict[str, dict[str, list[float]]],
    legacy_single: int | None,
) -> None:
    if cap_layers:
        resp["captured_layers"] = cap_layers
    if cap_sites:
        resp["captured_sites"] = cap_sites
    if legacy_single is not None and str(legacy_single) in cap_layers:
        resp["captured_pre_mlp"] = cap_layers[str(legacy_single)]["pre_mlp"]


def handle_inkling_worker_request(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Dispatch `Inkling` dumb-tensor JSON-over-stdio ops (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`).

    Canonical `PenSpanRecord` schedule emitted by `generate_span` (`inkling_tml_v0.rs`):
    1. Retained thinking (`thinking_stripped_from_kv == False`):
       `TurnOpenPrefill` (`[200_001, 200_008]`) -> `ThinkingBody` -> `PostThinkingPrefill` (`[200_010, 200_001]`)
       Stripped / absent thinking:
       `TurnOpenPrefill` (`[200_001]`)
    2. `ModeLabel` (`RouterPen`, `OrientTrunk` or `Base`) across routed header tokens
    3. `PayloadBody` (`PayloadPen`, `ExoPayload:<tool>` or `Base`) across body tokens,
       detaching `consumer_bank -> "Base"` on `TOK_END_MESSAGE (200_010)`
    4. `TurnComplete` (`HarnessPen`, `"Base"`) on `TOK_MODEL_END_SAMPLING (200_006)`
    """
    op = req.get("op")
    slot_id = _normalize_kv_slot_id(req.get("kv_slot"))
    top_k = int(req.get("top_k_competitors", 2))
    top_fn = getattr(engine, "top_competitor_token_ids", lambda _k: [])

    if op == "runtime_metadata":
        return {
            "status": "runtime_metadata",
            "provenance": engine.runtime_provenance,
            "available_banks": sorted(b for b in getattr(engine, "available_banks", []) if b != "Base"),
        }

    if op == "clone_kv_slot":
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is None or not str(raw_dst).strip():
            raise ValueError("clone_kv_slot requires a non-empty dst_kv_slot")
        src_id = _normalize_kv_slot_id(req.get("src_kv_slot"))
        dst_id = _normalize_kv_slot_id(raw_dst)
        existed = bool(engine.clone_kv_slot(src_id, dst_id))
        return {
            "status": "kv_slot_cloned",
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": existed,
        }

    if op == "drop_kv_slot":
        existed = bool(engine.drop_kv_slot(slot_id))
        return {"status": "kv_slot_dropped", "kv_slot": slot_id, "existed": existed}

    if op in (
        "reset_session",
        "reset_task_state",
        "begin_task",
        "prefill",
        "sample_token",
        "consume_token",
        "generate_span",
        "replay_from_snapshot",
        "capture_visit48_sidecar",
    ):
        engine.select_kv_slot(slot_id)

    if op == "reset_session":
        engine.reset_session()
        return {"status": "prefilled", "token_ids": []}

    if op in ("reset_task_state", "begin_task"):
        engine.reset_task_execution_state()
        return {"status": "prefilled", "token_ids": []}

    if op == "prefill":
        layers, legacy_single, sites, cap_res = _resolve_capture_args(req)
        tids, cap_sites, cap_layers = engine.prefill(
            req.get("bank", "Base"),
            req.get("pen", "HarnessPen"),
            req.get("text", ""),
            reset_kv=bool(req.get("reset_kv", False)),
            token_batches=req.get("token_batches"),
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp: dict[str, Any] = {"status": "prefilled", "token_ids": tids}
        if top_ids := top_fn(top_k):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "sample_token":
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
            "token_ids": [int(tid)],
        }
        if top_ids:
            resp["top_token_ids"] = top_ids
        return resp

    if op == "consume_token":
        cid = int(req["token_id"])
        layers, legacy_single, sites, cap_res = _resolve_capture_args(req)
        cap_sites, cap_layers = engine.consume_token(
            req.get("bank", "Base"),
            cid,
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp = {"status": "consumed_token", "token_ids": [cid]}
        if top_ids := top_fn(top_k):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "generate_span":
        return engine.generate_span(req, kv_slot=slot_id)

    if op == "replay_from_snapshot":
        return engine.replay_from_snapshot(req, kv_slot=slot_id)

    if op == "capture_visit48_sidecar":
        return engine.capture_visit48_sidecar(req, kv_slot=slot_id)

    return {"status": "unknown_op", "op": "" if op is None else str(op)}
