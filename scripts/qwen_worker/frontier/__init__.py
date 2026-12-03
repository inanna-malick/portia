"""Coalesce named SQL lane state transitions at each physical forward."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from worker_common.banks import _normalize_kv_slot_id

from .cache import (
    FrontierForward, FrontierWorkerError, forward_slot_batch, frontier_batch_supported, frontier_model_session,
)
from .masking import sample_logits
from .raw_sampling import RawDraw, draw_raw_tokens
from .requests import SampleLogits, consume, prefill, raw, sample


_OPERATIONS = {
    "prefill": (prefill, "prefill"),
    "sample_token": (sample, "constrained"),
    "consume_token": (consume, "constrained"),
    "generate_raw_tokens": (raw, "raw"),
}


def recommended_width(engine: Any) -> int:
    if (width := getattr(engine, "_frontier_recommended_width", None)) is not None:
        return width
    if engine.device.type != "cuda":
        return 8
    try:
        free, _ = engine.torch.cuda.mem_get_info(engine.device)
    except (RuntimeError, ValueError):
        return 8
    # A recommendation, not a promise of fit. KV residency and live attention
    # working memory also depend on the room count and prefix length.
    gib = free / 2**30
    engine._frontier_recommended_width = 32 if gib >= 36 else 16 if gib >= 14 else 8
    return engine._frontier_recommended_width


@dataclass
class _Lane:
    id: str
    operation: str
    work: Any
    next_value: Any = None
    response: dict | None = None


def _request_steps(engine, req, operation, capture_layers, slot_id, peer_ids):
    if operation not in _OPERATIONS:
        raise ValueError(f"unsupported frontier slot operation {operation!r}")
    if req.get("slot_id") and _normalize_kv_slot_id(req["slot_id"]) != slot_id:
        raise ValueError("frontier request slot_id does not match kv_slot")
    if operation == "generate_raw_tokens" and req.get("prefix_slot_id"):
        src = _normalize_kv_slot_id(req["prefix_slot_id"])
        if src != slot_id and src in peer_ids:
            raise ValueError("a frontier lane cannot clone another lane undergoing the same batch")
    runner, _ = _OPERATIONS[operation]
    slot = engine._current_slot()
    layers, residual = capture_layers(req)
    plan_fork = operation == "sample_token" and req.get("phase") == "PlanBody"
    top_k = int(req.get("top_k_competitors", 4 if plan_fork else 2))
    response = yield from runner(engine, slot, req, layers, residual)
    if operation == "generate_raw_tokens":
        return response
    if top_ids := engine.top_competitor_token_ids(top_k):
        response["top_token_ids"] = top_ids
    if layers:
        captured = {
            str(layer): {
                "pre_mlp": entry["pre_mlp"],
                **({"residual": entry["residual"]} if residual and "residual" in entry else {}),
            }
            for layer in layers
            if (entry := slot.last_captured_layers.get(str(layer))) is not None
        }
        if captured:
            response["captured_layers"] = captured
    return response


def _poison_worker(engine, exc):
    if not getattr(engine, "_worker_poisoned", False):
        engine._worker_poisoned = True
        engine._worker_poison_reason = str(exc)
    raise exc


def _poison_lane(engine, lane, exc):
    if isinstance(exc, FrontierWorkerError) or getattr(engine, "_worker_poisoned", False):
        _poison_worker(engine, exc)
    err = engine._poison_slot(engine._current_slot(), lane.operation, exc)
    lane.response = {"status": "error", "error_kind": "slot_poisoned", "kv_slot": lane.id, "message": str(err)}


def _advance(engine, lane):
    engine.select_kv_slot(lane.id)
    try:
        value, lane.next_value = lane.next_value, None
        return lane.work.send(value)
    except StopIteration as done:
        lane.response = done.value
    except Exception as exc:
        _poison_lane(engine, lane, exc)


def _resolve_draws(engine, draws, predict, waiting):
    if not draws:
        return
    try:
        values = predict(engine, [draw for _, draw in draws])
    except Exception as exc:
        values = [exc] * len(draws)
    for (lane, _), value in zip(draws, values, strict=True):
        if isinstance(value, Exception):
            engine.select_kv_slot(lane.id)
            _poison_lane(engine, lane, value)
        else:
            lane.next_value = value
            waiting.append(lane)


def _run_stages(engine, lanes):
    widths = dict.fromkeys(("prefill", "raw", "constrained"), 0)
    waiting = lanes
    while waiting:
        forwards: list[tuple[_Lane, FrontierForward]] = []
        draws: list[tuple[_Lane, SampleLogits]] = []
        raw_draws: list[tuple[_Lane, RawDraw]] = []
        for lane in waiting:
            action = _advance(engine, lane)
            if isinstance(action, FrontierForward):
                forwards.append((lane, action))
            elif isinstance(action, SampleLogits):
                draws.append((lane, action))
            elif isinstance(action, RawDraw):
                raw_draws.append((lane, action))
        waiting = []
        if forwards:
            try:
                results = forward_slot_batch(engine, [row for _, row in forwards])
            except Exception as exc:
                if isinstance(exc, FrontierWorkerError) or getattr(engine, "_worker_poisoned", False):
                    _poison_worker(engine, exc)
                for lane, _ in forwards:
                    engine.select_kv_slot(lane.id)
                    _poison_lane(engine, lane, exc)
            else:
                for (lane, _), result in zip(forwards, results, strict=True):
                    kind = _OPERATIONS[lane.operation][1]
                    widths[kind] = max(widths[kind], result.batch_width)
                    lane.next_value = result
                    waiting.append(lane)
        _resolve_draws(engine, draws, sample_logits, waiting)
        _resolve_draws(engine, raw_draws, draw_raw_tokens, waiting)
    return widths


def run_frontier_batch(engine, req, capture_layers):
    if not frontier_batch_supported(engine):
        raise ValueError("the installed model does not support named frontier batches")
    requests = req.get("requests")
    if not isinstance(requests, list) or not requests or any(not isinstance(r, dict) for r in requests):
        raise ValueError("frontier_slot_batch requires a nonempty list of request objects")
    raw_only = req.get("op") == "generate_raw_tokens_slots_batch"
    slot_ids = [_normalize_kv_slot_id(row.get("kv_slot")) for row in requests]
    ids = set(slot_ids)
    if len(ids) != len(slot_ids):
        raise ValueError("frontier_slot_batch requires distinct kv_slot values")
    lanes = []
    for row, slot_id in zip(requests, slot_ids, strict=True):
        op = "generate_raw_tokens" if raw_only else row.get("op")
        if not isinstance(op, str):
            op = ""
        lanes.append(_Lane(slot_id, op, _request_steps(engine, row, op, capture_layers, slot_id, ids)))

    _, previous = engine._ensure_kv_slot_table()
    try:
        with frontier_model_session(engine):
            widths = _run_stages(engine, lanes)
    finally:
        if not getattr(engine, "_worker_poisoned", False):
            engine.select_kv_slot(previous)
    return {
        "status": "frontier_slot_batch",
        "outcomes": [{"kv_slot": lane.id, "response": lane.response} for lane in lanes],
        "actual_max_batch_size": max(widths.values()),
        "actual_max_batch_size_by_operation": widths,
    }
