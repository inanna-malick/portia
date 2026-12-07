"""Batched `[B, T]` stage-forward execution with right-padded causal masking and per-token bank muxing."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
import gc
import os
import traceback

import torch

from qwen_worker.siblings.common import _register_site_hook
from worker_common.qwen_mlp import (
    LayerRecurrentGateTable,
    ProjectionRows,
    SlotProjection,
    build_recurrent_gate_tables,
    physical_bank_projections,
    physical_recurrent_gates,
)

from .mount import StageBankSwitch
from ...sql_organs.cursor_logits import contrast_token_ids, project_cursor_logits
from .suffix_replay import replay_actuator_suffix


STAGE_BANK_ARITHMETIC = "physical_single_rounding_v1"
_LOW_VRAM_THRESHOLD_BYTES = 20 * (1024 ** 3)
_LOW_VRAM_MAX_BATCH_TOKENS = 8192
_OOM_EXCEPTION_TYPES = tuple(
    dict.fromkeys(
        exc_type
        for exc_type in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        )
        if isinstance(exc_type, type) and issubclass(exc_type, BaseException)
    )
)


def _cuda_total_memory_bytes(device: torch.device) -> int | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        index = torch.cuda.current_device() if device.index is None else device.index
        return int(torch.cuda.get_device_properties(index).total_memory)
    except Exception:
        return None


def _max_batch_tokens_for_device(device: torch.device) -> int | None:
    total_bytes = _cuda_total_memory_bytes(device)
    if total_bytes is not None and total_bytes < _LOW_VRAM_THRESHOLD_BYTES:
        return _LOW_VRAM_MAX_BATCH_TOKENS
    return None


def _is_cuda_oom(exc: BaseException, device: torch.device) -> bool:
    if _OOM_EXCEPTION_TYPES and isinstance(exc, _OOM_EXCEPTION_TYPES):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return device.type == "cuda" or "cuda" in str(exc).lower()
    return False


def _release_cuda_cache(device: torch.device) -> None:
    gc.collect()
    if not torch.cuda.is_available():
        return
    if device.type == "cuda" and device.index is not None:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    else:
        torch.cuda.empty_cache()


def resolve_stage_batch_size(device: torch.device) -> int:
    raw = os.environ.get("PORTIA_STAGE_BATCH_SIZE", "").strip()
    if not raw:
        if device.type == "cuda":
            total_bytes = _cuda_total_memory_bytes(device)
            if total_bytes is not None and total_bytes < _LOW_VRAM_THRESHOLD_BYTES:
                return 16
            return 32
        return 16
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"PORTIA_STAGE_BATCH_SIZE must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"PORTIA_STAGE_BATCH_SIZE must be >= 1, got {value}")
    return value


@dataclass(frozen=True)
class _BankRoutingPlan:
    req_to_actual: dict[str, str]
    mux_bank_names: tuple[str, ...]
    layer_bank_specs: dict[int, list[tuple[int, list[SlotProjection]]]]
    rec_bank_to_col: dict[str, int] = field(default_factory=dict)
    rec_pad_col: int | None = None
    layer_recurrent_tables: dict[int, LayerRecurrentGateTable] = field(default_factory=dict)


@dataclass(frozen=True)
class _ScheduleGroup:
    ordinal: int
    flat_tokens: tuple[int, ...]
    exec_spans: tuple[tuple[str, tuple[int, ...]], ...]
    member_indices: tuple[int, ...]
    wanted_hooks: frozenset[tuple[int, str]]
    need_logits: bool

    @property
    def total_tokens(self) -> int:
        return len(self.flat_tokens)


def _swiglu_triplet(block) -> ProjectionRows | None:
    mlp = getattr(block, "mlp", None)
    projections = [getattr(mlp, name, None) for name in ("gate_proj", "up_proj", "down_proj")]
    if (getattr(getattr(mlp, "config", None), "hidden_act", None) not in ("silu", "swish")
            or any(type(p) is not torch.nn.Linear or p.bias is not None for p in projections)):
        return None
    gate, up, down = (p.weight.detach() for p in projections)
    if (gate.shape != up.shape or down.shape != gate.shape[::-1]
            or gate.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or gate.dtype != up.dtype or gate.dtype != down.dtype
            or gate.device != up.device or gate.device != down.device):
        return None
    return ProjectionRows(gate, up, down)


def _slot_changes(base: ProjectionRows, bank: ProjectionRows) -> torch.Tensor:
    # Slot identity is a gate row, an up row and the matching down column.
    # Compare stored coefficients, not aggregate moments of native rows: a
    # replacement can preserve sums/norms or erase a formerly nonzero slot.
    def different(x, y):
        dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
        return x.contiguous().view(dtype) != y.contiguous().view(dtype)

    changed = (
        different(base.gate, bank.gate).any(dim=1)
        | different(base.up, bank.up).any(dim=1)
        | different(base.down, bank.down).any(dim=0)
    )
    return changed.nonzero().flatten()


def _verified_bank_edits(layers, activate, actual_to_req, base_actual):
    candidates = {}
    for layer, ids in activate.slots_by_layer.items():
        if not ids:
            continue
        whole = _swiglu_triplet(layers[layer])
        if whole is None:
            return None
        slots = torch.tensor(ids, dtype=torch.long, device=whole.gate.device)
        candidates[layer] = (slots, whole.gate.shape, whole.take(slots))

    edits = defaultdict(dict)
    for actual, req in actual_to_req.items():
        if actual == base_actual:
            continue
        if activate(req) != actual:
            raise ValueError("stage switch activated a bank different from its resolved route")
        for layer, (slots, shape, base) in candidates.items():
            weights = _swiglu_triplet(layers[layer])
            if (weights is None or weights.gate.shape != shape
                    or weights.gate.dtype != base.gate.dtype or weights.gate.device != base.gate.device):
                return None
            bank_rows = weights.take(slots)
            changed = _slot_changes(base, bank_rows)
            if changed.numel():
                edits[actual][layer] = SlotProjection(slots.index_select(0, changed), bank_rows.take(changed))
    return edits


def _resolve_bank_mux(layers, activate, unique_req_banks: list[str]) -> _BankRoutingPlan | None:
    has_rec = isinstance(activate, StageBankSwitch) and activate.has_recurrent_gates
    if len(unique_req_banks) == 1 and not has_rec:
        only_req = unique_req_banks[0]
        return _BankRoutingPlan({only_req: activate(only_req)}, (), {})

    # A custom switch does not attest which tensors change. Use ordinary
    # scalar span replay rather than guessing from a scan of only the MLPs.
    if not isinstance(activate, StageBankSwitch):
        return None
    req_to_actual = {req: activate.resolve(req) for req in unique_req_banks}
    actual_to_req = {actual: req for req, actual in req_to_actual.items()}
    if len(actual_to_req) == 1 and not has_rec:
        activate(next(iter(actual_to_req.values())))
        return _BankRoutingPlan(req_to_actual, (), {})

    base_actual = activate("Base")
    try:
        edits = _verified_bank_edits(layers, activate, actual_to_req, base_actual)
    finally:
        activate("Base")
    if edits is None:
        return None
    rec_banks = [b for b in actual_to_req if b != base_actual and b in activate.recurrent_gates] if has_rec else []
    names = tuple(dict.fromkeys([*edits.keys(), *rec_banks]))
    layer_specs = defaultdict(list)
    for column, bank in enumerate(names):
        if bank in edits:
            for layer, slots in edits[bank].items():
                layer_specs[layer].append((column, [slots]))
    active_rec_staged = {b: activate.recurrent_gates[b] for b in rec_banks} if rec_banks else {}
    rec_b2c, rec_pad, rec_tables = (
        build_recurrent_gate_tables(layers, active_rec_staged, include_pad_col=True)
        if active_rec_staged
        else ({}, None, {})
    )
    return _BankRoutingPlan(req_to_actual, names, dict(layer_specs), rec_b2c, rec_pad, rec_tables)


def capture_receivers_batched(
    model,
    layers,
    register_receiver_hook,
    activate,
    indices: list[int],
    histories,
    wanted,
    contrasts,
    residual_turn,
    batch_size: int,
    observed_histories: list,
    rows: dict,
    *,
    actuator_turns=None,
) -> bool:
    """Execute `indices` in right-padded batches, or decline an unsupported bank switch."""
    unique_req_banks: list[str] = []
    seen_req: set[str] = set()
    for index in indices:
        spans = histories[index]["spans"]
        if not spans:
            raise ValueError("cannot replay an empty history")
        for span in spans:
            if not len(span["token_ids"]):
                raise ValueError("cannot replay an empty token span")
            req_bank = span["requested_bank"]
            if req_bank not in seen_req:
                seen_req.add(req_bank)
                unique_req_banks.append(req_bank)

    # Validate all requested receiver hooks upfront before mutating state.
    all_hooks = sorted({hk for idx in indices for hk in wanted[idx]})
    if actuator_turns is not None and (all_hooks or residual_turn is not None):
        raise ValueError("actuator suffix replay only captures contrasts")
    with ExitStack() as probe_stack:
        for layer, kind in all_hooks:
            probe_stack.callback(register_receiver_hook(layers, layer, kind, lambda _v: None).remove)

    plan = _resolve_bank_mux(layers, activate, unique_req_banks)
    if plan is None:
        return False

    grouped_members: dict[tuple[tuple[str, tuple[int, ...]], ...], list[int]] = defaultdict(list)
    schedule_Order: list[tuple[tuple[str, tuple[int, ...]], ...]] = []
    flat_by_schedule: dict[tuple[tuple[str, tuple[int, ...]], ...], tuple[int, ...]] = {}

    for index in indices:
        history = histories[index]
        recorded = []
        exec_coalesced: list[list] = []
        flat_ids: list[int] = []
        for span in history["spans"]:
            req_bank = span["requested_bank"]
            actual_bank = plan.req_to_actual[req_bank]
            ids = [int(t) for t in span["token_ids"]]
            flat_ids.extend(ids)
            if recorded and recorded[-1]["requested_bank"] == req_bank and recorded[-1]["bank"] == actual_bank:
                recorded[-1]["token_ids"].extend(ids)
            else:
                recorded.append({"requested_bank": req_bank, "bank": actual_bank, "token_ids": ids})
            if exec_coalesced and exec_coalesced[-1][0] == actual_bank:
                exec_coalesced[-1][1].extend(ids)
            else:
                exec_coalesced.append([actual_bank, list(ids)])
        observed_histories[index] = {**history, "spans": recorded}
        sched_key = tuple((b_name, tuple(tids)) for b_name, tids in exec_coalesced)
        if sched_key not in grouped_members:
            schedule_Order.append(sched_key)
            flat_by_schedule[sched_key] = tuple(flat_ids)
        grouped_members[sched_key].append(index)

    groups: list[_ScheduleGroup] = []
    for ordinal, sched_key in enumerate(schedule_Order):
        members_list = tuple(grouped_members[sched_key])
        hooks_union = frozenset(hk for idx in members_list for hk in wanted[idx])
        need_logits = any(bool(contrasts[idx]) for idx in members_list)
        groups.append(
            _ScheduleGroup(
                ordinal=ordinal,
                flat_tokens=flat_by_schedule[sched_key],
                exec_spans=sched_key,
                member_indices=members_list,
                wanted_hooks=hooks_union,
                need_logits=need_logits,
            )
        )

    # Sort descending by total length so equal/similar lengths pack together and the largest workspace allocates first.
    groups.sort(key=lambda g: (-g.total_tokens, g.ordinal))

    device = next(model.parameters()).device
    decoder = model.base_model
    bank_to_col = {name: i for i, name in enumerate(plan.mux_bank_names)}
    routing = (None, frozenset())
    rec_routing: tuple[torch.Tensor | None, frozenset[int]] = (None, frozenset())
    max_batch_tokens = _max_batch_tokens_for_device(device)

    def run_slice(batch_items: list[_ScheduleGroup]) -> dict:
        nonlocal routing, rec_routing
        bsz = len(batch_items)
        t_max = batch_items[0].total_tokens
        t_min = batch_items[-1].total_tokens
        cursors_list = [item.total_tokens - 1 for item in batch_items]

        if t_min == t_max:
            inp_dev = torch.tensor([item.flat_tokens for item in batch_items], dtype=torch.long, device=device)
            amask_dev = None
            pos_dev = None
        else:
            inp_cpu = torch.zeros((bsz, t_max), dtype=torch.long)
            amask_cpu = torch.zeros((bsz, t_max), dtype=torch.long)
            for b, item in enumerate(batch_items):
                slen = item.total_tokens
                inp_cpu[b, :slen] = torch.tensor(item.flat_tokens, dtype=torch.long)
                amask_cpu[b, :slen] = 1
            inp_dev = inp_cpu.to(device=device)
            amask_dev = amask_cpu.to(device=device)
            pos_dev = torch.arange(t_max, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, t_max)

        if bank_to_col:
            ids = torch.full((bsz, t_max), -1, dtype=torch.int32)
            pad_fill = plan.rec_pad_col if (plan.rec_pad_col is not None and t_min != t_max) else 0
            rec_ids = (
                torch.full((bsz, t_max), pad_fill, dtype=torch.long)
                if plan.layer_recurrent_tables
                else None
            )
            present_cols: set[int] = set()
            rec_present: set[int] = {pad_fill} if (rec_ids is not None and t_min != t_max) else set()
            for b, item in enumerate(batch_items):
                pos_cursor = 0
                for actual_bank, tids in item.exec_spans:
                    span_len = len(tids)
                    col = bank_to_col.get(actual_bank)
                    if rec_ids is not None:
                        rcol = plan.rec_bank_to_col.get(actual_bank, 0)
                        rec_ids[b, pos_cursor : pos_cursor + span_len] = rcol
                        rec_present.add(rcol)
                    if col is not None:
                        ids[b, pos_cursor : pos_cursor + span_len] = col
                        present_cols.add(col)
                    pos_cursor += span_len
            routing = (ids.to(device=device), frozenset(present_cols))
            rec_routing = (
                (rec_ids.to(device=device), frozenset(rec_present))
                if rec_ids is not None
                else (None, frozenset())
            )
        else:
            routing = (None, frozenset())
            rec_routing = (None, frozenset())

        batch_hooks = sorted({hk for item in batch_items for hk in item.wanted_hooks})
        latest: dict[tuple[int, str], torch.Tensor] = {}
        stage_rows: dict = {}
        batch_rows = torch.arange(bsz, device=device, dtype=torch.long)
        cursors_dev = torch.tensor(cursors_list, device=device, dtype=torch.long)

        def run_decoder():
            return decoder(input_ids=inp_dev, attention_mask=amask_dev, position_ids=pos_dev, use_cache=False)

        logit_lanes = [b for b, item in enumerate(batch_items) if item.need_logits]
        logit_cursors = [cursors_list[b] for b in logit_lanes]
        token_ids = contrast_token_ids(
            spec for b in logit_lanes for idx in batch_items[b].member_indices for spec in contrasts[idx]
        )

        def record_logits(arm, out):
            if not logit_lanes:
                return
            cursor_hidden = out.last_hidden_state[logit_lanes, logit_cursors]
            cursor_logits = project_cursor_logits(model.lm_head, cursor_hidden, token_ids)
            for k, b in enumerate(logit_lanes):
                for idx in batch_items[b].member_indices:
                    for spec in contrasts[idx]:
                        name = spec["tensor"]
                        key = (idx, name) if arm is None else (idx, arm, name)
                        stage_rows[key] = cursor_logits.margin(k, spec)

        try:
            if actuator_turns is not None:
                replay_actuator_suffix(layers, run_decoder, cursors_list, actuator_turns, record_logits)
                return stage_rows

            def store(key, value):
                if (
                    not isinstance(value, torch.Tensor)
                    or value.ndim != 3
                    or value.shape[0] != bsz
                    or value.shape[1] != t_max
                ):
                    raise ValueError(f"receiver {key} did not observe a [{bsz}, {t_max}, hidden] activation")
                if key in latest:
                    raise ValueError(f"receiver {key} fired more than once per forward")
                latest[key] = value[batch_rows, cursors_dev].detach().clone()

            with ExitStack() as cleanup:
                for key in batch_hooks:
                    handle = register_receiver_hook(layers, *key, lambda value, key=key: store(key, value))
                    cleanup.callback(handle.remove)
                applied = 0
                if residual_turn is not None:
                    turn_layer, rotate = residual_turn

                    def turn_at_cursors(state):
                        nonlocal applied
                        if state.ndim != 3 or state.shape[0] != bsz or state.shape[1] != t_max:
                            raise ValueError("unexpected batched residual state shape at placement turn")
                        applied += 1
                        result = state.clone()
                        for b, c in enumerate(cursors_list):
                            result[b, c] = rotate(state[b, c])
                        return result

                    cleanup.enter_context(_register_site_hook(layers[turn_layer], "resid_post", turn_at_cursors))

                out = run_decoder()
                if residual_turn is not None and applied != 1:
                    raise ValueError("placement turn must execute once at the registered cursor")

            if set(latest) != set(batch_hooks):
                raise ValueError("forward did not consume the registered bank and receiver hooks")

            record_logits(None, out)
            del out

            for b, item in enumerate(batch_items):
                for idx in item.member_indices:
                    for key in wanted[idx]:
                        row = latest[key][b]
                        if not row.numel() or not torch.isfinite(row).all().item():
                            raise ValueError(f"nonfinite or empty receiver {key}")
                        stage_rows[idx, key] = row.to(device="cpu", dtype=torch.float64)
            return stage_rows
        finally:
            latest.clear()
            routing = (None, frozenset())
            rec_routing = (None, frozenset())

    effective_batch_size = max(1, batch_size)
    with (
        physical_bank_projections(layers, plan.layer_bank_specs, lambda: routing),
        physical_recurrent_gates(layers, plan.layer_recurrent_tables, lambda: rec_routing),
    ):
        start = 0
        while start < len(groups):
            t_max = groups[start].total_tokens
            chunk_cap = effective_batch_size
            if max_batch_tokens is not None and t_max > 0:
                chunk_cap = min(chunk_cap, max(1, max_batch_tokens // t_max))
            current_batch_len = min(chunk_cap, len(groups) - start)

            while True:
                oom_backoff = False
                try:
                    stage_rows = run_slice(groups[start : start + current_batch_len])
                except BaseException as exc:
                    if current_batch_len > 1 and _is_cuda_oom(exc, device):
                        oom_backoff = True
                        if exc.__traceback__ is not None:
                            traceback.clear_frames(exc.__traceback__)
                    else:
                        raise
                if not oom_backoff:
                    break
                _release_cuda_cache(device)
                current_batch_len = max(1, current_batch_len // 2)
                effective_batch_size = min(effective_batch_size, current_batch_len)

            rows.update(stage_rows)
            del stage_rows
            start += current_batch_len

    return True
