"""Batched `[B, T]` stage-forward execution with right-padded causal masking and per-token bank muxing."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import os

import torch
import torch.nn.functional as F

from qwen_worker.siblings.common import _register_site_hook

from .mount import StageBankSwitch
from ...sql_organs.cursor_logits import contrast_token_ids, project_cursor_logits
from .suffix_replay import replay_actuator_suffix


def resolve_stage_batch_size(device: torch.device) -> int:
    raw = os.environ.get("PORTIA_STAGE_BATCH_SIZE", "").strip()
    if not raw:
        return 32 if device.type == "cuda" else 16
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"PORTIA_STAGE_BATCH_SIZE must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"PORTIA_STAGE_BATCH_SIZE must be >= 1, got {value}")
    return value


@dataclass(frozen=True)
class _Triplet:
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor

    def take(self, slots: torch.Tensor) -> _Triplet:
        return _Triplet(
            self.gate.index_select(0, slots),
            self.up.index_select(0, slots),
            self.down.index_select(1, slots),
        )


@dataclass(frozen=True)
class _SlotDelta:
    column: int
    bank: _Triplet
    base: _Triplet | None


@dataclass(frozen=True)
class _BankRoutingPlan:
    req_to_actual: dict[str, str]
    mux_bank_names: tuple[str, ...]
    layer_bank_specs: dict[int, list[_SlotDelta]]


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


def _swiglu_triplet(block) -> _Triplet | None:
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
    return _Triplet(gate, up, down)


def _slot_changes(base: _Triplet, bank: _Triplet) -> torch.Tensor:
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


def _stage_delta(base: _Triplet, bank: _Triplet) -> tuple[_Triplet, _Triplet | None] | None:
    changed = _slot_changes(base, bank)
    if not changed.numel():
        return None
    original = base.take(changed)
    # An all-zero gate or up row cannot emit, nor can a zero down
    # column. Common widened slots need no subtraction.
    can_emit = original.gate.any(dim=1) & original.up.any(dim=1) & original.down.any(dim=0)
    emitting_slots = can_emit.nonzero().flatten()
    return bank.take(changed), original.take(emitting_slots) if emitting_slots.numel() else None


def _same_geometry(a: _Triplet, b: _Triplet) -> bool:
    return a.gate.shape == b.gate.shape and a.gate.dtype == b.gate.dtype and a.gate.device == b.gate.device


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
            if weights is None or weights.gate.shape != shape or weights.gate.dtype != base.gate.dtype:
                return None
            if (delta := _stage_delta(base, weights.take(slots))) is not None:
                edits[actual][layer] = delta
    return edits


def _generic_bank_edits(layers, activate, actual_to_req, base_actual):
    # Legacy/test switches have no signed slot inventory. Compare the live
    # coefficients exactly, but snapshot only one layer at a time, regardless
    # of model size. Do not use this repeated-switch path for verified stages.
    edits = defaultdict(dict)
    for layer, block in enumerate(layers):
        if activate("Base") != base_actual:
            return None
        base = _swiglu_triplet(block)
        if base is None:
            return None
        base = _Triplet(base.gate.clone(), base.up.clone(), base.down.clone())
        for actual, req in actual_to_req.items():
            if actual == base_actual:
                continue
            if activate(req) != actual:
                return None
            bank = _swiglu_triplet(block)
            if bank is None or not _same_geometry(base, bank):
                return None
            if (delta := _stage_delta(base, bank)) is not None:
                edits[actual][layer] = delta
    return edits


def _resolve_bank_mux(layers, activate, unique_req_banks: list[str]) -> _BankRoutingPlan | None:
    if len(unique_req_banks) == 1:
        only_req = unique_req_banks[0]
        return _BankRoutingPlan({only_req: activate(only_req)}, (), {})

    verified = isinstance(activate, StageBankSwitch)
    if verified:
        req_to_actual = {req: activate.resolve(req) for req in unique_req_banks}
    else:
        req_to_actual = {req: activate(req) for req in unique_req_banks}
    actual_to_req = {actual: req for req, actual in req_to_actual.items()}
    if len(actual_to_req) == 1:
        activate(next(iter(actual_to_req.values())))
        return _BankRoutingPlan(req_to_actual, (), {})

    base_actual = activate("Base")
    edits_for = _verified_bank_edits if verified else _generic_bank_edits
    try:
        edits = edits_for(layers, activate, actual_to_req, base_actual)
    finally:
        activate("Base")
    if edits is None:
        return None
    names = tuple(edits)
    layer_specs: dict[int, list[_SlotDelta]] = defaultdict(list)
    for column, bank in enumerate(names):
        for layer, (replacement, base) in edits[bank].items():
            layer_specs[layer].append(_SlotDelta(column, replacement, base))
    return _BankRoutingPlan(req_to_actual, names, dict(layer_specs))


def _slot_write(hidden: torch.Tensor, triplet: _Triplet) -> torch.Tensor:
    x = hidden.to(dtype=triplet.gate.dtype)
    slots = F.silu(F.linear(x, triplet.gate)) * F.linear(x, triplet.up)
    # Keep the gate/up and activation rounding of a physically mounted
    # SwiGLU. Subtract changed-slot writes before rounding the MLP output.
    accumulation_dtype = torch.float64 if slots.dtype == torch.float64 else torch.float32
    return F.linear(slots.to(accumulation_dtype), triplet.down.to(accumulation_dtype))


@contextmanager
def _stage_batched_mux_scope(layers, plan: _BankRoutingPlan, state_box: list[tuple[torch.Tensor, frozenset[int]]]):
    if not plan.mux_bank_names:
        yield
        return
    num_banks = len(plan.mux_bank_names)
    handles = []
    try:
        def _make_hook(specs: list[_SlotDelta]):
            def _hook(_mod, args, out):
                if not args or not specs:
                    return out
                cur_flags, present_cols = state_box[0]
                if not present_cols:
                    return out
                x_in = args[0]
                out_t = out[0] if isinstance(out, tuple) else out
                if (
                    x_in.ndim != 3
                    or cur_flags.ndim != 3
                    or cur_flags.shape[0] != x_in.shape[0]
                    or cur_flags.shape[1] != x_in.shape[1]
                    or cur_flags.shape[2] != num_banks
                ):
                    raise ValueError("batched stage mux flags disagree with MLP activation shape")
                acc_wide: torch.Tensor | None = None
                any_applied: torch.Tensor | None = None
                for spec in specs:
                    if spec.column not in present_cols:
                        continue
                    mask_b = cur_flags[:, :, spec.column].unsqueeze(-1)
                    v_delta = _slot_write(x_in, spec.bank)
                    if spec.base is not None:
                        v_delta = v_delta - _slot_write(x_in, spec.base)
                    if acc_wide is None:
                        acc_wide = out_t.to(v_delta.dtype)
                        any_applied = mask_b
                    else:
                        assert any_applied is not None
                        any_applied = any_applied | mask_b
                    acc_wide = torch.where(mask_b, acc_wide + v_delta, acc_wide)
                if acc_wide is None or any_applied is None:
                    return out
                acc = torch.where(any_applied, acc_wide.to(dtype=out_t.dtype), out_t)
                return (acc,) + out[1:] if isinstance(out, tuple) else acc

            return _hook

        for l_idx in sorted(plan.layer_bank_specs):
            handles.append(layers[l_idx].mlp.register_forward_hook(_make_hook(plan.layer_bank_specs[l_idx])))
        yield
    finally:
        for h in handles:
            h.remove()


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
    """Execute `indices` in right-padded `[B, T_max]` batches. Returns False only if custom `activate` requires B=1."""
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
    num_mux_banks = len(plan.mux_bank_names)
    state_box: list[tuple[torch.Tensor, frozenset[int]]] = [
        (torch.empty((0, 0, num_mux_banks), dtype=torch.bool, device=device), frozenset())
    ]

    with _stage_batched_mux_scope(layers, plan, state_box):
        for start in range(0, len(groups), batch_size):
            batch_items = groups[start : start + batch_size]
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

            if num_mux_banks > 0:
                flags_cpu = torch.zeros((bsz, t_max, num_mux_banks), dtype=torch.bool)
                present_cols: set[int] = set()
                for b, item in enumerate(batch_items):
                    pos_cursor = 0
                    for actual_bank, tids in item.exec_spans:
                        span_len = len(tids)
                        col = bank_to_col.get(actual_bank)
                        if col is not None:
                            flags_cpu[b, pos_cursor : pos_cursor + span_len, col] = True
                            present_cols.add(col)
                        pos_cursor += span_len
                state_box[0] = (flags_cpu.to(device=device), frozenset(present_cols))

            batch_hooks = sorted({hk for item in batch_items for hk in item.wanted_hooks})
            latest: dict[tuple[int, str], torch.Tensor] = {}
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
                            rows[key] = cursor_logits.margin(k, spec)

            if actuator_turns is not None:
                replay_actuator_suffix(layers, run_decoder, cursors_list, actuator_turns, record_logits)
                continue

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

            for b, item in enumerate(batch_items):
                for idx in item.member_indices:
                    for key in wanted[idx]:
                        row = latest[key][b]
                        if not row.numel() or not torch.isfinite(row).all().item():
                            raise ValueError(f"nonfinite or empty receiver {key}")
                        rows[idx, key] = row.to(device="cpu", dtype=torch.float64)

    return True
