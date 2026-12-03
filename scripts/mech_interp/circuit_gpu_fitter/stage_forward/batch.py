"""Batched `[B, T]` stage-forward execution with right-padded causal masking and per-token bank muxing."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import os

import torch
import torch.nn.functional as F

from qwen_worker.siblings.common import _register_site_hook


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
class _BankRoutingPlan:
    req_to_actual: dict[str, str]
    mux_bank_names: tuple[str, ...]
    layer_bank_specs: dict[int, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]]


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


def _nonzero_signature(gw: torch.Tensor, uw: torch.Tensor, dw: torch.Tensor, keep: torch.Tensor):
    if not bool(keep.any().item()):
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    g, u, d = gw[keep].double(), uw[keep].double(), dw[:, keep].double()
    return (
        g.sum().item(), g.square().sum().item(),
        u.sum().item(), u.square().sum().item(),
        d.sum().item(), d.square().sum().item(),
    )


def _resolve_bank_mux(layers, activate, unique_req_banks: list[str]) -> _BankRoutingPlan | None:
    if len(unique_req_banks) == 1:
        only_req = unique_req_banks[0]
        return _BankRoutingPlan({only_req: activate(only_req)}, (), {})

    base_actual = activate("Base")
    zero_masks: list[torch.Tensor] = []
    keep_masks: list[torch.Tensor] = []
    base_sigs: list[tuple[float, ...]] = []
    base_shapes: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    for block in layers:
        mlp = block.mlp
        gw, uw, dw = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        zmask = (gw.count_nonzero(dim=1) == 0) & (uw.count_nonzero(dim=1) == 0) & (dw.count_nonzero(dim=0) == 0)
        keep = ~zmask
        zero_masks.append(zmask)
        keep_masks.append(keep)
        base_sigs.append(_nonzero_signature(gw, uw, dw, keep))
        base_shapes.append((tuple(gw.shape), tuple(uw.shape), tuple(dw.shape)))

    req_to_actual: dict[str, str] = {}
    actual_to_req: dict[str, str] = {}
    bank_deltas: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {base_actual: {}}

    for req_bank in unique_req_banks:
        actual = activate(req_bank)
        req_to_actual[req_bank] = actual
        actual_to_req.setdefault(actual, req_bank)
        if actual in bank_deltas:
            continue
        layer_deltas: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for l_idx, block in enumerate(layers):
            mlp = block.mlp
            gw, uw, dw = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
            if (tuple(gw.shape), tuple(uw.shape), tuple(dw.shape)) != base_shapes[l_idx]:
                activate("Base")
                return None
            if _nonzero_signature(gw, uw, dw, keep_masks[l_idx]) != base_sigs[l_idx]:
                activate("Base")
                return None
            active = zero_masks[l_idx] & (
                (gw.count_nonzero(dim=1) != 0)
                | (uw.count_nonzero(dim=1) != 0)
                | (dw.count_nonzero(dim=0) != 0)
            )
            if bool(active.any().item()):
                layer_deltas[l_idx] = (
                    gw[active].detach().clone(),
                    uw[active].detach().clone(),
                    dw[:, active].detach().clone(),
                )
        bank_deltas[actual] = layer_deltas

    used_actuals = list(dict.fromkeys(req_to_actual[r] for r in unique_req_banks))
    non_empty_actuals = [a for a in used_actuals if bank_deltas.get(a)]
    if len(used_actuals) == 1:
        activate(actual_to_req[used_actuals[0]])
        return _BankRoutingPlan(req_to_actual, (), {})
    if not non_empty_actuals:
        activate("Base")
        return _BankRoutingPlan(req_to_actual, (), {})

    activate("Base")
    mux_bank_names = tuple(non_empty_actuals)
    layer_bank_specs: dict[int, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    for col, bname in enumerate(mux_bank_names):
        for l_idx, (wg, wu, wd) in bank_deltas[bname].items():
            layer_bank_specs.setdefault(l_idx, []).append((col, wg, wu, wd))
    return _BankRoutingPlan(req_to_actual, mux_bank_names, layer_bank_specs)


@contextmanager
def _stage_batched_mux_scope(layers, plan: _BankRoutingPlan, state_box: list[tuple[torch.Tensor, frozenset[int]]]):
    if not plan.mux_bank_names:
        yield
        return
    num_banks = len(plan.mux_bank_names)
    handles = []
    try:
        def _make_hook(specs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]):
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
                acc_f32: torch.Tensor | None = None
                any_applied: torch.Tensor | None = None
                for col, wg, wu, wd in specs:
                    if col not in present_cols:
                        continue
                    mask_b = cur_flags[:, :, col].unsqueeze(-1)
                    x_cast = x_in.to(dtype=wg.dtype)
                    act = F.silu(F.linear(x_cast, wg)) * F.linear(x_cast, wu)
                    v_delta = F.linear(act, wd).float()
                    if acc_f32 is None:
                        acc_f32 = out_t.float()
                        any_applied = mask_b
                    else:
                        assert any_applied is not None
                        any_applied = any_applied | mask_b
                    acc_f32 = torch.where(mask_b, acc_f32 + v_delta, acc_f32)
                if acc_f32 is None or any_applied is None:
                    return out
                acc = torch.where(any_applied, acc_f32.to(dtype=out_t.dtype), out_t)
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

                out = decoder(
                    input_ids=inp_dev,
                    attention_mask=amask_dev,
                    position_ids=pos_dev,
                    use_cache=False,
                )
                if residual_turn is not None and applied != 1:
                    raise ValueError("placement turn must execute once at the registered cursor")

            if set(latest) != set(batch_hooks):
                raise ValueError("forward did not consume the registered bank and receiver hooks")

            logit_lanes = [b for b, item in enumerate(batch_items) if item.need_logits]
            if logit_lanes:
                logit_cursors = [cursors_list[b] for b in logit_lanes]
                cursor_hidden = out.last_hidden_state[logit_lanes, logit_cursors]
                cursor_logits = model.lm_head(cursor_hidden)
                for k, b in enumerate(logit_lanes):
                    logits_1d = cursor_logits[k]
                    for idx in batch_items[b].member_indices:
                        for spec in contrasts[idx]:
                            plus, minus = spec["promote"], spec["suppress"]
                            if max(max(plus), max(minus)) >= logits_1d.numel():
                                raise ValueError("contrast token outside checkpoint logits")
                            gain = logits_1d[plus].double().mean() - logits_1d[minus].double().mean()
                            if not gain.isfinite().item():
                                raise ValueError("nonfinite stage logit contrast")
                            rows[idx, spec["tensor"]] = gain.reshape(1).cpu()

            for b, item in enumerate(batch_items):
                for idx in item.member_indices:
                    for key in wanted[idx]:
                        row = latest[key][b]
                        if not row.numel() or not torch.isfinite(row).all().item():
                            raise ValueError(f"nonfinite or empty receiver {key}")
                        rows[idx, key] = row.to(device="cpu", dtype=torch.float64)

    return True
