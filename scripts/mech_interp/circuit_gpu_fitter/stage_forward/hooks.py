"""Observe the declared receiver at the last consumed token of a history."""
from contextlib import ExitStack
from collections import defaultdict
from functools import partial

import torch

from qwen_worker.siblings.common import _register_site_hook
from worker_common.banks import _clone_past_key_values
from ...model_hooks import _get_layers
from worker_common.qwen_mlp import build_recurrent_gate_tables, physical_recurrent_gates
from .batch import capture_receivers_batched, resolve_stage_batch_size
from .intervention import replay_history
from .mount import StageBankSwitch
from .suffix_replay import ACTUATOR_ARMS, supports_actuator_suffix
from ...sql_organs.cursor_logits import CursorLogits, contrast_token_ids
from ...sql_organs.operational_replay import replay_token_spans

_DEFAULT_REPLAY_TOKEN_SPANS = replay_token_spans


HOOKS = {
    "pre_mlp_normalized", "residual_after_attention", "recurrent_input_after_layer_norm",
    "resid_pre", "resid_post",
}


def forkable_text_model(model):
    from transformers import Qwen3ForCausalLM, Qwen3_5ForCausalLM

    global_hooks = torch.nn.modules.module
    return (type(model) in (Qwen3ForCausalLM, Qwen3_5ForCausalLM) and not model.training
            and not global_hooks._global_forward_hooks and not global_hooks._global_forward_pre_hooks
            and not any(m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m) for m in model.modules()))


def observed_prefix(model, activate, spans):
    recorded = []

    def observed(label, bank, tokens, _output):
        recorded.append({"requested_bank": label["requested_bank"], "bank": bank, "token_ids": tokens[0].tolist()})

    receipt = replay_token_spans(model, ((s, s["requested_bank"], s["token_ids"]) for s in spans),
                                activate, observed, logits_at=())
    return recorded, receipt.cache


def _history_forks(model, activate, histories, initial_cache):
    """Keep one verified same-world prefix resident for its sibling cursors at a single mount."""
    if len(histories) < 2 or not forkable_text_model(model) or getattr(activate, "has_recurrent_gates", False):
        for i, history in enumerate(histories):
            yield i, history, [], initial_cache
        return
    groups = defaultdict(list)
    for i, history in enumerate(histories):
        key = i
        spans = history["spans"]
        if (history.get("intervention") is None and len(spans) > 1 and {"world_id", "fold", "pack"} <= history.keys()
                and all(a["requested_bank"] != b["requested_bank"] for a, b in zip(spans, spans[1:]))):
            spans = tuple((s["requested_bank"], s["bank"], tuple(s["token_ids"])) for s in spans[:-1])
            key = (history["world_id"], history["fold"], history["pack"], spans)
        groups[key].append(i)
    for indices in groups.values():
        if len(indices) == 1:
            i, = indices
            yield i, histories[i], [], None
            continue
        prefix, cache = observed_prefix(model, activate, histories[indices[0]]["spans"][:-1])
        for i in indices:
            history = histories[i]
            tail = {**history, "spans": history["spans"][-1:]}
            yield i, tail, prefix, cache if i == indices[-1] else _clone_past_key_values(cache)
        del cache


def _hook(layers, layer, kind, callback):
    if layer >= len(layers):
        raise ValueError(f"receiver layer {layer} outside model")
    block = layers[layer]
    if kind in {"pre_mlp_normalized", "residual_after_attention"}:
        module = block.post_attention_layernorm
    elif kind == "recurrent_input_after_layer_norm":
        module = getattr(block, "linear_attn", None)
        if module is None:
            raise ValueError(f"layer {layer} has no recurrent attention receiver")
    else:
        module = block
    if kind in {"pre_mlp_normalized", "resid_post"}:
        def observe_result(_module, _args, out):
            callback(out[0] if isinstance(out, tuple) else out)
        return module.register_forward_hook(observe_result)

    def observe_input(_module, args, kwargs):
        callback(args[0] if args else kwargs.get("hidden_states", kwargs.get("x")))
    return module.register_forward_pre_hook(observe_input, with_kwargs=True)


@torch.inference_mode()
def capture_actuator_arms(model, activate, histories, contrast, turns):
    """Measure three controls through a single scheduled stock-prefix traversal when supported."""
    if (not histories or not isinstance(activate, StageBankSwitch)
            or replay_token_spans is not _DEFAULT_REPLAY_TOKEN_SPANS or not forkable_text_model(model)
            or any(history.get("intervention") is not None for history in histories)):
        return None
    layers = _get_layers(model)
    if not supports_actuator_suffix(
        model, layers, turns.layer, has_recurrent_gates=getattr(activate, "has_recurrent_gates", False)
    ):
        return None
    batch_size = resolve_stage_batch_size(next(model.parameters()).device)
    if batch_size < 1:
        return None

    indices = list(range(len(histories)))
    observed, rows = [None] * len(histories), {}
    wanted = {index: () for index in indices}
    contrasts = {index: (contrast,) for index in indices}
    if not capture_receivers_batched(
        model, layers, _hook, activate, indices, histories, wanted, contrasts, None, batch_size, observed, rows,
        actuator_turns=turns,
    ):
        return None
    return observed, {
        arm: torch.stack([rows[index, arm, contrast["tensor"]] for index in contrast["history_indices"]])
        for arm in ACTUATOR_ARMS
    }


@torch.inference_mode()
def capture_receivers(model, activate, inputs, histories, *, bases=None, family=None, logit_contrasts=(),
                      residual_turn=None, initial_cache=None):
    """Replay each unique registered history once and collect its requested raw hook rows."""
    wanted = defaultdict(set)
    for field in inputs:
        for index in field["history_indices"]:
            wanted[index].add((field["layer"], field["hook"]))
    contrasts = defaultdict(list)
    for field in logit_contrasts:
        for index in set(field["history_indices"]):
            contrasts[index].append(field)
    if set(wanted) | set(contrasts) != set(range(len(histories))):
        raise ValueError("every registered history must be referenced by a stage output")
    layers = _get_layers(model)
    if initial_cache is not None and len(histories) != 1:
        raise ValueError("a forked KV prefix belongs to one physical history")
    rows = {}
    observed_histories = [None] * len(histories)
    can_batch = (
        initial_cache is None
        and replay_token_spans is _DEFAULT_REPLAY_TOKEN_SPANS
        and forkable_text_model(model)
    )
    batch_size = resolve_stage_batch_size(next(model.parameters()).device) if can_batch else 0
    batched_indices = (
        [i for i, h in enumerate(histories) if h.get("intervention") is None]
        if can_batch and batch_size >= 1
        else []
    )
    if batched_indices:
        if capture_receivers_batched(
            model, layers, _hook, activate, batched_indices, histories, wanted, contrasts,
            residual_turn, batch_size, observed_histories, rows,
        ):
            pending = [(i, histories[i], [], None) for i in range(len(histories)) if histories[i].get("intervention") is not None]
        else:
            pending = _history_forks(model, activate, histories, initial_cache)
    else:
        pending = _history_forks(model, activate, histories, initial_cache)
    pending_list = list(pending)
    with ExitStack() as rec_stack:
        scalar_activate = activate
        if pending_list and getattr(activate, "has_recurrent_gates", False):
            rec_col_map, _pad, rec_tables = build_recurrent_gate_tables(
                layers, activate.recurrent_gates, include_pad_col=False
            )
            active_col = [0]

            def _scalar_switch(requested_bank: str) -> str:
                actual = activate(requested_bank)
                active_col[0] = rec_col_map.get(actual, 0)
                return actual

            rec_stack.enter_context(
                physical_recurrent_gates(
                    layers, rec_tables, lambda: (active_col[0], frozenset({active_col[0]}))
                )
            )
            scalar_activate = _scalar_switch

        for index, history, prefix, cache in pending_list:
            replay = replay_token_spans if cache is None else partial(replay_token_spans, initial_cache=cache)
            recorded = []
            consumed = 0
            total_tokens = sum(len(span["token_ids"]) for span in history["spans"])
            hooks = wanted[index]
            latest = {}

            def store(key, value):
                if not isinstance(value, torch.Tensor) or value.ndim != 3 or value.shape[0] != 1 or value.shape[1] == 0:
                    raise ValueError(f"receiver {key} did not observe a [1, tokens, hidden] activation")
                if key in latest:
                    raise ValueError(f"receiver {key} fired more than once per forward")
                latest[key] = value[0, -1].detach().clone()

            def observed(label, bank, tokens, output):
                if set(latest) != hooks:
                    raise ValueError("forward did not consume the registered bank and receiver hooks")
                nonlocal consumed
                ids = tokens[0].tolist()
                consumed += len(ids)
                if recorded and recorded[-1]["requested_bank"] == label["requested_bank"] and recorded[-1]["bank"] == bank:
                    recorded[-1]["token_ids"].extend(ids)
                else:
                    recorded.append({"requested_bank": label["requested_bank"], "bank": bank, "token_ids": ids})
                if consumed == total_tokens:
                    if specs := contrasts[index]:
                        logits = getattr(output, "cursor_logits", None)
                        if logits is None:
                            logits = CursorLogits(output.logits[:, -1])
                        for spec in specs:
                            rows[index, spec["tensor"]] = logits.margin(0, spec)
                    for key, row in latest.items():
                        if not row.numel() or not torch.isfinite(row).all().item():
                            raise ValueError(f"nonfinite or empty receiver {key}")
                        rows[index, key] = row.to(device="cpu", dtype=torch.float64)
                latest.clear()

            with ExitStack() as cleanup:
                for key in hooks:
                    handle = _hook(layers, *key, lambda value, key=key: store(key, value))
                    cleanup.callback(handle.remove)
                if residual_turn is not None:
                    layer, rotate = residual_turn
                    applied = 0

                    def turn_at_cursor(state):
                        nonlocal applied
                        if consumed + state.shape[1] != total_tokens:
                            return state
                        applied += 1
                        result = state.clone()
                        result[0, -1] = rotate(state[0, -1])
                        return result

                    cleanup.enter_context(_register_site_hook(layers[layer], "resid_post", turn_at_cursor))
                with replay_history(layers, history, bases or {}, family) as spans:
                    logits_at = {total_tokens: contrast_token_ids(contrasts[index])} if contrasts[index] else ()
                    replay(model, spans, scalar_activate, observed, logits_at=logits_at)
                if residual_turn is not None and applied != 1:
                    raise ValueError("placement turn must execute once at the registered cursor")
            observed_histories[index] = {**history, "spans": prefix + recorded}
            del cache, replay
    matrices = {
        field["tensor"]: torch.stack([rows[i, (field["layer"], field["hook"])] for i in field["history_indices"]])
        for field in inputs
    }
    for field in logit_contrasts:
        name = field["tensor"]
        matrices[name] = torch.stack([rows[i, name] for i in field["history_indices"]])
    return observed_histories, matrices
