"""Observe the declared receiver at the last consumed token of a history."""
from contextlib import ExitStack
from collections import defaultdict

import torch

from qwen_worker.siblings.common import _register_site_hook
from ...model_hooks import _get_layers
from .intervention import replay_history
from ...sql_organs.operational_replay import replay_token_spans


HOOKS = {
    "pre_mlp_normalized", "residual_after_attention", "recurrent_input_after_layer_norm",
    "resid_pre", "resid_post",
}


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
def capture_receivers(model, activate, inputs, histories, *, bases=None, family=None, logit_contrasts=(),
                      residual_turn=None):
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
    rows = {}
    observed_histories = []
    for index, history in enumerate(histories):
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
                for spec in contrasts[index]:
                    logits = output.logits[0, -1]
                    plus, minus = spec["promote"], spec["suppress"]
                    if max(max(plus), max(minus)) >= logits.numel():
                        raise ValueError("contrast token outside checkpoint logits")
                    gain = logits[plus].double().mean() - logits[minus].double().mean()
                    if not gain.isfinite().item():
                        raise ValueError("nonfinite stage logit contrast")
                    rows[index, spec["tensor"]] = gain.reshape(1).cpu()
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
                logits_at = (total_tokens,) if contrasts[index] else ()
                replay_token_spans(model, spans, activate, observed, logits_at=logits_at)
            if residual_turn is not None and applied != 1:
                raise ValueError("placement turn must execute once at the registered cursor")
        observed_histories.append({**history, "spans": recorded})
    matrices = {
        field["tensor"]: torch.stack([rows[i, (field["layer"], field["hook"])] for i in field["history_indices"]])
        for field in inputs
    }
    for field in logit_contrasts:
        name = field["tensor"]
        matrices[name] = torch.stack([rows[i, name] for i in field["history_indices"]])
    return observed_histories, matrices
