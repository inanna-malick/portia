"""Reuse a stock decoder activation for placement's two altered arms."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable

import torch


ACTUATOR_ARMS = ("stock", "turn", "sham")


@dataclass(frozen=True)
class ActuatorTurns:
    layer: int
    rotate: Callable[[torch.Tensor, bool], torch.Tensor]


def supports_actuator_suffix(model, layers, turn_layer, *, has_recurrent_gates: bool = False):
    if has_recurrent_gates:
        return False
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3Model
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextModel

    decoder = model.base_model
    layer_type = {Qwen3Model: Qwen3DecoderLayer, Qwen3_5TextModel: Qwen3_5DecoderLayer}.get(type(decoder))
    for layer in layers:
        lin = getattr(layer, "linear_attn", None)
        if lin is not None:
            for pname in ("in_proj_a", "in_proj_b"):
                proj = getattr(lin, pname, None)
                if proj is not None and (
                    "forward" in vars(proj)
                    or getattr(proj, "_forward_hooks", None)
                    or getattr(proj, "bias", None) is not None
                ):
                    return False
    return (layer_type is not None and decoder.layers is layers
            and 0 <= turn_layer < len(layers) == decoder.config.num_hidden_layers
            and not decoder.training and all(type(layer) is layer_type and not layer.training for layer in layers)
            and not decoder.config.output_attentions and not decoder.config.output_hidden_states
            and not getattr(model, "_use_kernels", False) and not getattr(decoder, "_use_kernels", False))


def replay_actuator_suffix(layers, run_decoder, cursors, turns, observe):
    """Observe stock, then only re-execute blocks above the rotated stock residual.

    Do not slice the decoder's layer list. The HF loop selects attention masks
    by absolute layer index, including DeltaNet and sliding attention. Keeping
    the loop and its original inputs also preserves the native RoPE arguments.
    """
    target = layers[turns.layer]
    stock = None

    def save_residual(_module, _args, output):
        nonlocal stock
        if stock is not None or not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError("placement stock layer did not yield one [batch, tokens, hidden] residual")
        if output.shape[0] != len(cursors) or any(not 0 <= pos < output.shape[1] for pos in cursors):
            raise ValueError("placement stock residual disagrees with the true batch cursors")
        stock = output.detach().clone()

    handle = target.register_forward_hook(save_residual)
    try:
        out = run_decoder()
    finally:
        handle.remove()
    if stock is None:
        raise ValueError("placement target layer was not executed on the stock arm")
    observe("stock", out)
    del out

    def passthrough(hidden_states, *_args, **_kwargs):
        return hidden_states

    for arm in ACTUATOR_ARMS[1:]:
        altered = stock.clone()
        for lane, cursor in enumerate(cursors):
            altered[lane, cursor] = turns.rotate(altered[lane, cursor], arm == "sham")

        def inject(hidden_states, *_args, **_kwargs):
            return altered

        with ExitStack() as cleanup:
            for layer in layers[:turns.layer + 1]:
                if "forward" in vars(layer):
                    raise ValueError("placement suffix requires unmodified decoder block forwards")
                layer.forward = inject if layer is target else passthrough
                cleanup.callback(delattr, layer, "forward")
            out = run_decoder()
        observe(arm, out)
        del out, altered
