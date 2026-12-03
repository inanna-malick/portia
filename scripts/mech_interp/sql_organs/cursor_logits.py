"""Project and address only the vocabulary rows requested by cursor contrasts."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


_NATIVE_LINEAR_FORWARD = torch.nn.Linear.forward


def _validate_tokens(ids, width=None):
    if any(type(tid) is not int or tid < 0 or (width is not None and tid >= width) for tid in ids):
        raise ValueError("contrast token outside checkpoint logits")


def contrast_token_ids(specs):
    ids = [tid for spec in specs for side in ("promote", "suppress") for tid in spec[side]]
    _validate_tokens(ids)
    return tuple(sorted(set(ids)))


def can_project_cursor_logits(head) -> bool:
    hooks = torch.nn.modules.module
    return (
        type(head) is torch.nn.Linear
        and type(head).forward is _NATIVE_LINEAR_FORWARD
        and head.weight.shape[0] == head.out_features
        and (head.bias is None or head.bias.shape == (head.out_features,))
        and "forward" not in vars(head)
        and head._compiled_call_impl is None
        and not (head._forward_hooks or head._forward_pre_hooks or head._backward_hooks or head._backward_pre_hooks)
        and not (hooks._global_forward_hooks or hooks._global_forward_pre_hooks or hooks._global_backward_hooks
                 or hooks._global_backward_pre_hooks)
    )


@dataclass(frozen=True, slots=True)
class CursorLogits:
    values: torch.Tensor
    token_columns: dict[int, int] | None = None

    def margin(self, lane: int, spec) -> torch.Tensor:
        plus, minus = spec["promote"], spec["suppress"]
        if not plus or not minus:
            raise ValueError("logit contrast needs nonempty promote and suppress IDs")
        if self.token_columns is None:
            _validate_tokens((*plus, *minus), self.values.shape[-1])
        else:
            _validate_tokens((*plus, *minus))
            try:
                plus = [self.token_columns[tid] for tid in plus]
                minus = [self.token_columns[tid] for tid in minus]
            except KeyError as exc:
                raise ValueError("contrast token outside checkpoint logits") from exc
        logits = self.values[lane]
        gain = logits[plus].double().mean() - logits[minus].double().mean()
        if not gain.isfinite().item():
            raise ValueError("nonfinite stage logit contrast")
        return gain.reshape(1).cpu()


def project_cursor_logits(head, cursor_hidden: torch.Tensor, requested_ids) -> CursorLogits:
    """Keep the head's math and dtype, without materializing unused vocabulary rows."""
    if not can_project_cursor_logits(head):
        return CursorLogits(head(cursor_hidden))
    ids = tuple(requested_ids)
    _validate_tokens(ids, head.out_features)
    ids = tuple(sorted(set(ids)))
    if not ids:
        raise ValueError("cannot project a cursor without contrast tokens")
    if len(ids) == head.out_features:
        return CursorLogits(head(cursor_hidden))
    index = torch.tensor(ids, device=head.weight.device, dtype=torch.long)
    weight = head.weight.index_select(0, index)
    bias = None if head.bias is None else head.bias.index_select(0, index.to(head.bias.device))
    values = F.linear(cursor_hidden, weight, bias)
    return CursorLogits(values, {tid: col for col, tid in enumerate(ids)})
