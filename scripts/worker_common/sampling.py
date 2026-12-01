"""Canonical single-sync logit-space `min_p` / `top_p` / `temperature` token sampler (`worker_common`)."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True, slots=True)
class QwenSamplingVocabulary:
    """Token rows accepted by the loaded HF tokenizer, before any grammar or stop policy."""

    effective_size: int
    plain_size: int
    think_close: int | None
    reserved_inside_plain: tuple[int, ...] = ()

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> QwenSamplingVocabulary:
        effective = len(tokenizer)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        close = backend.token_to_id("</think>") if backend is not None else None
        reserved = set(getattr(tokenizer, "all_special_ids", ()))
        if backend is not None:
            added = getattr(backend, "get_added_tokens_decoder", lambda: {})()
            reserved.update(i for i, token in added.items() if token.special)
            if close is not None and backend.token_to_id("<|im_start|>") is not None and backend.token_to_id("<|im_end|>") is not None:
                # Qwen registers these protocol markers as ordinary AddedTokens.
                markers = ("<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
                           "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
                           "<tool_response>", "</tool_response>", "<think>", "</think>")
                reserved.update(i for marker in markers if (i := backend.token_to_id(marker)) is not None)
        plain = effective
        while plain and plain - 1 in reserved:
            plain -= 1
        if not 0 < plain <= effective:
            raise ValueError(f"Invalid Qwen tokenizer widths: plain={plain}, effective={effective}")
        return cls(effective, plain, close, tuple(sorted(i for i in reserved if i < plain)))

    def mask_logits(self, logits: Any, phase: str | None = None, *, constrained: bool = False) -> Any:
        """Intersect a single row or batch with the vocabulary without modifying cached logits."""
        width = logits.shape[-1]
        if phase == "ThinkingBody":
            close = self.think_close
            if close is None or not 0 <= close < min(width, self.effective_size):
                raise ValueError("ThinkingBody requires a checkpoint </think> added token in the LM head")
            masked = logits.clone()
            masked[..., self.plain_size:] = float("-inf")
            if self.reserved_inside_plain:
                masked[..., [i for i in self.reserved_inside_plain if i < width]] = float("-inf")
            masked[..., close] = logits[..., close]
            return masked
        prose = phase in ("PlanBody", "PayloadBody") and not constrained
        limit = self.plain_size if prose else self.effective_size
        if limit >= width and not (prose and self.reserved_inside_plain):
            return logits
        masked = logits.clone()
        masked[..., limit:] = float("-inf")
        if prose and self.reserved_inside_plain:
            masked[..., [i for i in self.reserved_inside_plain if i < width]] = float("-inf")
        return masked


def sample_next_token(
    logits_1d: Any,
    *,
    temperature: float | None = None,
    min_p: float | None = None,
    top_p: float | None = None,
    generator: Any = None,
    empty_error: str | None = None,
    mask_from_vocab_id: int | None = None,
    preserve_token_ids: Iterable[int] = (),
    unpadded_limit: int | None = None,
) -> int:
    """Sample one token ID from `1D` `logits_1d` using logit-space `min_p` (`scaled < max_logit + log(min_p)`),
    optional `top_p`, isolated `torch.Generator`, and single-sync `empty_error` guard."""
    import torch

    temp = float(temperature) if temperature is not None else 0.0
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"Invalid sampling temperature: {temperature!r}")

    logits_f = logits_1d.detach().float()
    if mask_from_vocab_id is not None or unpadded_limit is not None:
        logits_f = logits_f.clone()
        v_len = int(logits_f.shape[-1])
        saved: list[tuple[int, Any]] = []
        for raw_tid in preserve_token_ids:
            tid = int(raw_tid)
            if 0 <= tid < v_len:
                saved.append((tid, logits_f[tid].clone()))
        if mask_from_vocab_id is not None and int(mask_from_vocab_id) < v_len:
            logits_f[max(0, int(mask_from_vocab_id)) :] = float("-inf")
        if unpadded_limit is not None and int(unpadded_limit) < v_len:
            logits_f[max(0, int(unpadded_limit)) :] = float("-inf")
        for tid, val in saved:
            if unpadded_limit is None or tid < int(unpadded_limit):
                logits_f[tid] = val

    max_logit: Any = None
    if empty_error is not None:
        max_logit = logits_f.amax()
        logits_f = torch.where(torch.isfinite(max_logit), logits_f, torch.zeros_like(logits_f))

    if temp > 0.0:
        scaled = logits_f / temp
        if top_p is not None and 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
            drop = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > float(top_p)
            drop[..., 1:], drop[..., 0] = drop[..., :-1].clone(), False
            scaled = scaled.clone()
            scaled[sorted_idx[drop]] = float("-inf")
        if min_p is not None and 0.0 < float(min_p) <= 1.0:
            s_max = scaled.amax(dim=-1, keepdim=True)
            thresh = s_max + math.log(float(min_p))
            scaled = torch.where(scaled < thresh, torch.full_like(scaled, float("-inf")), scaled)
        probs = torch.softmax(scaled, dim=-1)
        if generator is not None and getattr(generator, "device", probs.device) != probs.device:
            probs = probs.to(device=generator.device)
        sampled_t = torch.multinomial(probs, num_samples=1, generator=generator).reshape(())
    else:
        sampled_t = torch.argmax(logits_f).reshape(())

    if empty_error is not None:
        pair_cpu = torch.stack(
            [
                sampled_t.to(device=logits_f.device, dtype=torch.float64),
                max_logit.reshape(()).to(dtype=torch.float64),
            ]
        ).to(device="cpu")
        if not math.isfinite(float(pair_cpu[1].item())):
            raise RuntimeError(empty_error)
        return int(pair_cpu[0].item())
    return int(sampled_t.item())


__all__ = ["QwenSamplingVocabulary", "sample_next_token"]
