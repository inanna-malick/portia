"""Device-batched raw draws, using legacy per-lane RNGs for stochastic thinking."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ..siblings.common import _sample_with_generator


@dataclass(frozen=True, slots=True)
class RawDraw:
    slot: Any
    phase: str | None
    bounds: list[int] | None
    temperature: float
    top_p: float | None
    min_p: float | None
    generator: Any


def _bounded(logits, draws):
    for row, draw in zip(logits, draws, strict=True):
        if draw.bounds is not None:
            lo, hi = draw.bounds
            row[:lo] = row[hi:] = float("-inf")
    return logits


def draw_raw_tokens(engine, draws):
    results = [None] * len(draws)
    groups = defaultdict(list)
    for i, draw in enumerate(draws):
        groups[(draw.phase, draw.temperature > 1e-8)].append(i)
    vocabulary = engine._sampling_vocabulary
    for (phase, stochastic), indexes in groups.items():
        rows = [draws[i] for i in indexes]
        logits = _bounded(engine.torch.stack([row.slot.last_logits for row in rows]), rows)
        if not stochastic:
            peak, tid = vocabulary.mask_logits(logits, phase).max(dim=-1)
            tids = tid.masked_fill(~engine.torch.isfinite(peak), -1).tolist()
            for i, token_id in zip(indexes, tids, strict=True):
                results[i] = token_id if token_id >= 0 else RuntimeError("no finite legal Qwen token")
            continue
        # The scalar raw protocol draws from CPU generators. Transfer all rows
        # together, preserving that RNG and its existing filtering and ties.
        for i, logits_row, row in zip(indexes, logits.cpu(), rows, strict=True):
            try:
                results[i] = _sample_with_generator(
                    logits_row, vocabulary=vocabulary, phase=row.phase, temperature=row.temperature, top_p=row.top_p,
                    min_p=row.min_p, generator=row.generator,
                )
            except Exception as exc:
                results[i] = exc
    return results
