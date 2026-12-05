"""Cosine circularity and 3-sub-cone ``<think>`` cursor classification.

Mirrors ``portia_core::domain::epistemic::ThinkingSubcone`` so Python readers emit the same
three sub-cone names the Rust fitter consumes: uninspected speculation steered to the scout,
first-pass verification over disclosed evidence held at zero gain, and settled ``\\n\\nWait``
rehash whose residual deltas repeat an earlier stride of the same trace.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

if TYPE_CHECKING:  # pragma: no cover - annotation-only import
    import numpy as np

#: Ordered sub-cone names; ``as_str`` on the Rust side agrees index for index.
THINKING_SUBCONES = (
    "uninspected_speculation_to_scout",
    "fresh_evidence_hands_off",
    "post_settlement_circular_handoff",
)

UNINSPECTED_SPECULATION_TO_SCOUT = THINKING_SUBCONES[0]
FRESH_EVIDENCE_HANDS_OFF = THINKING_SUBCONES[1]
POST_SETTLEMENT_CIRCULAR_HANDOFF = THINKING_SUBCONES[2]

#: Default stride between a ``<think>`` residual delta and the earlier one it rehashes.
DEFAULT_LOOKBACK = 32
#: Settled plans whose later deltas repeat this closely count as circular rehash.
DEFAULT_CIRCULAR_COS_THRESHOLD = 0.90
#: ``\\n\\nWait`` occurrences after which a settled plan is checked for circularity.
CIRCULAR_WAIT_OCCURRENCE = 2

STEERING_SUBCONES = (UNINSPECTED_SPECULATION_TO_SCOUT, POST_SETTLEMENT_CIRCULAR_HANDOFF)


def _as_rows(deltas: Iterable[Sequence[float]]) -> list[Sequence[float]]:
    """Materialize the delta rows of a dense array, or pass a plain sequence through."""
    tolist = getattr(deltas, "tolist", None)
    return list(tolist()) if tolist is not None else list(deltas)


def _as_vector(row: Sequence[float] | "np.ndarray") -> list[float]:
    """Materialize one delta row, accepting dense arrays through ``tolist``."""
    tolist = getattr(row, "tolist", None)
    if tolist is not None:
        row = tolist()
    elif not isinstance(row, (list, tuple)):
        row = list(row)
    return [float(value) for value in row]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Return ``cos(left, right)``, collapsing either zero-norm vector to ``0.0``."""
    if len(left) != len(right):
        raise ValueError("delta rows must share a width")
    dot = math.fsum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(math.fsum(a * a for a in left))
    right_norm = math.sqrt(math.fsum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


def cosine_delta_self_similarity(
    deltas: Sequence[Sequence[float]] | "np.ndarray",
    *,
    lookback: int = DEFAULT_LOOKBACK,
) -> list[float | None]:
    """Score each residual delta against the delta ``lookback`` steps earlier.

    The first ``lookback`` offsets have no counterpart and report ``None``. A zero-norm delta
    on either side of a pair reports ``0.0`` instead of a NaN or a division error.
    """
    if lookback < 1:
        raise ValueError("lookback must be at least one delta")
    rows = [_as_vector(row) for row in _as_rows(deltas)]
    return [None if index < lookback else _cosine(rows[index], rows[index - lookback])
            for index in range(len(rows))]


def classify_thinking_subcone_step(
    *,
    visibility: str,
    wait_occurrence: int,
    has_speculative_identifier: bool,
    self_similarity_cos: float | None,
    circular_cos_threshold: float = DEFAULT_CIRCULAR_COS_THRESHOLD,
) -> str:
    """Name the sub-cone owning one ``<think>`` cursor step.

    ``visibility`` is the Rust ``Visibility`` snake_case name (``uninspected``,
    ``structure_disclosed`` or ``evidence_observed``). Uninspected external state paired with a
    speculative identifier or any ``\\n\\nWait`` steers to the scout. A settled plan that waits
    twice more and repeats its earlier delta at ``circular_cos_threshold`` hands off. Everything
    else is the zero-gain guard fold over fresh evidence.
    """
    if visibility == "uninspected" and (has_speculative_identifier or wait_occurrence >= 1):
        return UNINSPECTED_SPECULATION_TO_SCOUT
    if (wait_occurrence >= CIRCULAR_WAIT_OCCURRENCE and self_similarity_cos is not None
            and self_similarity_cos >= circular_cos_threshold):
        return POST_SETTLEMENT_CIRCULAR_HANDOFF
    return FRESH_EVIDENCE_HANDS_OFF


def requires_active_steering(subcone: str) -> bool:
    """Report whether the fitter may steer this sub-cone instead of holding it at zero gain."""
    if subcone not in THINKING_SUBCONES:
        raise ValueError(f"unknown thinking sub-cone: {subcone}")
    return subcone in STEERING_SUBCONES


def partition_thinking_trace_subcones(
    steps: Sequence[Mapping[str, object]],
    deltas: Sequence[Sequence[float]] | "np.ndarray" | None = None,
    *,
    lookback: int = DEFAULT_LOOKBACK,
    circular_cos_threshold: float = DEFAULT_CIRCULAR_COS_THRESHOLD,
) -> dict[str, object]:
    """Classify every step of one ``<think>`` trace and total the sub-cones.

    Each step mapping carries ``visibility``, ``wait_occurrence`` and
    ``has_speculative_identifier``, plus an optional ``token_offset`` (defaulting to its index).
    ``deltas`` supplies the residual deltas the circularity score is measured on; omitting it
    leaves every ``self_similarity_cos`` unset, so only uninspected speculation can be steered.
    """
    if deltas is not None:
        deltas = _as_rows(deltas)
    if deltas is not None and len(deltas) != len(steps):
        raise ValueError("deltas must align one-for-one with trace steps")
    similarities = ([None] * len(steps) if deltas is None
                    else cosine_delta_self_similarity(deltas, lookback=lookback))
    counts = dict.fromkeys(THINKING_SUBCONES, 0)
    observations = []
    for index, step in enumerate(steps):
        subcone = classify_thinking_subcone_step(
            visibility=str(step["visibility"]),
            wait_occurrence=int(step["wait_occurrence"]),
            has_speculative_identifier=bool(step["has_speculative_identifier"]),
            self_similarity_cos=similarities[index],
            circular_cos_threshold=circular_cos_threshold,
        )
        counts[subcone] += 1
        observations.append({
            "subcone": subcone,
            "token_offset": int(step.get("token_offset", index)),
            "self_similarity_cos": similarities[index],
        })
    return {
        "counts": counts,
        "observations": observations,
        "circular_offsets": [observation["token_offset"] for observation in observations
                             if observation["subcone"] == POST_SETTLEMENT_CIRCULAR_HANDOFF],
    }


def iter_steering_offsets(partition: Mapping[str, object]) -> Iterable[int]:
    """Yield the token offsets whose observation requires active steering."""
    for observation in partition["observations"]:
        if requires_active_steering(observation["subcone"]):
            yield observation["token_offset"]
