"""Detector 5: Premature-Commitment / Front-Loaded Causal-Inversion Detector."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from .. import wire_friction as _pkg


@dataclass
class SpanCausalOrderMetrics:
    span_id: str
    label: str
    kind: str
    num_semantic_tokens: int
    early_semantic_entropy_bits: float
    late_semantic_entropy_bits: float
    inversion_ratio: float
    peak_early_token: str
    peak_early_entropy_bits: float
    flagged_causal_inversion: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def analyze_span_causal_order(
    *,
    span_id: str,
    label: str,
    kind: str,
    semantic_tokens: Sequence[str],
    semantic_entropies_bits: Sequence[float],
    min_semantic_tokens: Optional[int] = None,
    inversion_ratio_warn: Optional[float] = None,
    min_early_entropy_bits: Optional[float] = None,
    late_entropy_floor_bits: float = 0.15,
) -> SpanCausalOrderMetrics:
    """Detect Front-Loaded Uncertainty Inversion inside generated structured spans:
    `early_semantic_entropy_bits / max(late_semantic_entropy_bits, 0.15) >= 2.0x`
    (with `early_semantic_entropy_bits >= min_early_entropy_bits` to ignore confident near-zero spans).
    """
    min_sem = int(
        _pkg.DEFAULT_CAUSAL_MIN_SEMANTIC_TOKENS
        if min_semantic_tokens is None
        else min_semantic_tokens
    )
    ratio_warn = float(
        _pkg.DEFAULT_CAUSAL_INVERSION_RATIO_WARN
        if inversion_ratio_warn is None
        else inversion_ratio_warn
    )
    early_floor = float(
        _pkg.DEFAULT_CAUSAL_MIN_EARLY_ENTROPY_BITS
        if min_early_entropy_bits is None
        else min_early_entropy_bits
    )

    ents = [max(0.0, float(x)) for x in semantic_entropies_bits]
    n_sem = len(ents)
    if n_sem < 2:
        return SpanCausalOrderMetrics(
            span_id=span_id,
            label=label,
            kind=kind,
            num_semantic_tokens=n_sem,
            early_semantic_entropy_bits=ents[0] if ents else 0.0,
            late_semantic_entropy_bits=0.0,
            inversion_ratio=1.0,
            peak_early_token=semantic_tokens[0] if semantic_tokens else "",
            peak_early_entropy_bits=ents[0] if ents else 0.0,
            flagged_causal_inversion=False,
        )

    mid = n_sem // 2
    early_slice = ents[:mid]
    late_slice = ents[mid:]
    early_mean = float(sum(early_slice) / len(early_slice))
    late_mean = float(sum(late_slice) / len(late_slice))
    inv_ratio = early_mean / max(late_mean, float(late_entropy_floor_bits))

    peak_idx = max(range(len(early_slice)), key=lambda i: early_slice[i])
    peak_tok = semantic_tokens[peak_idx] if peak_idx < len(semantic_tokens) else ""
    peak_val = float(early_slice[peak_idx])

    flagged = bool(
        n_sem >= min_sem
        and early_mean >= early_floor
        and inv_ratio >= ratio_warn
    )

    return SpanCausalOrderMetrics(
        span_id=span_id,
        label=label,
        kind=kind,
        num_semantic_tokens=n_sem,
        early_semantic_entropy_bits=early_mean,
        late_semantic_entropy_bits=late_mean,
        inversion_ratio=inv_ratio,
        peak_early_token=peak_tok,
        peak_early_entropy_bits=peak_val,
        flagged_causal_inversion=flagged,
    )
