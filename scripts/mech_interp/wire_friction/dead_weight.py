"""Detector 2: Dead-Weight Wire Bloat Flamegraph (`token_share_pct` vs `AtP* + Full-GQA` Saliency)."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List, Optional, Sequence

import torch

from .. import wire_friction as _pkg

_BOILERPLATE_TOKEN_RE = re.compile(
    r'^(?:[\s{}\[\]":,01]+|"?(?:cid|notnull|has_default|pk|dflt_value|status|purpose|completeness|rows_truncated|returned_rows|total_rows_matched)"?)$'
)


@dataclass
class SpanDeadWeightMetrics:
    span_id: str
    label: str
    kind: str
    tok_lo: int
    tok_hi: int
    num_tokens: int
    token_share_pct: float
    atp_share_pct: float
    gqa_share_pct: float
    saliency_pct: float
    bloat_ratio: float
    has_downstream_cursor: bool
    dead_boilerplate_share_pct: float
    dead_boilerplate_bloat_ratio: float
    effective_bloat_ratio: float
    top_dead_tokens: List[str]
    flagged_dead_weight: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_recurring_boilerplate_token(tok_str: str, span_counts: Counter[str]) -> bool:
    clean = tok_str.strip()
    if not clean:
        return True
    if _BOILERPLATE_TOKEN_RE.match(clean):
        return True
    return span_counts[clean] >= 3


def compute_dead_weight_flamegraph(
    *,
    spans: Sequence[Any],
    total_tokens: int,
    token_atp_scores: torch.Tensor,
    token_gqa_scores: torch.Tensor,
    decoded_tokens: Sequence[str],
    max_cursor_tok_idx: int,
    min_token_share_pct: Optional[float] = None,
    saliency_floor_pct: Optional[float] = None,
    bloat_ratio_warn: Optional[float] = None,
) -> List[SpanDeadWeightMetrics]:
    """Compute per-span `token_share_pct` vs causal saliency (`0.5 * AtP*_pct + 0.5 * Full-GQA_pct`)
    over upstream spans preceding `max_cursor_tok_idx`.

    Flags:
      1. Whole-span dead weight: `token_share_pct >= 10%` and
         `BloatRatio = token_share_pct / max(saliency_pct, 0.25) >= 5.0`.
      2. Embedded schema/JSON boilerplate bloat: inside an observation/context span, recurring
         near-zero-saliency scaffolding tokens (`{"notnull":1,"has_default":0}`, test dot-streams)
         that alone consume `>= 10%` of total episode tokens with `sub_bloat_ratio >= 5.0` and
         account for `>= 55%` of that span's tokens.
    """
    min_share = float(
        _pkg.DEFAULT_BLOAT_MIN_TOKEN_SHARE_PCT if min_token_share_pct is None else min_token_share_pct
    )
    sal_floor = float(
        _pkg.DEFAULT_BLOAT_SALIENCY_FLOOR_PCT if saliency_floor_pct is None else saliency_floor_pct
    )
    ratio_warn = float(_pkg.DEFAULT_BLOAT_RATIO_WARN if bloat_ratio_warn is None else bloat_ratio_warn)

    T = max(1, int(total_tokens))
    upstream_lim = max(1, min(T, int(max_cursor_tok_idx) + 1))

    atp_f = token_atp_scores[:T].detach().float().clamp(min=0.0).cpu()
    gqa_f = token_gqa_scores[:T].detach().float().clamp(min=0.0).cpu()
    # Zero out token-0 BOS attention-sink spike if sequence has real content tokens.
    if T > 2 and float(gqa_f[1:upstream_lim].sum().item()) > 1e-9:
        gqa_f = gqa_f.clone()
        gqa_f[0] = min(float(gqa_f[0].item()), float(gqa_f[1:upstream_lim].median().item()))

    atp_tot = float(atp_f[:upstream_lim].sum().item())
    gqa_tot = float(gqa_f[:upstream_lim].sum().item())

    if atp_tot > 1e-12 and gqa_tot > 1e-12:
        atp_pct_vec = 100.0 * atp_f / atp_tot
        gqa_pct_vec = 100.0 * gqa_f / gqa_tot
        sal_pct_vec = 0.5 * atp_pct_vec + 0.5 * gqa_pct_vec
    elif atp_tot > 1e-12:
        atp_pct_vec = 100.0 * atp_f / atp_tot
        gqa_pct_vec = torch.zeros_like(atp_pct_vec)
        sal_pct_vec = atp_pct_vec
    elif gqa_tot > 1e-12:
        gqa_pct_vec = 100.0 * gqa_f / gqa_tot
        atp_pct_vec = torch.zeros_like(gqa_pct_vec)
        sal_pct_vec = gqa_pct_vec
    else:
        atp_pct_vec = torch.zeros(T, dtype=torch.float32)
        gqa_pct_vec = torch.zeros(T, dtype=torch.float32)
        sal_pct_vec = torch.full((T,), 100.0 / float(T), dtype=torch.float32)

    uniform_tok_pct = 100.0 / float(upstream_lim)
    results: List[SpanDeadWeightMetrics] = []

    for sp in spans:
        lo = max(0, min(int(sp.tok_lo), T))
        hi = max(lo, min(int(sp.tok_hi), T))
        n_toks = hi - lo
        tok_share = 100.0 * float(n_toks) / float(T)
        has_downstream = bool(lo < int(max_cursor_tok_idx) and sp.kind != "terminal_commit")

        atp_share = float(atp_pct_vec[lo:hi].sum().item()) if n_toks > 0 else 0.0
        gqa_share = float(gqa_pct_vec[lo:hi].sum().item()) if n_toks > 0 else 0.0
        sal_share = float(sal_pct_vec[lo:hi].sum().item()) if n_toks > 0 else 0.0
        bloat_ratio = tok_share / max(sal_share, sal_floor) if n_toks > 0 else 0.0

        dead_sub_share = 0.0
        dead_sub_ratio = 0.0
        dead_counts: Counter[str] = Counter()

        if has_downstream and n_toks > 0 and sp.kind in ("observation", "prompt", "context"):
            span_strs = [decoded_tokens[i] if i < len(decoded_tokens) else "" for i in range(lo, hi)]
            tok_freq = Counter(s.strip() for s in span_strs if s.strip())
            dead_indices: List[int] = []
            for offset, raw_tok in enumerate(span_strs):
                idx = lo + offset
                tok_sal = float(sal_pct_vec[idx].item())
                if tok_sal <= 0.20 * uniform_tok_pct and _is_recurring_boilerplate_token(raw_tok, tok_freq):
                    dead_indices.append(idx)
                    stripped = raw_tok.strip()
                    if stripped and any(ch.isalnum() or ch in "{}_." for ch in stripped):
                        dead_counts[stripped] += 1
            if dead_indices and (len(dead_indices) / float(n_toks)) >= 0.55:
                dead_sub_share = 100.0 * float(len(dead_indices)) / float(T)
                dead_sub_sal = float(sum(float(sal_pct_vec[i].item()) for i in dead_indices))
                dead_sub_ratio = dead_sub_share / max(dead_sub_sal, sal_floor)

        flagged_whole = has_downstream and tok_share >= min_share and bloat_ratio >= ratio_warn
        flagged_sub = (
            has_downstream
            and sp.kind in ("observation", "context")
            and dead_sub_share >= min_share
            and dead_sub_ratio >= ratio_warn
        )
        flagged = bool(flagged_whole or flagged_sub)
        eff_ratio = max(bloat_ratio, dead_sub_ratio) if flagged_sub else bloat_ratio

        if not dead_counts and flagged_whole:
            for i in range(lo, hi):
                if i < len(decoded_tokens):
                    st = decoded_tokens[i].strip()
                    if st:
                        dead_counts[st] += 1

        results.append(
            SpanDeadWeightMetrics(
                span_id=sp.span_id,
                label=sp.label,
                kind=sp.kind,
                tok_lo=lo,
                tok_hi=hi,
                num_tokens=n_toks,
                token_share_pct=tok_share,
                atp_share_pct=atp_share,
                gqa_share_pct=gqa_share,
                saliency_pct=sal_share,
                bloat_ratio=bloat_ratio,
                has_downstream_cursor=has_downstream,
                dead_boilerplate_share_pct=dead_sub_share,
                dead_boilerplate_bloat_ratio=dead_sub_ratio,
                effective_bloat_ratio=eff_ratio,
                top_dead_tokens=[t for t, _ in dead_counts.most_common(5)],
                flagged_dead_weight=flagged,
            )
        )
    return results
