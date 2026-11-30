from __future__ import annotations

from .. import head_and_patchscope as _pkg
from . import Any, Dict, List, Optional, Sequence, Tuple, ValueWeightedGQAHeadRecord, nn, torch


@torch.no_grad()
def probe_gqa_source_span_competition(
    model: nn.Module,
    tokenizer: Any,
    full_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    named_substrings: Optional[Dict[str, str]] = None,
    *,
    target_layer: Optional[int] = None,
    input_ids_override: Optional[Sequence[int]] = None,
    source_token_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """
    Measure exact value-weighted `Full-GQA` source-span attribution (`DLA_src`) at the final
    cursor of `full_text` toward `pos_tok_id - neg_tok_id`, partitioned across `named_substrings`
    (e.g. `ancestor_result` vs `tool_observation`) on `penultimate` and `final` Full-GQA layers.
    Recorded tapes may supply exact checkpoint IDs and half-open source ranges in that sequence.
    """
    analyzer = _pkg.HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer)
    if input_ids_override is None:
        ids = tokenizer(full_text, add_special_tokens=False).input_ids
    else:
        ids = tuple(input_ids_override)
        vocab_size = analyzer.w_u.shape[0]
        if not ids or any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
            raise ValueError(f'native GQA input must contain valid checkpoint token IDs in [0, {vocab_size})')
        if named_substrings and source_token_ranges is None:
            raise ValueError('native GQA inputs require explicit source token ranges for span attribution')
    t_last = max(0, len(ids) - 1)

    span_ranges: Dict[str, Tuple[int, int]] = {}
    if source_token_ranges is not None:
        for name, bounds in source_token_ranges.items():
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError(f'{name}: expected a half-open GQA source token range')
            lo, hi = bounds
            if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= len(ids):
                raise ValueError(f'{name}: invalid GQA source token range {bounds!r} for {len(ids)} tokens')
            span_ranges[name] = (lo, hi)
    else:
        for span_name, sub in (named_substrings or {}).items():
            if not sub:
                continue
            char_lo = full_text.find(sub)
            if char_lo < 0:
                continue
            tok_lo = len(tokenizer(full_text[:char_lo], add_special_tokens=False).input_ids)
            tok_hi = len(
                tokenizer(full_text[: char_lo + len(sub)], add_special_tokens=False).input_ids
            )
            tok_lo = max(0, min(tok_lo, t_last + 1))
            tok_hi = max(tok_lo, min(tok_hi, t_last + 1))
            span_ranges[span_name] = (tok_lo, tok_hi)

    res = analyzer.compute_value_weighted_gqa_source_attribution(
        full_text=full_text,
        token_pos=t_last,
        cand_a_id=int(pos_tok_id),
        cand_b_id=int(neg_tok_id),
        target_neuron_layer=0,
        target_neuron_col=0,
        top_k_sources=4,
        input_ids_override=ids if input_ids_override is not None else None,
    )
    penult_gqa, final_gqa = _pkg.resolve_penultimate_and_final_gqa_layers(
        analyzer.layers, target_layer=target_layer
    )

    def _sum_spans(heads: Sequence[ValueWeightedGQAHeadRecord]) -> Dict[str, float]:
        totals = {k: 0.0 for k in span_ranges}
        for rec in heads:
            src = rec.all_source_dla
            for k, (lo, hi) in span_ranges.items():
                totals[k] += float(sum(src[lo:hi]))
        return totals

    gqa_heads: List[ValueWeightedGQAHeadRecord] = res["gqa_heads"]
    penult_heads = [h for h in gqa_heads if penult_gqa is not None and h.layer == penult_gqa]
    final_heads = [h for h in gqa_heads if final_gqa is not None and h.layer == final_gqa]

    return {
        "cursor_pos": t_last,
        "penult_gqa_layer": penult_gqa,
        "final_gqa_layer": final_gqa,
        "span_token_ranges": {k: [lo, hi] for k, (lo, hi) in span_ranges.items()},
        "span_dla_all_gqa": _sum_spans(gqa_heads),
        "span_dla_penult_gqa": _sum_spans(penult_heads),
        "span_dla_final_gqa": _sum_spans(final_heads),
        "top_heads": [
            {
                "head_label": h.head_label,
                "layer": h.layer,
                "head_dla": h.head_dla,
                "conservation_err_dla": h.conservation_err_dla,
            }
            for h in gqa_heads[:8]
        ],
    }
