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
    named_substrings: Dict[str, str],
    *,
    target_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Measure exact value-weighted `Full-GQA` source-span attribution (`DLA_src`) at the final
    cursor of `full_text` toward `pos_tok_id - neg_tok_id`, partitioned across `named_substrings`
    (e.g. `ancestor_result` vs `tool_observation`) on `penultimate` and `final` Full-GQA layers.
    """
    analyzer = _pkg.HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer)
    enc_full = tokenizer(full_text, add_special_tokens=False).input_ids
    t_last = max(0, len(enc_full) - 1)

    span_ranges: Dict[str, Tuple[int, int]] = {}
    for span_name, sub in named_substrings.items():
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
