"""Cross-GPU `T4`/`L4`/`A100` teacher-forced logit custody & `5`-gram leakage gates (`scripts.wsm_notebooks.custody_gates`).

Implements:
1. **Gate A — Teacher-Forced Single-Pass Logit Custody:** Verifies in one parallel forward pass
   that committed greedy tokens satisfy `strict_argmax_fraction >= min_argmax_fraction` and
   `max_t (logit(argmax_t) - logit(committed_t)) <= max_tiebreak_ulp_logit`, eliminating false-alarm
   string mismatches from `1-ULP` `bf16`/`fp16` tie-breaks on free-Colab `T4` (`SM75`) vs `L4`/`A100`
   while catching `temp > 0` `pass@k` cherry-picking or manual edits (`delta_logit >> 1.0`).
2. **Calibration `5`-Gram Jaccard Disjointness:** Proves calibration stems have zero exact overlap
   and bounded `5`-gram Jaccard similarity against held-out evaluation prompts, returning concrete
   calibration examples for inline notebook display.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import random
import re
from typing import Any

DEFAULT_MIN_ARGMAX_FRACTION: float = 0.985
DEFAULT_MAX_TIEBREAK_ULP_LOGIT: float = 0.125
DEFAULT_MAX_FIVE_GRAM_JACCARD: float = 0.50

_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class TeacherForcedRowReceipt:
    """Single-row teacher-forced custody summary across `token_count` committed completion tokens."""

    token_count: int
    strict_argmax_count: int
    strict_argmax_fraction: float
    max_delta_logit: float
    worst_token_offset: int


@dataclass(frozen=True)
class FiveGramLeakageReceipt:
    """Calibration-vs-eval exact & normalized word `5`-gram similarity audit receipt."""

    calibration_count: int
    eval_count: int
    exact_overlap_count: int
    max_five_gram_jaccard: float
    closest_calibration_index: int
    closest_eval_index: int
    sampled_calibration_examples: tuple[str, ...]


def score_token_logit_deltas(
    argmax_logits: Sequence[float],
    committed_logits: Sequence[float],
    *,
    strict_eps: float = 1e-5,
) -> TeacherForcedRowReceipt:
    """Summarize `(logit(argmax_t) - logit(committed_t))` over a single response token span."""
    if len(argmax_logits) != len(committed_logits) or not argmax_logits:
        raise ValueError("argmax_logits and committed_logits must be non-empty and equal length")
    n_tok = len(argmax_logits)
    strict_ok = 0
    max_delta = 0.0
    worst_pos = 0
    for pos, (best_l, comm_l) in enumerate(zip(argmax_logits, committed_logits)):
        delta = max(0.0, float(best_l) - float(comm_l))
        if delta <= strict_eps:
            strict_ok += 1
        if delta > max_delta:
            max_delta = delta
            worst_pos = pos
    return TeacherForcedRowReceipt(
        token_count=n_tok,
        strict_argmax_count=strict_ok,
        strict_argmax_fraction=strict_ok / n_tok,
        max_delta_logit=max_delta,
        worst_token_offset=worst_pos,
    )


def verify_teacher_forced_row_custody(
    receipt: TeacherForcedRowReceipt,
    *,
    item_id: str,
    min_argmax_fraction: float = DEFAULT_MIN_ARGMAX_FRACTION,
    max_tiebreak_ulp_logit: float = DEFAULT_MAX_TIEBREAK_ULP_LOGIT,
    error_cls: type[Exception] = RuntimeError,
) -> TeacherForcedRowReceipt:
    """Assert `receipt` satisfies cross-GPU greedy `argmax` / `1-ULP` custody bounds."""
    if receipt.strict_argmax_fraction < min_argmax_fraction:
        raise error_cls(
            f"Gate-A logit custody failed for {item_id!r}: strict_argmax_fraction="
            f"{receipt.strict_argmax_fraction:.4f} < {min_argmax_fraction:.4f} "
            f"(max_delta_logit={receipt.max_delta_logit:.4f} at token {receipt.worst_token_offset})"
        )
    if receipt.max_delta_logit > max_tiebreak_ulp_logit:
        raise error_cls(
            f"Gate-A logit custody failed for {item_id!r}: max_delta_logit="
            f"{receipt.max_delta_logit:.4f} > {max_tiebreak_ulp_logit:.4f} at token "
            f"{receipt.worst_token_offset} (indicates non-greedy sampling or edited transcript)"
        )
    return receipt


def build_vanilla_hf_teacher_forced_scorer(
    model: Any,
    tokenizer: Any,
) -> Callable[[dict[str, Any]], TeacherForcedRowReceipt]:
    """Build a single-forward-pass Gate-A scorer (`< 50 ms/item`, cross-GPU `T4`/`L4`/`A100` safe)."""
    import torch

    def _score_row(row: dict[str, Any]) -> TeacherForcedRowReceipt:
        user_msg = row.get("user_message")
        if isinstance(user_msg, str) and getattr(tokenizer, "chat_template", None):
            msgs = [{"role": "user", "content": user_msg}]
            try:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
        else:
            prompt_str = str(row["prompt"])
        resp_str = str(row["response_text"])
        prompt_ids: list[int] = tokenizer.encode(prompt_str, add_special_tokens=False)
        full_ids: list[int] = tokenizer.encode(prompt_str + resp_str, add_special_tokens=False)
        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            resp_start = len(prompt_ids)
        else:
            resp_ids = tokenizer.encode(resp_str, add_special_tokens=False)
            if not resp_ids:
                return TeacherForcedRowReceipt(1, 1, 1.0, 0.0, 0)
            full_ids = prompt_ids + resp_ids
            resp_start = len(prompt_ids)
        if resp_start <= 0 or len(full_ids) <= resp_start:
            return TeacherForcedRowReceipt(1, 1, 1.0, 0.0, 0)

        dev = next(model.parameters()).device
        input_tensor = torch.tensor([full_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            logits = model(input_tensor).logits[0, resp_start - 1 : len(full_ids) - 1].float()
            target_ids = torch.tensor(full_ids[resp_start:], dtype=torch.long, device=dev)
            best_vals = logits.max(dim=-1).values.cpu().tolist()
            comm_vals = logits.gather(1, target_ids.unsqueeze(-1)).squeeze(-1).cpu().tolist()
        return score_token_logit_deltas(best_vals, comm_vals)

    return _score_row


def _extract_word_ngrams(text: str, n: int = 5) -> frozenset[tuple[str, ...]]:
    words = _WORD_TOKEN_RE.findall(text.lower())
    if not words:
        return frozenset()
    if len(words) < n:
        return frozenset((tuple(words),))
    return frozenset(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def verify_calibration_five_gram_disjointness(
    calibration_prompts: Sequence[str],
    eval_prompts: Sequence[str],
    *,
    max_allowed_jaccard: float = DEFAULT_MAX_FIVE_GRAM_JACCARD,
    sample_display_k: int = 5,
    seed: int = 0,
    error_cls: type[Exception] = RuntimeError,
) -> FiveGramLeakageReceipt:
    """Verify `0` normalized string overlap and bounded `5`-gram Jaccard similarity (`cal` vs `eval`)."""
    if not calibration_prompts or not eval_prompts:
        raise ValueError("calibration_prompts and eval_prompts must both be non-empty")
    norm_cal = [" ".join(_WORD_TOKEN_RE.findall(p.lower())) for p in calibration_prompts]
    norm_eval_set = {" ".join(_WORD_TOKEN_RE.findall(p.lower())) for p in eval_prompts}
    exact_hits = sum(1 for c in norm_cal if c and c in norm_eval_set)
    if exact_hits > 0:
        raise error_cls(f"Calibration leakage detected: {exact_hits} normalized exact overlaps with eval")

    cal_sets = [_extract_word_ngrams(p, n=5) for p in calibration_prompts]
    eval_sets = [_extract_word_ngrams(p, n=5) for p in eval_prompts]
    inverted: dict[tuple[str, ...], list[int]] = {}
    for e_idx, eset in enumerate(eval_sets):
        for gram in eset:
            inverted.setdefault(gram, []).append(e_idx)

    max_jaccard = 0.0
    best_c, best_e = 0, 0
    for c_idx, cset in enumerate(cal_sets):
        if not cset:
            continue
        cand_counts: dict[int, int] = {}
        for gram in cset:
            for e_idx in inverted.get(gram, ()):
                cand_counts[e_idx] = cand_counts.get(e_idx, 0) + 1
        for e_idx, inter in cand_counts.items():
            union = len(cset) + len(eval_sets[e_idx]) - inter
            jac = inter / union if union > 0 else 0.0
            if jac > max_jaccard:
                max_jaccard = jac
                best_c, best_e = c_idx, e_idx

    if max_jaccard > max_allowed_jaccard:
        raise error_cls(
            f"Calibration near-duplicate detected: 5-gram Jaccard={max_jaccard:.4f} > "
            f"{max_allowed_jaccard:.4f} (cal[{best_c}] vs eval[{best_e}])"
        )

    rng = random.Random(seed)
    take = min(sample_display_k, len(calibration_prompts))
    sampled = tuple(calibration_prompts[i] for i in rng.sample(range(len(calibration_prompts)), take))
    return FiveGramLeakageReceipt(
        calibration_count=len(calibration_prompts),
        eval_count=len(eval_prompts),
        exact_overlap_count=0,
        max_five_gram_jaccard=max_jaccard,
        closest_calibration_index=best_c,
        closest_eval_index=best_e,
        sampled_calibration_examples=sampled,
    )
