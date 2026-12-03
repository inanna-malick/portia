"""Apply independent llguidance parser masks in one device-side matrix."""
from __future__ import annotations

from worker_common.grammar import llguidance


def sample_logits(engine, draws):
    results = [None] * len(draws)
    parsed = []
    for i, draw in enumerate(draws):
        slot = draw.slot
        matcher = slot.active_ll_matcher
        if matcher is None:
            logits = slot.last_logits.detach()
            results[i] = logits.float().clone() if logits.device.type == "cuda" else logits.to("cpu").float().clone()
        else:
            parsed.append((i, slot, matcher))
    if not parsed:
        return results

    ll_tok = engine._ensure_ll_tokenizer()
    limit = min(int(ll_tok.vocab_size), len(engine.tokenizer))
    slots = llguidance.torch.allocate_token_bitmask(len(parsed), int(ll_tok.vocab_size))
    good = []
    for row, (i, slot, matcher) in enumerate(parsed):
        try:
            if matcher.is_error():
                raise slot.fail_span(f"llguidance matcher error during bitmask: {matcher.get_error()}")
            if not matcher.is_stopped():
                llguidance.torch.fill_next_token_bitmask(matcher, slots, row)
            else:
                slots[row].zero_()
            if matcher.is_error():
                raise slot.fail_span(f"llguidance matcher error during bitmask: {matcher.get_error()}")
            good.append(row)
        except Exception as exc:
            results[i] = exc
    if not good:
        return results
    cpu_mask = slots if len(good) == len(parsed) else slots[good]
    logits = engine.torch.stack([parsed[row][1].last_logits.detach() for row in good]).float()
    if logits.device.type == "cuda":
        try:
            llguidance.torch.apply_token_bitmask_inplace(logits, cpu_mask.to(logits.device, non_blocking=True))
        except (NotImplementedError, RuntimeError):
            # Match the scalar CPU masking fallback on unsupported CUDA mask
            # kernels. Re-read the original logits if the operation partially wrote.
            logits = engine.torch.stack([
                parsed[row][1].last_logits.detach().to("cpu", dtype=engine.torch.float32) for row in good
            ])
            llguidance.torch.apply_token_bitmask_inplace(logits, cpu_mask)
    else:
        logits = logits.cpu()
        llguidance.torch.apply_token_bitmask_inplace(logits, cpu_mask)
    special = set(getattr(engine.tokenizer, "all_special_ids", ())) | {ll_tok.eos_token}
    logits[:, [tid for tid in special if 0 <= tid < logits.shape[-1]]] = float("-inf")
    logits[:, limit:] = float("-inf")
    valid_rows = engine.torch.isfinite(logits).any(dim=-1).tolist()
    for row, good_row, is_valid in zip(logits, good, valid_rows):
        i, slot, _ = parsed[good_row]
        results[i] = row if is_valid else slot.fail_span(
            "llguidance bitmask has no finite legal token before span delimiter"
        )
    return results
