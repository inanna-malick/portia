from __future__ import annotations

from .. import capture_runner as _pkg
from . import Any, Mapping, Sequence


def _advance_python_comment_hinge(
    token_ids: Sequence[int],
    pieces: Sequence[str],
    *,
    start_tok: int,
    start_char: int,
    fallback_idx: int,
) -> int:
    """Advance past leading blank lines and `# ...` comment lines inside a Python block/payload
    to the first executable Python statement token, falling back to `fallback_idx` if none exists."""
    seq_len = len(token_ids)
    at_line_start = True
    in_comment = False
    for j in range(start_tok, seq_len):
        if int(token_ids[j]) >= _pkg.INKLING_NATURAL_VOCAB_LIMIT:
            break
        seg = pieces[j][start_char:] if j == start_tok else pieces[j]
        for k_ch, ch in enumerate(seg):
            if in_comment:
                if ch == "\n":
                    in_comment = False
                    at_line_start = True
                continue
            if ch == "\n":
                at_line_start = True
            elif ch in (" ", "\t", "\r"):
                continue
            elif at_line_start and ch == "#":
                in_comment = True
                at_line_start = False
            elif at_line_start and ch == "`":
                rem = seg[k_ch:] + "".join(
                    pieces[m]
                    for m in range(j + 1, min(seq_len, j + 4))
                    if int(token_ids[m]) < _pkg.INKLING_NATURAL_VOCAB_LIMIT
                )
                if rem.startswith("```"):
                    return fallback_idx
                return j
            else:
                return j
    return fallback_idx


def _find_markdown_code_fence_hinge(
    token_ids: Sequence[int],
    pieces: Sequence[str],
    *,
    start_idx: int,
    habitat: str = "",
) -> int | None:
    """Locate opening markdown ```` ``` ```` fence token, advancing past leading `#` comments on Python blocks."""
    seq_len = len(token_ids)
    running = ""
    fence_tok_idx: int | None = None
    fence_char_end_in_running = -1
    tok_end_offsets: list[tuple[int, int]] = []
    for idx in range(start_idx, seq_len):
        prev_len = len(running)
        running += pieces[idx]
        tok_end_offsets.append((idx, len(running)))
        if fence_tok_idx is None and "```" in running:
            fence_tok_idx = idx
            fence_pos = running.index("```")
            fence_char_end_in_running = fence_pos + 3
            if "\n" in running[fence_char_end_in_running:]:
                break
        elif fence_tok_idx is not None:
            if int(token_ids[idx]) >= _pkg.INKLING_NATURAL_VOCAB_LIMIT or "\n" in running[fence_char_end_in_running:]:
                break
            if idx - fence_tok_idx >= 8:
                break
        _ = prev_len

    if fence_tok_idx is None:
        return None

    tail_after_ticks = running[fence_char_end_in_running:]
    if "\n" not in tail_after_ticks:
        return fence_tok_idx

    nl_rel = tail_after_ticks.index("\n")
    lang_tag = tail_after_ticks[:nl_rel].strip().lower()
    is_python_fence = lang_tag in ("python", "py", "python3") or (
        lang_tag == "" and habitat.strip().lower() == "python"
    )
    if not is_python_fence:
        return fence_tok_idx

    body_abs_char = fence_char_end_in_running + nl_rel + 1
    prev_end = 0
    for tok_i, end_off in tok_end_offsets:
        if body_abs_char < end_off:
            return _pkg._advance_python_comment_hinge(
                token_ids,
                pieces,
                start_tok=tok_i,
                start_char=body_abs_char - prev_end,
                fallback_idx=fence_tok_idx,
            )
        prev_end = end_off
    return _pkg._advance_python_comment_hinge(
        token_ids,
        pieces,
        start_tok=tok_end_offsets[-1][0] + 1,
        start_char=0,
        fallback_idx=fence_tok_idx,
    )


def resolve_five_hinge_anchors(
    token_ids: Sequence[int],
    tokenizer: Any,
    requested_kinds: Sequence[str],
    explicit_offsets: Sequence[int] = (),
    *,
    prompt_len: int = 0,
    habitat: str = "",
) -> list[tuple[str, int]]:
    """Locate `(anchor_kind, tok_idx)` across the `5` biological hinges + explicit token offsets."""
    seq_len = len(token_ids)
    if seq_len == 0:
        raise ValueError("Cannot resolve hinges on empty token sequence")

    kinds = [_pkg.normalize_anchor_kind(k) for k in requested_kinds]
    if not kinds and not explicit_offsets:
        kinds = list(_pkg.VALID_ANCHOR_KINDS)

    pieces: list[str] = []
    for tid in token_ids:
        if int(tid) < _pkg.INKLING_NATURAL_VOCAB_LIMIT:
            try:
                pieces.append(tokenizer.decode([int(tid)], skip_special_tokens=False))
            except Exception:
                pieces.append("")
        else:
            pieces.append("")

    # Locate structural spans:
    think_open: int | None = None
    think_close: int | None = None
    code_hinge: int | None = None
    post_probe: int | None = None
    python_invoke_tid = _pkg.EXO_CHANNEL_TOKEN_IDS.get("python")

    search_start = max(0, min(prompt_len, seq_len - 1))
    for idx in range(search_start, seq_len):
        tid = int(token_ids[idx])
        if tid == _pkg.TOK_CONTENT_THINKING and think_open is None:
            think_open = idx
        elif tid == _pkg.TOK_END_MESSAGE and think_open is not None and think_close is None and idx > think_open:
            think_close = idx
        if tid in _pkg._TOOL_INVOKE_IDS and code_hinge is None:
            if python_invoke_tid is not None and tid == int(python_invoke_tid):
                code_hinge = _pkg._advance_python_comment_hinge(
                    token_ids,
                    pieces,
                    start_tok=idx + 1,
                    start_char=0,
                    fallback_idx=idx,
                )
            else:
                code_hinge = idx

    if think_open is None:
        for idx, tid in enumerate(token_ids):
            if int(tid) == _pkg.TOK_CONTENT_THINKING:
                think_open = idx
            elif int(tid) == _pkg.TOK_END_MESSAGE and think_open is not None and think_close is None and idx > think_open:
                think_close = idx

    # Code fence ```` ``` ```` search in assistant / full sequence (skipping `#` comments on Python fences):
    if code_hinge is None:
        code_hinge = _pkg._find_markdown_code_fence_hinge(
            token_ids, pieces, start_idx=search_start, habitat=habitat
        )
    if code_hinge is None:
        code_hinge = _pkg._find_markdown_code_fence_hinge(
            token_ids, pieces, start_idx=0, habitat=habitat
        )

    # Post-probe digest: emit ONLY when `<|message_tool|>` exists after a preceding `cot_end`,
    # and NEVER alias `<|content_model_end_sampling|>` EOS!
    seen_think_open = False
    first_cot_end: int | None = None
    for idx, raw_t in enumerate(token_ids):
        t = int(raw_t)
        if t == _pkg.TOK_CONTENT_THINKING:
            seen_think_open = True
        elif seen_think_open and t == _pkg.TOK_END_MESSAGE:
            first_cot_end = idx
            break

    if first_cot_end is not None:
        last_tool_close: int | None = None
        in_tool_msg = False
        for idx in range(first_cot_end + 1, seq_len):
            t = int(token_ids[idx])
            if t == _pkg.TOK_MESSAGE_TOOL:
                in_tool_msg = True
            elif in_tool_msg and t == _pkg.TOK_END_MESSAGE:
                last_tool_close = idx
                in_tool_msg = False
        if last_tool_close is not None and last_tool_close + 1 < seq_len:
            cand_digest: int | None = None
            for idx in range(last_tool_close + 1, seq_len):
                t = int(token_ids[idx])
                if t == _pkg.TOK_MODEL_END_SAMPLING:
                    break
                if t == _pkg.TOK_CONTENT_THINKING:
                    cand_digest = idx
                    break
                if cand_digest is None and t != _pkg.TOK_MESSAGE_MODEL:
                    cand_digest = idx
            if cand_digest is None and int(token_ids[last_tool_close + 1]) != _pkg.TOK_MODEL_END_SAMPLING:
                cand_digest = last_tool_close + 1
            if cand_digest is not None and int(token_ids[cand_digest]) != _pkg.TOK_MODEL_END_SAMPLING:
                post_probe = cand_digest

    # CoT mid-realization pivot (`Wait` / `Actually` / `However` / `But`, else CoT midpoint):
    t_lo = think_open if think_open is not None else search_start
    t_hi = think_close if think_close is not None else (seq_len - 1)
    cot_mid: int | None = None
    if t_hi > t_lo + 1:
        acc = ""
        for idx in range(t_lo + 1, t_hi):
            acc += pieces[idx].lower()
            if any(pw in acc for pw in _pkg._PIVOT_WORDS):
                cot_mid = idx
                break
        if cot_mid is None:
            cot_mid = (t_lo + t_hi) // 2

    span_len = max(1, seq_len - search_start)
    idx_open = think_open if think_open is not None else search_start
    idx_mid = (
        cot_mid
        if cot_mid is not None
        else min(seq_len - 1, search_start + max(0, span_len // 4))
    )
    handoff_cursor: int | None = None
    if think_close is not None:
        if think_close + 1 < seq_len and int(token_ids[think_close + 1]) == _pkg.TOK_MESSAGE_MODEL:
            handoff_cursor = think_close + 1
        else:
            handoff_cursor = think_close
    else:
        for idx in range(max(search_start, (think_open + 1) if think_open is not None else search_start), seq_len):
            if int(token_ids[idx]) == _pkg.TOK_MESSAGE_MODEL:
                handoff_cursor = idx
                break

    idx_end = (
        handoff_cursor
        if handoff_cursor is not None
        else min(seq_len - 1, search_start + max(0, span_len // 2))
    )
    idx_code = (
        code_hinge
        if code_hinge is not None
        else min(seq_len - 1, search_start + max(0, (3 * span_len) // 4))
    )

    resolved_by_kind: dict[str, int] = {
        "turn_open_think": max(0, min(seq_len - 1, idx_open)),
        "cot_mid_realization": max(0, min(seq_len - 1, idx_mid)),
        "cot_end_handoff": max(0, min(seq_len - 1, idx_end)),
        "code_fence_hinge": max(0, min(seq_len - 1, idx_code)),
    }
    if post_probe is not None:
        resolved_by_kind["post_probe_digest"] = max(0, min(seq_len - 1, post_probe))

    if "command_head" in kinds or "subcommand_head" in kinds:
        from worker_common.tml_bash_loci import scan_tml_bash_command_loci

        tok_invoke_json = int(_pkg.TOK_INVOKE_TOOL_JSON)
        for idx in range(search_start, seq_len):
            if int(token_ids[idx]) == tok_invoke_json:
                j_end = idx + 1
                while j_end < seq_len and int(token_ids[j_end]) not in (
                    _pkg.TOK_END_MESSAGE,
                    _pkg.TOK_MODEL_END_SAMPLING,
                ):
                    j_end += 1
                loci = scan_tml_bash_command_loci(
                    pieces[p_i].encode("utf-8") for p_i in range(idx + 1, j_end)
                )
                if loci.command_head is not None:
                    resolved_by_kind["command_head"] = idx + int(loci.command_head.token_index)
                if loci.subcommand_head is not None:
                    resolved_by_kind["subcommand_head"] = idx + int(loci.subcommand_head.token_index)
                if loci.command_head is not None or loci.subcommand_head is not None:
                    break

    anchors: list[tuple[str, int]] = []
    seen_pairs: set[tuple[str, int]] = set()
    for k in kinds:
        if k not in resolved_by_kind:
            continue
        pos = resolved_by_kind[k]
        if (k, pos) not in seen_pairs:
            seen_pairs.add((k, pos))
            anchors.append((k, pos))

    for raw_off in explicit_offsets:
        off = int(raw_off)
        if not 0 <= off < seq_len:
            raise ValueError(f"anchor_token_offset {off} out of range 0..{seq_len}")
        inferred = "cot_mid_realization"
        for k_cand, k_pos in resolved_by_kind.items():
            if k_pos == off:
                inferred = k_cand
                break
        else:
            if off <= idx_open:
                inferred = "turn_open_think"
            elif off == idx_end:
                inferred = "cot_end_handoff"
            elif post_probe is not None and off >= post_probe:
                inferred = "post_probe_digest"
            elif off >= idx_code:
                inferred = "code_fence_hinge"
        if (inferred, off) not in seen_pairs:
            seen_pairs.add((inferred, off))
            anchors.append((inferred, off))

    return anchors


def resolve_semantic_spans(
    token_ids: Sequence[int],
    explicit_spans: Sequence[Mapping[str, Any]] = (),
    *,
    prompt_len: int = 0,
) -> list[tuple[str, int, int]]:
    """Resolve `(span_kind, start_token, end_token)` semantic spans for `attn_spans.parquet`."""
    seq_len = len(token_ids)
    out: list[tuple[str, int, int]] = []
    for sp in explicit_spans:
        sk = str(sp["span_kind"])
        lo = max(0, min(seq_len, int(sp["start_token"])))
        hi = max(lo, min(seq_len, int(sp["end_token"])))
        if hi > lo:
            out.append((sk, lo, hi))
    if out:
        return out

    # Auto-discover semantic spans (`goal_clause_0`, `self_prev_edits`, `live_traceback`) from `tml_v0` envelopes:
    cur_role: int | None = None
    span_lo = 0
    goal_idx = 0
    for idx, raw_t in enumerate(token_ids):
        tid = int(raw_t)
        if tid in (_pkg.TOK_MESSAGE_USER, _pkg.TOK_MESSAGE_MODEL, _pkg.TOK_MESSAGE_TOOL, _pkg.TOK_MESSAGE_PARENT, _pkg.TOK_MESSAGE_CHILD):
            cur_role = tid
            span_lo = idx
        elif tid == _pkg.TOK_END_MESSAGE and cur_role is not None:
            hi = idx + 1
            if cur_role in (_pkg.TOK_MESSAGE_USER, _pkg.TOK_MESSAGE_PARENT):
                out.append((f"goal_clause_{goal_idx}", span_lo, hi))
                goal_idx += 1
            elif cur_role == _pkg.TOK_MESSAGE_TOOL:
                out.append(("live_traceback", span_lo, hi))
            elif cur_role == _pkg.TOK_MESSAGE_MODEL and hi <= max(prompt_len, 1):
                out.append(("self_prev_edits", span_lo, hi))
            cur_role = None

    if not out and seq_len > 0:
        goal_hi = max(1, prompt_len if 0 < prompt_len <= seq_len else seq_len // 2 or 1)
        out.append(("goal_clause_0", 0, goal_hi))
    return out
