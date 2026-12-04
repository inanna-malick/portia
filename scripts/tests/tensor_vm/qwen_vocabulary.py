"""Exact one-digit Qwen test vocabulary shared with the Rust fixture exporter."""

_QWEN_1DIGIT_MERGES: tuple[str, ...] = (
    " +", " -", " *", " /", " //", "//", " %", " =", " (", " )", "((", "))", "([", "])", "{}",
    "\n\n", "***", "\n- ", "\n* ", ", ", ". ", "P.S.", " True", "True", " False", "False",
    " and", "and", " or", "or", " not", "not", " valid", "valid", " invalid", "invalid",
    " Step", "Step", " Item", "Item", " Total", "Total", " quantum", " straw", "berry",
)
_SPECIAL_STOPS: tuple[str, ...] = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")


def _qwen_1digit_vocab_pieces() -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = [("\n", False), ("\r", False), ("\t", False)]
    seen: set[bytes] = {b"\n", b"\r", b"\t"}
    for b in range(0x20, 0x7F):
        ch = chr(b)
        seen.add(ch.encode("utf-8"))
        out.append((ch, False))
    for sp in _SPECIAL_STOPS:
        out.append((sp, True))
    for m in _QWEN_1DIGIT_MERGES:
        mb = m.encode("utf-8")
        if mb not in seen:
            seen.add(mb)
            out.append((m, False))
    return out
