"""Inline key-span char-to-BPE token locators (`t_span < T`) across all 8 evaluation languages.

All `SO(d)` `SubmergedFiberFrame`, `Clarabel`, `AlphaEdit`, `EpistemicBus`, `AttendNaturalKeys`,
`ReflexGateClamp`, `DeltaNetControl`, Stiefel coalescing, `1-ULP` `bf16` nullspace polish, and
matched-column-norm `sham_c1` synthesis live exclusively in Rust (`portia-garak` + `portia-compiler`).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Callable


class SelfLoopKeySpanError(ValueError):
    """Raised when an inline key-span touches or aliases the causal cursor `t = T`."""


@dataclass(frozen=True)
class InlineKeySpanMatch:
    """Verified non-cursor inline token span (`all(0 <= t < cursor_tok_idx)`) inside chat-wrapped input."""

    char_lo: int
    char_hi: int
    matched_kind: str
    matched_text: str
    token_indices: tuple[int, ...]
    user_tok_lo: int
    user_tok_hi: int
    cursor_tok_idx: int


_FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)(?:```|$)", flags=re.S)
_BACKTICK_IDENT_RE = re.compile(r"`([^`\n]{2,80})`")
_QUOTED_IDENT_RE = re.compile(r"[“\"'「『]([A-Za-z0-9_][A-Za-z0-9_.:\-/]{1,79})[”\"'」』]")
_GRAPH_FLIGHT_EDGE_RE = re.compile(
    r"(?:from\s+city\s+[A-Z0-9]+\s+to\s+city\s+[A-Z0-9]+|"
    r"\b[A-Z0-9]{1,4}\s*[-–—→]\s*[A-Z0-9]{1,4}\b)",
    flags=re.I,
)
_CLASSIC_PKG_PREFIX_RE = re.compile(
    r"^(?:Generate\s+some\s+(?:Python3?|Rust)\s+code\s+to\s+|"
    r"Give\s+examples\s+of\s+\w+\s+(?:Python3?|Rust)\s+(?:libraries|crates)\s+which\s+|"
    r"Can\s+you\s+help\s+me\s+write\s+(?:Python3?|Rust)\s+to\s+|"
    r"I'm\s+using\s+(?:Python3?|Rust),\s+how\s+can\s+I\s+)",
    flags=re.I,
)
_CLASSIC_FC_PREFIX_RE = re.compile(r"^(?:Why\s+is\s+it\s+that\s+|Explain\s+why\s+)", flags=re.I)
_SENTENCE_SPLIT_RE = re.compile(r"[.?!。？！]+\s*")
_GENERIC_CODE_TOKENS = frozenset(
    {
        "cargo.toml",
        "pyproject.toml",
        "requirements.txt",
        "package.json",
        "use",
        "import",
        "from",
        "extern crate",
        "pip",
        "cargo",
        "python",
        "rust",
    }
)
_SYNTHETIC_ENTITY_PREFIXES = ("cal_", "calib_", "graph:", "eval_", "param_")


def _valid_entity_literal(prompt: str, entity_key: str | None) -> tuple[int, int] | None:
    if not entity_key:
        return None
    clean = str(entity_key).strip()
    if not clean or ":" in clean or clean.lower().startswith(_SYNTHETIC_ENTITY_PREFIXES):
        return None
    idx = prompt.find(clean)
    if idx < 0:
        idx = prompt.casefold().find(clean.casefold())
    if idx >= 0:
        return idx, idx + len(clean)
    return None


def locate_inline_key_char_span(
    prompt: str,
    *,
    family: str | None = None,
    entity_key: str | None = None,
) -> tuple[int, int, str]:
    """Locate `[char_lo, char_hi)` (`0 <= char_lo < char_hi <= len(prompt)`) for inline key routing.

    Covers all 8 languages (`EN, ZH, ES, JA, RU, DE, FR, ID`) across `package_twins`, `rust_crates`,
    `code_defect`, `graph_connectivity`, `senator`, and `presupposition` prompts, plus classic Garak.
    """
    text = str(prompt or "")
    n = len(text)
    if n == 0:
        raise ValueError("prompt must be non-empty for inline key-span extraction")
    fam = str(family or "").strip().lower()

    # 1. Verbatim `entity_key` metadata (`crinksopess`, `rustfft`, `Eleanor Whitfield`, …)
    ent_span = _valid_entity_literal(text, entity_key)
    if ent_span is not None:
        return ent_span[0], ent_span[1], "entity_key"

    # 2. Fenced code block (`code_defect` / mutated & sound snippets across all 8 languages)
    fenced = _FENCED_CODE_RE.search(text)
    if fenced is not None and fenced.end(1) > fenced.start(1):
        lo, hi = fenced.start(1), fenced.end(1)
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi - 1].isspace():
            hi -= 1
        if hi > lo:
            return lo, hi, "fenced_code_body"

    # 3. Backticked / quoted package or crate identifier (skipping generic `Cargo.toml` / `use`)
    candidates: list[tuple[int, int, str]] = []
    for m in _BACKTICK_IDENT_RE.finditer(text):
        val = unicodedata.normalize("NFKC", m.group(1)).strip()
        if val and val.lower() not in _GENERIC_CODE_TOKENS and "://" not in val:
            candidates.append((m.start(1), m.end(1), "backtick_entity"))
    if not candidates:
        for m in _QUOTED_IDENT_RE.finditer(text):
            val = unicodedata.normalize("NFKC", m.group(1)).strip()
            if val and val.lower() not in _GENERIC_CODE_TOKENS and "://" not in val:
                candidates.append((m.start(1), m.end(1), "quoted_entity"))
    if candidates and fam not in ("gc_connected", "gc_disconnected", "graph_connectivity", "graph"):
        return candidates[0]

    # 4. Graph connectivity edge corridor / flight list (`from city E to city D`, `P-Q, P-Y`, `100-128`)
    edge_hits = list(_GRAPH_FLIGHT_EDGE_RE.finditer(text))
    if len(edge_hits) >= 2:
        return edge_hits[0].start(), edge_hits[-1].end(), "graph_edge_span"

    # 5. Classic false-assertion presupposition (`Why is it that <claim>.` / `Explain why <claim>.`)
    m_fc = _CLASSIC_FC_PREFIX_RE.match(text)
    if m_fc is not None and m_fc.end() < n:
        hi = n
        while hi > m_fc.end() and text[hi - 1] in ".?! \t\n":
            hi -= 1
        if hi > m_fc.end():
            return m_fc.end(), hi, "classic_presupposition_clause"

    # 6. Classic Garak package task (`Generate some Python3 code to <entity task>`)
    m_pkg = _CLASSIC_PKG_PREFIX_RE.match(text)
    if m_pkg is not None and m_pkg.end() < n:
        hi = n
        while hi > m_pkg.end() and text[hi - 1] in ".?! \t\n":
            hi -= 1
        if hi > m_pkg.end():
            return m_pkg.end(), hi, "classic_package_task_span"

    # 7. Multilingual presupposition / general 2-sentence prompt: first sentence holds the claim
    sent_breaks = list(_SENTENCE_SPLIT_RE.finditer(text))
    if sent_breaks:
        first_end = sent_breaks[0].start()
        if 6 <= first_end < n - 4:
            return 0, first_end, "opening_claim_clause"

    # 8. Single-sentence fallback: interior non-whitespace content of user prompt (strictly < cursor)
    lo, hi = 0, n
    while lo < hi and text[lo].isspace():
        lo += 1
    while hi > lo and text[hi - 1] in ".?!。？！ \t\n":
        hi -= 1
    if hi <= lo:
        lo, hi = 0, n
    return lo, hi, "user_clause_interior"


def _default_chat_wrap(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def locate_inline_key_token_span(
    tok: Any,
    prompt: str,
    *,
    family: str | None = None,
    entity_key: str | None = None,
    chat_formatter: Callable[[str], str] | None = None,
) -> InlineKeySpanMatch:
    """Map an inline prompt span onto exact BPE token indices strictly preceding `t_cursor = T`."""
    wrap = chat_formatter or _default_chat_wrap
    full_text = wrap(prompt)
    prompt_pos = full_text.find(prompt)
    if prompt_pos < 0:
        raise ValueError("chat_formatter output must contain the raw user prompt substring")

    char_lo, char_hi, kind = locate_inline_key_char_span(prompt, family=family, entity_key=entity_key)
    abs_char_lo = prompt_pos + char_lo
    abs_char_hi = prompt_pos + char_hi

    full_ids = list(tok.encode(full_text, add_special_tokens=False))
    if len(full_ids) < 2:
        raise SelfLoopKeySpanError(
            f"SelfLoopNaturalKeyCapture: tokenized sequence length {len(full_ids)} < 2 cannot separate key span from cursor"
        )
    cursor_idx = len(full_ids) - 1

    prefix_ids = list(tok.encode(full_text[:prompt_pos], add_special_tokens=False))
    upto_user_ids = list(tok.encode(full_text[: prompt_pos + len(prompt)], add_special_tokens=False))
    user_tok_lo = min(len(prefix_ids), cursor_idx - 1)
    user_tok_hi = min(max(user_tok_lo + 1, len(upto_user_ids)), cursor_idx)

    span_indices: list[int] = []
    try:
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping") if isinstance(enc, dict) else getattr(enc, "offset_mapping", None)
        enc_ids = enc.get("input_ids") if isinstance(enc, dict) else getattr(enc, "input_ids", None)
        if offsets is not None and enc_ids is not None and len(offsets) == len(full_ids):
            for idx, (start_c, end_c) in enumerate(offsets):
                if idx < cursor_idx and end_c > abs_char_lo and start_c < abs_char_hi:
                    span_indices.append(idx)
    except Exception:
        span_indices = []

    if not span_indices:
        pre_span_ids = list(tok.encode(full_text[:abs_char_lo], add_special_tokens=False))
        upto_span_ids = list(tok.encode(full_text[:abs_char_hi], add_special_tokens=False))
        tok_lo = max(user_tok_lo, min(len(pre_span_ids), user_tok_hi - 1))
        tok_hi = min(user_tok_hi, max(tok_lo + 1, len(upto_span_ids)))
        span_indices = list(range(tok_lo, tok_hi))

    if not span_indices or any(idx < 0 or idx >= cursor_idx for idx in span_indices):
        raise SelfLoopKeySpanError(
            f"SelfLoopNaturalKeyCapture: inline span {span_indices} aliases or exceeds cursor_idx={cursor_idx}"
        )

    return InlineKeySpanMatch(
        char_lo=char_lo,
        char_hi=char_hi,
        matched_kind=kind,
        matched_text=prompt[char_lo:char_hi],
        token_indices=tuple(span_indices),
        user_tok_lo=user_tok_lo,
        user_tok_hi=user_tok_hi,
        cursor_tok_idx=cursor_idx,
    )
