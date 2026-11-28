"""Detector 4: Cursive Motor-Formatting Tax (`syntax_token_pct`, `syntax_nll_bits_pct`, `peak_syntax_entropy_bits`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .. import wire_friction as _pkg

_XML_WRAPPER_RE = re.compile(
    r"^\s*(?:</?[A-Za-z_][A-Za-z0-9_:-]*>|<\|[A-Za-z0-9_:-]+\|>)\s*$"
)
_ESCAPE_SUBSTRINGS = ('\\"', "\\\\", "\\n", "\\t", "\\r", "\\/", "\\u")
_JSON_ENCLOSURE_CHARS = frozenset('{}[]"')
_JSON_DELIMITER_CHARS = frozenset('{}[]":,')
_STRICT_DELIMITER_CHARS = frozenset('{}[]"')


@dataclass
class SpanMotorTaxMetrics:
    span_id: str
    label: str
    kind: str
    tok_lo: int
    tok_hi: int
    num_tokens: int
    syntax_tokens: int
    semantic_tokens: int
    whitespace_tokens: int
    syntax_token_pct: float
    total_nll_bits: float
    syntax_nll_bits: float
    semantic_nll_bits: float
    syntax_nll_bits_pct: float
    peak_syntax_entropy_bits: float
    peak_syntax_token: str
    mean_semantic_entropy_bits: float
    token_is_syntax: List[bool]
    token_nll_bits: List[float]
    token_entropy_bits: List[float]
    flagged_motor_tax: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_action_token_is_structural(
    tok_str: str,
    *,
    has_json_enclosure: bool = True,
) -> bool:
    """Return `True` iff `tok_str` is a structural/escaping wrapper token rather than semantic payload.

    Structural/escaping tokens include:
      - Backslash escape sequences (`\\"`, `\\\\`, `\\n`, `\\t`, `\\r`, `\\u`),
      - XML / ChatML wrapper tags (`<sql>`, `</result>`, `<|im_end|>`, ...),
      - JSON delimiter tokens (`{`, `}`, `[`, `]`, `"`, `":"`, `","`, `},{`, etc.; bare `,` or `:`
        without quotes/braces counts as JSON syntax only when `has_json_enclosure=True`).
    Pure whitespace tokens return `False` so normal code/SQL indentation is never penalized.
    """
    if not tok_str:
        return False
    stripped = tok_str.strip()
    if not stripped:
        return False
    if any(esc in tok_str for esc in _ESCAPE_SUBSTRINGS):
        return True
    if _XML_WRAPPER_RE.match(stripped):
        return True
    allowed = _JSON_DELIMITER_CHARS if has_json_enclosure else _STRICT_DELIMITER_CHARS
    if all(ch in allowed for ch in stripped):
        return True
    return False


@torch.no_grad()
def analyze_action_span_motor_tax(
    *,
    span_id: str,
    label: str,
    kind: str,
    tok_lo: int,
    tok_hi: int,
    token_ids: Sequence[int],
    decoded_tokens: Sequence[str],
    all_logits: torch.Tensor,
    min_span_tokens: Optional[int] = None,
    syntax_token_pct_warn: Optional[float] = None,
    syntax_nll_pct_warn: Optional[float] = None,
    peak_syntax_entropy_warn: Optional[float] = None,
) -> SpanMotorTaxMetrics:
    """Partition generated tokens in `[tok_lo, tok_hi)` into structural/escaping vs semantic tokens
    and compute NLL bits share and Shannon entropy spikes.

    `all_logits` has shape `[T, V]`, where token at index `pos` is scored under `all_logits[pos - 1]`.
    """
    min_toks = int(
        _pkg.DEFAULT_MOTOR_MIN_SPAN_TOKENS if min_span_tokens is None else min_span_tokens
    )
    tok_pct_warn = float(
        _pkg.DEFAULT_MOTOR_SYNTAX_TOKEN_PCT_WARN
        if syntax_token_pct_warn is None
        else syntax_token_pct_warn
    )
    nll_pct_warn = float(
        _pkg.DEFAULT_MOTOR_SYNTAX_NLL_PCT_WARN
        if syntax_nll_pct_warn is None
        else syntax_nll_pct_warn
    )
    ent_warn = float(
        _pkg.DEFAULT_MOTOR_PEAK_SYNTAX_ENTROPY_BITS
        if peak_syntax_entropy_warn is None
        else peak_syntax_entropy_warn
    )

    T = min(len(token_ids), int(all_logits.shape[0]))
    lo = max(0, min(int(tok_lo), T))
    hi = max(lo, min(int(tok_hi), T))
    n_toks = hi - lo

    span_text = "".join(decoded_tokens[lo:hi])
    has_json = any(ch in _JSON_ENCLOSURE_CHARS for ch in span_text) and ("{" in span_text or '"' in span_text)

    inv_ln2 = 1.0 / math.log(2.0)
    is_syntax_list: List[bool] = []
    nll_list: List[float] = []
    ent_list: List[float] = []

    syntax_count = 0
    semantic_count = 0
    ws_count = 0
    syntax_nll = 0.0
    semantic_nll = 0.0
    peak_syn_ent = 0.0
    peak_syn_tok = ""
    sem_ents: List[float] = []

    vocab_sz = int(all_logits.shape[-1]) if all_logits.ndim == 2 and all_logits.numel() > 0 else 1

    for pos in range(lo, hi):
        raw_tok = decoded_tokens[pos] if pos < len(decoded_tokens) else ""
        is_ws = (raw_tok.strip() == "")
        is_syn = False if is_ws else classify_action_token_is_structural(raw_tok, has_json_enclosure=has_json)

        if pos >= 1 and vocab_sz > 1:
            row_logits = all_logits[pos - 1].float()
            log_probs = F.log_softmax(row_logits, dim=-1)
            probs = log_probs.exp()
            tid = max(0, min(int(token_ids[pos]), vocab_sz - 1))
            nll_b = float(-log_probs[tid].item() * inv_ln2)
            ent_b = float(-(probs * log_probs).sum().item() * inv_ln2)
        else:
            nll_b = 0.0
            ent_b = 0.0

        is_syntax_list.append(is_syn)
        nll_list.append(nll_b)
        ent_list.append(ent_b)

        if is_ws:
            ws_count += 1
        elif is_syn:
            syntax_count += 1
            syntax_nll += nll_b
            if ent_b >= peak_syn_ent:
                peak_syn_ent = ent_b
                peak_syn_tok = raw_tok
        else:
            semantic_count += 1
            semantic_nll += nll_b
            sem_ents.append(ent_b)

    non_ws = max(1, syntax_count + semantic_count)
    tot_nll = syntax_nll + semantic_nll
    syn_tok_pct = 100.0 * float(syntax_count) / float(non_ws) if (syntax_count + semantic_count) > 0 else 0.0
    syn_nll_pct = 100.0 * syntax_nll / max(tot_nll, 1e-6) if tot_nll > 0.0 else 0.0
    mean_sem_ent = float(sum(sem_ents) / len(sem_ents)) if sem_ents else 0.0

    flagged = False
    if non_ws >= min_toks:
        if syn_tok_pct >= tok_pct_warn or syn_nll_pct >= nll_pct_warn:
            flagged = True
        elif syn_tok_pct >= 20.0 and peak_syn_ent >= ent_warn:
            flagged = True

    return SpanMotorTaxMetrics(
        span_id=span_id,
        label=label,
        kind=kind,
        tok_lo=lo,
        tok_hi=hi,
        num_tokens=n_toks,
        syntax_tokens=syntax_count,
        semantic_tokens=semantic_count,
        whitespace_tokens=ws_count,
        syntax_token_pct=syn_tok_pct,
        total_nll_bits=tot_nll,
        syntax_nll_bits=syntax_nll,
        semantic_nll_bits=semantic_nll,
        syntax_nll_bits_pct=syn_nll_pct,
        peak_syntax_entropy_bits=peak_syn_ent,
        peak_syntax_token=peak_syn_tok,
        mean_semantic_entropy_bits=mean_sem_ent,
        token_is_syntax=is_syntax_list,
        token_nll_bits=nll_list,
        token_entropy_bits=ent_list,
        flagged_motor_tax=flagged,
    )
