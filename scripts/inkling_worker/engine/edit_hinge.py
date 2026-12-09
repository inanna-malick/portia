"""Deterministic `H = 0` streaming JSON `"new_string"` entry-hinge lexer for `ExoPayload:edit`.

Routes `edit` JSON tool payloads (`<|content_invoke_tool_json|>{...}`) across three physical banks
without mutating logical `PenSpanRecord` or `session_token_banks` provenance:
1. `EditHingePhase.BEFORE_NEW_STRING` (`file_path`/`path`, `old_string`, keys/delimiters) -> `"Base"`
2. `EditHingePhase.NEW_STRING_HINGE` (first `10` value tokens inside `"new_string"`) -> `"ExoPayload:edit"`
3. `EditHingePhase.NEW_STRING_BODY` (value tokens `10+`, closing quote, trailing fields/braces) -> `"Base"`
"""
from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from typing import Any

from worker_common.banks import BASE_BANK

EDIT_PAYLOAD_BANK: str = "ExoPayload:edit"
NEW_STRING_HINGE_MAX_TOKENS: int = 10

_JSON_WS_BYTES: frozenset[int] = frozenset((0x20, 0x09, 0x0A, 0x0D))
_HEX_BYTES: frozenset[int] = frozenset(b"0123456789abcdefABCDEF")
_SIMPLE_KEY_ESCAPES: dict[int, str] = {
    ord('"'): '"',
    ord("\\"): "\\",
    ord("/"): "/",
    ord("b"): "\x08",
    ord("f"): "\x0c",
    ord("n"): "\n",
    ord("r"): "\r",
    ord("t"): "\t",
}


class EditHingePhase(str, Enum):
    BEFORE_NEW_STRING = "before_new_string"
    NEW_STRING_HINGE = "new_string_hinge"
    NEW_STRING_BODY = "new_string_body"


class _JsonKeyUnescaper:
    __slots__ = ("_mode", "_digits", "_acc")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._mode: str = "idle"
        self._digits: int = 0
        self._acc: int = 0

    @property
    def is_idle(self) -> bool:
        return self._mode == "idle"

    def step_byte(self, b: int) -> tuple[bool, str | None]:
        if self._mode == "idle":
            if b == 0x5C:  # '\\'
                self._mode = "esc"
                return True, None
            if b < 0x20:
                return False, None
            if b >= 0x80:
                return True, "\ufffd"
            return True, chr(b)

        if self._mode == "esc":
            if b in _SIMPLE_KEY_ESCAPES:
                self._mode = "idle"
                return True, _SIMPLE_KEY_ESCAPES[b]
            if b == ord("u"):
                self._mode = "unicode"
                self._digits = 0
                self._acc = 0
                return True, None
            return False, None

        if self._mode == "unicode":
            if b not in _HEX_BYTES:
                return False, None
            self._acc = (self._acc << 4) | int(chr(b), 16)
            self._digits += 1
            if self._digits < 4:
                return True, None
            code = self._acc
            self._mode = "idle"
            return True, ("\ufffd" if 0xD800 <= code <= 0xDFFF else chr(code))

        return False, None


class EditNewStringHingeTracker:
    """Streaming byte-level JSON lexer tracking `"new_string"` value tokens across BPE boundaries.

    Matches `"new_string"` at top-level object depth `1` (unwrapped `{"file_path": ..., "old_string": ...,
    "new_string": ...}`) and at object depth `2` inside top-level `"args"` / `"arguments"` envelopes
    (`{"name": "edit", "args": {"path": ..., "old_string": ..., "new_string": ...}}`), handling `\\"`
    and `\\\\` escapes across arbitrary BPE token splits so `"\\"new_string\\""` inside `old_string`
    or nested data never false-triggers.
    """

    __slots__ = (
        "_max_hinge_tokens",
        "_lex_state",
        "_depth",
        "_args_depth",
        "_key_buf",
        "_key_esc",
        "_pending_val_kind",
        "_in_escape",
        "_skip_kind",
        "_skip_nest",
        "_skip_in_str",
        "_skip_esc",
        "_new_string_val_toks",
        "_phase",
    )

    def __init__(self, *, max_hinge_tokens: int = NEW_STRING_HINGE_MAX_TOKENS) -> None:
        self._max_hinge_tokens: int = max(0, int(max_hinge_tokens))
        self._key_buf: list[str] = []
        self._key_esc = _JsonKeyUnescaper()
        self.reset()

    def reset(self) -> None:
        self._lex_state: str = "expect_top_open"
        self._depth: int = 0
        self._args_depth: int = 0
        self._key_buf.clear()
        self._key_esc.reset()
        self._pending_val_kind: str = "other"
        self._in_escape: bool = False
        self._skip_kind: str = "none"
        self._skip_nest: int = 0
        self._skip_in_str: bool = False
        self._skip_esc: bool = False
        self._new_string_val_toks: int = 0
        self._phase: EditHingePhase = EditHingePhase.BEFORE_NEW_STRING

    @property
    def phase(self) -> EditHingePhase:
        return self._phase

    @property
    def new_string_val_tokens(self) -> int:
        return self._new_string_val_toks

    def _reset_skip_val(self) -> None:
        self._skip_kind = "none"
        self._skip_nest = 0
        self._skip_in_str = False
        self._skip_esc = False

    def _close_object_level(self) -> None:
        if self._depth == self._args_depth:
            self._args_depth = 0
        self._depth -= 1
        self._lex_state = "done" if self._depth <= 0 else "obj_comma_or_close"

    def _step_skip_val_byte(self, b: int) -> None:
        kind = self._skip_kind
        if kind == "none":
            if b in _JSON_WS_BYTES:
                return
            if b == 0x22:  # '"'
                self._skip_kind = "string"
                self._skip_esc = False
            elif b in (0x7B, 0x5B):  # '{' or '['
                self._skip_kind = "compound"
                self._skip_nest = 1
                self._skip_in_str = False
                self._skip_esc = False
            elif b in (0x2C, 0x7D, 0x5D):
                self._lex_state = "failed"
            else:
                self._skip_kind = "primitive"
            return

        if kind == "string":
            if self._skip_esc:
                self._skip_esc = False
            elif b == 0x5C:  # '\\'
                self._skip_esc = True
            elif b == 0x22:  # '"'
                self._lex_state = "obj_comma_or_close"
            return

        if kind == "compound":
            if self._skip_in_str:
                if self._skip_esc:
                    self._skip_esc = False
                elif b == 0x5C:
                    self._skip_esc = True
                elif b == 0x22:
                    self._skip_in_str = False
                return
            if b == 0x22:
                self._skip_in_str = True
                self._skip_esc = False
            elif b in (0x7B, 0x5B):
                self._skip_nest += 1
            elif b in (0x7D, 0x5D):
                self._skip_nest -= 1
                if self._skip_nest <= 0:
                    self._lex_state = "obj_comma_or_close"
                return
            return

        if kind == "primitive":
            if b in _JSON_WS_BYTES:
                self._lex_state = "obj_comma_or_close"
            elif b == 0x2C:  # ','
                self._lex_state = "obj_key_or_close"
            elif b == 0x7D:  # '}'
                self._close_object_level()
            return

    def _step_byte(self, b: int) -> bool:
        """Advance 1 byte; return `True` iff `b` is a value byte inside `"new_string"`."""
        st = self._lex_state
        if st in ("after_new_string", "done", "failed"):
            return False

        if st == "in_new_string_val":
            if self._in_escape:
                self._in_escape = False
                return True
            if b == 0x5C:  # '\\'
                self._in_escape = True
                return True
            if b == 0x22:  # unescaped closing '"'
                self._lex_state = "after_new_string"
                return False
            return True

        if st == "skip_val":
            self._step_skip_val_byte(b)
            return False

        if st == "expect_top_open":
            if b in _JSON_WS_BYTES:
                return False
            if b == 0x7B:  # '{'
                self._depth = 1
                self._args_depth = 0
                self._lex_state = "obj_key_or_close"
            else:
                self._lex_state = "failed"
            return False

        if st == "obj_key_or_close":
            if b in _JSON_WS_BYTES:
                return False
            if b == 0x7D:  # '}'
                self._close_object_level()
            elif b == 0x22:  # '"'
                self._key_buf.clear()
                self._key_esc.reset()
                self._lex_state = "in_key"
            else:
                self._lex_state = "failed"
            return False

        if st == "in_key":
            if self._key_esc.is_idle and b == 0x22:
                key = "".join(self._key_buf)
                if self._depth == 1 and key in ("args", "arguments"):
                    self._pending_val_kind = "args_wrapper"
                elif (self._depth == 1 or self._depth == self._args_depth) and key == "new_string":
                    self._pending_val_kind = "new_string"
                else:
                    self._pending_val_kind = "other"
                self._lex_state = "expect_colon"
                return False
            ok, ch = self._key_esc.step_byte(b)
            if not ok:
                self._lex_state = "failed"
            elif ch is not None:
                self._key_buf.append(ch)
            return False

        if st == "expect_colon":
            if b in _JSON_WS_BYTES:
                return False
            if b == 0x3A:  # ':'
                if self._pending_val_kind == "new_string":
                    self._lex_state = "expect_new_string_val"
                elif self._pending_val_kind == "args_wrapper":
                    self._lex_state = "expect_args_val"
                else:
                    self._reset_skip_val()
                    self._lex_state = "skip_val"
            else:
                self._lex_state = "failed"
            return False

        if st == "expect_args_val":
            if b in _JSON_WS_BYTES:
                return False
            if b == 0x7B:  # '{'
                self._depth = 2
                self._args_depth = 2
                self._lex_state = "obj_key_or_close"
            else:
                self._reset_skip_val()
                self._lex_state = "skip_val"
                self._step_skip_val_byte(b)
            return False

        if st == "expect_new_string_val":
            if b in _JSON_WS_BYTES:
                return False
            if b == 0x22:  # opening '"' of "new_string" value
                self._in_escape = False
                self._lex_state = "in_new_string_val"
            else:
                self._reset_skip_val()
                self._lex_state = "skip_val"
                self._step_skip_val_byte(b)
            return False

        if st == "obj_comma_or_close":
            if b in _JSON_WS_BYTES:
                return False
            if b == 0x2C:  # ','
                self._lex_state = "obj_key_or_close"
            elif b == 0x7D:  # '}'
                self._close_object_level()
            else:
                self._lex_state = "failed"
            return False

        return False

    def step_token_bytes(self, raw_bytes: bytes) -> str:
        """Consume one BPE token's UTF-8 bytes and return `"Base"` or `"ExoPayload:edit"`."""
        saw_val_byte = False
        for b in raw_bytes:
            if self._step_byte(b):
                saw_val_byte = True

        if saw_val_byte:
            val_idx = self._new_string_val_toks
            self._new_string_val_toks = val_idx + 1
            if val_idx < self._max_hinge_tokens:
                self._phase = EditHingePhase.NEW_STRING_HINGE
                return EDIT_PAYLOAD_BANK
            self._phase = EditHingePhase.NEW_STRING_BODY
            return BASE_BANK

        if self._lex_state == "after_new_string" or self._new_string_val_toks >= self._max_hinge_tokens:
            if self._new_string_val_toks > 0 or self._lex_state == "after_new_string":
                self._phase = EditHingePhase.NEW_STRING_BODY
        return BASE_BANK

    def classify_token_bytes_stream(self, token_bytes_seq: Iterable[bytes]) -> list[str]:
        """Classify a sequence of BPE token byte slices into per-token physical banks."""
        return [self.step_token_bytes(raw) for raw in token_bytes_seq]


def _tokens_open_json_object(engine: Any, ids: list[int]) -> bool:
    nat_limit = int(getattr(engine, "natural_vocab_limit", 199_998))
    for tid in ids:
        t_i = int(tid)
        if not (0 <= t_i < nat_limit):
            return False
        for b in engine._raw_token_bytes(t_i):
            if b in _JSON_WS_BYTES:
                continue
            return b == 0x7B  # '{'
    return False


def maybe_forward_edit_hinge_tokens(
    engine: Any,
    slot: Any,
    eff_slot_id: str,
    eff_sb: Any,
    resolved_bank: str,
    ids: list[int],
    *,
    tok_invoke_tool_json: int,
    record_tokens: bool,
    capture_sites: Any,
    capture_layers: Any,
    capture_residual: bool,
    active_thinking: bool,
    deflator: Any,
    deflator_last_token_only: bool,
    observe_passive_v41: bool,
    clause_token_spans: Any,
    clause_mass_acc: Any,
    anchor_site_steps: Any,
    anchor_out: Any,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]] | None:
    """Segment `<|content_invoke_tool_json|>` / JSON `"ExoPayload:edit"` forwards across the 10-token hinge.

    Returns `None` when `resolved_bank != "ExoPayload:edit"` or when forwarding raw non-JSON synthetic
    tokens (preserving low-level unit tests), and otherwise replays contiguous `(phys_bank, sub_ids)` runs
    while recording logical `"ExoPayload:edit"` in `slot.session_token_banks`.
    """
    if resolved_bank != EDIT_PAYLOAD_BANK:
        slot.active_edit_hinge = None
        return None

    cur_seq_len = len(slot.session_token_ids)
    state_pair = getattr(slot, "active_edit_hinge", None)
    tracker: EditNewStringHingeTracker | None = None
    if isinstance(state_pair, tuple) and len(state_pair) == 2 and state_pair[1] == cur_seq_len:
        tracker = state_pair[0]

    if tracker is None:
        prev_tid = int(slot.session_token_ids[-1]) if cur_seq_len > 0 else None
        if prev_tid != int(tok_invoke_tool_json) and not _tokens_open_json_object(engine, ids):
            slot.active_edit_hinge = None
            return None
        tracker = EditNewStringHingeTracker()

    runs: list[tuple[str, list[int]]] = []
    for tid in ids:
        t_i = int(tid)
        phys_b = eff_sb.resolve_bank_key(tracker.step_token_bytes(engine._raw_token_bytes(t_i)))
        if runs and runs[-1][0] == phys_b:
            runs[-1][1].append(t_i)
        else:
            runs.append((phys_b, [t_i]))

    last_cs: dict[str, dict[str, list[float]]] = {}
    last_cl: dict[str, dict[str, list[float]]] = {}
    for r_idx, (phys_bank, run_ids) in enumerate(runs):
        is_last = r_idx == len(runs) - 1
        cs, cl = engine._forward_tokens(
            phys_bank,
            run_ids,
            slot=slot,
            slot_id=eff_slot_id,
            sidecar_bank=eff_sb,
            record_tokens=record_tokens,
            capture_sites=capture_sites if is_last else None,
            capture_layers=capture_layers if is_last else None,
            capture_residual=capture_residual,
            active_thinking=active_thinking,
            deflator=deflator if (not deflator_last_token_only or is_last) else None,
            deflator_last_token_only=deflator_last_token_only,
            observe_passive_v41=observe_passive_v41 if is_last else False,
            clause_token_spans=clause_token_spans,
            clause_mass_acc=clause_mass_acc,
            anchor_site_steps=anchor_site_steps if is_last else None,
            anchor_out=anchor_out if is_last else None,
            _bypass_edit_hinge=True,
            _logical_record_bank=resolved_bank,
        )
        if is_last:
            last_cs, last_cl = cs, cl

    engine.active_bank = resolved_bank
    slot.active_edit_hinge = (tracker, len(slot.session_token_ids))
    return last_cs, last_cl
