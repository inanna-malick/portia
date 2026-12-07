"""Streaming byte-level JSON + shell prefix scanner for `ExoWireProfile::TmlNativeBash`.

Pinpoints `command_head` (first non-whitespace command token after opening `"command":"`) and
`subcommand_head` (first non-whitespace `<actual_cmd>` token after leading `cd <non-meta-arg> && `
or `cd <non-meta-arg> ; `) with `1:1` parity to `portia_core::exo::TmlBashCommandAnchorScanner`
and `0` regex hacks.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .utf8_stream import IncrementalUtf8Decoder

_JSON_WS = frozenset((" ", "\t", "\n", "\r"))
_SHELL_WS = frozenset((" ", "\t", "\n", "\r"))
_HORIZ_WS = frozenset((" ", "\t"))
_UNQUOTED_SHELL_META = frozenset(
    ("|", "&", ";", "<", ">", "(", ")", "$", "`", "*", "?", "[", "]", "{", "}", "!", "\n", "\r")
)
_INVALID_SUBCMD_LEAD = frozenset((";", "&", "|", ")", "\n", "\r"))
_SIMPLE_JSON_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\x08",
    "f": "\x0c",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


@dataclass(frozen=True, slots=True)
class TmlBashCommandTokenHit:
    token_index: int
    byte_offset: int


@dataclass(frozen=True, slots=True)
class TmlBashCommandLoci:
    command_head: TmlBashCommandTokenHit | None = None
    subcommand_head: TmlBashCommandTokenHit | None = None


class _JsonStringUnescaper:
    __slots__ = ("_mode", "_digits", "_acc", "_high_surrogate")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._mode: str = "none"
        self._digits: int = 0
        self._acc: int = 0
        self._high_surrogate: int | None = None

    @property
    def is_idle(self) -> bool:
        return self._mode == "none"

    def step(self, ch: str) -> tuple[bool, str | None]:
        """Return `(ok, unescaped_char_or_none)`."""
        if self._mode == "none":
            if ch == "\\":
                self._mode = "backslash"
                return True, None
            if ord(ch) < 0x20:
                return False, None
            return True, ch

        if self._mode == "backslash":
            if ch in _SIMPLE_JSON_ESCAPES:
                self._mode = "none"
                return True, _SIMPLE_JSON_ESCAPES[ch]
            if ch == "u":
                self._mode = "unicode"
                self._digits = 0
                self._acc = 0
                self._high_surrogate = None
                return True, None
            return False, None

        if self._mode == "unicode":
            if ch not in "0123456789abcdefABCDEF":
                return False, None
            self._acc = (self._acc << 4) | int(ch, 16)
            self._digits += 1
            if self._digits < 4:
                return True, None
            code = self._acc
            if self._high_surrogate is not None:
                high = self._high_surrogate
                self.reset()
                if not (0xDC00 <= code <= 0xDFFF):
                    return False, None
                scalar = 0x10000 + ((high - 0xD800) << 10) + (code - 0xDC00)
                return True, chr(scalar)
            if 0xD800 <= code <= 0xDBFF:
                self._high_surrogate = code
                self._mode = "surr_slash"
                return True, None
            if 0xDC00 <= code <= 0xDFFF:
                self.reset()
                return False, None
            self.reset()
            return True, chr(code)

        if self._mode == "surr_slash":
            if ch != "\\":
                return False, None
            self._mode = "surr_u"
            return True, None

        if self._mode == "surr_u":
            if ch != "u":
                return False, None
            self._mode = "unicode"
            self._digits = 0
            self._acc = 0
            return True, None

        return False, None


class TmlBashCommandAnchorScanner:
    """Incremental byte-streaming JSON + shell prefix scanner for `TmlNativeBash` payloads."""

    __slots__ = (
        "_utf8",
        "_esc",
        "_json_phase",
        "_depth",
        "_in_args",
        "_key_buf",
        "_is_args_key",
        "_is_cmd_key",
        "_skip_started",
        "_skip_nest",
        "_skip_in_str",
        "_skip_esc",
        "_shell_phase",
        "_quote_non_empty",
        "_quote_esc",
        "_command_head",
        "_subcommand_head",
        "_token_count",
        "_total_bytes",
    )

    def __init__(self) -> None:
        self._utf8 = IncrementalUtf8Decoder()
        self._esc = _JsonStringUnescaper()
        self._json_phase: str = "expect_top_open"
        self._depth: int = 0
        self._in_args: bool = False
        self._key_buf: list[str] = []
        self._is_args_key: bool = False
        self._is_cmd_key: bool = False
        self._skip_started: bool = False
        self._skip_nest: int = 0
        self._skip_in_str: bool = False
        self._skip_esc: bool = False
        self._shell_phase: str = "awaiting_command_head"
        self._quote_non_empty: bool = False
        self._quote_esc: bool = False
        self._command_head: TmlBashCommandTokenHit | None = None
        self._subcommand_head: TmlBashCommandTokenHit | None = None
        self._token_count: int = 0
        self._total_bytes: int = 0

    def loci(self) -> TmlBashCommandLoci:
        return TmlBashCommandLoci(
            command_head=self._command_head,
            subcommand_head=self._subcommand_head,
        )

    @property
    def is_finished(self) -> bool:
        return self._json_phase in ("done", "failed")

    def push_token_bytes(self, raw_bytes: bytes) -> tuple[bool, bool]:
        tok_idx = self._token_count
        tok_byte_offset = self._total_bytes
        self._token_count += 1
        self._total_bytes += len(raw_bytes)
        prev_cmd = self._command_head is not None
        prev_sub = self._subcommand_head is not None

        if not self.is_finished and raw_bytes:
            piece = self._utf8.push_token_bytes(raw_bytes, final=False)
            for ch in piece:
                if self.is_finished:
                    break
                self._step_json_char(ch, tok_idx, tok_byte_offset)

        return (
            (not prev_cmd) and (self._command_head is not None),
            (not prev_sub) and (self._subcommand_head is not None),
        )

    def wants_live_cursor_capture(self, want_cmd: bool, want_subcmd: bool) -> bool:
        need_cmd = want_cmd and (self._command_head is None)
        need_sub = want_subcmd and (self._subcommand_head is None)
        if not need_cmd and not need_sub:
            return False
        if self._json_phase == "obj_expect_colon":
            return self._is_cmd_key and need_cmd
        if self._json_phase == "expect_command_quote":
            return need_cmd
        if self._json_phase == "in_command_string":
            return (need_cmd and self._shell_phase == "awaiting_command_head") or (
                need_sub and self._shell_phase != "done"
            )
        return False

    def _step_json_char(self, ch: str, tok_idx: int, tok_byte_offset: int) -> None:
        ph = self._json_phase
        if ph == "expect_top_open":
            if ch in _JSON_WS:
                return
            if ch == "{":
                self._depth = 1
                self._in_args = False
                self._json_phase = "obj_expect_key_or_close"
            else:
                self._json_phase = "failed"
            return

        if ph == "obj_expect_key_or_close":
            if ch in _JSON_WS:
                return
            if ch == "}":
                if self._depth <= 1:
                    self._json_phase = "done"
                else:
                    self._depth -= 1
                    self._in_args = False
                    self._json_phase = "obj_expect_comma_or_close"
            elif ch == '"':
                self._key_buf.clear()
                self._esc.reset()
                self._json_phase = "in_key_string"
            else:
                self._json_phase = "failed"
            return

        if ph == "in_key_string":
            if self._esc.is_idle and ch == '"':
                key = "".join(self._key_buf)
                self._is_args_key = self._depth == 1 and key == "args"
                self._is_cmd_key = self._depth == 2 and self._in_args and key == "command"
                self._json_phase = "obj_expect_colon"
                return
            ok, dec = self._esc.step(ch)
            if not ok:
                self._json_phase = "failed"
            elif dec is not None and len(self._key_buf) < 32:
                self._key_buf.append(dec)
            return

        if ph == "obj_expect_colon":
            if ch in _JSON_WS:
                return
            if ch != ":":
                self._json_phase = "failed"
                return
            if self._is_cmd_key:
                self._json_phase = "expect_command_quote"
            elif self._is_args_key:
                self._json_phase = "expect_args_open"
            else:
                self._skip_started = False
                self._skip_nest = 0
                self._skip_in_str = False
                self._skip_esc = False
                self._json_phase = "skip_arbitrary_value"
            return

        if ph == "expect_args_open":
            if ch in _JSON_WS:
                return
            if ch == "{":
                self._depth = 2
                self._in_args = True
                self._json_phase = "obj_expect_key_or_close"
            else:
                self._json_phase = "failed"
            return

        if ph == "expect_command_quote":
            if ch in _JSON_WS:
                return
            if ch == '"':
                self._esc.reset()
                self._json_phase = "in_command_string"
            else:
                self._json_phase = "failed"
            return

        if ph == "in_command_string":
            if self._esc.is_idle and ch == '"':
                self._shell_phase = "done"
                self._json_phase = "done"
                return
            ok, dec = self._esc.step(ch)
            if not ok:
                self._json_phase = "failed"
                return
            if dec is not None:
                self._step_shell_char(dec, tok_idx, tok_byte_offset)
                if self._shell_phase == "done":
                    self._json_phase = "done"
            return

        if ph == "skip_arbitrary_value":
            if not self._skip_started and ch in _JSON_WS:
                return
            self._skip_started = True
            if self._skip_in_str:
                if self._skip_esc:
                    self._skip_esc = False
                elif ch == "\\":
                    self._skip_esc = True
                elif ch == '"':
                    self._skip_in_str = False
                    if self._skip_nest == 0:
                        self._json_phase = "obj_expect_comma_or_close"
                return
            if ch == '"':
                self._skip_in_str = True
                self._skip_esc = False
            elif ch in ("{", "["):
                self._skip_nest += 1
            elif ch in ("}", "]"):
                if self._skip_nest == 0:
                    if ch == "}":
                        if self._depth <= 1:
                            self._json_phase = "done"
                        else:
                            self._depth -= 1
                            self._in_args = False
                            self._json_phase = "obj_expect_comma_or_close"
                    else:
                        self._json_phase = "failed"
                else:
                    self._skip_nest -= 1
                    if self._skip_nest == 0:
                        self._json_phase = "obj_expect_comma_or_close"
            elif self._skip_nest == 0 and ch == ",":
                self._json_phase = "obj_expect_key_or_close"
            return

        if ph == "obj_expect_comma_or_close":
            if ch in _JSON_WS:
                return
            if ch == ",":
                self._json_phase = "obj_expect_key_or_close"
            elif ch == "}":
                if self._depth <= 1:
                    self._json_phase = "done"
                else:
                    self._depth -= 1
                    self._in_args = False
            else:
                self._json_phase = "failed"

    def _step_shell_char(self, ch: str, tok_idx: int, tok_byte_offset: int) -> None:
        sp = self._shell_phase
        if sp == "awaiting_command_head":
            if ch in _SHELL_WS:
                return
            self._command_head = TmlBashCommandTokenHit(
                token_index=tok_idx,
                byte_offset=tok_byte_offset,
            )
            self._shell_phase = "saw_c" if ch == "c" else "done"
            return

        if sp == "saw_c":
            self._shell_phase = "saw_cd" if ch == "d" else "done"
            return

        if sp == "saw_cd":
            self._shell_phase = "expect_cd_arg" if ch in _HORIZ_WS else "done"
            return

        if sp == "expect_cd_arg":
            if ch in _HORIZ_WS:
                return
            if ch == "'":
                self._quote_non_empty = False
                self._shell_phase = "cd_single_quote"
            elif ch == '"':
                self._quote_non_empty = False
                self._quote_esc = False
                self._shell_phase = "cd_double_quote"
            elif ch == "\\":
                self._shell_phase = "cd_backslash"
            elif ch == "#" or ch in _UNQUOTED_SHELL_META:
                self._shell_phase = "done"
            else:
                self._shell_phase = "cd_unquoted"
            return

        if sp == "cd_unquoted":
            if ch in _HORIZ_WS:
                self._shell_phase = "after_cd_arg_ws"
            elif ch == ";":
                self._shell_phase = "awaiting_subcommand_head"
            elif ch == "&":
                self._shell_phase = "saw_first_amp"
            elif ch == "'":
                self._quote_non_empty = True
                self._shell_phase = "cd_single_quote"
            elif ch == '"':
                self._quote_non_empty = True
                self._quote_esc = False
                self._shell_phase = "cd_double_quote"
            elif ch == "\\":
                self._shell_phase = "cd_backslash"
            elif ch in _UNQUOTED_SHELL_META:
                self._shell_phase = "done"
            return

        if sp == "cd_backslash":
            self._shell_phase = "done" if ch in ("\n", "\r") else "cd_unquoted"
            return

        if sp == "cd_single_quote":
            if ch == "'":
                self._shell_phase = "cd_unquoted" if self._quote_non_empty else "done"
            elif ch in ("\n", "\r"):
                self._shell_phase = "done"
            else:
                self._quote_non_empty = True
            return

        if sp == "cd_double_quote":
            if self._quote_esc:
                if ch in ("\n", "\r"):
                    self._shell_phase = "done"
                else:
                    self._quote_esc = False
                    self._quote_non_empty = True
            elif ch == "\\":
                self._quote_esc = True
            elif ch == '"':
                self._shell_phase = "cd_unquoted" if self._quote_non_empty else "done"
            elif ch in ("$", "`", "\n", "\r"):
                self._shell_phase = "done"
            else:
                self._quote_non_empty = True
            return

        if sp == "after_cd_arg_ws":
            if ch in _HORIZ_WS:
                return
            if ch == ";":
                self._shell_phase = "awaiting_subcommand_head"
            elif ch == "&":
                self._shell_phase = "saw_first_amp"
            else:
                self._shell_phase = "done"
            return

        if sp == "saw_first_amp":
            self._shell_phase = "awaiting_subcommand_head" if ch == "&" else "done"
            return

        if sp == "awaiting_subcommand_head":
            if ch in _SHELL_WS:
                return
            if ch in _INVALID_SUBCMD_LEAD:
                self._shell_phase = "done"
                return
            if self._command_head is None or self._command_head.token_index < tok_idx:
                self._subcommand_head = TmlBashCommandTokenHit(
                    token_index=tok_idx,
                    byte_offset=tok_byte_offset,
                )
            self._shell_phase = "done"


def scan_tml_bash_command_loci(token_byte_slices: Iterable[bytes]) -> TmlBashCommandLoci:
    """Scan raw payload token byte slices and resolve `(command_head, subcommand_head)` loci."""
    scanner = TmlBashCommandAnchorScanner()
    for chunk in token_byte_slices:
        scanner.push_token_bytes(chunk)
        if scanner.is_finished:
            break
    return scanner.loci()
