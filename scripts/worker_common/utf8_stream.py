"""Incremental byte-level BPE UTF-8 stream decoder handling multi-token UTF-8 sequences cleanly."""
from __future__ import annotations

import codecs


class IncrementalUtf8Decoder:
    """Stateful incremental UTF-8 decoder over BPE byte pieces (compatible with `codecs.IncrementalDecoder`)."""

    def __init__(self) -> None:
        self._pending = bytearray()

    def push_token_bytes(self, raw_bytes: bytes, *, final: bool = False) -> str:
        if raw_bytes:
            self._pending.extend(raw_bytes)
        if not self._pending:
            return ""
        decoded, consumed = codecs.utf_8_decode(bytes(self._pending), "replace", bool(final))
        if consumed:
            del self._pending[:consumed]
        elif final:
            self._pending.clear()
        return decoded

    def decode(self, raw_bytes: bytes, final: bool = False) -> str:
        return self.push_token_bytes(raw_bytes, final=final)

    def getstate(self) -> tuple[bytes, int]:
        return (bytes(self._pending), 0)

    def setstate(self, state: tuple[bytes, ...]) -> None:
        self._pending.clear()
        if state and state[0]:
            self._pending.extend(state[0])

    def clone(self) -> IncrementalUtf8Decoder:
        out = IncrementalUtf8Decoder()
        out._pending.extend(self._pending)
        return out

    def reset(self) -> None:
        self._pending.clear()
