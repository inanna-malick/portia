"""Incremental byte-level BPE UTF-8 stream decoder handling multi-token UTF-8 sequences cleanly."""
from __future__ import annotations

import codecs

_BaseUtf8Decoder = codecs.getincrementaldecoder("utf-8")


class IncrementalUtf8Decoder(_BaseUtf8Decoder):  # type: ignore[valid-type,misc]
    """Stateful incremental UTF-8 decoder over BPE byte pieces."""

    _pending = property(lambda self: self.buffer)

    def __init__(self, errors: str = "replace") -> None:
        super().__init__(errors)

    def push_token_bytes(self, raw_bytes: bytes, final: bool = False) -> str:
        return self.decode(raw_bytes, bool(final))

    def flush(self) -> str:
        return self.decode(b"", True)

    def clone(self) -> IncrementalUtf8Decoder:
        out = IncrementalUtf8Decoder(self.errors)
        out.setstate(self.getstate())
        return out
