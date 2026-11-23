"""Incremental byte-level BPE UTF-8 stream decoder handling multi-token UTF-8 sequences cleanly."""
from __future__ import annotations


class IncrementalUtf8Decoder:
    """Stateful incremental UTF-8 decoder over BPE byte pieces."""

    def __init__(self) -> None:
        self._pending = bytearray()

    def push_token_bytes(self, raw_bytes: bytes, *, final: bool = False) -> str:
        raise NotImplementedError("@scaffold: Station 4")

    def reset(self) -> None:
        self._pending.clear()
