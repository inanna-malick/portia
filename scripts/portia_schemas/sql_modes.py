"""Typed SQL modes and the Qwen router's single-token wire labels."""
from __future__ import annotations


MODE_WIRE = {
    "Probe": "Probe",
    "Read": "Read",
    "Ask": "Ask",
    "Write": "Write",
    "Result": "Result",
    "Abstain": "Hold",
}
SQL_MODES = tuple(MODE_WIRE)
MODE_FROM_WIRE = {label: mode for mode, label in MODE_WIRE.items()}
MODE_LABEL_PATTERN = "|".join(MODE_FROM_WIRE)

MODE_TOKEN_IDS_QWEN35 = dict(zip(SQL_MODES, (74636, 4310, 19814, 9357, 5536, 22041), strict=True))
MODE_TOKEN_IDS_QWEN3 = dict(zip(SQL_MODES, (77278, 4457, 20437, 9645, 5714, 22749), strict=True))


def mode_token_piece(mode: str) -> str:
    return " " + MODE_WIRE[mode]


def _mode_header_ids(tokenizer, mode: str, vocab_len: int) -> list[int] | None:
    def encode(text):
        result = tokenizer.encode(text, add_special_tokens=False)
        return getattr(result, "ids", result)

    piece = mode_token_piece(mode)
    label = encode(piece)
    bracket = encode("]")
    ids = label + bracket
    if (len(label) != 1 or len(bracket) != 1 or not all(0 <= tid < vocab_len for tid in ids)
            or encode(piece + "]") != ids
            or tokenizer.decode(label) != piece or tokenizer.decode(bracket) != "]"
            or tokenizer.decode(ids) != piece + "]"):
        return None
    return ids


def require_mode_header_ids(tokenizer, mode: str, vocab_len: int) -> list[int]:
    ids = _mode_header_ids(tokenizer, mode, vocab_len)
    if ids is None:
        raise ValueError(f"{mode}: expected exact mode piece {mode_token_piece(mode)!r} and standalone bracket")
    return ids


def require_mode_token_id(tokenizer, mode: str, vocab_len: int) -> int:
    return require_mode_header_ids(tokenizer, mode, vocab_len)[0]


def resolve_mode_token_ids(tokenizer, vocab_len: int, *, require_all: bool = False) -> dict[str, int]:
    """Read exact checkpoint mode IDs, allowing partial readouts for non-SQL probes."""
    if require_all:
        return {mode: require_mode_token_id(tokenizer, mode, vocab_len) for mode in SQL_MODES}
    return {mode: ids[0] for mode in SQL_MODES
            if (ids := _mode_header_ids(tokenizer, mode, vocab_len)) is not None}
