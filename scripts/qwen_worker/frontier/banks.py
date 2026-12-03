"""Exclusive per-position routing through the shared batched mux scope."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from typing import Any

import torch

from ..batched_raw import _batched_mux_scope


def mount_position_banks(
    engine: Any, backbone: Any, bank_rows: Sequence[Sequence[str]], width: int, cleanup: ExitStack,
) -> None:
    del backbone
    banks = list(dict.fromkeys(bank for row in bank_rows for bank in row))
    if len(banks) == 1:
        engine._mount_bank(banks[0])
        return
    indices = {bank: index for index, bank in enumerate(banks)}
    ids = torch.full((len(bank_rows), width), -1, dtype=torch.int32, device="cpu")
    for row, bank_row in enumerate(bank_rows):
        for col, bank in enumerate(bank_row):
            ids[row, col] = indices[bank]
    ids = ids.to(engine.device)
    flags = ids.unsqueeze(-1) == torch.arange(len(banks), dtype=ids.dtype, device=engine.device)
    cleanup.enter_context(_batched_mux_scope(engine, banks, [flags], physical=True))
