"""Resolve live cartridge banks for exclusive per-position SwiGLU routing."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from worker_common.banks import stage_qwen_mlp_slot_entries
from worker_common.qwen_mlp import (
    ProjectionRows, SlotProjection, StaticBankRouting, physical_bank_projections,
)


@contextmanager
def _physical_mux(engine, layers, banks, route):
    if getattr(engine, "_in_mux_scope", False):
        raise RuntimeError("Nested mux_scope is forbidden; detach outer mux_scope first")
    def poison(exc):
        engine._worker_poisoned = True
        engine._worker_poison_reason = str(exc)

    engine._in_mux_scope = True
    try:
        engine._mount_bank("Base")
        bank_specs = defaultdict(list)
        for index, bank in enumerate(banks):
            if bank == "Base":
                continue
            layer_map = engine.cartridges.get(bank, {})
            for layer, entries in layer_map.items():
                lid = int(layer)
                if not 0 <= lid < len(layers):
                    raise ValueError(f"physical bank {bank!r} layer {lid} out of bounds")
                mlp = layers[lid].mlp
                slots = [
                    SlotProjection(slice(lo, hi), ProjectionRows(gate, up, down))
                    for lo, hi, gate, up, down in stage_qwen_mlp_slot_entries(
                        mlp, entries, torch_mod=engine.torch, cache_in_dict=True,
                    )
                ]
                if slots:
                    bank_specs[lid].append((index, slots))
        with physical_bank_projections(layers, bank_specs, route, on_restore_error=poison):
            yield
    finally:
        engine._in_mux_scope = False


def _mount_rows(engine, backbone, bank_rows, width, cleanup):
    banks = list(dict.fromkeys(bank for row in bank_rows for bank in row))
    if len(banks) == 1:
        engine._mount_bank(banks[0])
        return
    indices = {bank: index for index, bank in enumerate(banks)}
    ids = torch.full((len(bank_rows), width), -1, dtype=torch.int32, device="cpu")
    for row, bank_row in enumerate(bank_rows):
        for col, bank in enumerate(bank_row):
            ids[row, col] = indices[bank]
    cleanup.enter_context(_physical_mux(engine, backbone.layers, banks, StaticBankRouting(ids)))


def mount_position_banks(
    engine: Any, backbone: Any, bank_rows: Sequence[Sequence[str]], width: int, cleanup: ExitStack,
    decode_banks: Sequence[str] = (),
):
    if not decode_banks:
        _mount_rows(engine, backbone, bank_rows, width, cleanup)
        return

    decode_rows = [(bank,) for bank in decode_banks]
    if not width:
        _mount_rows(engine, backbone, decode_rows, 1, cleanup)
        return
    if len(set(decode_banks)) == 1 and all(bank == decode_banks[0] for row in bank_rows for bank in row):
        engine._mount_bank(decode_banks[0])
        return

    # Preparation and decode may have different shapes and bank membership.
    # Detach the prep mux before entering the fixed decode bank or lane mux.
    prep = cleanup.enter_context(ExitStack())
    _mount_rows(engine, backbone, bank_rows, width, prep)

    def start_decode():
        prep.close()
        _mount_rows(engine, backbone, decode_rows, 1, cleanup)

    return start_decode
