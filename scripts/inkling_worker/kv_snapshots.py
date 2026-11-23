"""Exact `TurnBoundarySnapshotStore` (`record_past = False`, `visit_to_cache_idx` mapping, `ADR-08`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class TurnBoundarySnapshot:
    """Saved KV lengths, `40` SWA ring buffers, and `192` bounded `ShortConv` states (`~5.1 MB`)."""

    snapshot_id: str
    seq_len: int
    swa_rings: Any
    conv_states: Any


class TurnBoundarySnapshotStore:
    """Per-slot store of exact `TurnBoundarySnapshot` handles (`0` approximate splice math, `ADR-08`)."""

    def __init__(self, max_snapshots: int = 32) -> None:
        self.max_snapshots = max_snapshots
        self._snapshots: dict[str, TurnBoundarySnapshot] = {}

    def save_snapshot(self, snapshot_id: str, cache_state: Any) -> TurnBoundarySnapshot:
        raise NotImplementedError("@scaffold: Station 4")

    def restore_snapshot(self, snapshot_id: str, cache_state: Any) -> int:
        raise NotImplementedError("@scaffold: Station 4")
