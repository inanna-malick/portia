"""Canonical `CartridgeBank` and `LoopSiteCoord` (`"22"` / `"17@2"`) wire parsers (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass

INKLING_2_MINI_TOTAL_VISITS: int = 48
INKLING_2_MINI_GLOBAL_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


@dataclass(frozen=True, slots=True)
class LoopSiteKey:
    """Typed `(layer, visit)` coordinate mirroring `portia_core::coords::LoopSiteCoord` (`ADR-03`)."""

    layer: int
    visit: int = 0

    def to_canonical_wire_key(self) -> str:
        if self.visit == 0:
            return str(self.layer)
        return f"{self.layer}@{self.visit}"


def parse_canonical_site_key(raw_key: str) -> LoopSiteKey:
    """Parse `"22"` -> `(22, 0)` or `"17@2"` -> `(17, 2)`, rejecting `"17@0"` fail-closed (`ADR-03`)."""
    raise NotImplementedError("@scaffold: Station 4")


def coord_to_visit_step(coord: LoopSiteKey) -> int:
    """Map `LoopSiteKey(layer, visit)` onto `0..47` under `INKLING_2_MINI_3PASS` (`ADR-03`)."""
    raise NotImplementedError("@scaffold: Station 4")


def visit_step_to_coord(visit_step: int) -> LoopSiteKey:
    """Map unrolled `visit_step` (`0..47`) onto `LoopSiteKey(layer, visit)` (`ADR-03`)."""
    raise NotImplementedError("@scaffold: Station 4")


def visit_to_cache_idx(visit_step: int) -> int:
    """Map unrolled `visit_step` (`0..47`) onto HF `DynamicCache.layers` index (`ADR-08`, `ADR-10`)."""
    raise NotImplementedError("@scaffold: Station 4")
