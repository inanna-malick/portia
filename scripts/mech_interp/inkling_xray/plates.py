"""Matplotlib renderer producing the `4`-card `(48 Visits x Token)` `.png` X-ray suite (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .sidecar_schema import Visit48SidecarBundle


@dataclass(frozen=True, slots=True)
class Visit48XRayPlates:
    card1_patchscopes_dla_png: Path
    card2_loop_drift_gate_png: Path
    card3_moe_jaccard_atp_png: Path
    card4_block_attnres_sink_png: Path


def render_visit48_four_card_suite(
    bundle: Visit48SidecarBundle,
    output_dir: Path,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
) -> Visit48XRayPlates:
    """Render all 4 `(48 Visits x Token)` `.png` plates into `output_dir`."""
    raise NotImplementedError("@scaffold: Station 4")
