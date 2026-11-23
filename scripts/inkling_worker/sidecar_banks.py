"""Post-`post_mlp_convolution` `VisitStepSidecarBank` (`0..47`) guaranteeing `0.0` `conv_states[3]` bleed (`ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SoftcappedSwiGLUSidecar:
    """Additive `SoftcappedSwiGLU(gate_cap=4.0, up_cap=25.0)` slot bundle mounted at a single `visit_step`."""

    visit_step: int
    w_gate: Any
    w_up: Any
    w_down: Any
    gate_cap: float = 4.0
    up_cap: float = 25.0

    def apply(self, post_conv_hidden: Any) -> Any:
        raise NotImplementedError("@scaffold: Station 4")


class VisitStepSidecarBank:
    """`48`-step sidecar table indexed by ` bank_key -> visit_step (0..47) -> SoftcappedSwiGLUSidecar` (`ADR-10`)."""

    def __init__(self) -> None:
        self._by_bank: dict[str, dict[int, SoftcappedSwiGLUSidecar]] = {}

    def apply_visit_step(self, bank_key: str, visit_step: int, post_conv_hidden: Any) -> Any:
        raise NotImplementedError("@scaffold: Station 4")
