"""Numerical `48`-visit X-ray lens projections (`Patchscopes + DLA`, `Loop-Visit Drift + MessageGate`, `MoE Jaccard + AtP*`, `5-Tower BlockAttnRes + L23 Sink`)."""
from __future__ import annotations

from typing import Any

from .sidecar_schema import Visit48SidecarBundle


def compute_patchscopes_and_dla_lens(
    bundle: Visit48SidecarBundle,
    *,
    unembed_weight: Any | None = None,
) -> dict[str, Any]:
    raise NotImplementedError("@scaffold: Station 4")


def compute_loop_visit_drift_and_message_gate_lens(bundle: Visit48SidecarBundle) -> dict[str, Any]:
    raise NotImplementedError("@scaffold: Station 4")


def compute_moe_router_jaccard_and_atp_lens(
    bundle: Visit48SidecarBundle,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
) -> dict[str, Any]:
    raise NotImplementedError("@scaffold: Station 4")


def compute_block_attn_res_and_sink_lens(bundle: Visit48SidecarBundle) -> dict[str, Any]:
    raise NotImplementedError("@scaffold: Station 4")
