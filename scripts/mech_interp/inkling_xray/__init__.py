"""`4`-card `(48 Visits x Token)` `.png` X-ray suite over `portia-inkling-visit48-v1` sidecars
and `D1` `Parquet ⋈ states.safetensors` bundles (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from .lenses import (
    compute_block_attn_res_and_sink_lens,
    compute_first_unforced_locus_divergence,
    compute_loop_visit_drift_and_message_gate_lens,
    compute_moe_router_jaccard_and_atp_lens,
    compute_patchscopes_and_dla_lens,
)
from .plates import (
    Visit48XRayPlates,
    render_inkling_visit48_plates,
    render_visit48_four_card_suite,
)
from .sidecar_schema import (
    OPTIONAL_VISIT48_TENSOR_NAMES,
    PORTIA_INKLING_VISIT48_SCHEMA_V1,
    REQUIRED_VISIT48_TENSOR_NAMES,
    Visit48SidecarBundle,
    load_visit48_from_d1_bundle,
    load_visit48_sidecar,
)

__all__ = [
    "OPTIONAL_VISIT48_TENSOR_NAMES",
    "PORTIA_INKLING_VISIT48_SCHEMA_V1",
    "REQUIRED_VISIT48_TENSOR_NAMES",
    "Visit48SidecarBundle",
    "Visit48XRayPlates",
    "compute_block_attn_res_and_sink_lens",
    "compute_first_unforced_locus_divergence",
    "compute_loop_visit_drift_and_message_gate_lens",
    "compute_moe_router_jaccard_and_atp_lens",
    "compute_patchscopes_and_dla_lens",
    "load_visit48_from_d1_bundle",
    "load_visit48_sidecar",
    "render_inkling_visit48_plates",
    "render_visit48_four_card_suite",
]
