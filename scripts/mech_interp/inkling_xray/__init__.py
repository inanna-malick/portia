"""`Inkling2Loop` `(48 Visits x Token)` `.png` X-ray suite, `5`-panel Episode Flight EKG
(`flight_ekg.png`), Per-Head Global-GQA `DLA_src` + 2-Hop `SoftcappedSwiGLU` Receptor, and
`Card 5` Gate-1 Stop-the-Line Cartridge Audit over `portia-inkling-visit48-v1` sidecars and
`D1` `Parquet ⋈ states.safetensors` bundles (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from .flight_ekg import render_episode_flight_ekg, render_flight_episode_ekg_png
from .gate1_card import TEN_HIPPOCRATIC_HABITATS, render_card5_gate1_diode_router_wake
from .lenses import (
    IntraEditEchopraxiaHinge,
    compute_block_attn_res_and_sink_lens,
    compute_coordinate_free_locus_weights,
    compute_first_unforced_locus_divergence,
    compute_global_gqa_source_span_and_receptor_lens,
    compute_loop_visit_drift_and_message_gate_lens,
    compute_moe_router_jaccard_and_atp_lens,
    compute_patchscopes_and_dla_lens,
    extract_intra_edit_echopraxia_hinge,
    replay_offline_final_input_5tower,
)
from .plates import (
    Visit48XRayPlates,
    render_inkling_visit48_plates,
    render_visit48_four_card_suite,
)
from .sidecar_schema import (
    CHANNEL_ISA_TOKEN_IDS,
    GLOBAL_GQA_VISITS,
    OPTIONAL_VISIT48_TENSOR_NAMES,
    PORTIA_INKLING_VISIT48_SCHEMA_V1,
    REQUIRED_VISIT48_TENSOR_NAMES,
    Visit48SidecarBundle,
    load_visit48_from_d1_bundle,
    load_visit48_sidecar,
)

__all__ = [
    "CHANNEL_ISA_TOKEN_IDS",
    "GLOBAL_GQA_VISITS",
    "IntraEditEchopraxiaHinge",
    "OPTIONAL_VISIT48_TENSOR_NAMES",
    "PORTIA_INKLING_VISIT48_SCHEMA_V1",
    "REQUIRED_VISIT48_TENSOR_NAMES",
    "TEN_HIPPOCRATIC_HABITATS",
    "Visit48SidecarBundle",
    "Visit48XRayPlates",
    "compute_block_attn_res_and_sink_lens",
    "compute_coordinate_free_locus_weights",
    "compute_first_unforced_locus_divergence",
    "compute_global_gqa_source_span_and_receptor_lens",
    "compute_loop_visit_drift_and_message_gate_lens",
    "compute_moe_router_jaccard_and_atp_lens",
    "compute_patchscopes_and_dla_lens",
    "extract_intra_edit_echopraxia_hinge",
    "load_visit48_from_d1_bundle",
    "load_visit48_sidecar",
    " render_card5_gate1_diode_router_wake".strip(),
    "render_episode_flight_ekg",
    "render_flight_episode_ekg_png",
    "render_inkling_visit48_plates",
    "render_visit48_four_card_suite",
    "replay_offline_final_input_5tower",
]
