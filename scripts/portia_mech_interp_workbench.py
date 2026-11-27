#!/usr/bin/env python3
"""Command-line entry point for the mechanistic interpretability workbench."""
from __future__ import annotations

from pathlib import Path
import sys

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from mech_interp.workbench import (
    Any,
    CartridgeBankMounter,
    DeltaNetStateScope,
    Dict,
    ExitStack,
    F,
    HeadAndPatchscopeAnalyzer,
    LatentScorer,
    List,
    MODE_TOKEN_IDS_QWEN35,
    NamedTuple,
    Optional,
    RecordedForward,
    Subspace,
    Tuple,
    _get_layers,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _resolve_base_intermediate_size,
    _resolve_probe_token_id,
    _select_patchscope_layers,
    _unwrap_language_model,
    argparse,
    attribute_upstream_to_neuron_receptor,
    canonical_manifest_bank,
    cmd_compile_and_xray,
    compile_fisher_cartridge_from_captures,
    compute_atp_star,
    compute_layer_by_token_patchscope_grid,
    compute_payload_and_plan_cursor_silence,
    compute_ribbon_crossfire_and_tail_margins,
    compute_whitened_recurrence_matrix,
    evaluate_existing_cartridge_on_split,
    find_dormant_slots,
    json,
    load_capture_bundle,
    load_qwen_for_mech_interp,
    main,
    matplotlib,
    normalize_bank_key,
    np,
    plt,
    principal_angles_deg,
    probe_gqa_source_span_competition,
    probe_result_and_abstain_cursor_shadowing,
    reconstruct_turn_prefixes_from_trace_jsonl,
    render_3way_patchscope_and_dla_card,
    render_deltanet_householder_erasure_vs_gqa_card,
    render_fisher_vs_conic_diagnostics_figure,
    render_multitoken_patchscopes_grid,
    render_payload_cursor_shadowing_and_silence_card,
    render_ribbon_crossfire_and_post_router_gqa_card,
    resolve_fallback_bank_key,
    resolve_penultimate_and_final_gqa_layers,
    run_atp_and_deltanet_xray,
    run_repeated_turn_deltanet_and_gqa_xray,
    segment_capture_trajectories,
    sns,
    torch,
)


if __name__ == "__main__":
    main()
