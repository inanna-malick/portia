"""
`scripts.mech_interp` — Ported `weight-space-lab` Mechanistic Interpretability, Visual `.png`
Circuit Cartography (`Patchscopes`, `DLA`, `AtP*`, `Gated-DeltaNet` Scope), & Fisher `G_pair`
Cartridge Compiler for Portia (`wt-sqlx-multi-db`).
"""
from .attribution_patching import (
    attribute_upstream_to_neuron_receptor,
    compute_atp_star,
    render_atp_circuit_figures,
    run_causal_path_patching,
)
from .branch_tree_xray import (
    BranchWireSpan,
    discover_differential_branch_pairs,
    emit_exact_turn_wire_spans,
    reconstruct_node_lineage_spans,
    render_sibling_branch_xray_card,
    run_branch_xray_cli,
    spot_check_eval_report_context_windows,
)
from .deltanet_state_scope import (
    DeltaNetHeadDecompositionRecord,
    DeltaNetStateScope,
    render_deltanet_householder_erasure_vs_gqa_card,
    render_deltanet_state_dynamics_figure,
    render_deltanet_vs_gqa_handoff_figure,
)
from .fisher_compiler import (
    compile_fisher_cartridge_from_captures,
    evaluate_existing_cartridge_on_split,
    load_capture_bundle,
    render_fisher_vs_conic_diagnostics_figure,
    segment_capture_trajectories,
    solve_fisher_reverse_bias_slot_pair,
)
from .head_and_patchscope import (
    HeadAndPatchscopeAnalyzer,
    _resolve_language_config,
    probe_gqa_source_span_competition,
    render_head_source_token_heatmap,
    render_multitoken_patchscopes_grid,
    resolve_penultimate_and_final_gqa_layers,
)
from .latent_scope import LatentScorer, render_phase_portrait_figures
from .model_hooks import (
    CartridgeBankMounter,
    compute_dual_gram_readout,
    find_dormant_slots,
    load_qwen_for_mech_interp,
)
from .subspace import Subspace, fit_contrastive_subspace, fit_das_rotation, principal_angles_cos

__all__ = [
    "CartridgeBankMounter",
    "DeltaNetHeadDecompositionRecord",
    "DeltaNetStateScope",
    "HeadAndPatchscopeAnalyzer",
    "LatentScorer",
    "Subspace",
    "_resolve_language_config",
    "attribute_upstream_to_neuron_receptor",
    "compile_fisher_cartridge_from_captures",
    "compute_atp_star",
    "compute_dual_gram_readout",
    "evaluate_existing_cartridge_on_split",
    "find_dormant_slots",
    "fit_contrastive_subspace",
    "fit_das_rotation",
    "load_capture_bundle",
    "load_qwen_for_mech_interp",
    "principal_angles_cos",
    "probe_gqa_source_span_competition",
    "render_atp_circuit_figures",
    "render_deltanet_householder_erasure_vs_gqa_card",
    "render_deltanet_state_dynamics_figure",
    "render_deltanet_vs_gqa_handoff_figure",
    "render_fisher_vs_conic_diagnostics_figure",
    "render_head_source_token_heatmap",
    "render_multitoken_patchscopes_grid",
    "render_phase_portrait_figures",
    "resolve_penultimate_and_final_gqa_layers",
    "run_causal_path_patching",
    "segment_capture_trajectories",
    "solve_fisher_reverse_bias_slot_pair",
]
