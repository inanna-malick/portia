"""
`scripts.mech_interp` — Ported `weight-space-lab` Mechanistic Interpretability, Visual `.png`
Circuit Cartography (`Patchscopes`, `DLA`, `AtP*`, `Gated-DeltaNet` Scope, `Inkling2Loop` Visit-48
& Episode Flight EKG), & Fisher `G_pair` Cartridge Compiler for Portia (`wt-sqlx-multi-db`).

Uses PEP 562 lazy submodule attribute resolution so stdlib-only tools (`mech_interp.frontier_db`)
can be imported in `< 10 ms` without eagerly loading PyTorch, CUDA, NumPy, or Matplotlib.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "attribute_upstream_to_neuron_receptor": (".scopes.attribution_patching", "attribute_upstream_to_neuron_receptor"),
    "compute_atp_star": (".scopes.attribution_patching", "compute_atp_star"),
    "compute_softcapped_swiglu_2hop_receptor": (".scopes.attribution_patching", "compute_softcapped_swiglu_2hop_receptor"),
    "render_atp_circuit_figures": (".scopes.attribution_patching", "render_atp_circuit_figures"),
    "run_causal_path_patching": (".scopes.attribution_patching", "run_causal_path_patching"),
    "BranchWireSpan": (".branch_tree_xray", "BranchWireSpan"),
    "discover_differential_branch_pairs": (".branch_tree_xray", "discover_differential_branch_pairs"),
    "emit_exact_turn_wire_spans": (".branch_tree_xray", "emit_exact_turn_wire_spans"),
    "reconstruct_node_lineage_spans": (".branch_tree_xray", "reconstruct_node_lineage_spans"),
    "render_sibling_branch_xray_card": (".branch_tree_xray", "render_sibling_branch_xray_card"),
    "run_branch_xray_cli": (".branch_tree_xray", "run_branch_xray_cli"),
    "spot_check_eval_report_context_windows": (".branch_tree_xray", "spot_check_eval_report_context_windows"),
    "DeltaNetHeadDecompositionRecord": (".scopes.deltanet_state_scope", "DeltaNetHeadDecompositionRecord"),
    "DeltaNetStateScope": (".scopes.deltanet_state_scope", "DeltaNetStateScope"),
    "render_deltanet_householder_erasure_vs_gqa_card": (".scopes.deltanet_state_scope", "render_deltanet_householder_erasure_vs_gqa_card"),
    "render_deltanet_state_dynamics_figure": (".scopes.deltanet_state_scope", "render_deltanet_state_dynamics_figure"),
    "render_deltanet_vs_gqa_handoff_figure": (".scopes.deltanet_state_scope", "render_deltanet_vs_gqa_handoff_figure"),
    "compile_fisher_cartridge_from_captures": (".fisher_compiler", "compile_fisher_cartridge_from_captures"),
    "evaluate_existing_cartridge_on_split": (".fisher_compiler", "evaluate_existing_cartridge_on_split"),
    "load_capture_bundle": (".fisher_compiler", "load_capture_bundle"),
    "render_fisher_vs_conic_diagnostics_figure": (".fisher_compiler", "render_fisher_vs_conic_diagnostics_figure"),
    "segment_capture_trajectories": (".fisher_compiler", "segment_capture_trajectories"),
    "solve_fisher_reverse_bias_slot_pair": (".fisher_compiler", "solve_fisher_reverse_bias_slot_pair"),
    "HeadAndPatchscopeAnalyzer": (".scopes.head_and_patchscope", "HeadAndPatchscopeAnalyzer"),
    "_resolve_language_config": (".scopes.head_and_patchscope", "_resolve_language_config"),
    "probe_gqa_source_span_competition": (".scopes.head_and_patchscope", "probe_gqa_source_span_competition"),
    "render_head_source_token_heatmap": (".scopes.head_and_patchscope", "render_head_source_token_heatmap"),
    "render_multitoken_patchscopes_grid": (".scopes.head_and_patchscope", "render_multitoken_patchscopes_grid"),
    "resolve_penultimate_and_final_gqa_layers": (".scopes.head_and_patchscope", "resolve_penultimate_and_final_gqa_layers"),
    "LatentScorer": (".scopes.latent_scope", "LatentScorer"),
    "render_phase_portrait_figures": (".scopes.latent_scope", "render_phase_portrait_figures"),
    "CartridgeBankMounter": (".model_hooks", "CartridgeBankMounter"),
    "compute_dual_gram_readout": (".model_hooks", "compute_dual_gram_readout"),
    "find_dormant_slots": (".model_hooks", "find_dormant_slots"),
    "load_qwen_for_mech_interp": (".model_hooks", "load_qwen_for_mech_interp"),
    "Subspace": (".scopes.subspace", "Subspace"),
    "compute_whitened_recurrence_matrix": (".scopes.subspace", "compute_whitened_recurrence_matrix"),
    "fit_contrastive_subspace": (".scopes.subspace", "fit_contrastive_subspace"),
    "fit_das_rotation": (".scopes.subspace", "fit_das_rotation"),
    "principal_angles_cos": (".scopes.subspace", "principal_angles_cos"),
    "principal_angles_deg": (".scopes.subspace", "principal_angles_deg"),
    "verify_nullspace_submersion": (".scopes.subspace", "verify_nullspace_submersion"),
    "DarkAtlasAxisScore": (".scopes.dark_atlas_scope", "DarkAtlasAxisScore"),
    "DarkAtlasBundle": (".scopes.dark_atlas_scope", "DarkAtlasBundle"),
    "PlatosKeyMap": (".scopes.dark_atlas_scope", "PlatosKeyMap"),
    "compute_wu_topk_basis": (".scopes.dark_atlas_scope", "compute_wu_topk_basis"),
    "compute_wu_topk_visible_projections": (".scopes.dark_atlas_scope", "compute_wu_topk_visible_projections"),
    "decode_vector_against_rotated_atlas": (".scopes.dark_atlas_scope", "decode_vector_against_rotated_atlas"),
    "fit_platos_key_stiefel_map": (".scopes.dark_atlas_scope", "fit_platos_key_stiefel_map"),
    "load_dark_atlas_bundle": (".scopes.dark_atlas_scope", "load_dark_atlas_bundle"),
    "project_into_omega_dark": (".scopes.dark_atlas_scope", "project_into_omega_dark"),
    "save_dark_atlas_bundle": (".scopes.dark_atlas_scope", "save_dark_atlas_bundle"),
    "summarize_dark_atlas_scores": (".scopes.dark_atlas_scope", "summarize_dark_atlas_scores"),
    "profile_episode_wire_friction": (".wire_friction", "profile_episode_wire_friction"),
    "profile_transcript_wire_friction": (".wire_friction", "profile_transcript_wire_friction"),
    "render_wire_friction_flamegraph_card": (".wire_friction", "render_wire_friction_flamegraph_card"),
    "run_wire_friction_cli": (".wire_friction", "run_wire_friction_cli"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
