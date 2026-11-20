"""
`scripts.mech_interp` — Ported `weight-space-lab` Mechanistic Interpretability, Visual `.png`
Circuit Cartography (`Patchscopes`, `DLA`, `AtP*`, `Gated-DeltaNet` Scope), & Fisher `G_pair`
Cartridge Compiler for Portia (`wt-sqlx-multi-db`).

Uses PEP 562 lazy submodule attribute resolution so stdlib-only tools (`mech_interp.frontier_db`)
can be imported in `< 10 ms` without eagerly loading PyTorch, CUDA, NumPy, or Matplotlib.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "attribute_upstream_to_neuron_receptor": (".attribution_patching", "attribute_upstream_to_neuron_receptor"),
    "compute_atp_star": (".attribution_patching", "compute_atp_star"),
    "render_atp_circuit_figures": (".attribution_patching", "render_atp_circuit_figures"),
    "run_causal_path_patching": (".attribution_patching", "run_causal_path_patching"),
    "BranchWireSpan": (".branch_tree_xray", "BranchWireSpan"),
    "discover_differential_branch_pairs": (".branch_tree_xray", "discover_differential_branch_pairs"),
    "emit_exact_turn_wire_spans": (".branch_tree_xray", "emit_exact_turn_wire_spans"),
    "reconstruct_node_lineage_spans": (".branch_tree_xray", "reconstruct_node_lineage_spans"),
    "render_sibling_branch_xray_card": (".branch_tree_xray", "render_sibling_branch_xray_card"),
    "run_branch_xray_cli": (".branch_tree_xray", "run_branch_xray_cli"),
    "spot_check_eval_report_context_windows": (".branch_tree_xray", "spot_check_eval_report_context_windows"),
    "DeltaNetHeadDecompositionRecord": (".deltanet_state_scope", "DeltaNetHeadDecompositionRecord"),
    "DeltaNetStateScope": (".deltanet_state_scope", "DeltaNetStateScope"),
    "render_deltanet_householder_erasure_vs_gqa_card": (".deltanet_state_scope", "render_deltanet_householder_erasure_vs_gqa_card"),
    "render_deltanet_state_dynamics_figure": (".deltanet_state_scope", "render_deltanet_state_dynamics_figure"),
    "render_deltanet_vs_gqa_handoff_figure": (".deltanet_state_scope", "render_deltanet_vs_gqa_handoff_figure"),
    "compile_fisher_cartridge_from_captures": (".fisher_compiler", "compile_fisher_cartridge_from_captures"),
    "evaluate_existing_cartridge_on_split": (".fisher_compiler", "evaluate_existing_cartridge_on_split"),
    "load_capture_bundle": (".fisher_compiler", "load_capture_bundle"),
    "render_fisher_vs_conic_diagnostics_figure": (".fisher_compiler", "render_fisher_vs_conic_diagnostics_figure"),
    "segment_capture_trajectories": (".fisher_compiler", "segment_capture_trajectories"),
    "solve_fisher_reverse_bias_slot_pair": (".fisher_compiler", "solve_fisher_reverse_bias_slot_pair"),
    "HeadAndPatchscopeAnalyzer": (".head_and_patchscope", "HeadAndPatchscopeAnalyzer"),
    "_resolve_language_config": (".head_and_patchscope", "_resolve_language_config"),
    "probe_gqa_source_span_competition": (".head_and_patchscope", "probe_gqa_source_span_competition"),
    "render_head_source_token_heatmap": (".head_and_patchscope", "render_head_source_token_heatmap"),
    "render_multitoken_patchscopes_grid": (".head_and_patchscope", "render_multitoken_patchscopes_grid"),
    "resolve_penultimate_and_final_gqa_layers": (".head_and_patchscope", "resolve_penultimate_and_final_gqa_layers"),
    "LatentScorer": (".latent_scope", "LatentScorer"),
    "render_phase_portrait_figures": (".latent_scope", "render_phase_portrait_figures"),
    "CartridgeBankMounter": (".model_hooks", "CartridgeBankMounter"),
    "compute_dual_gram_readout": (".model_hooks", "compute_dual_gram_readout"),
    "find_dormant_slots": (".model_hooks", "find_dormant_slots"),
    "load_qwen_for_mech_interp": (".model_hooks", "load_qwen_for_mech_interp"),
    "Subspace": (".subspace", "Subspace"),
    "fit_contrastive_subspace": (".subspace", "fit_contrastive_subspace"),
    "fit_das_rotation": (".subspace", "fit_das_rotation"),
    "principal_angles_cos": (".subspace", "principal_angles_cos"),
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
