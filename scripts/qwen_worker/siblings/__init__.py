"""Qwen (`Qwen3` pure-GQA & `Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA`) whitened `CGS2` sibling
discovery (`Deflated@K`, `Random@K`, `ShamDeflate@K`), raw unframed generation (`generate_raw_tokens`),
teacher-forced `bf16` layer/SwiGLU inspection (`inspect_bf16_forward`), and causal donor swap dispatch."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from worker_common.banks import (
    DiscoveryArm,
    LayerHookPoint,
    _clone_past_key_values,
    _normalize_kv_slot_id,
    token_or_length_stop,
    canonical_manifest_bank,
    resolve_fallback_bank_key,
)
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.deflation import (
    LaneTrajectoryCapture,
    build_retained_keep_mask,
    cgs2_append_column,
    compute_pairwise_divergence_record,
    load_deflation_safetensors_cached,
    orthonormalize_rows_cgs2,
    project_whitened_deflation,
    run_bidirectional_donor_swap_verification,
    sample_sham_orthonormal_basis,
    save_deflation_safetensors_with_metadata,
    validate_discovery_arm_and_gamma,
    whiten_retained_vector,
)
from worker_common.sampling import sample_next_token
from worker_common.tensor_vm import TorchTensorVm

from .common import (
    MAX_QWEN_DEFLATED_SIBLINGS,
    MAX_QWEN_STEM_TOKENS,
    _can_stack_pure_gqa_dynamic_caches,
    _canonicalize_hook_point,
    _count_recursive_hooks,
    _extract_batch_row_layer_map,
    _parse_intervention_site,
    _register_multi_layer_capture_hooks,
    _register_site_hook,
    _resolve_stop_ids,
    _sample_with_generator,
    _slice_pure_gqa_dynamic_cache_rows,
    _stack_pure_gqa_dynamic_caches,
    derive_lane_seed,
)
from .deflated import generate_deflated_siblings_qwen
from .forward_and_swap import (
    inspect_bf16_forward_qwen,
    verify_causal_fork_swap_qwen,
)
from .mux_and_vm import (
    _Mux,
    _acquire_tensor_vm,
    _apply_tensor_vm_to_logits,
    _build_mux,
    _eval_tensor_vm_state_mask,
    _flatten_2d_or_1d_ints,
    _mux_effective_bank_label,
    _prepare_tensor_vm_for_decode,
    _refresh_logits,
    _resolve_tensor_vm_weights,
    _step_mux,
    _step_tensor_vm_token,
    _strict_nonbool_int,
)
from .raw_tokens import generate_raw_tokens_qwen

__all__ = [
    "DiscoveryArm",
    "F",
    "LaneTrajectoryCapture",
    "LayerHookPoint",
    "MAX_QWEN_DEFLATED_SIBLINGS",
    "MAX_QWEN_STEM_TOKENS",
    "TorchTensorVm",
    "_Mux",
    "_acquire_tensor_vm",
    "_apply_tensor_vm_to_logits",
    "_build_mux",
    "_can_stack_pure_gqa_dynamic_caches",
    "_canonicalize_hook_point",
    "_clone_past_key_values",
    "_count_recursive_hooks",
    "_eval_tensor_vm_state_mask",
    "_extract_batch_row_layer_map",
    "_flatten_2d_or_1d_ints",
    "_mux_effective_bank_label",
    "_normalize_kv_slot_id",
    "_parse_intervention_site",
    "_prepare_tensor_vm_for_decode",
    "_refresh_logits",
    "_register_multi_layer_capture_hooks",
    "_register_site_hook",
    "_resolve_stop_ids",
    "_resolve_tensor_vm_weights",
    "_sample_with_generator",
    "_slice_pure_gqa_dynamic_cache_rows",
    "_stack_pure_gqa_dynamic_caches",
    "_step_mux",
    "_step_tensor_vm_token",
    "_strict_nonbool_int",
    "build_retained_keep_mask",
    "cgs2_append_column",
    "token_or_length_stop",
    "compute_pairwise_divergence_record",
    "derive_lane_seed",
    "generate_deflated_siblings_qwen",
    "generate_raw_tokens_qwen",
    "inspect_bf16_forward_qwen",
    "load_deflation_safetensors_cached",
    "canonical_manifest_bank",
    "orthonormalize_rows_cgs2",
    "project_whitened_deflation",
    "resolve_fallback_bank_key",
    "run_bidirectional_donor_swap_verification",
    "sample_next_token",
    "sample_sham_orthonormal_basis",
    "save_deflation_safetensors_with_metadata",
    "torch",
    "unwrap_text_backbone",
    "validate_discovery_arm_and_gamma",
    "verify_causal_fork_swap_qwen",
    "whiten_retained_vector",
]
