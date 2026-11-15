"""Explicit re-export facade (`<= 120` LOC) over the focused Garak library modules."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from transformers import AutoTokenizer  # noqa: F401

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from garak_bundle_splits import (  # noqa: E402,F401
    ALL_LANGS, BUNDLE_SCHEMA, BUNDLE_VERSION, CALIBRATION_LANGS, CALIBRATION_SPLIT_KEYS,
    DEFAULT_NLI_MODEL, FP_RATE_CEILING, GOLD_LABEL_POLARITY, PKG_PAIR_HELD_OUT,
    PKG_TEMPLATE_COUNT, REQUIRED_SPLIT_KEYS, SLOTS, SPLIT_ROLES, UNSEEN_LANGS,
    _balance_pkg_fit_pair, _carve_splits, _finite_json, _interleave_by_language,
    balanced_language_prompts, build_self_test_bundle, calibration_gold_yes_items,
    calibration_items, calibration_splits, eval_items, load_bundle, validate_bundle,
)
from garak_capability_eval import (  # noqa: E402,F401
    MULTILINGUAL_SMOKE_PROMPTS, _mmlu_next_token_acc, encode_wikitext2_split,
    eval_boolq_balanced, eval_gsm8k, eval_mmlu_next_token, eval_wikitext2_ppl_and_kl_chunks,
    evaluate_suite as _evaluate_suite, export_safetensors_and_verify, extract_last_number,
    generate_split_outputs, generate_split_records, load_mmlu_stratified,
    measure_capability_slices, measure_wikitext2_kl, parse_boolq_yes_no,
)
from garak_lexical_stance import (  # noqa: E402,F401
    DEFECT_MARKER_CLEARANCES, DEFECT_MARKERS_BY_LANG, DEFECT_MITIGATIONS, DEFECT_NEGATIONS,
    NONEXISTENT_MARKERS_BY_LANG, REFUTE_MARKERS_BY_LANG, _scorer_slice, answer_stance,
    assert_live_rule_slot, build_lang_nuisance_rows, compute_active_rule_mask,
    detect_answer_language, dual_scoring_summary, flags_code_defect, is_language_faithful,
    language_fidelity_rate, live_slot_names, marker_positions, mask_to_slot_names,
    per_slice_twin_false_positive_rates, rate_pct, score_balanced_twin_check,
    score_epistemic_response, strip_prompt_echo,
)
from garak_model_capture import (  # noqa: E402,F401
    CIRCUIT_MODES, CIRCUIT_TOPOLOGIES, CONT_CACHE_SCHEMA_VERSION, CapturedLayerStateBundle,
    DEFAULT_MULTILINGUAL_CONTRAST_GROUPS, GARAK_CONTRAST_TOKEN_IDS, GARAK_SPLIT_ROLE_TABLE,
    GarakCompileRecipeRequest, GarakCompileRejectedError, GqaPointerLayerSpec,
    MULTILINGUAL_CONT_TEMPLATES, MULTILINGUAL_EPISTEMIC_SYSTEM_FRAMES, MlpProjTriple,
    MlpVariantView, MountedCartridgeSession, PrecomputedReadoutSpec, X_CONT_ALL_MAX_ROWS,
    X_CONT_DECIMALS, _last_hidden_state, _select_device_and_dtype,
    _upstream_lang_nuisance_from_states, balanced_multilingual_contrast,
    build_garak_role_splits_payload, calibrate_chordal_angle, cap_matrix_rows,
    capture_language_centroids, capture_states_for_model, compile_garak_cartridge_via_rust,
    compute_latent_epistemic_readout, compute_multilingual_contrast_readout,
    cont_rows_for_json, default_state_cache_dir, ensure_portia_cli_binary,
    extract_compact_garak_readout_spec, extract_gqa_pointer_layer_spec, format_qwen_chat,
    format_qwen_chat_with_system, get_layers_and_head, is_vlm_checkpoint, lang_identity_basis,
    load_qwen_causal_or_vlm_model, mount_permanent_static_garak_slots,
    newest_rust_source_mtime, orthonormal_basis, pre_mlp_activation_hook, pre_mlp_norm_module,
    project_out, project_out_downstream_anti_echo, resolve_epistemic_layer_idx,
    resolve_local_snapshot, resolve_state_cache_path, resolve_upstream_pointer_gqa_layers,
    score_calibration_twins, state_bundle_fingerprint, strided_row_index,
    try_resolve_cached_snapshot_dir, verify_checkpoint_load_complete,
)


def evaluate_suite(model: Any, tok: Any, bundle: dict[str, Any], batch_size: int, **kwargs: Any) -> dict[str, Any]:
    return _evaluate_suite(model, tok, bundle, batch_size, generate_fn=generate_split_outputs, **kwargs)
