"""Notebook verification helpers for plain-text WSM evaluation bundles (`scripts.wsm_notebooks`)."""

from .spot_check import (
    AUDIT_SPOT_CHECK_K,
    QUICK_SPOT_CHECK_K,
    SpotCheckItemMismatch,
    SpotCheckReceipt,
    SpotCheckVerificationError,
    assert_zero_module_hooks,
    count_recursive_module_hooks,
    load_and_validate_transcript_jsonl,
    min_samples_for_inflation_detection,
    render_cell1_spot_check_snippet,
    resolve_vanilla_hf_eos_token_ids,
    run_random_seed_spot_check,
    sample_spot_check_indices,
    verify_sha256sums,
    write_sha256sums,
)

__all__ = [
    "AUDIT_SPOT_CHECK_K",
    "QUICK_SPOT_CHECK_K",
    "SpotCheckItemMismatch",
    "SpotCheckReceipt",
    "SpotCheckVerificationError",
    "assert_zero_module_hooks",
    "count_recursive_module_hooks",
    "load_and_validate_transcript_jsonl",
    "min_samples_for_inflation_detection",
    "render_cell1_spot_check_snippet",
    "resolve_vanilla_hf_eos_token_ids",
    "run_random_seed_spot_check",
    "sample_spot_check_indices",
    "verify_sha256sums",
    "write_sha256sums",
]
