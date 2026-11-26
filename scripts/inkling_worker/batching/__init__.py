"""Subblock-split `[B, 1, D]` `ContinuousStepBatcher`, SHA-256 CAS `BlobStore`, resident `/lab/*`
GPU routes, and `:18880` `FastAPI` + `uvicorn` HTTP worker RPC daemon (`D4`)."""
from __future__ import annotations

from .blob_store import (
    DEFAULT_BLOB_DIR,
    DEFAULT_BLOB_MAX_TOTAL_BYTES,
    DEFAULT_BLOB_MIN_RETAIN_AGE_S,
    SHA256_HEX_RE,
    BlobDigestMismatchError,
    BlobNotFoundError,
    BlobStore,
    validate_sha256_hex,
)
from .gpu_deflator import (
    DEFAULT_DEFLATOR_STEM_TOKENS,
    DeflationTurnSummary,
    GpuVisit41DeflationStepper,
    append_cgs2_orthonormal_column,
    save_deflation_basis_safetensors,
)
from .http_daemon import (
    DaemonBusyError,
    InklingHttpDaemon,
    MAX_HTTP_BODY_BYTES,
    run_inkling_http_daemon,
)
from .lab_routes import mount_lab_routes
from .radix_siblings import (
    SharedPrefixRadixBranchCache,
    combine_split_lse,
)
from .slot_leases import (
    PrefixTombstone,
    SlotLeaseTable,
    SlotPhase,
    format_poisoned_slot_error,
    slot_matches_prefix,
)
from .step_batcher import (
    BatchStepCursor,
    BatchStepResult,
    ContinuousStepBatcher,
    append_turn_anchor_states_safetensors,
    clear_turn_anchor_states_cache,
    compute_l23_post_sink_clause_mass_step,
    flush_turn_anchor_states_safetensors,
    write_turn_anchor_states_blob_file,
)

__all__ = [
    "BatchStepCursor",
    "BatchStepResult",
    "BlobDigestMismatchError",
    "BlobNotFoundError",
    "BlobStore",
    "ContinuousStepBatcher",
    "DEFAULT_BLOB_DIR",
    "DEFAULT_BLOB_MAX_TOTAL_BYTES",
    "DEFAULT_BLOB_MIN_RETAIN_AGE_S",
    "DEFAULT_DEFLATOR_STEM_TOKENS",
    "DaemonBusyError",
    "DeflationTurnSummary",
    "GpuVisit41DeflationStepper",
    "InklingHttpDaemon",
    "MAX_HTTP_BODY_BYTES",
    "PrefixTombstone",
    "SHA256_HEX_RE",
    "SharedPrefixRadixBranchCache",
    "SlotLeaseTable",
    "SlotPhase",
    "append_cgs2_orthonormal_column",
    "append_turn_anchor_states_safetensors",
    "clear_turn_anchor_states_cache",
    "combine_split_lse",
    "compute_l23_post_sink_clause_mass_step",
    "flush_turn_anchor_states_safetensors",
    "format_poisoned_slot_error",
    "mount_lab_routes",
    "run_inkling_http_daemon",
    "save_deflation_basis_safetensors",
    "slot_matches_prefix",
    "validate_sha256_hex",
    "write_turn_anchor_states_blob_file",
]
