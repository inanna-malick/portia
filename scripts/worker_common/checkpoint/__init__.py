"""Shared local-first HuggingFace checkpoint resolution, VLM/CausalLM text-backbone unwrapping, and decoder weight guards."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from typing import Any

from ..banks import (
    LayerAttentionKind,
    OutputHeadBinding,
    QueryLayout,
    RmsNormWeightConvention,
)

from .loading import (
    _EXPECTED_VLM_AUX_PREFIXES,
    _SUBSTRATE_COMPANION_PATTERNS,
    CheckpointLoadSpec,
    unwrap_text_backbone,
    unwrap_inkling_text_model,
    _unwrap_language_model,
    hf_hub_cache_roots,
    _resolve_hf_hub_cache_root,
    _is_valid_checkpoint_snapshot_dir,
    _resolve_hf_repo_cache,
    try_resolve_cached_snapshot_dir,
    _verify_pretrained_loading_info,
    _load_causal_lm_checked,
    _set_hf_download_progress,
    _resolve_startup_load_dtype,
    _materialize_hf_substrate_companions,
    _load_checkpoint_local_first,
    _dtype_canonical_name,
    resolve_local_or_hf_checkpoint,
    trim_process_heap,
)

from .digests import (
    _SHARD_SAMPLE_WINDOW_BYTES,
    _read_validated_safetensors_header_bytes,
    _hash_safetensors_payload_window,
    compute_config_json_sha256,
    compute_framed_tokenizer_sha256,
    compute_rust_parity_checkpoint_config_sha256,
    compute_installed_substrate_sha256,
    _hash_file_bounded,
    _compute_dir_digests,
)

from .family import (
    _QWEN3_GEOM_TO_SCALE,
    _QWEN35_GEOM_TO_SCALE,
    _QWEN3_VALID_SCALES,
    _QWEN35_VALID_SCALES,
    _ALL_QWEN_SCALES,
    _parse_requested_family_hint,
    _extract_eos_ids,
    _infer_measured_canonical_family,
)

from .provenance import (
    _synthesize_in_memory_config_sha256,
    _synthesize_in_memory_tokenizer_sha256,
    compute_measured_worker_hello,
)

from .cli_binary import (
    candidate_cargo_target_dirs,
    try_resolve_portia_cli_binary,
    resolve_portia_cli_binary,
)
