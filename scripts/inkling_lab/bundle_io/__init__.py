"""Unified `DuckDB (Parquet) ⋈ Mmap .safetensors` data-plane writer, validator,
and `< 20 ms` zero-copy `DuckDB + PyTorch + einops` loader (`exo_v2_3 §2`, `D1`).

Invariants:
1. Zero `xarray`, zero `Cypher`, zero custom query DSLs.
2. Zero `FLOAT[D]` hidden-state vector columns inside Parquet (`anchors.parquet`, `expert_fires.parquet`,
   `attn_spans.parquet`); all `[N_anchors, n_sites, D]` vectors (`mlp_in` `z` and `resid_post` `h`) live
   exclusively in `states.safetensors` (`bfloat16`) coupled 1-to-1 by `anchor_id: int64` (`0..N-1`).
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
import uuid

import duckdb
from einops import rearrange
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .schema import (
    ALL_BUNDLE_ANCHOR_KINDS,
    ANCHORS_ARROW_SCHEMA,
    ANCHORS_FILENAME,
    ATTN_SPANS_ARROW_SCHEMA,
    ATTN_SPANS_FILENAME,
    AnchorRecord,
    AttnSpanRecord,
    BUNDLE_SCHEMA_VERSION,
    CURRENT_SYMLINK_NAME,
    D1_LOCK_FILENAME,
    DEFAULT_INKLING_HIDDEN_SIZE,
    EXPERT_FIRES_ARROW_SCHEMA,
    EXPERT_FIRES_FILENAME,
    ExpertFireRecord,
    GENERATIONS_DIRNAME,
    GENERATION_MANIFEST_FILENAME,
    GLOBAL_HUB_LAYERS,
    LEGACY_26_ANCHORS_ARROW_SCHEMA,
    LEGACY_28_ANCHORS_ARROW_SCHEMA,
    MIN_GENERATION_PRUNE_AGE_SECS,
    MIN_RETAINED_GENERATIONS,
    PAD_EXPERT_ID_U8,
    PHENOMENON_VAULT_ANCHOR_KINDS,
    QueriedAnchorTensors,
    REQUIRED_MEMBER_FILENAMES,
    STATES_FILENAME,
    TOP_K_EXPERTS_FIXED_WIDTH,
    VALID_ANCHOR_KINDS,
    VALID_ARMS,
    _LEGACY_26_ANCHORS_FIELDS,
    _RESOLVE_CURRENT_MAX_ATTEMPTS,
    _SHA256_STREAM_CHUNK_BYTES,
    _UNCACHED_HASH_MAX_TOTAL_BYTES,
    normalize_anchor_kind,
    normalize_arm_name,
    normalize_repo_slug,
    normalize_trajectory_role,
    pad_or_trim_top8,
)
from .paths import (
    BundlePaths,
    VerifiedBundleGeneration,
    _ResolvedReadPaths,
    _build_paths_in_pinned_dir,
    _path_looks_like_generation_dir,
    _resolve_bundle_read_paths_detailed,
    _resolve_symlink_or_dir_once_with_retry,
    extract_ordered_site_visits,
    parse_metadata_site_visits,
    resolve_and_verify_bundle_generation,
    resolve_bundle_paths,
    resolve_bundle_read_paths,
)
from .generations import (
    _INPROC_LOCKS,
    _INPROC_LOCK_GUARD,
    _LOCK_TLS,
    _QUERY_DUCKDB_TLS,
    _RefCountedRLock,
    _VERIFIED_DIGEST_CACHE,
    _VERIFIED_DIGEST_CACHE_LOCK,
    _acquire_d1_bundle_lock,
    _fsync_path,
    _hardlink_or_copy_atomic,
    _is_safe_single_filename,
    _is_valid_sha256_hex,
    _manifest_present_or_required,
    _prune_stale_generations,
    _publish_generation_unlocked,
    _save_safetensors_atomic,
    _sha256_file,
    _sha256_open_handle,
    _tmp_sibling_path,
    _write_parquet_atomic,
    verify_generation_manifest,
)
from .writer import (
    _assert_zero_float_vector_columns,
    _coerce_anchor_dict,
    _coerce_bool_presence_mask,
    _opt_str,
    _write_unified_bundle_unlocked,
    append_states_safetensors,
    write_unified_bundle,
)
from .reader import (
    LoadedUnifiedBundle,
    _SAFETENSORS_DTYPE_TO_TORCH,
    _get_thread_local_query_duckdb,
    _open_read_and_validate_parquet_tables,
    _slice_mmap_tensor_rows,
    _sql_quote_path,
    load_bundle,
    open_bundle_duckdb,
    query_anchor_tensors,
    validate_bundle_dir,
    validate_unified_bundle,
)
