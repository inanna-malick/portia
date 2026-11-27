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

BUNDLE_SCHEMA_VERSION: str = "portia-exo-bundle-v2.3"

ANCHORS_FILENAME: str = "anchors.parquet"
EXPERT_FIRES_FILENAME: str = "expert_fires.parquet"
ATTN_SPANS_FILENAME: str = "attn_spans.parquet"
STATES_FILENAME: str = "states.safetensors"
GENERATION_MANIFEST_FILENAME: str = "generation_manifest.json"
D1_LOCK_FILENAME: str = ".d1.lock"
GENERATIONS_DIRNAME: str = "generations"
CURRENT_SYMLINK_NAME: str = "current"
REQUIRED_MEMBER_FILENAMES: tuple[str, ...] = (
    ANCHORS_FILENAME,
    ATTN_SPANS_FILENAME,
    EXPERT_FIRES_FILENAME,
    STATES_FILENAME,
)
MIN_RETAINED_GENERATIONS: int = 4
MIN_GENERATION_PRUNE_AGE_SECS: float = 60.0
_RESOLVE_CURRENT_MAX_ATTEMPTS: int = 3
_UNCACHED_HASH_MAX_TOTAL_BYTES: int = 32 * 1024 * 1024
_SHA256_STREAM_CHUNK_BYTES: int = 64 * 1024

VALID_ARMS: tuple[str, ...] = ("stock", "sham", "patch", "exomonad")
VALID_ANCHOR_KINDS: tuple[str, ...] = (
    "turn_open_think",
    "cot_mid_realization",
    "cot_end_handoff",
    "code_fence_hinge",
    "post_probe_digest",
)
PHENOMENON_VAULT_ANCHOR_KINDS: tuple[str, ...] = (
    "opcode_cursor",
    "k_div_pre_cursor",
    "k_div",
)
ALL_BUNDLE_ANCHOR_KINDS: tuple[str, ...] = VALID_ANCHOR_KINDS + PHENOMENON_VAULT_ANCHOR_KINDS
GLOBAL_HUB_LAYERS: frozenset[int] = frozenset({5, 11, 17, 23})
TOP_K_EXPERTS_FIXED_WIDTH: int = 8
PAD_EXPERT_ID_U8: int = 255
DEFAULT_INKLING_HIDDEN_SIZE: int = 2304

_LEGACY_26_ANCHORS_FIELDS: list[pa.Field] = [
    pa.field("anchor_id", pa.int64(), nullable=False),
    pa.field("parent_anchor_id", pa.int64(), nullable=True),
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("task_id", pa.string(), nullable=False),
    pa.field("arm", pa.string(), nullable=False),
    pa.field("habitat", pa.string(), nullable=False),
    pa.field("actor_id", pa.string(), nullable=False),
    pa.field("role_stance", pa.string(), nullable=False),
    pa.field("turn_seq", pa.int32(), nullable=False),
    pa.field("anchor_kind", pa.string(), nullable=False),
    pa.field("tok_idx", pa.int32(), nullable=False),
    pa.field("channel", pa.string(), nullable=False),
    pa.field("exit_code", pa.int32(), nullable=True),
    pa.field("mutated", pa.bool_(), nullable=True),
    pa.field("bounced", pa.bool_(), nullable=False),
    pa.field("kv_tokens", pa.int32(), nullable=False),
    pa.field("orient_entropy_nats", pa.float32(), nullable=True),
    pa.field("opcode_margin_logits", pa.float32(), nullable=True),
    pa.field("v41_whitened_max_lag4_cos", pa.float32(), nullable=True),
    pa.field("h0_pass", pa.bool_(), nullable=True),
    pa.field("payload_preview", pa.string(), nullable=False),
    pa.field("obs_preview", pa.string(), nullable=False),
    pa.field("actor_path", pa.string(), nullable=True),
    pa.field("route_score_domain", pa.string(), nullable=True),
    pa.field("emitted_token_id", pa.int32(), nullable=True),
    pa.field("phenomenon_tag", pa.string(), nullable=True),
]
LEGACY_26_ANCHORS_ARROW_SCHEMA: pa.Schema = pa.schema(_LEGACY_26_ANCHORS_FIELDS)

ANCHORS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        *_LEGACY_26_ANCHORS_FIELDS,
        pa.field("repo_slug", pa.string(), nullable=True),
        pa.field("trajectory_role", pa.string(), nullable=True),
    ]
)

EXPERT_FIRES_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("anchor_id", pa.int64(), nullable=False),
        pa.field("visit_idx", pa.uint8(), nullable=False),
        pa.field("layer", pa.uint8(), nullable=False),
        pa.field(
            "top8_ids",
            pa.list_(pa.field("item", pa.uint8(), nullable=False), TOP_K_EXPERTS_FIXED_WIDTH),
            nullable=False,
        ),
        pa.field(
            "top8_weights",
            pa.list_(pa.field("item", pa.float32(), nullable=False), TOP_K_EXPERTS_FIXED_WIDTH),
            nullable=False,
        ),
    ]
)

ATTN_SPANS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("anchor_id", pa.int64(), nullable=False),
        pa.field("visit_idx", pa.uint8(), nullable=False),
        pa.field("head_id", pa.uint8(), nullable=False),
        pa.field("span_kind", pa.string(), nullable=False),
        pa.field("attn_mass", pa.float32(), nullable=False),
    ]
)


def normalize_anchor_kind(raw: str) -> str:
    """Normalize `ExoAnchorKind` / Phenomenon Vault wire strings (`ALL_BUNDLE_ANCHOR_KINDS`)."""
    val = str(raw).strip().lower()
    if val == "post_probe_turn":
        return "post_probe_digest"
    if val not in ALL_BUNDLE_ANCHOR_KINDS:
        raise ValueError(f"Invalid anchor_kind {raw!r}; expected one of {ALL_BUNDLE_ANCHOR_KINDS}")
    return val


def normalize_arm_name(raw: str) -> str:
    """Validate `arm` string strictly against `stock | sham | patch | exomonad` (`1:1` with `D1ExperimentArm::from_str`)."""
    val = str(raw).strip().lower()
    if val == "exo_monad":
        return "exomonad"
    if val not in VALID_ARMS:
        raise ValueError(f"Invalid arm {raw!r}; expected one of {VALID_ARMS}")
    return val


def normalize_trajectory_role(raw: str | None) -> str:
    """Normalize `TrajectoryRole` wire strings (`primary | cf_baseline | cf_sibling:<u32>`)."""
    if raw is None:
        return "primary"
    val = str(raw).strip().lower()
    if val in ("", "primary", "primary_episode"):
        return "primary"
    if val in ("cf_baseline", "counterfactual_baseline"):
        return "cf_baseline"
    if val.startswith("cf_sibling:"):
        tail = val[len("cf_sibling:") :]
        if tail.isdigit():
            idx = int(tail)
            if 0 <= idx < (1 << 32):
                return f"cf_sibling:{idx}"
        raise ValueError(f"Invalid sibling_idx in trajectory_role {raw!r}")
    raise ValueError(
        f"Invalid trajectory_role {raw!r}; expected primary, cf_baseline, or cf_sibling:<u32>"
    )


def normalize_repo_slug(raw: Any) -> str | None:
    """Validate optional `RepoSlug` matching `portia_core::RepoSlug::try_new`."""
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if not norm:
        return None
    if len(norm) > 160 or not all(
        ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in "-_./" for ch in norm
    ):
        raise ValueError(f"Invalid repo_slug {raw!r}")
    return norm


def pad_or_trim_top8(
    expert_ids: Sequence[int],
    expert_weights: Sequence[float],
) -> tuple[list[int], list[float]]:
    """Normalize router top-k indices and weights to exact `fixed_size_list[8]` (`255` / `0.0` right-padded)."""
    if len(expert_ids) != len(expert_weights):
        raise ValueError(
            f"expert_ids length ({len(expert_ids)}) != expert_weights length ({len(expert_weights)})"
        )
    ids_out = [int(i) for i in expert_ids[:TOP_K_EXPERTS_FIXED_WIDTH]]
    w_out = [float(w) for w in expert_weights[:TOP_K_EXPERTS_FIXED_WIDTH]]
    for eid in ids_out:
        if not 0 <= eid <= 255:
            raise ValueError(f"expert_id {eid} out of uint8 range 0..255")
    while len(ids_out) < TOP_K_EXPERTS_FIXED_WIDTH:
        ids_out.append(PAD_EXPERT_ID_U8)
        w_out.append(0.0)
    return ids_out, w_out


@dataclass(frozen=True, slots=True)
class BundlePaths:
    """Canonical filesystem layout matching Rust `ParquetSafetensorsBundlePaths` (`lab_bridge.rs`)."""

    bundle_dir: Path
    anchors_parquet: Path
    expert_fires_parquet: Path
    attn_spans_parquet: Path
    states_safetensors: Path

    @classmethod
    def from_bundle_dir(cls, bundle_dir: Path | str) -> BundlePaths:
        root = Path(bundle_dir)
        return cls(
            bundle_dir=root,
            anchors_parquet=root / ANCHORS_FILENAME,
            expert_fires_parquet=root / EXPERT_FIRES_FILENAME,
            attn_spans_parquet=root / ATTN_SPANS_FILENAME,
            states_safetensors=root / STATES_FILENAME,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "bundle_dir": str(self.bundle_dir),
            "anchors_parquet": str(self.anchors_parquet),
            "expert_fires_parquet": str(self.expert_fires_parquet),
            "attn_spans_parquet": str(self.attn_spans_parquet),
            "states_safetensors": str(self.states_safetensors),
        }


@dataclass(frozen=True, slots=True)
class VerifiedBundleGeneration:
    """Immutable pinned `D1` generation handle resolved and verified once (`B11`)."""

    paths: BundlePaths
    pinned_dir: Path
    logical_bundle_dir: Path
    is_generational: bool
    manifest: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class _ResolvedReadPaths:
    paths: BundlePaths
    pinned_dir: Path
    is_generational: bool


def _path_looks_like_generation_dir(path: Path) -> bool:
    return path.name.startswith("gen_") and path.parent.name == GENERATIONS_DIRNAME


def _build_paths_in_pinned_dir(logical_bundle_dir: Path, pinned_dir: Path) -> BundlePaths:
    return BundlePaths(
        bundle_dir=logical_bundle_dir,
        anchors_parquet=pinned_dir / ANCHORS_FILENAME,
        expert_fires_parquet=pinned_dir / EXPERT_FIRES_FILENAME,
        attn_spans_parquet=pinned_dir / ATTN_SPANS_FILENAME,
        states_safetensors=pinned_dir / STATES_FILENAME,
    )


def parse_metadata_site_visits(metadata: Mapping[str, str] | None) -> list[int] | None:
    """Parse ordered `site_visits` from `states.safetensors` metadata (`site_visits` and/or
    `visit_steps_json`), failing closed if both keys exist and disagree (`B10`)."""
    if not metadata:
        return None

    def _parse_single(raw: str, key_name: str) -> list[int]:
        txt = raw.strip()
        if not txt:
            return []
        if txt.startswith("["):
            parsed = json.loads(txt)
            if not isinstance(parsed, list):
                raise ValueError(f"Metadata {key_name!r} must decode to a JSON array of ints")
            return [int(v) for v in parsed]
        return [int(part.strip()) for part in txt.split(",") if part.strip()]

    sv_meta = _parse_single(metadata["site_visits"], "site_visits") if "site_visits" in metadata else None
    vs_meta = (
        _parse_single(metadata["visit_steps_json"], "visit_steps_json")
        if "visit_steps_json" in metadata
        else None
    )
    if sv_meta is not None and vs_meta is not None and sv_meta != vs_meta:
        raise ValueError(
            f"states.safetensors metadata site_visits {sv_meta} != visit_steps_json {vs_meta}"
        )
    return sv_meta if sv_meta is not None else vs_meta


def extract_ordered_site_visits(
    sf: Any,
    *,
    expected_n_sites: int | None = None,
    allow_ordinal_fallback: bool = False,
) -> list[int]:
    """Extract ordered `site_visits` from an open `safetensors` handle, enforcing exact ordered
    agreement between the `site_visits` tensor and metadata (`site_visits` / `visit_steps_json`)
    and honoring legacy metadata visit lists before any ordinal fallback (`B10`)."""
    keys = set(sf.keys())
    raw_meta = {str(k): str(v) for k, v in (sf.metadata() or {}).items()}
    meta_visits = parse_metadata_site_visits(raw_meta)
    tensor_visits: list[int] | None = None
    if "site_visits" in keys:
        sv_t = sf.get_tensor("site_visits")
        if sv_t.ndim != 1:
            raise ValueError(f"Invalid site_visits tensor shape {tuple(sv_t.shape)}")
        tensor_visits = [int(v) for v in sv_t.tolist()]
    if tensor_visits is not None and meta_visits is not None and tensor_visits != meta_visits:
        raise ValueError(
            f"states.safetensors site_visits tensor {tensor_visits} != metadata {meta_visits}"
        )
    resolved = tensor_visits if tensor_visits is not None else meta_visits
    if resolved is None:
        if allow_ordinal_fallback and expected_n_sites is not None:
            resolved = list(range(int(expected_n_sites)))
        else:
            raise ValueError(
                "states.safetensors missing ordered 'site_visits' tensor and metadata"
            )
    if expected_n_sites is not None and len(resolved) != int(expected_n_sites):
        raise ValueError(
            f"states.safetensors site_visits length ({len(resolved)}) != n_sites ({expected_n_sites})"
        )
    return resolved


def _resolve_symlink_or_dir_once_with_retry(link_or_dir: Path, base_dir: Path) -> Path | None:
    last_dangling: Path | None = None
    for attempt in range(_RESOLVE_CURRENT_MAX_ATTEMPTS):
        try:
            st = os.lstat(link_or_dir)
        except FileNotFoundError:
            return None
        except OSError:
            return None

        mode = st.st_mode
        if os.path.samestat(st, st) and os.path.islink(link_or_dir):
            try:
                raw_target = Path(os.readlink(link_or_dir))
            except OSError:
                if attempt + 1 < _RESOLVE_CURRENT_MAX_ATTEMPTS:
                    time.sleep(0)
                    continue
                return last_dangling
            joined = (base_dir / raw_target) if not raw_target.is_absolute() else raw_target
            try:
                return joined.resolve(strict=True)
            except FileNotFoundError:
                last_dangling = joined
                if attempt + 1 < _RESOLVE_CURRENT_MAX_ATTEMPTS:
                    time.sleep(0)
                    continue
                return last_dangling
            except OSError:
                return joined
        elif (mode & 0o170000) == 0o040000:
            try:
                return link_or_dir.resolve(strict=True)
            except OSError:
                return link_or_dir
        else:
            return None
    return last_dangling


def _resolve_bundle_read_paths_detailed(
    bundle_dir: Path | str | BundlePaths | VerifiedBundleGeneration,
) -> _ResolvedReadPaths:
    if isinstance(bundle_dir, VerifiedBundleGeneration):
        return _ResolvedReadPaths(
            paths=bundle_dir.paths,
            pinned_dir=bundle_dir.pinned_dir,
            is_generational=bundle_dir.is_generational,
        )
    if isinstance(bundle_dir, BundlePaths):
        pinned = bundle_dir.anchors_parquet.parent
        return _ResolvedReadPaths(
            paths=bundle_dir,
            pinned_dir=pinned,
            is_generational=_path_looks_like_generation_dir(pinned),
        )
    root = Path(bundle_dir)

    # Case 1: Caller passed `<bundle_dir>/current` symlink directly as `bundle_dir`.
    if root.name == CURRENT_SYMLINK_NAME and os.path.islink(root):
        parent_base = root.parent if str(root.parent) else Path(".")
        pinned = _resolve_symlink_or_dir_once_with_retry(root, parent_base)
        if pinned is not None:
            return _ResolvedReadPaths(
                paths=_build_paths_in_pinned_dir(parent_base, pinned),
                pinned_dir=pinned,
                is_generational=True,
            )

    # Case 2: Standard generational bundle `<bundle_dir>/current -> generations/gen_<uuid>`.
    cur = root / CURRENT_SYMLINK_NAME
    pinned = _resolve_symlink_or_dir_once_with_retry(cur, root)
    if pinned is not None:
        is_gen = (CURRENT_SYMLINK_NAME not in pinned.parts) or _path_looks_like_generation_dir(pinned)
        return _ResolvedReadPaths(
            paths=_build_paths_in_pinned_dir(root, pinned),
            pinned_dir=pinned,
            is_generational=is_gen,
        )

    # Case 3: Caller passed `<bundle_dir>/generations/gen_<uuid>` directly or legacy flat `<bundle_dir>`.
    is_gen_dir = _path_looks_like_generation_dir(root)
    logical_root = root.parent.parent if is_gen_dir else root
    return _ResolvedReadPaths(
        paths=_build_paths_in_pinned_dir(logical_root, root),
        pinned_dir=root,
        is_generational=is_gen_dir,
    )


def resolve_and_verify_bundle_generation(
    bundle_dir: Path | str | BundlePaths | VerifiedBundleGeneration,
    *,
    allow_large_file_stat_cache: bool = False,
) -> VerifiedBundleGeneration:
    """Resolve `<bundle_dir>/current` **once** to an immutable `generations/gen_<uuid>` directory
    and verify `generation_manifest.json` SHA-256 digests and 4-member completeness (`B11`)."""
    if isinstance(bundle_dir, VerifiedBundleGeneration):
        return bundle_dir
    resolved = _resolve_bundle_read_paths_detailed(bundle_dir)
    manifest_obj: dict[str, Any] | None = None
    if _manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        manifest_obj = verify_generation_manifest(
            resolved.pinned_dir,
            allow_large_file_stat_cache=allow_large_file_stat_cache,
        )
    else:
        for req_name in REQUIRED_MEMBER_FILENAMES:
            req_path = resolved.pinned_dir / req_name
            if not req_path.is_file():
                raise FileNotFoundError(f"Missing bundle file: {req_path}")
    return VerifiedBundleGeneration(
        paths=resolved.paths,
        pinned_dir=resolved.pinned_dir,
        logical_bundle_dir=resolved.paths.bundle_dir,
        is_generational=resolved.is_generational,
        manifest=manifest_obj,
    )


def resolve_bundle_read_paths(
    bundle_dir: Path | str | BundlePaths | VerifiedBundleGeneration,
    *,
    verify: bool = False,
) -> BundlePaths:
    """Resolve `<bundle_dir>/current` **once** (with a bounded 3-attempt retry loop on concurrent
    swap + cleanup) into concrete immutable paths inside `<bundle_dir>/generations/gen_<uuid>/`
    (never containing `/current/`), falling back to `<bundle_dir>/` for legacy flat bundles (`[R2-15]`)."""
    if verify:
        return resolve_and_verify_bundle_generation(bundle_dir).paths
    resolved = _resolve_bundle_read_paths_detailed(bundle_dir)
    return resolved.paths


resolve_bundle_paths = resolve_bundle_read_paths


@dataclass(slots=True)
class AnchorRecord:
    """Single row in `anchors.parquet` (`anchor_id` indexes row `0..N-1` of `states.safetensors`)."""

    anchor_id: int
    parent_anchor_id: int | None
    run_id: str
    task_id: str
    arm: str
    habitat: str
    actor_id: str = "root"
    role_stance: str = "implementer"
    turn_seq: int = 0
    anchor_kind: str = "turn_open_think"
    tok_idx: int = 0
    channel: str = "content_text"
    exit_code: int | None = None
    mutated: bool | None = None
    bounced: bool = False
    kv_tokens: int = 0
    orient_entropy_nats: float | None = None
    opcode_margin_logits: float | None = None
    v41_whitened_max_lag4_cos: float | None = None
    h0_pass: bool | None = None
    payload_preview: str = ""
    obs_preview: str = ""
    actor_path: str | None = None
    route_score_domain: str | None = None
    emitted_token_id: int | None = None
    phenomenon_tag: str | None = None
    repo_slug: str | None = None
    trajectory_role: str = "primary"


@dataclass(slots=True)
class ExpertFireRecord:
    """Single `(anchor_id, visit_idx, layer)` router top-8 row in `expert_fires.parquet`."""

    anchor_id: int
    visit_idx: int
    layer: int
    top8_ids: list[int]
    top8_weights: list[float]


@dataclass(slots=True)
class AttnSpanRecord:
    """Single `(anchor_id, visit_idx, head_id, span_kind)` Global-hub row in `attn_spans.parquet`."""

    anchor_id: int
    visit_idx: int
    head_id: int
    span_kind: str
    attn_mass: float


@dataclass(slots=True)
class QueriedAnchorTensors:
    """Zero-copy mmap slice result from `query_anchor_tensors`."""

    anchor_ids: torch.Tensor
    site_visits: torch.Tensor
    tensors: dict[str, torch.Tensor]
    anchors_table: pa.Table
    elapsed_ms: float

    @property
    def mlp_in(self) -> torch.Tensor:
        return self.tensors["mlp_in"]

    @property
    def resid_post(self) -> torch.Tensor:
        return self.tensors["resid_post"]

    def __getitem__(self, key: str) -> Any:
        if key == "anchor_ids":
            return self.anchor_ids
        if key == "site_visits":
            return self.site_visits
        if key == "anchors_table":
            return self.anchors_table
        if key == "elapsed_ms":
            return self.elapsed_ms
        return self.tensors[key]


class _RefCountedRLock:
    __slots__ = ("rlock", "refs")

    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.refs = 0


_LOCK_TLS = threading.local()
_QUERY_DUCKDB_TLS = threading.local()
_INPROC_LOCK_GUARD = threading.Lock()
_INPROC_LOCKS: dict[str, _RefCountedRLock] = {}
_VERIFIED_DIGEST_CACHE_LOCK = threading.Lock()
_VERIFIED_DIGEST_CACHE: dict[tuple[str, int, int, int, int, str], bool] = {}


def _tmp_sibling_path(dest: Path) -> Path:
    return dest.with_name(
        f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    )


def _fsync_path(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _sha256_open_handle(fh: Any) -> str:
    fh.seek(0)
    if hasattr(hashlib, "file_digest"):
        digest_hex = hashlib.file_digest(fh, "sha256").hexdigest()
    else:
        h = hashlib.sha256()
        while True:
            chunk = fh.read(_SHA256_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
        digest_hex = h.hexdigest()
    fh.seek(0)
    return digest_hex


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return _sha256_open_handle(f)


def _is_safe_single_filename(name: str) -> bool:
    if not name or "/" in name or "\\" in name or "\x00" in name or name in (".", ".."):
        return False
    p = Path(name)
    return len(p.parts) == 1 and p.parts[0] == name


def _is_valid_sha256_hex(raw: Any) -> bool:
    if not isinstance(raw, str) or len(raw) != 64:
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in raw)


def _manifest_present_or_required(pinned_dir: Path, is_generational: bool) -> bool:
    return is_generational or os.path.lexists(pinned_dir / GENERATION_MANIFEST_FILENAME)


def verify_generation_manifest(
    gen_dir: Path | str,
    *,
    expected_n_anchors: int | None = None,
    actual_digests: Mapping[str, str] | None = None,
    allow_large_file_stat_cache: bool = False,
) -> dict[str, Any]:
    """Verify `generation_manifest.json` (`schema_version`, `generation_uuid`, `n_anchors`, exact 4
    member filenames, and streaming SHA-256 digests), failing closed with `ValueError` (`[R2-15]`)."""
    gdir = Path(gen_dir)
    manifest_path = gdir / GENERATION_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: missing required {GENERATION_MANIFEST_FILENAME}"
        )
    try:
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: invalid JSON ({exc})"
        ) from exc
    if not isinstance(manifest_obj, dict):
        raise ValueError(f"CorruptBundleManifest at {manifest_path}: expected JSON object")

    schema_ver = manifest_obj.get("schema_version")
    if schema_ver != BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: schema_version={schema_ver!r} != {BUNDLE_SCHEMA_VERSION!r}"
        )

    gen_uuid = manifest_obj.get("generation_uuid")
    if not isinstance(gen_uuid, str) or not _is_safe_single_filename(gen_uuid.strip()):
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: invalid generation_uuid={gen_uuid!r}"
        )

    raw_n_anchors = manifest_obj.get("n_anchors")
    if isinstance(raw_n_anchors, bool) or not isinstance(raw_n_anchors, int) or raw_n_anchors < 0:
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: invalid n_anchors={raw_n_anchors!r}"
        )
    if expected_n_anchors is not None and raw_n_anchors != expected_n_anchors:
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: n_anchors={raw_n_anchors} != actual {expected_n_anchors}"
        )

    files_map = manifest_obj.get("files")
    if not isinstance(files_map, dict):
        raise ValueError(f"CorruptBundleManifest at {manifest_path}: missing `files` object")

    for raw_key in files_map:
        if not isinstance(raw_key, str) or not _is_safe_single_filename(raw_key):
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: invalid or path-traversal member {raw_key!r}"
            )
        if raw_key not in REQUIRED_MEMBER_FILENAMES:
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: unexpected member {raw_key!r}"
            )

    total_disk_bytes = 0
    member_stats: dict[str, os.stat_result] = {}
    for req_name in REQUIRED_MEMBER_FILENAMES:
        if req_name not in files_map:
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: missing required member {req_name!r}"
            )
        if not _is_valid_sha256_hex(files_map[req_name]):
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: malformed SHA-256 hex for {req_name!r}"
            )
        if actual_digests is None or req_name not in actual_digests:
            mpath = gdir / req_name
            if not mpath.is_file():
                raise FileNotFoundError(f"Missing bundle member referenced by manifest: {mpath}")
            st = mpath.stat()
            member_stats[req_name] = st
            total_disk_bytes += int(st.st_size)

    use_stat_cache = allow_large_file_stat_cache and total_disk_bytes > _UNCACHED_HASH_MAX_TOTAL_BYTES

    for req_name in REQUIRED_MEMBER_FILENAMES:
        expected_sha = str(files_map[req_name]).lower()
        if actual_digests is not None and req_name in actual_digests:
            actual_sha = actual_digests[req_name].lower()
        else:
            mpath = gdir / req_name
            st = member_stats[req_name]
            cache_key = (
                str(mpath),
                int(st.st_dev),
                int(st.st_ino),
                int(st.st_mtime_ns),
                int(st.st_size),
                expected_sha,
            )
            if use_stat_cache:
                with _VERIFIED_DIGEST_CACHE_LOCK:
                    if _VERIFIED_DIGEST_CACHE.get(cache_key) is True:
                        continue
            actual_sha = _sha256_file(mpath)
            if actual_sha == expected_sha and use_stat_cache:
                with _VERIFIED_DIGEST_CACHE_LOCK:
                    if len(_VERIFIED_DIGEST_CACHE) >= 512:
                        _VERIFIED_DIGEST_CACHE.clear()
                    _VERIFIED_DIGEST_CACHE[cache_key] = True
        if actual_sha != expected_sha:
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: SHA-256 mismatch on {req_name} "
                f"(expected {expected_sha}, actual {actual_sha})"
            )

    return manifest_obj


def _prune_stale_generations(root_dir: Path, active_gen_name: str) -> None:
    gens_root = root_dir / GENERATIONS_DIRNAME
    if not gens_root.is_dir():
        return
    cur_link = root_dir / CURRENT_SYMLINK_NAME
    current_target_name: str | None = None
    try:
        current_target_name = Path(os.readlink(cur_link)).name
    except OSError:
        pass

    now = time.time()
    candidates: list[tuple[float, str, Path]] = []
    try:
        entries = list(gens_root.iterdir())
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith("gen_"):
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        if (st.st_mode & 0o170000) != 0o040000:
            continue
        candidates.append((float(st.st_mtime), entry.name, entry))

    if len(candidates) <= MIN_RETAINED_GENERATIONS:
        return

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for idx, (mtime, name, path) in enumerate(candidates):
        if idx < MIN_RETAINED_GENERATIONS:
            continue
        if name == active_gen_name or name == current_target_name:
            continue
        if (now - mtime) >= MIN_GENERATION_PRUNE_AGE_SECS:
            shutil.rmtree(path, ignore_errors=True)


@contextmanager
def _acquire_d1_bundle_lock(bundle_dir: Path) -> Iterator[None]:
    """Acquire both ref-counted in-process `RLock` (`0` table leak) and cross-process `fcntl.flock(LOCK_EX)`."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    lock_path = (bundle_dir / D1_LOCK_FILENAME).resolve()
    key = str(lock_path)
    with _INPROC_LOCK_GUARD:
        entry = _INPROC_LOCKS.get(key)
        if entry is None:
            entry = _RefCountedRLock()
            _INPROC_LOCKS[key] = entry
        entry.refs += 1
    try:
        held_map: dict[str, int] = getattr(_LOCK_TLS, "held", None) or {}
        _LOCK_TLS.held = held_map
        with entry.rlock:
            depth = held_map.get(key, 0)
            if depth > 0:
                held_map[key] = depth + 1
                try:
                    yield
                finally:
                    held_map[key] = depth
                return
            lock_f = lock_path.open("a+b")
            try:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                held_map[key] = 1
                try:
                    yield
                finally:
                    held_map.pop(key, None)
                    try:
                        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
            finally:
                lock_f.close()
    finally:
        with _INPROC_LOCK_GUARD:
            entry.refs -= 1
            if entry.refs <= 0 and _INPROC_LOCKS.get(key) is entry:
                _INPROC_LOCKS.pop(key, None)


def _write_parquet_atomic(table: pa.Table, dest: Path) -> None:
    tmp = _tmp_sibling_path(dest)
    pq.write_table(table, tmp, compression="zstd")
    _fsync_path(tmp)
    os.replace(tmp, dest)


def _save_safetensors_atomic(
    tensors: dict[str, torch.Tensor],
    dest: Path,
    metadata: dict[str, str],
) -> None:
    tmp = _tmp_sibling_path(dest)
    save_file(tensors, str(tmp), metadata=metadata)
    _fsync_path(tmp)
    os.replace(tmp, dest)


def _hardlink_or_copy_atomic(src: Path, dest: Path) -> None:
    tmp = _tmp_sibling_path(dest)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
        _fsync_path(tmp)
    os.replace(tmp, dest)


def _publish_generation_unlocked(
    root_dir: Path,
    *,
    n_anchors: int,
    anchors_table: pa.Table,
    ef_table: pa.Table | None = None,
    as_table: pa.Table | None = None,
    states_tensors: dict[str, torch.Tensor] | None = None,
    states_metadata: dict[str, str] | None = None,
    reuse_paths: BundlePaths | None = None,
) -> BundlePaths:
    """Write a complete 4-file generation under `<bundle_dir>/generations/gen_<uuid>/`, `fsync`,
    atomically swap `<bundle_dir>/current`, and refresh top-level hardlinks (`R-8`)."""
    gen_uuid = uuid.uuid4().hex
    gens_root = root_dir / GENERATIONS_DIRNAME
    gen_dir = gens_root / f"gen_{gen_uuid}"
    gen_dir.mkdir(parents=True, exist_ok=False)

    gen_paths = BundlePaths.from_bundle_dir(gen_dir)
    _write_parquet_atomic(anchors_table, gen_paths.anchors_parquet)

    if ef_table is not None:
        _write_parquet_atomic(ef_table, gen_paths.expert_fires_parquet)
    elif reuse_paths is not None:
        _hardlink_or_copy_atomic(reuse_paths.expert_fires_parquet, gen_paths.expert_fires_parquet)
    else:
        raise ValueError("Missing expert_fires table or reuse_paths")

    if as_table is not None:
        _write_parquet_atomic(as_table, gen_paths.attn_spans_parquet)
    elif reuse_paths is not None:
        _hardlink_or_copy_atomic(reuse_paths.attn_spans_parquet, gen_paths.attn_spans_parquet)
    else:
        raise ValueError("Missing attn_spans table or reuse_paths")

    if states_tensors is not None and states_metadata is not None:
        _save_safetensors_atomic(states_tensors, gen_paths.states_safetensors, metadata=states_metadata)
    elif reuse_paths is not None:
        _hardlink_or_copy_atomic(reuse_paths.states_safetensors, gen_paths.states_safetensors)
    else:
        raise ValueError("Missing states_tensors or reuse_paths")

    manifest_obj = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "generation_uuid": gen_uuid,
        "n_anchors": int(n_anchors),
        "files": {
            ANCHORS_FILENAME: _sha256_file(gen_paths.anchors_parquet),
            EXPERT_FIRES_FILENAME: _sha256_file(gen_paths.expert_fires_parquet),
            ATTN_SPANS_FILENAME: _sha256_file(gen_paths.attn_spans_parquet),
            STATES_FILENAME: _sha256_file(gen_paths.states_safetensors),
        },
    }
    manifest_path = gen_dir / GENERATION_MANIFEST_FILENAME
    manifest_tmp = _tmp_sibling_path(manifest_path)
    manifest_tmp.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _fsync_path(manifest_tmp)
    os.replace(manifest_tmp, manifest_path)
    _fsync_path(gen_dir)
    _fsync_path(gens_root)

    # Atomically swap `<bundle_dir>/current` -> `generations/gen_<uuid>` before refreshing top-level hardlinks:
    current_link = root_dir / CURRENT_SYMLINK_NAME
    tmp_link = root_dir / f".{CURRENT_SYMLINK_NAME}.tmp.{os.getpid()}.{threading.get_ident()}.{gen_uuid[:8]}"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(f"{GENERATIONS_DIRNAME}/{gen_dir.name}", tmp_link)
    os.replace(tmp_link, current_link)
    _fsync_path(root_dir)

    top_paths = BundlePaths.from_bundle_dir(root_dir)
    _hardlink_or_copy_atomic(gen_paths.anchors_parquet, top_paths.anchors_parquet)
    _hardlink_or_copy_atomic(gen_paths.expert_fires_parquet, top_paths.expert_fires_parquet)
    _hardlink_or_copy_atomic(gen_paths.attn_spans_parquet, top_paths.attn_spans_parquet)
    _hardlink_or_copy_atomic(gen_paths.states_safetensors, top_paths.states_safetensors)
    _fsync_path(root_dir)
    _prune_stale_generations(root_dir, gen_dir.name)
    return top_paths


def _assert_zero_float_vector_columns(
    schema: pa.Schema, filename: str, *, allow_top8_weights: bool = False
) -> None:
    """Enforce `0` `FLOAT[D]` vector columns in Parquet (`exo_v2_3 §1` Non-Negotiable Invariant #2)."""
    for field in schema:
        ftype = field.type
        if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
            val_type = ftype.value_type
            if pa.types.is_floating(val_type):
                if (
                    allow_top8_weights
                    and field.name == "top8_weights"
                    and pa.types.is_fixed_size_list(ftype)
                    and ftype.list_size == TOP_K_EXPERTS_FIXED_WIDTH
                ):
                    continue
                raise ValueError(
                    f"Forbidden float-vector column {field.name!r} ({ftype}) in {filename}: "
                    "all hidden-state float vectors must reside in states.safetensors"
                )


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    txt = str(val)
    return txt if txt != "" else None


def _coerce_anchor_dict(rec: AnchorRecord | Mapping[str, Any]) -> dict[str, Any]:
    raw = (
        dict(rec)
        if isinstance(rec, Mapping)
        else {
            "anchor_id": rec.anchor_id,
            "parent_anchor_id": rec.parent_anchor_id,
            "run_id": rec.run_id,
            "task_id": rec.task_id,
            "arm": rec.arm,
            "habitat": rec.habitat,
            "actor_id": rec.actor_id,
            "role_stance": rec.role_stance,
            "turn_seq": rec.turn_seq,
            "anchor_kind": rec.anchor_kind,
            "tok_idx": rec.tok_idx,
            "channel": rec.channel,
            "exit_code": rec.exit_code,
            "mutated": rec.mutated,
            "bounced": rec.bounced,
            "kv_tokens": rec.kv_tokens,
            "orient_entropy_nats": rec.orient_entropy_nats,
            "opcode_margin_logits": rec.opcode_margin_logits,
            "v41_whitened_max_lag4_cos": rec.v41_whitened_max_lag4_cos,
            "h0_pass": rec.h0_pass,
            "payload_preview": rec.payload_preview,
            "obs_preview": rec.obs_preview,
            "actor_path": rec.actor_path,
            "route_score_domain": rec.route_score_domain,
            "emitted_token_id": rec.emitted_token_id,
            "phenomenon_tag": rec.phenomenon_tag,
            "repo_slug": rec.repo_slug,
            "trajectory_role": rec.trajectory_role,
        }
    )
    aid = int(raw["anchor_id"])
    pid_raw = raw.get("parent_anchor_id")
    pid = None if pid_raw is None else int(pid_raw)
    if pid is not None and pid == aid:
        raise ValueError(f"anchor_id={aid} cannot have self-referential parent_anchor_id={pid}")
    run_id_val = raw.get("run_id")
    if run_id_val is None or str(run_id_val) == "":
        run_id_val = raw.get("episode_id") or "default"
    raw_arm = raw.get("arm")
    arm_raw = "stock" if raw_arm is None or str(raw_arm).strip() == "" else str(raw_arm)
    return {
        "anchor_id": aid,
        "parent_anchor_id": pid,
        "run_id": str(run_id_val),
        "task_id": str(raw["task_id"]),
        "arm": normalize_arm_name(arm_raw),
        "habitat": str(raw.get("habitat") if raw.get("habitat") is not None else "swe"),
        "actor_id": str(raw.get("actor_id") or "root"),
        "role_stance": str(raw.get("role_stance") or "implementer"),
        "turn_seq": int(raw.get("turn_seq", raw.get("turn_id", 0))),
        "anchor_kind": normalize_anchor_kind(str(raw.get("anchor_kind") or "cot_end_handoff")),
        "tok_idx": int(raw.get("tok_idx", 0)),
        "channel": str(raw.get("channel") or "content_text"),
        "exit_code": None if raw.get("exit_code") is None else int(raw["exit_code"]),
        "mutated": None if raw.get("mutated") is None else bool(raw["mutated"]),
        "bounced": bool(raw.get("bounced", False)),
        "kv_tokens": int(raw.get("kv_tokens", 0)),
        "orient_entropy_nats": (
            None if raw.get("orient_entropy_nats") is None else float(raw["orient_entropy_nats"])
        ),
        "opcode_margin_logits": (
            None if raw.get("opcode_margin_logits") is None else float(raw["opcode_margin_logits"])
        ),
        "v41_whitened_max_lag4_cos": (
            None
            if raw.get("v41_whitened_max_lag4_cos") is None
            else float(raw["v41_whitened_max_lag4_cos"])
        ),
        "h0_pass": None if raw.get("h0_pass") is None else bool(raw["h0_pass"]),
        "payload_preview": str(raw.get("payload_preview") or ""),
        "obs_preview": str(raw.get("obs_preview") or ""),
        "actor_path": _opt_str(raw.get("actor_path")),
        "route_score_domain": _opt_str(raw.get("route_score_domain")),
        "emitted_token_id": (
            None if raw.get("emitted_token_id") is None else int(raw["emitted_token_id"])
        ),
        "phenomenon_tag": _opt_str(raw.get("phenomenon_tag")),
        "repo_slug": normalize_repo_slug(raw.get("repo_slug")),
        "trajectory_role": normalize_trajectory_role(raw.get("trajectory_role")),
    }


def _coerce_bool_presence_mask(
    raw_mask: Sequence[bool] | torch.Tensor | None,
    n_anchors: int,
    has_tensor: bool,
    mask_name: str,
) -> torch.Tensor | None:
    if raw_mask is None:
        return None
    if isinstance(raw_mask, torch.Tensor):
        if raw_mask.dtype != torch.bool or raw_mask.ndim != 1:
            raise ValueError(f"{mask_name} tensor must be 1D torch.bool, got {raw_mask.dtype} {tuple(raw_mask.shape)}")
        mask_t = raw_mask.detach().cpu().contiguous()
    else:
        mask_t = torch.tensor([bool(x) for x in raw_mask], dtype=torch.bool)
    if int(mask_t.shape[0]) != n_anchors:
        raise ValueError(f"{mask_name} length ({int(mask_t.shape[0])}) != n_anchors ({n_anchors})")
    if not has_tensor and bool(mask_t.any().item()):
        raise ValueError(f"{mask_name} has True entries while corresponding tensor is None")
    return mask_t


def _write_unified_bundle_unlocked(
    root_dir: Path,
    *,
    anchors: Sequence[AnchorRecord | Mapping[str, Any]],
    mlp_in: torch.Tensor,
    resid_post: torch.Tensor,
    site_visits: Sequence[int] | torch.Tensor,
    h_final: torch.Tensor | None = None,
    h_final_present: Sequence[bool] | torch.Tensor | None = None,
    final_input_alpha: torch.Tensor | None = None,
    final_input_alpha_present: Sequence[bool] | torch.Tensor | None = None,
    expert_fires: Sequence[ExpertFireRecord | Mapping[str, Any]] = (),
    attn_spans: Sequence[AttnSpanRecord | Mapping[str, Any]] = (),
    extra_metadata: Mapping[str, str] | None = None,
) -> BundlePaths:
    norm_anchors = [_coerce_anchor_dict(a) for a in anchors]
    n_anchors = len(norm_anchors)
    for expected_id, row in enumerate(norm_anchors):
        if row["anchor_id"] != expected_id:
            raise ValueError(
                f"anchors[{expected_id}].anchor_id={row['anchor_id']} must equal contiguous row index {expected_id}"
            )
        pid = row["parent_anchor_id"]
        if pid is not None and not 0 <= pid < n_anchors:
            raise ValueError(
                f"anchor_id={expected_id} has out-of-bounds parent_anchor_id={pid} (n_anchors={n_anchors})"
            )

    if isinstance(site_visits, torch.Tensor):
        sv_tensor = site_visits.detach().cpu().to(torch.int16).contiguous()
    else:
        sv_tensor = torch.tensor([int(v) for v in site_visits], dtype=torch.int16)
    if sv_tensor.ndim != 1:
        raise ValueError(f"site_visits must be 1D, got {tuple(sv_tensor.shape)}")
    sv_list = [int(v) for v in sv_tensor.tolist()]
    n_sites = int(sv_tensor.shape[0])
    if n_sites == 0 and any(
        r["anchor_kind"] in ("k_div", "k_div_pre_cursor") or r["trajectory_role"] != "primary"
        for r in norm_anchors
    ):
        raise ValueError("k_div and counterfactual rows require n_sites >= 1 captured hidden states")

    if mlp_in.ndim != 3 or resid_post.ndim != 3:
        raise ValueError(
            f"mlp_in {tuple(mlp_in.shape)} and resid_post {tuple(resid_post.shape)} must be 3D [N_anchors, n_sites, D]"
        )
    if tuple(mlp_in.shape) != tuple(resid_post.shape):
        raise ValueError(
            f"mlp_in shape {tuple(mlp_in.shape)} != resid_post shape {tuple(resid_post.shape)}"
        )
    if int(mlp_in.shape[0]) != n_anchors or int(mlp_in.shape[1]) != n_sites:
        raise ValueError(
            f"states shape {tuple(mlp_in.shape)} incompatible with (n_anchors={n_anchors}, n_sites={n_sites})"
        )
    hidden_size = int(mlp_in.shape[2])
    if hidden_size < 1:
        raise ValueError("hidden_size D must be >= 1")
    if n_anchors > 0 and (
        not torch.isfinite(mlp_in.float()).all() or not torch.isfinite(resid_post.float()).all()
    ):
        raise ValueError("mlp_in and resid_post must contain strictly finite values")

    hf_mask = _coerce_bool_presence_mask(
        h_final_present, n_anchors, h_final is not None, "h_final_present"
    )
    hf_tensor: torch.Tensor | None = None
    if h_final is not None:
        if h_final.ndim != 2 or tuple(int(x) for x in h_final.shape) != (n_anchors, hidden_size):
            raise ValueError(
                f"h_final shape {tuple(h_final.shape)} incompatible with (n_anchors={n_anchors}, hidden_size={hidden_size})"
            )
        if n_anchors > 0 and not torch.isfinite(h_final.float()).all():
            raise ValueError("h_final must contain strictly finite values")
        hf_tensor = h_final.detach().cpu().to(torch.bfloat16).contiguous()
        if hf_mask is not None and not bool(hf_mask.all().item()):
            hf_tensor = torch.where(hf_mask.unsqueeze(-1), hf_tensor, torch.zeros_like(hf_tensor))

    alpha_mask = _coerce_bool_presence_mask(
        final_input_alpha_present, n_anchors, final_input_alpha is not None, "final_input_alpha_present"
    )
    alpha_tensor: torch.Tensor | None = None
    if final_input_alpha is not None:
        if final_input_alpha.ndim not in (1, 2) or int(final_input_alpha.shape[0]) != n_anchors:
            raise ValueError(
                f"final_input_alpha shape {tuple(final_input_alpha.shape)} incompatible with n_anchors={n_anchors}"
            )
        if final_input_alpha.ndim == 2 and int(final_input_alpha.shape[1]) not in (1, 5):
            raise ValueError(
                f"final_input_alpha cols {int(final_input_alpha.shape[1])} must be 1 or 5"
            )
        if n_anchors > 0 and not torch.isfinite(final_input_alpha.float()).all():
            raise ValueError("final_input_alpha must contain strictly finite values")
        alpha_tensor = final_input_alpha.detach().cpu().to(torch.bfloat16).contiguous()
        if alpha_mask is not None and not bool(alpha_mask.all().item()):
            m_view = alpha_mask if alpha_tensor.ndim == 1 else alpha_mask.unsqueeze(-1)
            alpha_tensor = torch.where(m_view, alpha_tensor, torch.zeros_like(alpha_tensor))

    anchors_cols = {
        field.name: [row[field.name] for row in norm_anchors]
        for field in ANCHORS_ARROW_SCHEMA
    }
    anchors_table = pa.Table.from_pydict(anchors_cols, schema=ANCHORS_ARROW_SCHEMA)
    _assert_zero_float_vector_columns(anchors_table.schema, ANCHORS_FILENAME)

    ef_anchor_ids: list[int] = []
    ef_visits: list[int] = []
    ef_layers: list[int] = []
    ef_top8_ids: list[list[int]] = []
    ef_top8_weights: list[list[float]] = []
    for ef in expert_fires:
        if isinstance(ef, Mapping):
            aid = int(ef["anchor_id"])
            v_idx = int(ef["visit_idx"])
            lyr = int(ef["layer"])
            raw_ids = ef["top8_ids"]
            raw_w = ef["top8_weights"]
        else:
            aid = int(ef.anchor_id)
            v_idx = int(ef.visit_idx)
            lyr = int(ef.layer)
            raw_ids = ef.top8_ids
            raw_w = ef.top8_weights
        if not 0 <= aid < n_anchors:
            raise ValueError(f"expert_fires anchor_id={aid} out of 0..{n_anchors}")
        ids8, w8 = pad_or_trim_top8(raw_ids, raw_w)
        ef_anchor_ids.append(aid)
        ef_visits.append(v_idx)
        ef_layers.append(lyr)
        ef_top8_ids.append(ids8)
        ef_top8_weights.append(w8)

    ef_table = pa.Table.from_pydict(
        {
            "anchor_id": ef_anchor_ids,
            "visit_idx": ef_visits,
            "layer": ef_layers,
            "top8_ids": ef_top8_ids,
            "top8_weights": ef_top8_weights,
        },
        schema=EXPERT_FIRES_ARROW_SCHEMA,
    )
    _assert_zero_float_vector_columns(ef_table.schema, EXPERT_FIRES_FILENAME, allow_top8_weights=True)

    as_anchor_ids: list[int] = []
    as_visits: list[int] = []
    as_heads: list[int] = []
    as_kinds: list[str] = []
    as_masses: list[float] = []
    for sp in attn_spans:
        if isinstance(sp, Mapping):
            aid = int(sp["anchor_id"])
            v_idx = int(sp["visit_idx"])
            hid = int(sp["head_id"])
            skind = str(sp["span_kind"])
            mass = float(sp["attn_mass"])
        else:
            aid = int(sp.anchor_id)
            v_idx = int(sp.visit_idx)
            hid = int(sp.head_id)
            skind = str(sp.span_kind)
            mass = float(sp.attn_mass)
        if not 0 <= aid < n_anchors:
            raise ValueError(f"attn_spans anchor_id={aid} out of 0..{n_anchors}")
        as_anchor_ids.append(aid)
        as_visits.append(v_idx)
        as_heads.append(hid)
        as_kinds.append(skind)
        as_masses.append(mass)

    as_table = pa.Table.from_pydict(
        {
            "anchor_id": as_anchor_ids,
            "visit_idx": as_visits,
            "head_id": as_heads,
            "span_kind": as_kinds,
            "attn_mass": as_masses,
        },
        schema=ATTN_SPANS_ARROW_SCHEMA,
    )
    _assert_zero_float_vector_columns(as_table.schema, ATTN_SPANS_FILENAME)

    meta = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "n_anchors": str(n_anchors),
        "n_sites": str(n_sites),
        "hidden_size": str(hidden_size),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)
    parsed_extra_sv = parse_metadata_site_visits(meta)
    if parsed_extra_sv is not None and parsed_extra_sv != sv_list:
        raise ValueError(
            f"extra_metadata site_visits {parsed_extra_sv} != site_visits tensor {sv_list}"
        )
    meta["site_visits"] = json.dumps(sv_list)
    meta["visit_steps_json"] = json.dumps(sv_list)

    states_tensors: dict[str, torch.Tensor] = {
        "mlp_in": mlp_in.detach().cpu().to(torch.bfloat16).contiguous(),
        "resid_post": resid_post.detach().cpu().to(torch.bfloat16).contiguous(),
        "site_visits": sv_tensor,
    }
    if hf_tensor is not None:
        states_tensors["h_final"] = hf_tensor
        if hf_mask is not None:
            states_tensors["h_final_present"] = hf_mask
    if alpha_tensor is not None:
        states_tensors["final_input_alpha"] = alpha_tensor
        if alpha_mask is not None:
            states_tensors["final_input_alpha_present"] = alpha_mask

    published = _publish_generation_unlocked(
        root_dir,
        n_anchors=n_anchors,
        anchors_table=anchors_table,
        ef_table=ef_table,
        as_table=as_table,
        states_tensors=states_tensors,
        states_metadata=meta,
    )
    validate_unified_bundle(root_dir)
    return published


def write_unified_bundle(
    bundle_dir: Path | str,
    *,
    anchors: Sequence[AnchorRecord | Mapping[str, Any]],
    mlp_in: torch.Tensor,
    resid_post: torch.Tensor,
    site_visits: Sequence[int] | torch.Tensor,
    h_final: torch.Tensor | None = None,
    h_final_present: Sequence[bool] | torch.Tensor | None = None,
    final_input_alpha: torch.Tensor | None = None,
    final_input_alpha_present: Sequence[bool] | torch.Tensor | None = None,
    expert_fires: Sequence[ExpertFireRecord | Mapping[str, Any]] = (),
    attn_spans: Sequence[AttnSpanRecord | Mapping[str, Any]] = (),
    extra_metadata: Mapping[str, str] | None = None,
) -> BundlePaths:
    """Write `{anchors, expert_fires, attn_spans}.parquet ⋈ states.safetensors` atomically via
    generational `generations/gen_<uuid>` publication + `current` swap under `.d1.lock` (`R-8`)."""
    root_dir = Path(bundle_dir)
    with _acquire_d1_bundle_lock(root_dir):
        return _write_unified_bundle_unlocked(
            root_dir,
            anchors=anchors,
            mlp_in=mlp_in,
            resid_post=resid_post,
            site_visits=site_visits,
            h_final=h_final,
            h_final_present=h_final_present,
            final_input_alpha=final_input_alpha,
            final_input_alpha_present=final_input_alpha_present,
            expert_fires=expert_fires,
            attn_spans=attn_spans,
            extra_metadata=extra_metadata,
        )


def append_states_safetensors(
    dest_path: Path | str,
    next_source: Path | str | bytes,
) -> dict[str, Any]:
    """Append `next_source` `states.safetensors` onto `dest_path` atomically with `1:1` parity to
    Rust `append_d1_states_safetensors` (`B10`):
    - Enforces ordered `site_visits` equality across both tensor-backed and metadata-only slabs,
    - Preserves native tensor dtypes (`BF16` or `F32`) and ancillary metadata/tensors,
    - Preserves measured `h_final` / `final_input_alpha` rows across partial appends via `BOOL`
      `h_final_present` / `final_input_alpha_present` masks (`0` whole-column drop).
    """
    from safetensors.torch import load as load_safetensors_bytes

    dest = Path(dest_path)
    tmp_next: Path | None = None
    if isinstance(next_source, (bytes, bytearray)):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_next = _tmp_sibling_path(dest)
        tmp_next.write_bytes(bytes(next_source))
        next_file = tmp_next
    else:
        next_file = Path(next_source)

    def _read_slab(p: Path) -> tuple[dict[str, torch.Tensor], dict[str, str], list[int]]:
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            meta = {str(k): str(v) for k, v in (sf.metadata() or {}).items()}
            keys = set(sf.keys())
            for rk in ("mlp_in", "resid_post"):
                if rk not in keys:
                    raise ValueError(f"{p} missing required tensor {rk!r}")
            t_map = {k: sf.get_tensor(k) for k in sorted(keys)}
            mlp_t = t_map["mlp_in"]
            res_t = t_map["resid_post"]
            if mlp_t.ndim != 3 or tuple(mlp_t.shape) != tuple(res_t.shape):
                raise ValueError(f"{p} mismatched 3D state shapes: {tuple(mlp_t.shape)} vs {tuple(res_t.shape)}")
            if mlp_t.dtype not in (torch.bfloat16, torch.float32) or res_t.dtype != mlp_t.dtype:
                raise ValueError(f"{p} unsupported or mismatched state dtypes: {mlp_t.dtype} vs {res_t.dtype}")
            sv = extract_ordered_site_visits(
                sf, expected_n_sites=int(mlp_t.shape[1]), allow_ordinal_fallback=False
            )
            return t_map, meta, sv

    try:
        next_tensors, next_meta, next_sv = _read_slab(next_file)
        next_n, n_sites, hidden_size = (int(x) for x in next_tensors["mlp_in"].shape)
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            out_meta = dict(next_meta)
            out_meta.setdefault("schema_version", BUNDLE_SCHEMA_VERSION)
            out_meta["n_anchors"] = str(next_n)
            out_meta["n_sites"] = str(n_sites)
            out_meta["hidden_size"] = str(hidden_size)
            out_meta["site_visits"] = json.dumps(next_sv)
            out_meta["visit_steps_json"] = json.dumps(next_sv)
            out_tensors = dict(next_tensors)
            out_tensors["site_visits"] = torch.tensor(next_sv, dtype=torch.int16)
            _save_safetensors_atomic(out_tensors, dest, out_meta)
            return {"n_anchors": next_n, "n_sites": n_sites, "hidden_size": hidden_size}

        prior_tensors, prior_meta, prior_sv = _read_slab(dest)
        prior_n, prior_sites, prior_d = (int(x) for x in prior_tensors["mlp_in"].shape)
        if prior_sv != next_sv or prior_sites != n_sites:
            raise ValueError(
                f"Incompatible ordered site_visits across states.safetensors append: prior={prior_sv} vs incoming={next_sv}"
            )
        if prior_d != hidden_size:
            raise ValueError(
                f"Incompatible hidden_size across states.safetensors append: prior={prior_d} vs incoming={hidden_size}"
            )
        if prior_tensors["mlp_in"].dtype != next_tensors["mlp_in"].dtype:
            raise ValueError(
                f"Incompatible state dtype across states.safetensors append: prior={prior_tensors['mlp_in'].dtype} vs incoming={next_tensors['mlp_in'].dtype}"
            )

        total_n = prior_n + next_n
        out_tensors = {
            "mlp_in": torch.cat([prior_tensors["mlp_in"], next_tensors["mlp_in"]], dim=0).contiguous(),
            "resid_post": torch.cat([prior_tensors["resid_post"], next_tensors["resid_post"]], dim=0).contiguous(),
            "site_visits": torch.tensor(prior_sv, dtype=torch.int16),
        }

        def _merge_opt(val_key: str, mask_key: str) -> None:
            p_val = prior_tensors.get(val_key)
            n_val = next_tensors.get(val_key)
            if p_val is None and n_val is None:
                return
            ref = p_val if p_val is not None else n_val
            assert ref is not None
            if p_val is not None and n_val is not None:
                if p_val.dtype != n_val.dtype or tuple(p_val.shape[1:]) != tuple(n_val.shape[1:]):
                    raise ValueError(
                        f"Incompatible {val_key} shape/dtype across append: {p_val.dtype}{tuple(p_val.shape)} vs {n_val.dtype}{tuple(n_val.shape)}"
                    )
            tail_shape = tuple(int(x) for x in ref.shape[1:])
            p_mask = (
                prior_tensors[mask_key].to(torch.bool)
                if mask_key in prior_tensors
                else torch.full((prior_n,), p_val is not None, dtype=torch.bool)
            )
            n_mask = (
                next_tensors[mask_key].to(torch.bool)
                if mask_key in next_tensors
                else torch.full((next_n,), n_val is not None, dtype=torch.bool)
            )
            if int(p_mask.shape[0]) != prior_n or int(n_mask.shape[0]) != next_n:
                raise ValueError(f"Invalid {mask_key} length during append")
            p_eff = (
                p_val
                if p_val is not None
                else torch.zeros((prior_n, *tail_shape), dtype=ref.dtype)
            )
            n_eff = (
                n_val
                if n_val is not None
                else torch.zeros((next_n, *tail_shape), dtype=ref.dtype)
            )
            merged_mask = torch.cat([p_mask, n_mask], dim=0).contiguous()
            out_tensors[val_key] = torch.cat([p_eff, n_eff], dim=0).contiguous()
            if (mask_key in prior_tensors) or (mask_key in next_tensors) or not bool(merged_mask.all().item()):
                out_tensors[mask_key] = merged_mask

        _merge_opt("h_final", "h_final_present")
        _merge_opt("final_input_alpha", "final_input_alpha_present")

        handled = {
            "mlp_in",
            "resid_post",
            "site_visits",
            "h_final",
            "h_final_present",
            "final_input_alpha",
            "final_input_alpha_present",
        }
        for anc_k in sorted((set(prior_tensors.keys()) | set(next_tensors.keys())) - handled):
            if anc_k in prior_tensors and anc_k in next_tensors:
                pt = prior_tensors[anc_k]
                nt = next_tensors[anc_k]
                if pt.ndim >= 1 and int(pt.shape[0]) == prior_n and int(nt.shape[0]) == next_n and tuple(pt.shape[1:]) == tuple(nt.shape[1:]) and pt.dtype == nt.dtype:
                    out_tensors[anc_k] = torch.cat([pt, nt], dim=0).contiguous()
                elif pt.dtype == nt.dtype and tuple(pt.shape) == tuple(nt.shape) and torch.equal(pt, nt):
                    out_tensors[anc_k] = pt
                else:
                    raise ValueError(f"Incompatible ancillary tensor {anc_k!r} across append")
            elif anc_k in prior_tensors and prior_n == 0:
                continue
            elif anc_k in next_tensors and prior_n == 0:
                out_tensors[anc_k] = next_tensors[anc_k]
            elif anc_k in prior_tensors and next_n == 0:
                out_tensors[anc_k] = prior_tensors[anc_k]
            else:
                raise ValueError(f"Ancillary tensor {anc_k!r} missing from one non-empty slab during append")

        merged_meta = dict(next_meta)
        merged_meta.update(prior_meta)
        merged_meta["schema_version"] = prior_meta.get("schema_version", BUNDLE_SCHEMA_VERSION)
        merged_meta["n_anchors"] = str(total_n)
        merged_meta["n_sites"] = str(n_sites)
        merged_meta["hidden_size"] = str(hidden_size)
        merged_meta["site_visits"] = json.dumps(prior_sv)
        merged_meta["visit_steps_json"] = json.dumps(prior_sv)
        _save_safetensors_atomic(out_tensors, dest, merged_meta)
        _ = load_safetensors_bytes
        return {"n_anchors": total_n, "n_sites": n_sites, "hidden_size": hidden_size}
    finally:
        if tmp_next is not None:
            try:
                tmp_next.unlink()
            except OSError:
                pass


@dataclass(frozen=True, slots=True)
class LoadedUnifiedBundle:
    """Validated in-memory snapshot returned by `load_bundle` (`[R2-15]`)."""

    paths: BundlePaths
    anchors_table: pa.Table
    expert_fires_table: pa.Table
    attn_spans_table: pa.Table
    states: dict[str, torch.Tensor]
    states_metadata: dict[str, str]
    manifest: dict[str, Any] | None

    def __getitem__(self, key: str) -> Any:
        if key in ("paths",):
            return self.paths
        if key in ("anchors", "anchors_table"):
            return self.anchors_table
        if key in ("expert_fires", "expert_fires_table"):
            return self.expert_fires_table
        if key in ("attn_spans", "attn_spans_table"):
            return self.attn_spans_table
        if key in ("states",):
            return self.states
        if key in ("states_metadata", "metadata"):
            return self.states_metadata
        if key in ("manifest",):
            return self.manifest
        raise KeyError(key)


def _open_read_and_validate_parquet_tables(
    resolved: _ResolvedReadPaths,
) -> tuple[pa.Table, pa.Table, pa.Table, dict[str, str], dict[str, Any] | None]:
    paths = resolved.paths
    for required in (
        paths.anchors_parquet,
        paths.expert_fires_parquet,
        paths.attn_spans_parquet,
        paths.states_safetensors,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Missing bundle file: {required}")

    with (
        paths.anchors_parquet.open("rb") as f_anc,
        paths.expert_fires_parquet.open("rb") as f_ef,
        paths.attn_spans_parquet.open("rb") as f_as,
        paths.states_safetensors.open("rb") as f_st,
    ):
        actual_digests = {
            ANCHORS_FILENAME: _sha256_open_handle(f_anc),
            EXPERT_FIRES_FILENAME: _sha256_open_handle(f_ef),
            ATTN_SPANS_FILENAME: _sha256_open_handle(f_as),
            STATES_FILENAME: _sha256_open_handle(f_st),
        }
        anchors_tbl = pq.read_table(f_anc)
        ef_tbl = pq.read_table(f_ef)
        as_tbl = pq.read_table(f_as)

    _assert_zero_float_vector_columns(anchors_tbl.schema, ANCHORS_FILENAME)
    _assert_zero_float_vector_columns(ef_tbl.schema, EXPERT_FIRES_FILENAME, allow_top8_weights=True)
    _assert_zero_float_vector_columns(as_tbl.schema, ATTN_SPANS_FILENAME)

    if not (
        anchors_tbl.schema.equals(ANCHORS_ARROW_SCHEMA, check_metadata=False)
        or anchors_tbl.schema.equals(LEGACY_26_ANCHORS_ARROW_SCHEMA, check_metadata=False)
    ):
        raise ValueError(
            f"anchors.parquet schema mismatch:\nexpected:\n{ANCHORS_ARROW_SCHEMA}\nactual:\n{anchors_tbl.schema}"
        )
    if not ef_tbl.schema.equals(EXPERT_FIRES_ARROW_SCHEMA, check_metadata=False):
        raise ValueError(
            f"expert_fires.parquet schema mismatch:\nexpected:\n{EXPERT_FIRES_ARROW_SCHEMA}\nactual:\n{ef_tbl.schema}"
        )
    if not as_tbl.schema.equals(ATTN_SPANS_ARROW_SCHEMA, check_metadata=False):
        raise ValueError(
            f"attn_spans.parquet schema mismatch:\nexpected:\n{ATTN_SPANS_ARROW_SCHEMA}\nactual:\n{as_tbl.schema}"
        )

    n_anchors = anchors_tbl.num_rows
    anchor_ids = anchors_tbl.column("anchor_id").to_pylist()
    if anchor_ids != list(range(n_anchors)):
        raise ValueError(f"anchors.parquet anchor_id must be 0..{n_anchors - 1}, got {anchor_ids[:16]}")

    parent_ids = anchors_tbl.column("parent_anchor_id").to_pylist()
    for aid, pid in enumerate(parent_ids):
        if pid is not None and (not 0 <= int(pid) < n_anchors or int(pid) == aid):
            raise ValueError(f"Invalid parent_anchor_id={pid} at anchor_id={aid} (n_anchors={n_anchors})")

    for arm_val in anchors_tbl.column("arm").to_pylist():
        normalize_arm_name(arm_val)
    for kind_val in anchors_tbl.column("anchor_kind").to_pylist():
        normalize_anchor_kind(kind_val)
    if "trajectory_role" in anchors_tbl.column_names:
        for role_val in anchors_tbl.column("trajectory_role").to_pylist():
            normalize_trajectory_role(role_val)
    if "repo_slug" in anchors_tbl.column_names:
        for slug_val in anchors_tbl.column("repo_slug").to_pylist():
            normalize_repo_slug(slug_val)

    for ef_aid in ef_tbl.column("anchor_id").to_pylist():
        if ef_aid is None or not 0 <= int(ef_aid) < n_anchors:
            raise ValueError(
                f"expert_fires.parquet anchor_id={ef_aid} out of bounds 0..{n_anchors}"
            )
    for as_aid in as_tbl.column("anchor_id").to_pylist():
        if as_aid is None or not 0 <= int(as_aid) < n_anchors:
            raise ValueError(
                f"attn_spans.parquet anchor_id={as_aid} out of bounds 0..{n_anchors}"
            )

    manifest_obj: dict[str, Any] | None = None
    if _manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        manifest_obj = verify_generation_manifest(
            resolved.pinned_dir,
            expected_n_anchors=n_anchors,
            actual_digests=actual_digests,
            allow_large_file_stat_cache=False,
        )

    return anchors_tbl, ef_tbl, as_tbl, actual_digests, manifest_obj


def validate_unified_bundle(
    bundle_dir: Path | str | BundlePaths | VerifiedBundleGeneration,
) -> dict[str, Any]:
    """Validate strict PyArrow schemas, `0` float-vector Parquet columns, `0..N-1` `anchor_id`
    bijection, pinned `generations/gen_<uuid>/` `generation_manifest.json` SHA-256 digests across
    all 4 open files, and `bfloat16`/`float32` `states.safetensors` shapes (`[R2-15]`, `B10`)."""
    resolved = _resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    anchors_tbl, ef_tbl, as_tbl, _, _ = _open_read_and_validate_parquet_tables(resolved)
    n_anchors = anchors_tbl.num_rows

    with safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        for req_k in ("mlp_in", "resid_post", "site_visits"):
            if req_k not in keys:
                raise ValueError(f"states.safetensors missing tensor {req_k!r}")
        mlp_sl = sf.get_slice("mlp_in")
        res_sl = sf.get_slice("resid_post")
        sv_sl = sf.get_slice("site_visits")
        if mlp_sl.get_dtype() not in ("BF16", "F32") or res_sl.get_dtype() != mlp_sl.get_dtype():
            raise ValueError(
                f"states.safetensors mlp_in/resid_post must be BF16 or matching F32, got ({mlp_sl.get_dtype()}, {res_sl.get_dtype()})"
            )
        if sv_sl.get_dtype() != "I16":
            raise ValueError(f"states.safetensors site_visits must be I16, got {sv_sl.get_dtype()}")
        mlp_shape = tuple(int(x) for x in mlp_sl.get_shape())
        res_shape = tuple(int(x) for x in res_sl.get_shape())
        sv_shape = tuple(int(x) for x in sv_sl.get_shape())
        if len(sv_shape) != 1:
            raise ValueError(f"Invalid site_visits shape {sv_shape}")
        n_sites = sv_shape[0]
        extract_ordered_site_visits(sf, expected_n_sites=n_sites, allow_ordinal_fallback=False)
        if mlp_shape != res_shape or len(mlp_shape) != 3:
            raise ValueError(f"Mismatched 3D state shapes: mlp_in={mlp_shape}, resid_post={res_shape}")
        if mlp_shape[0] != n_anchors or mlp_shape[1] != n_sites:
            raise ValueError(
                f"states.safetensors shape {mlp_shape} != (n_anchors={n_anchors}, n_sites={n_sites}, D)"
            )
        hidden_size = mlp_shape[2]
        if "h_final" in keys:
            hf_sl = sf.get_slice("h_final")
            if hf_sl.get_dtype() not in ("BF16", "F32"):
                raise ValueError(
                    f"states.safetensors h_final must be BF16 or F32, got {hf_sl.get_dtype()}"
                )
            hf_shape = tuple(int(x) for x in hf_sl.get_shape())
            if hf_shape != (n_anchors, hidden_size):
                raise ValueError(
                    f"states.safetensors h_final shape {hf_shape} != (n_anchors={n_anchors}, hidden_size={hidden_size})"
                )
        if "h_final_present" in keys:
            if "h_final" not in keys:
                raise ValueError("states.safetensors contains h_final_present without h_final")
            hfp_sl = sf.get_slice("h_final_present")
            if hfp_sl.get_dtype() != "BOOL" or tuple(int(x) for x in hfp_sl.get_shape()) != (n_anchors,):
                raise ValueError(
                    f"states.safetensors h_final_present must be BOOL [{n_anchors}], got {hfp_sl.get_dtype()} {tuple(hfp_sl.get_shape())}"
                )
        if "final_input_alpha" in keys:
            fia_sl = sf.get_slice("final_input_alpha")
            if fia_sl.get_dtype() not in ("BF16", "F32"):
                raise ValueError(
                    f"states.safetensors final_input_alpha must be BF16 or F32, got {fia_sl.get_dtype()}"
                )
            fia_shape = tuple(int(x) for x in fia_sl.get_shape())
            if fia_shape not in ((n_anchors,), (n_anchors, 1), (n_anchors, 5)):
                raise ValueError(
                    f"states.safetensors final_input_alpha shape {fia_shape} must be ({n_anchors},) or ({n_anchors}, 1|5)"
                )
        if "final_input_alpha_present" in keys:
            if "final_input_alpha" not in keys:
                raise ValueError(
                    "states.safetensors contains final_input_alpha_present without final_input_alpha"
                )
            fiap_sl = sf.get_slice("final_input_alpha_present")
            if fiap_sl.get_dtype() != "BOOL" or tuple(int(x) for x in fiap_sl.get_shape()) != (n_anchors,):
                raise ValueError(
                    f"states.safetensors final_input_alpha_present must be BOOL [{n_anchors}]"
                )

    return {
        "n_anchors": n_anchors,
        "n_sites": n_sites,
        "hidden_size": hidden_size,
        "n_expert_fires": ef_tbl.num_rows,
        "n_attn_spans": as_tbl.num_rows,
    }


validate_bundle_dir = validate_unified_bundle


def load_bundle(
    bundle_dir: Path | str | BundlePaths | VerifiedBundleGeneration,
) -> LoadedUnifiedBundle:
    """Pin `<bundle_dir>/current` once to an immutable `generations/gen_<uuid>` snapshot, verify
    `generation_manifest.json` member SHA-256 digests across all 4 open files, and load the
    complete `Parquet + states.safetensors` bundle (`[R2-15]`)."""
    resolved = _resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    anchors_tbl, ef_tbl, as_tbl, _, manifest_obj = _open_read_and_validate_parquet_tables(resolved)
    n_anchors = anchors_tbl.num_rows

    states: dict[str, torch.Tensor] = {}
    with safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        for req_k in ("mlp_in", "resid_post", "site_visits"):
            if req_k not in keys:
                raise ValueError(f"states.safetensors missing tensor {req_k!r}")
        states_meta = dict(sf.metadata() or {})
        for k in sorted(keys):
            states[k] = sf.get_tensor(k)
        sv_t = states["site_visits"]
        if sv_t.ndim != 1:
            raise ValueError(f"Invalid site_visits shape {tuple(sv_t.shape)}")
        n_sites = int(sv_t.shape[0])
        extract_ordered_site_visits(sf, expected_n_sites=n_sites, allow_ordinal_fallback=False)

    mlp_t = states["mlp_in"]
    res_t = states["resid_post"]
    if mlp_t.ndim != 3 or tuple(mlp_t.shape) != tuple(res_t.shape):
        raise ValueError(
            f"Mismatched 3D state shapes: mlp_in={tuple(mlp_t.shape)}, resid_post={tuple(res_t.shape)}"
        )
    if int(mlp_t.shape[0]) != n_anchors or int(mlp_t.shape[1]) != n_sites:
        raise ValueError(
            f"states.safetensors shape {tuple(mlp_t.shape)} != (n_anchors={n_anchors}, n_sites={n_sites}, D)"
        )
    if "h_final" in states:
        hf_t = states["h_final"]
        if hf_t.ndim != 2 or tuple(hf_t.shape) != (n_anchors, int(mlp_t.shape[2])):
            raise ValueError(
                f"states.safetensors h_final shape {tuple(hf_t.shape)} != ({n_anchors}, {int(mlp_t.shape[2])})"
            )
    if "h_final_present" in states:
        hfp_t = states["h_final_present"]
        if hfp_t.dtype != torch.bool or tuple(hfp_t.shape) != (n_anchors,):
            raise ValueError(
                f"states.safetensors h_final_present must be torch.bool ({n_anchors},), got {hfp_t.dtype} {tuple(hfp_t.shape)}"
            )

    return LoadedUnifiedBundle(
        paths=paths,
        anchors_table=anchors_tbl,
        expert_fires_table=ef_tbl,
        attn_spans_table=as_tbl,
        states=states,
        states_metadata=states_meta,
        manifest=manifest_obj,
    )


def _sql_quote_path(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "''")
    return f"'{escaped}'"


def open_bundle_duckdb(
    bundle_dir: Path | str | BundlePaths | VerifiedBundleGeneration,
    *,
    verify_hashes: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Open an in-memory `DuckDB` connection with `anchors`, `expert_fires`, and `attn_spans`
    Parquet views pinned to a single concrete `generations/gen_<uuid>` snapshot (`[R2-15]`)."""
    resolved = _resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    if _manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        if verify_hashes:
            verify_generation_manifest(
                resolved.pinned_dir,
                allow_large_file_stat_cache=True,
            )
        else:
            manifest_path = resolved.pinned_dir / GENERATION_MANIFEST_FILENAME
            if not manifest_path.is_file():
                raise ValueError(
                    f"CorruptBundleManifest at {manifest_path}: missing required {GENERATION_MANIFEST_FILENAME}"
                )
    con = duckdb.connect(":memory:", config={"threads": 1})
    con.execute(
        f"CREATE VIEW anchors AS SELECT * FROM read_parquet({_sql_quote_path(paths.anchors_parquet)})"
    )
    con.execute(
        f"CREATE VIEW expert_fires AS SELECT * FROM read_parquet({_sql_quote_path(paths.expert_fires_parquet)})"
    )
    con.execute(
        f"CREATE VIEW attn_spans AS SELECT * FROM read_parquet({_sql_quote_path(paths.attn_spans_parquet)})"
    )
    return con


_SAFETENSORS_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _slice_mmap_tensor_rows(tensor_slice: Any, ids_np: np.ndarray) -> torch.Tensor:
    """Zero-copy mmap slice from `safe_open(...).get_slice(name)` indexed by `int64` `anchor_id`s."""
    n_sel = int(ids_np.shape[0])
    full_shape = tuple(int(x) for x in tensor_slice.get_shape())
    if n_sel == 0:
        dt = _SAFETENSORS_DTYPE_TO_TORCH.get(str(tensor_slice.get_dtype()), torch.bfloat16)
        return torch.empty((0, *full_shape[1:]), dtype=dt)
    if n_sel == 1:
        idx0 = int(ids_np[0])
        return tensor_slice[idx0 : idx0 + 1]
    diffs = np.diff(ids_np)
    if np.all(diffs == 1):
        lo = int(ids_np[0])
        hi = int(ids_np[-1]) + 1
        return tensor_slice[lo:hi]
    min_id = int(ids_np.min())
    max_id = int(ids_np.max()) + 1
    window = tensor_slice[min_id:max_id]
    rel_ids = torch.from_numpy((ids_np - min_id).astype(np.int64, copy=False))
    return window.index_select(0, rel_ids)


def _get_thread_local_query_duckdb() -> duckdb.DuckDBPyConnection:
    con: duckdb.DuckDBPyConnection | None = getattr(_QUERY_DUCKDB_TLS, "con", None)
    if con is None:
        con = duckdb.connect(":memory:", config={"threads": 1})
        _QUERY_DUCKDB_TLS.con = con
    return con


def query_anchor_tensors(
    bundle_dir: Path | str | BundlePaths | VerifiedBundleGeneration,
    sql_where: str | None = None,
    *,
    sql_query: str | None = None,
    tensor_keys: Sequence[str] = ("mlp_in", "resid_post"),
    einops_pattern: str = "n s d -> n s d",
    verify_hashes: bool = True,
) -> QueriedAnchorTensors:
    """Execute thread-safe per-call `DuckDB` SQL over pinned `gen_<uuid>/anchors.parquet` ->
    `safe_open(..., framework='pt')` -> `einops` slice (`< 20 ms`, `[R2-15]`)."""
    con = _get_thread_local_query_duckdb()
    t0 = time.perf_counter()
    resolved = _resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    manifest_obj: dict[str, Any] | None = None
    if _manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        if verify_hashes:
            manifest_obj = verify_generation_manifest(
                resolved.pinned_dir,
                allow_large_file_stat_cache=True,
            )
        else:
            manifest_path = resolved.pinned_dir / GENERATION_MANIFEST_FILENAME
            if not manifest_path.is_file():
                raise ValueError(
                    f"CorruptBundleManifest at {manifest_path}: missing required {GENERATION_MANIFEST_FILENAME}"
                )
            manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_obj.get("schema_version") != BUNDLE_SCHEMA_VERSION:
                raise ValueError(
                    f"CorruptBundleManifest at {manifest_path}: schema_version mismatch"
                )
            for req_name in REQUIRED_MEMBER_FILENAMES:
                if not (resolved.pinned_dir / req_name).is_file():
                    raise FileNotFoundError(f"Missing bundle member: {resolved.pinned_dir / req_name}")

    anchors_src = f"read_parquet({_sql_quote_path(paths.anchors_parquet)})"
    if sql_query is not None:
        con.execute("DROP VIEW IF EXISTS expert_fires")
        con.execute("DROP VIEW IF EXISTS attn_spans")
        con.execute(f"CREATE OR REPLACE TEMP VIEW anchors AS SELECT * FROM {anchors_src}")
        if "expert_fires" in sql_query:
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW expert_fires AS SELECT * FROM read_parquet({_sql_quote_path(paths.expert_fires_parquet)})"
            )
        if "attn_spans" in sql_query:
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW attn_spans AS SELECT * FROM read_parquet({_sql_quote_path(paths.attn_spans_parquet)})"
            )
        anchors_tbl = con.sql(sql_query).to_arrow_table()
    elif sql_where is not None and sql_where.strip():
        anchors_tbl = con.sql(
            f"SELECT * FROM {anchors_src} WHERE {sql_where} ORDER BY anchor_id"
        ).to_arrow_table()
    else:
        anchors_tbl = con.sql(f"SELECT * FROM {anchors_src} ORDER BY anchor_id").to_arrow_table()

    if "anchor_id" not in anchors_tbl.column_names:
        raise ValueError("SQL query passed to query_anchor_tensors must return an 'anchor_id' column")

    ids_np = anchors_tbl.column("anchor_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    anchor_ids_pt = torch.from_numpy(ids_np.copy())

    tensors_out: dict[str, torch.Tensor] = {}
    with safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
        if manifest_obj is not None and "mlp_in" in set(sf.keys()):
            st_n_anchors = int(sf.get_slice("mlp_in").get_shape()[0])
            if int(manifest_obj["n_anchors"]) != st_n_anchors:
                raise ValueError(
                    f"CorruptBundleManifest: manifest n_anchors={manifest_obj['n_anchors']} != states.safetensors rows={st_n_anchors}"
                )
        sv_list = extract_ordered_site_visits(sf, allow_ordinal_fallback=False)
        site_visits = torch.tensor(sv_list, dtype=torch.int16)
        for key in tensor_keys:
            raw = _slice_mmap_tensor_rows(sf.get_slice(key), ids_np)
            tensors_out[key] = rearrange(raw, einops_pattern) if raw.ndim == 3 else raw

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QueriedAnchorTensors(
        anchor_ids=anchor_ids_pt,
        site_visits=site_visits,
        tensors=tensors_out,
        anchors_table=anchors_tbl,
        elapsed_ms=elapsed_ms,
    )
