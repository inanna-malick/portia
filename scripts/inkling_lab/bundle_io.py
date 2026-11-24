"""Unified `DuckDB (Parquet) ⋈ Mmap .safetensors` data-plane writer, validator, and `< 20 ms`
zero-copy `DuckDB + PyTorch + einops` loader (`exo_v2_3 §2`, `D1`).

Invariants:
1. Zero `xarray`, zero `Cypher`, zero custom query DSLs.
2. Zero `FLOAT[D]` hidden-state vector columns inside Parquet (`anchors.parquet`, `expert_fires.parquet`,
   `attn_spans.parquet`); all `[N_anchors, n_sites, D]` vectors (`mlp_in` `z` and `resid_post` `h`) live
   exclusively in `states.safetensors` (`bfloat16`) coupled 1-to-1 by `anchor_id: int64` (`0..N-1`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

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

VALID_ARMS: tuple[str, ...] = ("stock", "sham", "patch", "exomonad")
VALID_ANCHOR_KINDS: tuple[str, ...] = (
    "turn_open_think",
    "cot_mid_realization",
    "cot_end_handoff",
    "code_fence_hinge",
    "post_probe_digest",
)
GLOBAL_HUB_LAYERS: frozenset[int] = frozenset({5, 11, 17, 23})
TOP_K_EXPERTS_FIXED_WIDTH: int = 8
PAD_EXPERT_ID_U8: int = 255

ANCHORS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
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
    """Normalize `ExoAnchorKind` wire strings (accepting `post_probe_turn` alias from `lab_bridge.rs`)."""
    val = str(raw).strip().lower()
    if val == "post_probe_turn":
        return "post_probe_digest"
    if val not in VALID_ANCHOR_KINDS:
        raise ValueError(f"Invalid anchor_kind {raw!r}; expected one of {VALID_ANCHOR_KINDS}")
    return val


def normalize_arm_name(raw: str) -> str:
    """Validate `arm` string against canonical `stock | sham | patch | exomonad` taxonomy."""
    val = str(raw).strip().lower()
    if val not in VALID_ARMS:
        raise ValueError(f"Invalid arm {raw!r}; expected one of {VALID_ARMS}")
    return val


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


def _assert_zero_float_vector_columns(schema: pa.Schema, filename: str, *, allow_top8_weights: bool = False) -> None:
    """Enforce `0` `FLOAT[D]` vector columns in Parquet (`exo_v2_3 §1` Non-Negotiable Invariant #2)."""
    for field in schema:
        ftype = field.type
        if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
            val_type = ftype.value_type
            if pa.types.is_floating(val_type):
                if allow_top8_weights and field.name == "top8_weights" and pa.types.is_fixed_size_list(ftype) and ftype.list_size == TOP_K_EXPERTS_FIXED_WIDTH:
                    continue
                raise ValueError(
                    f"Forbidden float-vector column {field.name!r} ({ftype}) in {filename}: "
                    "all hidden-state float vectors must reside in states.safetensors"
                )


def _coerce_anchor_dict(rec: AnchorRecord | Mapping[str, Any]) -> dict[str, Any]:
    raw = dict(rec) if isinstance(rec, Mapping) else {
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
    }
    aid = int(raw["anchor_id"])
    pid_raw = raw.get("parent_anchor_id")
    pid = None if pid_raw is None else int(pid_raw)
    if pid is not None and pid == aid:
        raise ValueError(f"anchor_id={aid} cannot have self-referential parent_anchor_id={pid}")
    return {
        "anchor_id": aid,
        "parent_anchor_id": pid,
        "run_id": str(raw["run_id"]),
        "task_id": str(raw["task_id"]),
        "arm": normalize_arm_name(str(raw["arm"])),
        "habitat": str(raw.get("habitat", "")),
        "actor_id": str(raw.get("actor_id", "root")),
        "role_stance": str(raw.get("role_stance", "implementer")),
        "turn_seq": int(raw.get("turn_seq", 0)),
        "anchor_kind": normalize_anchor_kind(str(raw["anchor_kind"])),
        "tok_idx": int(raw["tok_idx"]),
        "channel": str(raw.get("channel", "content_text")),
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
        "payload_preview": str(raw.get("payload_preview", "")),
        "obs_preview": str(raw.get("obs_preview", "")),
    }


def write_unified_bundle(
    bundle_dir: Path | str,
    *,
    anchors: Sequence[AnchorRecord | Mapping[str, Any]],
    mlp_in: torch.Tensor,
    resid_post: torch.Tensor,
    site_visits: Sequence[int] | torch.Tensor,
    expert_fires: Sequence[ExpertFireRecord | Mapping[str, Any]] = (),
    attn_spans: Sequence[AttnSpanRecord | Mapping[str, Any]] = (),
    extra_metadata: Mapping[str, str] | None = None,
) -> BundlePaths:
    """Write `{anchors, expert_fires, attn_spans}.parquet ⋈ states.safetensors` and validate invariants."""
    paths = BundlePaths.from_bundle_dir(bundle_dir)
    paths.bundle_dir.mkdir(parents=True, exist_ok=True)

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
    if sv_tensor.ndim != 1 or int(sv_tensor.shape[0]) < 1:
        raise ValueError(f"site_visits must be 1D [n_sites >= 1], got {tuple(sv_tensor.shape)}")
    n_sites = int(sv_tensor.shape[0])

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
    if n_anchors > 0 and (not torch.isfinite(mlp_in.float()).all() or not torch.isfinite(resid_post.float()).all()):
        raise ValueError("mlp_in and resid_post must contain strictly finite values")

    anchors_cols = {
        field.name: [row[field.name] for row in norm_anchors]
        for field in ANCHORS_ARROW_SCHEMA
    }
    anchors_table = pa.Table.from_pydict(anchors_cols, schema=ANCHORS_ARROW_SCHEMA)
    _assert_zero_float_vector_columns(anchors_table.schema, ANCHORS_FILENAME)
    pq.write_table(anchors_table, paths.anchors_parquet, compression="zstd")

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
    pq.write_table(ef_table, paths.expert_fires_parquet, compression="zstd")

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
    pq.write_table(as_table, paths.attn_spans_parquet, compression="zstd")

    meta = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "n_anchors": str(n_anchors),
        "n_sites": str(n_sites),
        "hidden_size": str(hidden_size),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)

    save_file(
        {
            "mlp_in": mlp_in.detach().cpu().to(torch.bfloat16).contiguous(),
            "resid_post": resid_post.detach().cpu().to(torch.bfloat16).contiguous(),
            "site_visits": sv_tensor,
        },
        str(paths.states_safetensors),
        metadata=meta,
    )
    validate_unified_bundle(paths.bundle_dir)
    return paths


def validate_unified_bundle(bundle_dir: Path | str) -> dict[str, Any]:
    """Validate strict PyArrow schemas, `0` float-vector Parquet columns, `0..N-1` `anchor_id`
    bijection, and `bfloat16` `states.safetensors` shapes."""
    paths = BundlePaths.from_bundle_dir(bundle_dir)
    for required in (
        paths.anchors_parquet,
        paths.expert_fires_parquet,
        paths.attn_spans_parquet,
        paths.states_safetensors,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Missing bundle file: {required}")

    anchors_tbl = pq.read_table(paths.anchors_parquet)
    ef_tbl = pq.read_table(paths.expert_fires_parquet)
    as_tbl = pq.read_table(paths.attn_spans_parquet)

    _assert_zero_float_vector_columns(anchors_tbl.schema, ANCHORS_FILENAME)
    _assert_zero_float_vector_columns(ef_tbl.schema, EXPERT_FIRES_FILENAME, allow_top8_weights=True)
    _assert_zero_float_vector_columns(as_tbl.schema, ATTN_SPANS_FILENAME)

    if not anchors_tbl.schema.equals(ANCHORS_ARROW_SCHEMA, check_metadata=False):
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

    with safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        for req_k in ("mlp_in", "resid_post", "site_visits"):
            if req_k not in keys:
                raise ValueError(f"states.safetensors missing tensor {req_k!r}")
        mlp_sl = sf.get_slice("mlp_in")
        res_sl = sf.get_slice("resid_post")
        sv_sl = sf.get_slice("site_visits")
        if mlp_sl.get_dtype() != "BF16" or res_sl.get_dtype() != "BF16":
            raise ValueError(
                f"states.safetensors mlp_in/resid_post must be BF16, got ({mlp_sl.get_dtype()}, {res_sl.get_dtype()})"
            )
        if sv_sl.get_dtype() != "I16":
            raise ValueError(f"states.safetensors site_visits must be I16, got {sv_sl.get_dtype()}")
        mlp_shape = tuple(int(x) for x in mlp_sl.get_shape())
        res_shape = tuple(int(x) for x in res_sl.get_shape())
        sv_shape = tuple(int(x) for x in sv_sl.get_shape())
        if len(sv_shape) != 1 or sv_shape[0] < 1:
            raise ValueError(f"Invalid site_visits shape {sv_shape}")
        n_sites = sv_shape[0]
        if mlp_shape != res_shape or len(mlp_shape) != 3:
            raise ValueError(f"Mismatched 3D state shapes: mlp_in={mlp_shape}, resid_post={res_shape}")
        if mlp_shape[0] != n_anchors or mlp_shape[1] != n_sites:
            raise ValueError(
                f"states.safetensors shape {mlp_shape} != (n_anchors={n_anchors}, n_sites={n_sites}, D)"
            )
        hidden_size = mlp_shape[2]

    return {
        "n_anchors": n_anchors,
        "n_sites": n_sites,
        "hidden_size": hidden_size,
        "n_expert_fires": ef_tbl.num_rows,
        "n_attn_spans": as_tbl.num_rows,
    }


def _sql_quote_path(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "''")
    return f"'{escaped}'"


_SHARED_DUCKDB_CON: duckdb.DuckDBPyConnection | None = None


def _get_shared_duckdb() -> duckdb.DuckDBPyConnection:
    global _SHARED_DUCKDB_CON
    if _SHARED_DUCKDB_CON is None:
        _SHARED_DUCKDB_CON = duckdb.connect(":memory:", config={"threads": 2})
    return _SHARED_DUCKDB_CON


def open_bundle_duckdb(bundle_dir: Path | str) -> duckdb.DuckDBPyConnection:
    """Open an in-memory `DuckDB` connection with `anchors`, `expert_fires`, and `attn_spans` Parquet views."""
    paths = BundlePaths.from_bundle_dir(bundle_dir)
    con = duckdb.connect(":memory:", config={"threads": 2})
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


def _slice_mmap_tensor_rows(tensor_slice: Any, ids_np: np.ndarray) -> torch.Tensor:
    """Zero-copy mmap slice from `safe_open(...).get_slice(name)` indexed by `int64` `anchor_id`s."""
    n_sel = int(ids_np.shape[0])
    full_shape = tuple(int(x) for x in tensor_slice.get_shape())
    if n_sel == 0:
        return torch.empty((0, *full_shape[1:]), dtype=torch.bfloat16)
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


def query_anchor_tensors(
    bundle_dir: Path | str,
    sql_where: str | None = None,
    *,
    sql_query: str | None = None,
    tensor_keys: Sequence[str] = ("mlp_in", "resid_post"),
    einops_pattern: str = "n s d -> n s d",
) -> QueriedAnchorTensors:
    """Execute `DuckDB` SQL over `anchors.parquet` -> `safe_open(..., framework='pt')` -> `einops` slice (`< 20 ms`)."""
    con = _get_shared_duckdb()
    t0 = time.perf_counter()
    paths = BundlePaths.from_bundle_dir(bundle_dir)
    anchors_src = f"read_parquet({_sql_quote_path(paths.anchors_parquet)})"
    if sql_query is not None:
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
        site_visits = sf.get_tensor("site_visits")
        for key in tensor_keys:
            raw = _slice_mmap_tensor_rows(sf.get_slice(key), ids_np)
            tensors_out[key] = rearrange(raw, einops_pattern)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QueriedAnchorTensors(
        anchor_ids=anchor_ids_pt,
        site_visits=site_visits,
        tensors=tensors_out,
        anchors_table=anchors_tbl,
        elapsed_ms=elapsed_ms,
    )
