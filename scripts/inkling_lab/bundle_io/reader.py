from __future__ import annotations

from .. import bundle_io as _pkg
from . import (
    Any,
    BundlePaths,
    Path,
    QueriedAnchorTensors,
    Sequence,
    VerifiedBundleGeneration,
    _ResolvedReadPaths,
    dataclass,
    duckdb,
    json,
    np,
    pa,
    pq,
    time,
    torch,
)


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
            _pkg.ANCHORS_FILENAME: _pkg._sha256_open_handle(f_anc),
            _pkg.EXPERT_FIRES_FILENAME: _pkg._sha256_open_handle(f_ef),
            _pkg.ATTN_SPANS_FILENAME: _pkg._sha256_open_handle(f_as),
            _pkg.STATES_FILENAME: _pkg._sha256_open_handle(f_st),
        }
        anchors_tbl = pq.read_table(f_anc)
        ef_tbl = pq.read_table(f_ef)
        as_tbl = pq.read_table(f_as)

    _pkg._assert_zero_float_vector_columns(anchors_tbl.schema, _pkg.ANCHORS_FILENAME)
    _pkg._assert_zero_float_vector_columns(ef_tbl.schema, _pkg.EXPERT_FIRES_FILENAME, allow_top8_weights=True)
    _pkg._assert_zero_float_vector_columns(as_tbl.schema, _pkg.ATTN_SPANS_FILENAME)

    if not (
        anchors_tbl.schema.equals(_pkg.ANCHORS_ARROW_SCHEMA, check_metadata=False)
        or anchors_tbl.schema.equals(_pkg.LEGACY_28_ANCHORS_ARROW_SCHEMA, check_metadata=False)
        or anchors_tbl.schema.equals(_pkg.LEGACY_26_ANCHORS_ARROW_SCHEMA, check_metadata=False)
    ):
        raise ValueError(
            f"anchors.parquet schema mismatch:\nexpected:\n{_pkg.ANCHORS_ARROW_SCHEMA}\nactual:\n{anchors_tbl.schema}"
        )
    if not ef_tbl.schema.equals(_pkg.EXPERT_FIRES_ARROW_SCHEMA, check_metadata=False):
        raise ValueError(
            f"expert_fires.parquet schema mismatch:\nexpected:\n{_pkg.EXPERT_FIRES_ARROW_SCHEMA}\nactual:\n{ef_tbl.schema}"
        )
    if not as_tbl.schema.equals(_pkg.ATTN_SPANS_ARROW_SCHEMA, check_metadata=False):
        raise ValueError(
            f"attn_spans.parquet schema mismatch:\nexpected:\n{_pkg.ATTN_SPANS_ARROW_SCHEMA}\nactual:\n{as_tbl.schema}"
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
        _pkg.normalize_arm_name(arm_val)
    for kind_val in anchors_tbl.column("anchor_kind").to_pylist():
        _pkg.normalize_anchor_kind(kind_val)
    if "trajectory_role" in anchors_tbl.column_names:
        for role_val in anchors_tbl.column("trajectory_role").to_pylist():
            _pkg.normalize_trajectory_role(role_val)
    if "repo_slug" in anchors_tbl.column_names:
        for slug_val in anchors_tbl.column("repo_slug").to_pylist():
            _pkg.normalize_repo_slug(slug_val)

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
    if _pkg._manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        manifest_obj = _pkg.verify_generation_manifest(
            resolved.pinned_dir,
            expected_n_anchors=n_anchors,
            anchors_table=anchors_tbl,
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
    resolved = _pkg._resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    anchors_tbl, ef_tbl, as_tbl, _, _ = _pkg._open_read_and_validate_parquet_tables(resolved)
    n_anchors = anchors_tbl.num_rows

    with _pkg.safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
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
        _pkg.extract_ordered_site_visits(sf, expected_n_sites=n_sites, allow_ordinal_fallback=False)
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
        if ("d1_captured_lm_head_token_ids" in keys) != ("d1_captured_lm_head_rows" in keys):
            raise ValueError(
                "states.safetensors must contain d1_captured_lm_head_token_ids and d1_captured_lm_head_rows together"
            )
        if "d1_captured_lm_head_token_ids" in keys:
            cid_sl = sf.get_slice("d1_captured_lm_head_token_ids")
            crow_sl = sf.get_slice("d1_captured_lm_head_rows")
            cid_shape = tuple(int(x) for x in cid_sl.get_shape())
            crow_shape = tuple(int(x) for x in crow_sl.get_shape())
            if cid_sl.get_dtype() != "I32" or len(cid_shape) != 1:
                raise ValueError(
                    f"states.safetensors d1_captured_lm_head_token_ids must be 1D I32, got {cid_sl.get_dtype()} {cid_shape}"
                )
            if crow_sl.get_dtype() not in ("BF16", "F32") or crow_shape != (cid_shape[0], hidden_size):
                raise ValueError(
                    f"states.safetensors d1_captured_lm_head_rows must be BF16/F32 ({cid_shape[0]}, {hidden_size}), got {crow_sl.get_dtype()} {crow_shape}"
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
    resolved = _pkg._resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    anchors_tbl, ef_tbl, as_tbl, _, manifest_obj = _pkg._open_read_and_validate_parquet_tables(resolved)
    n_anchors = anchors_tbl.num_rows

    states: dict[str, torch.Tensor] = {}
    with _pkg.safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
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
        _pkg.extract_ordered_site_visits(sf, expected_n_sites=n_sites, allow_ordinal_fallback=False)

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

    return _pkg.LoadedUnifiedBundle(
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
    resolved = _pkg._resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    if _pkg._manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        if verify_hashes:
            _pkg.verify_generation_manifest(
                resolved.pinned_dir,
                allow_large_file_stat_cache=True,
            )
        else:
            manifest_path = resolved.pinned_dir / _pkg.GENERATION_MANIFEST_FILENAME
            if not manifest_path.is_file():
                raise ValueError(
                    f"CorruptBundleManifest at {manifest_path}: missing required {_pkg.GENERATION_MANIFEST_FILENAME}"
                )
    con = duckdb.connect(":memory:", config={"threads": 1})
    con.execute(
        f"CREATE VIEW anchors AS SELECT * FROM read_parquet({_pkg._sql_quote_path(paths.anchors_parquet)})"
    )
    con.execute(
        f"CREATE VIEW expert_fires AS SELECT * FROM read_parquet({_pkg._sql_quote_path(paths.expert_fires_parquet)})"
    )
    con.execute(
        f"CREATE VIEW attn_spans AS SELECT * FROM read_parquet({_pkg._sql_quote_path(paths.attn_spans_parquet)})"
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
        dt = _pkg._SAFETENSORS_DTYPE_TO_TORCH.get(str(tensor_slice.get_dtype()), torch.bfloat16)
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
    con: duckdb.DuckDBPyConnection | None = getattr(_pkg._QUERY_DUCKDB_TLS, "con", None)
    if con is None:
        con = duckdb.connect(":memory:", config={"threads": 1})
        _pkg._QUERY_DUCKDB_TLS.con = con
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
    con = _pkg._get_thread_local_query_duckdb()
    t0 = time.perf_counter()
    resolved = _pkg._resolve_bundle_read_paths_detailed(bundle_dir)
    paths = resolved.paths
    manifest_obj: dict[str, Any] | None = None
    if _pkg._manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        if verify_hashes:
            manifest_obj = _pkg.verify_generation_manifest(
                resolved.pinned_dir,
                allow_large_file_stat_cache=True,
            )
        else:
            manifest_path = resolved.pinned_dir / _pkg.GENERATION_MANIFEST_FILENAME
            if not manifest_path.is_file():
                raise ValueError(
                    f"CorruptBundleManifest at {manifest_path}: missing required {_pkg.GENERATION_MANIFEST_FILENAME}"
                )
            manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_obj.get("schema_version") != _pkg.BUNDLE_SCHEMA_VERSION:
                raise ValueError(
                    f"CorruptBundleManifest at {manifest_path}: schema_version mismatch"
                )
            for req_name in _pkg.REQUIRED_MEMBER_FILENAMES:
                if not (resolved.pinned_dir / req_name).is_file():
                    raise FileNotFoundError(f"Missing bundle member: {resolved.pinned_dir / req_name}")

    anchors_src = f"read_parquet({_pkg._sql_quote_path(paths.anchors_parquet)})"
    if sql_query is not None:
        con.execute("DROP VIEW IF EXISTS expert_fires")
        con.execute("DROP VIEW IF EXISTS attn_spans")
        con.execute(f"CREATE OR REPLACE TEMP VIEW anchors AS SELECT * FROM {anchors_src}")
        if "expert_fires" in sql_query:
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW expert_fires AS SELECT * FROM read_parquet({_pkg._sql_quote_path(paths.expert_fires_parquet)})"
            )
        if "attn_spans" in sql_query:
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW attn_spans AS SELECT * FROM read_parquet({_pkg._sql_quote_path(paths.attn_spans_parquet)})"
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
    with _pkg.safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
        if manifest_obj is not None and "mlp_in" in set(sf.keys()):
            st_n_anchors = int(sf.get_slice("mlp_in").get_shape()[0])
            if int(manifest_obj["n_anchors"]) != st_n_anchors:
                raise ValueError(
                    f"CorruptBundleManifest: manifest n_anchors={manifest_obj['n_anchors']} != states.safetensors rows={st_n_anchors}"
                )
        sv_list = _pkg.extract_ordered_site_visits(sf, allow_ordinal_fallback=False)
        site_visits = torch.tensor(sv_list, dtype=torch.int16)
        for key in tensor_keys:
            raw = _pkg._slice_mmap_tensor_rows(sf.get_slice(key), ids_np)
            tensors_out[key] = _pkg.rearrange(raw, einops_pattern) if raw.ndim == 3 else raw

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _pkg.QueriedAnchorTensors(
        anchor_ids=anchor_ids_pt,
        site_visits=site_visits,
        tensors=tensors_out,
        anchors_table=anchors_tbl,
        elapsed_ms=elapsed_ms,
    )
