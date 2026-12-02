from __future__ import annotations

import math

from .. import bundle_io as _pkg
from . import (
    Any,
    BundlePaths,
    Iterator,
    Mapping,
    Path,
    contextmanager,
    fcntl,
    hashlib,
    json,
    os,
    pa,
    pq,
    shutil,
    threading,
    time,
    torch,
    uuid,
)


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
            chunk = fh.read(_pkg._SHA256_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
        digest_hex = h.hexdigest()
    fh.seek(0)
    return digest_hex


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return _pkg._sha256_open_handle(f)


def _is_safe_single_filename(name: str) -> bool:
    if not name or "/" in name or "\\" in name or "\x00" in name or name in (".", ".."):
        return False
    p = _pkg.Path(name)
    return len(p.parts) == 1 and p.parts[0] == name


def _is_valid_sha256_hex(raw: Any) -> bool:
    if not isinstance(raw, str) or len(raw) != 64:
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in raw)


def _manifest_present_or_required(pinned_dir: Path, is_generational: bool) -> bool:
    return is_generational or os.path.lexists(pinned_dir / _pkg.GENERATION_MANIFEST_FILENAME)


def verify_generation_manifest(
    gen_dir: Path | str,
    *,
    expected_n_anchors: int | None = None,
    anchors_table: pa.Table | None = None,
    actual_digests: Mapping[str, str] | None = None,
    allow_large_file_stat_cache: bool = False,
) -> dict[str, Any]:
    """Verify `generation_manifest.json` (`schema_version`, `generation_uuid`, `n_anchors`, exact 4
    member filenames, and streaming SHA-256 digests), failing closed with `ValueError` (`[R2-15]`)."""
    gdir = _pkg.Path(gen_dir)
    manifest_path = gdir / _pkg.GENERATION_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: missing required {_pkg.GENERATION_MANIFEST_FILENAME}"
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
    if schema_ver != _pkg.BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"CorruptBundleManifest at {manifest_path}: schema_version={schema_ver!r} != {_pkg.BUNDLE_SCHEMA_VERSION!r}"
        )

    gen_uuid = manifest_obj.get("generation_uuid")
    if not isinstance(gen_uuid, str) or not _pkg._is_safe_single_filename(gen_uuid.strip()):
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
        if not isinstance(raw_key, str) or not _pkg._is_safe_single_filename(raw_key):
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: invalid or path-traversal member {raw_key!r}"
            )
        if raw_key not in _pkg.REQUIRED_MEMBER_FILENAMES:
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: unexpected member {raw_key!r}"
            )

    total_disk_bytes = 0
    member_stats: dict[str, os.stat_result] = {}
    for req_name in _pkg.REQUIRED_MEMBER_FILENAMES:
        if req_name not in files_map:
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: missing required member {req_name!r}"
            )
        if not _pkg._is_valid_sha256_hex(files_map[req_name]):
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

    use_stat_cache = allow_large_file_stat_cache and total_disk_bytes > _pkg._UNCACHED_HASH_MAX_TOTAL_BYTES

    for req_name in _pkg.REQUIRED_MEMBER_FILENAMES:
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
                with _pkg._VERIFIED_DIGEST_CACHE_LOCK:
                    if _pkg._VERIFIED_DIGEST_CACHE.get(cache_key) is True:
                        continue
            actual_sha = _pkg._sha256_file(mpath)
            if actual_sha == expected_sha and use_stat_cache:
                with _pkg._VERIFIED_DIGEST_CACHE_LOCK:
                    if len(_pkg._VERIFIED_DIGEST_CACHE) >= 512:
                        _pkg._VERIFIED_DIGEST_CACHE.clear()
                    _pkg._VERIFIED_DIGEST_CACHE[cache_key] = True
        if actual_sha != expected_sha:
            raise ValueError(
                f"CorruptBundleManifest at {manifest_path}: SHA-256 mismatch on {req_name} "
                f"(expected {expected_sha}, actual {actual_sha})"
            )

    if anchors_table is None:
        with pq.ParquetFile(gdir / _pkg.ANCHORS_FILENAME) as anchors:
            anchors_table = anchors.read(columns=["anchor_id", "capture_provenance"])
    if manifest_obj.get("capture_provenance", {}) != capture_provenance_by_anchor(anchors_table):
        raise ValueError("generation capture provenance differs from anchors.parquet")
    return manifest_obj


def _prune_stale_generations(root_dir: Path, active_gen_name: str) -> None:
    gens_root = root_dir / _pkg.GENERATIONS_DIRNAME
    if not gens_root.is_dir():
        return
    cur_link = root_dir / _pkg.CURRENT_SYMLINK_NAME
    current_target_name: str | None = None
    try:
        current_target_name = _pkg.Path(os.readlink(cur_link)).name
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

    if len(candidates) <= _pkg.MIN_RETAINED_GENERATIONS:
        return

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for idx, (mtime, name, path) in enumerate(candidates):
        if idx < _pkg.MIN_RETAINED_GENERATIONS:
            continue
        if name == active_gen_name or name == current_target_name:
            continue
        if (now - mtime) >= _pkg.MIN_GENERATION_PRUNE_AGE_SECS:
            shutil.rmtree(path, ignore_errors=True)


@contextmanager
def _acquire_d1_bundle_lock(bundle_dir: Path) -> Iterator[None]:
    """Acquire both ref-counted in-process `RLock` (`0` table leak) and cross-process `fcntl.flock(LOCK_EX)`."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    lock_path = (bundle_dir / _pkg.D1_LOCK_FILENAME).resolve()
    key = str(lock_path)
    with _pkg._INPROC_LOCK_GUARD:
        entry = _pkg._INPROC_LOCKS.get(key)
        if entry is None:
            entry = _pkg._RefCountedRLock()
            _pkg._INPROC_LOCKS[key] = entry
        entry.refs += 1
    try:
        held_map: dict[str, int] = getattr(_pkg._LOCK_TLS, "held", None) or {}
        _pkg._LOCK_TLS.held = held_map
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
        with _pkg._INPROC_LOCK_GUARD:
            entry.refs -= 1
            if entry.refs <= 0 and _pkg._INPROC_LOCKS.get(key) is entry:
                _pkg._INPROC_LOCKS.pop(key, None)


def _write_parquet_atomic(table: pa.Table, dest: Path) -> None:
    tmp = _pkg._tmp_sibling_path(dest)
    pq.write_table(table, tmp, compression="zstd")
    _pkg._fsync_path(tmp)
    os.replace(tmp, dest)


def _save_safetensors_atomic(
    tensors: dict[str, torch.Tensor],
    dest: Path,
    metadata: dict[str, str],
) -> None:
    tmp = _pkg._tmp_sibling_path(dest)
    _pkg.save_file(tensors, str(tmp), metadata=metadata)
    _pkg._fsync_path(tmp)
    os.replace(tmp, dest)


def _hardlink_or_copy_atomic(src: Path, dest: Path) -> None:
    tmp = _pkg._tmp_sibling_path(dest)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
        _pkg._fsync_path(tmp)
    os.replace(tmp, dest)


def capture_provenance_by_anchor(anchors_table: pa.Table) -> dict[str, Any]:
    if "capture_provenance" not in anchors_table.column_names:
        return {}
    records = {}
    for row in anchors_table.select(["anchor_id", "capture_provenance"]).to_pylist():
        if row["capture_provenance"] is None:
            continue
        record = json.loads(row["capture_provenance"])
        if not isinstance(record, dict):
            raise ValueError("D1 capture provenance must be an object")
        effort, sampling = record.get("effort_milli"), record.get("sampling")
        if type(effort) is not int or not 0 <= effort < 1000 or not isinstance(sampling, dict):
            raise ValueError("invalid D1 effort or sampling")
        temperature, min_p, seed = sampling.get("temperature"), sampling.get("min_p"), sampling.get("seed")
        if type(temperature) not in (float, int) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("invalid D1 sampling temperature")
        if type(min_p) not in (float, int) or not 0 <= min_p <= 1:
            raise ValueError("invalid D1 sampling min_p")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError("invalid D1 sampling seed")
        path, digest = record.get("cartridge_path"), record.get("cartridge_sha256")
        if digest == "none":
            if path not in (None, "", "none"):
                raise ValueError("stock D1 provenance contains a cartridge path")
        elif not _is_valid_sha256_hex(digest) or digest != digest.lower():
            raise ValueError("D1 cartridge_sha256 must be lowercase SHA-256")
        records[str(row["anchor_id"])] = record
    return records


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
    provenance = capture_provenance_by_anchor(anchors_table)
    gen_uuid = uuid.uuid4().hex
    gens_root = root_dir / _pkg.GENERATIONS_DIRNAME
    gen_dir = gens_root / f"gen_{gen_uuid}"
    gen_dir.mkdir(parents=True, exist_ok=False)

    gen_paths = _pkg.BundlePaths.from_bundle_dir(gen_dir)
    _pkg._write_parquet_atomic(anchors_table, gen_paths.anchors_parquet)

    if ef_table is not None:
        _pkg._write_parquet_atomic(ef_table, gen_paths.expert_fires_parquet)
    elif reuse_paths is not None:
        _pkg._hardlink_or_copy_atomic(reuse_paths.expert_fires_parquet, gen_paths.expert_fires_parquet)
    else:
        raise ValueError("Missing expert_fires table or reuse_paths")

    if as_table is not None:
        _pkg._write_parquet_atomic(as_table, gen_paths.attn_spans_parquet)
    elif reuse_paths is not None:
        _pkg._hardlink_or_copy_atomic(reuse_paths.attn_spans_parquet, gen_paths.attn_spans_parquet)
    else:
        raise ValueError("Missing attn_spans table or reuse_paths")

    if states_tensors is not None and states_metadata is not None:
        _pkg._save_safetensors_atomic(states_tensors, gen_paths.states_safetensors, metadata=states_metadata)
    elif reuse_paths is not None:
        _pkg._hardlink_or_copy_atomic(reuse_paths.states_safetensors, gen_paths.states_safetensors)
    else:
        raise ValueError("Missing states_tensors or reuse_paths")

    manifest_obj = {
        "schema_version": _pkg.BUNDLE_SCHEMA_VERSION,
        "generation_uuid": gen_uuid,
        "capture_provenance": provenance,
        "n_anchors": int(n_anchors),
        "files": {
            _pkg.ANCHORS_FILENAME: _pkg._sha256_file(gen_paths.anchors_parquet),
            _pkg.EXPERT_FIRES_FILENAME: _pkg._sha256_file(gen_paths.expert_fires_parquet),
            _pkg.ATTN_SPANS_FILENAME: _pkg._sha256_file(gen_paths.attn_spans_parquet),
            _pkg.STATES_FILENAME: _pkg._sha256_file(gen_paths.states_safetensors),
        },
    }
    manifest_path = gen_dir / _pkg.GENERATION_MANIFEST_FILENAME
    manifest_tmp = _pkg._tmp_sibling_path(manifest_path)
    manifest_tmp.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _pkg._fsync_path(manifest_tmp)
    os.replace(manifest_tmp, manifest_path)
    _pkg._fsync_path(gen_dir)
    _pkg._fsync_path(gens_root)

    # Atomically swap `<bundle_dir>/current` -> `generations/gen_<uuid>` before refreshing top-level hardlinks:
    current_link = root_dir / _pkg.CURRENT_SYMLINK_NAME
    tmp_link = root_dir / f".{_pkg.CURRENT_SYMLINK_NAME}.tmp.{os.getpid()}.{threading.get_ident()}.{gen_uuid[:8]}"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(f"{_pkg.GENERATIONS_DIRNAME}/{gen_dir.name}", tmp_link)
    os.replace(tmp_link, current_link)
    _pkg._fsync_path(root_dir)

    top_paths = _pkg.BundlePaths.from_bundle_dir(root_dir)
    _pkg._hardlink_or_copy_atomic(gen_paths.anchors_parquet, top_paths.anchors_parquet)
    _pkg._hardlink_or_copy_atomic(gen_paths.expert_fires_parquet, top_paths.expert_fires_parquet)
    _pkg._hardlink_or_copy_atomic(gen_paths.attn_spans_parquet, top_paths.attn_spans_parquet)
    _pkg._hardlink_or_copy_atomic(gen_paths.states_safetensors, top_paths.states_safetensors)
    _pkg._fsync_path(root_dir)
    _pkg._prune_stale_generations(root_dir, gen_dir.name)
    return top_paths
