from __future__ import annotations

from .. import bundle_io as _pkg
from . import Any, Mapping, Path, dataclass, json, os, time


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
        root = _pkg.Path(bundle_dir)
        return cls(
            bundle_dir=root,
            anchors_parquet=root / _pkg.ANCHORS_FILENAME,
            expert_fires_parquet=root / _pkg.EXPERT_FIRES_FILENAME,
            attn_spans_parquet=root / _pkg.ATTN_SPANS_FILENAME,
            states_safetensors=root / _pkg.STATES_FILENAME,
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
    return path.name.startswith("gen_") and path.parent.name == _pkg.GENERATIONS_DIRNAME


def _build_paths_in_pinned_dir(logical_bundle_dir: Path, pinned_dir: Path) -> BundlePaths:
    return _pkg.BundlePaths(
        bundle_dir=logical_bundle_dir,
        anchors_parquet=pinned_dir / _pkg.ANCHORS_FILENAME,
        expert_fires_parquet=pinned_dir / _pkg.EXPERT_FIRES_FILENAME,
        attn_spans_parquet=pinned_dir / _pkg.ATTN_SPANS_FILENAME,
        states_safetensors=pinned_dir / _pkg.STATES_FILENAME,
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
    meta_visits = _pkg.parse_metadata_site_visits(raw_meta)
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
    for attempt in range(_pkg._RESOLVE_CURRENT_MAX_ATTEMPTS):
        try:
            st = os.lstat(link_or_dir)
        except FileNotFoundError:
            return None
        except OSError:
            return None

        mode = st.st_mode
        if os.path.samestat(st, st) and os.path.islink(link_or_dir):
            try:
                raw_target = _pkg.Path(os.readlink(link_or_dir))
            except OSError:
                if attempt + 1 < _pkg._RESOLVE_CURRENT_MAX_ATTEMPTS:
                    time.sleep(0)
                    continue
                return last_dangling
            joined = (base_dir / raw_target) if not raw_target.is_absolute() else raw_target
            try:
                return joined.resolve(strict=True)
            except FileNotFoundError:
                last_dangling = joined
                if attempt + 1 < _pkg._RESOLVE_CURRENT_MAX_ATTEMPTS:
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
    if isinstance(bundle_dir, _pkg.VerifiedBundleGeneration):
        return _pkg._ResolvedReadPaths(
            paths=bundle_dir.paths,
            pinned_dir=bundle_dir.pinned_dir,
            is_generational=bundle_dir.is_generational,
        )
    if isinstance(bundle_dir, _pkg.BundlePaths):
        pinned = bundle_dir.anchors_parquet.parent
        return _pkg._ResolvedReadPaths(
            paths=bundle_dir,
            pinned_dir=pinned,
            is_generational=_pkg._path_looks_like_generation_dir(pinned),
        )
    root = _pkg.Path(bundle_dir)

    # Case 1: Caller passed `<bundle_dir>/current` symlink directly as `bundle_dir`.
    if root.name == _pkg.CURRENT_SYMLINK_NAME and os.path.islink(root):
        parent_base = root.parent if str(root.parent) else _pkg.Path(".")
        pinned = _pkg._resolve_symlink_or_dir_once_with_retry(root, parent_base)
        if pinned is not None:
            return _pkg._ResolvedReadPaths(
                paths=_pkg._build_paths_in_pinned_dir(parent_base, pinned),
                pinned_dir=pinned,
                is_generational=True,
            )

    # Case 2: Standard generational bundle `<bundle_dir>/current -> generations/gen_<uuid>`.
    cur = root / _pkg.CURRENT_SYMLINK_NAME
    pinned = _pkg._resolve_symlink_or_dir_once_with_retry(cur, root)
    if pinned is not None:
        is_gen = (_pkg.CURRENT_SYMLINK_NAME not in pinned.parts) or _pkg._path_looks_like_generation_dir(pinned)
        return _pkg._ResolvedReadPaths(
            paths=_pkg._build_paths_in_pinned_dir(root, pinned),
            pinned_dir=pinned,
            is_generational=is_gen,
        )

    # Case 3: Caller passed `<bundle_dir>/generations/gen_<uuid>` directly or legacy flat `<bundle_dir>`.
    is_gen_dir = _pkg._path_looks_like_generation_dir(root)
    logical_root = root.parent.parent if is_gen_dir else root
    return _pkg._ResolvedReadPaths(
        paths=_pkg._build_paths_in_pinned_dir(logical_root, root),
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
    if isinstance(bundle_dir, _pkg.VerifiedBundleGeneration):
        return bundle_dir
    resolved = _pkg._resolve_bundle_read_paths_detailed(bundle_dir)
    manifest_obj: dict[str, Any] | None = None
    if _pkg._manifest_present_or_required(resolved.pinned_dir, resolved.is_generational):
        manifest_obj = _pkg.verify_generation_manifest(
            resolved.pinned_dir,
            allow_large_file_stat_cache=allow_large_file_stat_cache,
        )
    else:
        for req_name in _pkg.REQUIRED_MEMBER_FILENAMES:
            req_path = resolved.pinned_dir / req_name
            if not req_path.is_file():
                raise FileNotFoundError(f"Missing bundle file: {req_path}")
    return _pkg.VerifiedBundleGeneration(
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
        return _pkg.resolve_and_verify_bundle_generation(bundle_dir).paths
    resolved = _pkg._resolve_bundle_read_paths_detailed(bundle_dir)
    return resolved.paths


resolve_bundle_paths = resolve_bundle_read_paths
