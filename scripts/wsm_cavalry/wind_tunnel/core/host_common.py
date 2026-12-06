"""Shared GPU-host preflight omission verification, HF snapshot resolution, and compact archive packing."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ... import wind_tunnel as _pkg

COMPACT_ARCHIVE_DIRS: tuple[str, ...] = ("cartridges", "scorecards", "reports", "xrays")


class HostRunnerError(RuntimeError):
    """Raised when a GPU-host Wind-Tunnel stage or subprocess fails."""


class PreflightOmissionError(HostRunnerError):
    """Raised when a compiled stage or receiver group is unexpectedly omitted."""

    def __init__(
        self,
        message: str,
        *,
        omitted_stages: Sequence[str] = (),
        intersecting_groups: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        self.omitted_stages = tuple(omitted_stages)
        self.intersecting_groups = {
            str(k): tuple(int(g) for g in v) for k, v in (intersecting_groups or {}).items()
        }
        super().__init__(message)


def _snapshot_download(model_id: str, *, local_files_only: bool = False) -> str:
    from huggingface_hub import snapshot_download

    return str(snapshot_download(model_id, local_files_only=local_files_only))


def resolve_cached_hf_snapshot(model_id: str) -> Path:
    """Resolve cached HuggingFace checkpoint with `local_files_only=True` first so substrate digests stay fixed."""
    requested = str(model_id).strip()
    if not requested:
        raise ValueError("model_id must be non-empty")
    local_cand = _pkg.Path(requested).expanduser()
    if local_cand.is_dir() and (local_cand / "config.json").is_file():
        return local_cand.resolve()
    try:
        return _pkg.Path(_pkg._snapshot_download(requested, local_files_only=True)).resolve()
    except Exception as exc:
        if not (
            isinstance(exc, OSError)
            or exc.__class__.__name__ in ("LocalEntryNotFoundError", "EntryNotFoundError")
        ):
            raise
        return _pkg.Path(_pkg._snapshot_download(requested, local_files_only=False)).resolve()


def _load_json_mapping(source: Path | str | Mapping[str, Any], label: str) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        return source
    path = _pkg.Path(source)
    if not path.is_file():
        raise HostRunnerError(f"Missing {label} JSON file: {path}")
    data = _pkg.json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise HostRunnerError(f"Expected JSON object in {label} ({path})")
    return data


def verify_no_expected_omissions(
    scorecard: Path | str | Mapping[str, Any],
    cartridge: Path | str | Mapping[str, Any],
    expected_stages: Sequence[str] = (),
    *,
    forbid_any_omitted_stage: bool = False,
    forbid_any_omitted_group: bool = False,
) -> None:
    """Inspect `scorecard.json` + `cartridge.json` and fail immediately on unexpected omissions."""
    card_data, cart_data = _load_json_mapping(scorecard, "scorecard"), _load_json_mapping(cartridge, "cartridge")
    stages_raw = card_data.get("stages")
    if not isinstance(stages_raw, Mapping):
        raise PreflightOmissionError("scorecard.json is missing 'stages' mapping")

    compilation = cart_data.get("compilation")
    interference = compilation.get("interference") if isinstance(compilation, Mapping) else None
    omitted_raw = interference.get("omitted_groups") if isinstance(interference, Mapping) else None
    omitted_group_set: set[int] = {int(g) for g in (omitted_raw or ())}

    bad_stages: list[str] = []
    missing_stages: list[str] = []
    bad_groups: dict[str, list[int]] = {}
    for raw_stage in expected_stages:
        stage_name = str(raw_stage).strip()
        if not stage_name:
            continue
        entry = stages_raw.get(stage_name)
        if not isinstance(entry, Mapping):
            missing_stages.append(stage_name)
            continue
        if entry.get("disposition") == "omitted":
            bad_stages.append(stage_name)
        recv_groups = entry.get("receiver_groups")
        if isinstance(recv_groups, Mapping):
            if overlap := sorted({int(gid) for gid in recv_groups.values()} & omitted_group_set):
                bad_groups[stage_name] = overlap

    if forbid_any_omitted_stage:
        for s_name, entry in sorted(stages_raw.items()):
            if isinstance(entry, Mapping) and entry.get("disposition") == "omitted" and s_name not in bad_stages:
                bad_stages.append(str(s_name))
    if forbid_any_omitted_group and omitted_group_set and not bad_groups:
        bad_groups["__compilation__"] = sorted(omitted_group_set)

    if missing_stages or bad_stages or bad_groups:
        parts = [
            p
            for cond, p in (
                (bool(missing_stages), f"missing_stages={missing_stages}"),
                (bool(bad_stages), f"omitted_stages={bad_stages}"),
                (bool(bad_groups), f"omitted_receiver_groups={bad_groups}"),
            )
            if cond
        ]
        raise PreflightOmissionError(
            "Compile preflight detected omitted obligations: " + ", ".join(parts),
            omitted_stages=bad_stages + missing_stages,
            intersecting_groups=bad_groups,
        )


def _sha256_file(path: Path) -> str:
    h = _pkg.hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _make_tar_info(arcname: str, size: int) -> Any:
    info = _pkg.tarfile.TarInfo(name=arcname)
    info.size, info.mtime, info.mode = size, 0, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def pack_compact_results_archive(
    workspace_root: Path | str,
    out_archive: Path | str,
    *,
    manifest_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack deterministic `.tar.gz` of `cartridges/`, `scorecards/`, `reports/`, `xrays/`, and `host_run_manifest.json`."""
    ws_root, archive_path = _pkg.Path(workspace_root).resolve(), _pkg.Path(out_archive).resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    collected: list[tuple[str, Path]] = []
    for subdir in COMPACT_ARCHIVE_DIRS:
        root_sub = ws_root / subdir
        if not root_sub.is_dir():
            continue
        for cand in sorted(root_sub.rglob("*")):
            if not cand.is_file() or cand.is_symlink() or cand.resolve() == archive_path:
                continue
            rel = cand.relative_to(ws_root)
            if "stage_cache" in rel.parts or "captures" in rel.parts or rel.name.lower().endswith(".safetensors"):
                continue
            collected.append((rel.as_posix(), cand))

    collected.sort(key=lambda item: item[0])
    manifest: dict[str, Any] = {
        "schema": "portia-wind-tunnel-host-run-v1",
        "files_sha256": {rel_str: _sha256_file(src_p) for rel_str, src_p in collected},
    }
    for k, v in (manifest_extra or {}).items():
        manifest.setdefault(str(k), v)
    manifest_bytes = (_pkg.json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (ws_root / "host_run_manifest.json").write_bytes(manifest_bytes)
    with archive_path.open("wb") as raw_fh, _pkg.gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
        with _pkg.tarfile.open(mode="w", fileobj=gz, format=_pkg.tarfile.PAX_FORMAT) as tf:
            tf.addfile(_make_tar_info("host_run_manifest.json", len(manifest_bytes)), _pkg.io.BytesIO(manifest_bytes))
            for rel_str, src_path in collected:
                with src_path.open("rb") as entry_fh:
                    tf.addfile(_make_tar_info(rel_str, src_path.stat().st_size), entry_fh)
    return manifest


def _run_host_argv(argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, timeout: float | None = None) -> Any:
    import threading

    cmd = [str(a) for a in argv]
    if not cmd:
        raise ValueError("Host command argv must be non-empty")
    stop_evt = threading.Event()

    def _keepalive() -> None:
        elapsed = 0
        while not stop_evt.wait(15.0):
            elapsed += 15
            _pkg.sys.stderr.write(f"[wind-tunnel-host] running {_pkg.Path(cmd[0]).name} ({elapsed}s)...\n")
            _pkg.sys.stderr.flush()

    ka = threading.Thread(target=_keepalive, daemon=True)
    ka.start()
    try:
        proc = _pkg.subprocess.run(
            cmd,
            env=dict(env),
            cwd=str(cwd),
            stdin=_pkg.subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    finally:
        stop_evt.set()
        ka.join(timeout=1.0)
    if proc.returncode != 0:
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-2500:]
        raise HostRunnerError(f"Host command failed (rc={proc.returncode}): {cmd[0]} :: {tail}")
    return proc
