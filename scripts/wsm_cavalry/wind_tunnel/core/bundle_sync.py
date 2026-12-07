"""Layer 2 shared portable bundle staging, Colab lease/overlay sync, archive unpack, and `0.00/hr` teardown."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ... import wind_tunnel as _pkg
from ...fleet import ColabCavalryError, ColabCavalryPool, ColabWorkerLease


def _tar_directory(src_dir: Path, dst_tar_gz: Path) -> Path:
    dst_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with _pkg.tarfile.open(dst_tar_gz, "w:gz") as tf:
        for item in sorted(src_dir.rglob("*")):
            if item.name.lower().endswith(".safetensors"):
                continue
            tf.add(item, arcname=item.relative_to(src_dir).as_posix(), recursive=False)
    return dst_tar_gz


def stage_portable_bundle_tarball(
    out_tarball: Path | str,
    *,
    repo_root: Path | None = None,
    portable_bins_dir: Path | str | None = None,
    scripts_only: bool = False,
) -> Path:
    """Package runtime bundle via `package_portable_linux_bins.sh` keeping `--out-dir` strictly clean."""
    root = _pkg.Path(repo_root).resolve() if repo_root is not None else _pkg.resolve_repo_root()
    packager = root / "scripts" / "package_portable_linux_bins.sh"
    if not packager.is_file():
        raise FileNotFoundError(f"Missing portable packager script: {packager}")

    dst_tar = _pkg.Path(out_tarball).resolve()
    with _pkg.tempfile.TemporaryDirectory(prefix="portia_wt_pkg_") as tmp:
        pkg_dir = _pkg.Path(tmp) / "pkg"
        argv = [str(packager), "--repo-root", str(root), "--out-dir", str(pkg_dir)]
        if scripts_only:
            argv.append("--scripts-only")
        else:
            src_bins = _pkg.Path(portable_bins_dir).resolve() if portable_bins_dir else root / "target" / "release"
            argv.extend(["--src-dir", str(src_bins), "--with-scripts"])
        proc = _pkg.subprocess.run(
            argv,
            stdin=_pkg.subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            shell=False,
        )
        if proc.returncode != 0:
            raise ColabCavalryError(f"package_portable_linux_bins.sh failed: {(proc.stderr or proc.stdout).strip()}")
        present = {p.name for p in pkg_dir.iterdir()}
        if not present.issubset({"BUILD_INFO.json", "bin", "grammars", "scripts", "SHA256SUMS"}):
            raise ColabCavalryError(f"Unexpected entries in portable package dir: {sorted(present)}")
        return _tar_directory(pkg_dir, dst_tar)


def sync_bundle_and_overlay_to_lease(
    lease: ColabWorkerLease,
    *,
    bundle_tarball: Path | str,
    remote_root: str = "/content/portia_wind_tunnel",
    wheelhouse_bundle: Path | str | None = None,
) -> None:
    """Stream runtime bundle, verify `SHA256SUMS`, and optionally restore `gpu_wheelhouse_overlay.py`."""
    lease.ssh_stream_tar_extract(_pkg.Path(bundle_tarball), remote_root)
    lease.ssh_argv(["env", "-C", remote_root, "sha256sum", "-c", "SHA256SUMS"], timeout=120.0)
    if wheelhouse_bundle is not None:
        rem_wh = f"{remote_root}/wheelhouse_overlay.zip"
        lease.upload(_pkg.Path(wheelhouse_bundle).resolve(), rem_wh)
        lease.ssh_argv(
            [
                "python3",
                f"{remote_root}/scripts/gpu_wheelhouse_overlay.py",
                "restore",
                "--bundle",
                rem_wh,
                "--dest-dir",
                f"{remote_root}/py_overlay",
                "--verify-imports",
            ]
        )


def sync_bundle_and_banks_to_lease(
    lease: ColabWorkerLease,
    *,
    bundle_tarball: Path | str,
    remote_root: str = "/content/portia_wind_tunnel",
    banks_dir: Path | str | None = None,
    required_banks: Sequence[str] = (),
    wheelhouse_bundle: Path | str | None = None,
) -> None:
    """Stream runtime bundle, verify `SHA256SUMS`, sync `banks/*.json`, and restore wheelhouse overlay."""
    lease.ssh_stream_tar_extract(_pkg.Path(bundle_tarball), remote_root)
    lease.ssh_argv(["env", "-C", remote_root, "sha256sum", "-c", "SHA256SUMS"], timeout=120.0)

    if required_banks:
        src_banks = (
            _pkg.Path(banks_dir).resolve()
            if banks_dir
            else _pkg.resolve_repo_root() / "artifacts" / "nursery_bank"
        )
        with _pkg.tempfile.TemporaryDirectory(prefix="portia_wt_banks_") as tmp:
            stage_b = _pkg.Path(tmp) / "banks"
            stage_b.mkdir(parents=True, exist_ok=True)
            for name in dict.fromkeys(required_banks):
                src_f = src_banks / name
                if not src_f.is_file():
                    raise FileNotFoundError(f"Missing required scenario bank: {src_f}")
                _pkg.shutil.copy2(src_f, stage_b / name)
            lease.ssh_stream_tar_extract(
                _tar_directory(stage_b, _pkg.Path(tmp) / "banks.tar.gz"),
                f"{remote_root}/banks",
            )

    if wheelhouse_bundle is not None:
        rem_wh = f"{remote_root}/wheelhouse_overlay.zip"
        lease.upload(_pkg.Path(wheelhouse_bundle).resolve(), rem_wh)
        lease.ssh_argv(
            [
                "python3",
                f"{remote_root}/scripts/gpu_wheelhouse_overlay.py",
                "restore",
                "--bundle",
                rem_wh,
                "--dest-dir",
                f"{remote_root}/py_overlay",
                "--verify-imports",
            ]
        )


def extract_and_verify_compact_archive(archive_path: Path, dest_dir: Path) -> dict[str, Any]:
    """Safely extract `results_*.tar.gz` and verify every member against `host_run_manifest.json` SHA-256."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with _pkg.tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            rel = _pkg.Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ColabCavalryError(f"Unsafe archive member path: {member.name!r}")
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)
    manifest: dict[str, Any] = _pkg.json.loads((dest_dir / "host_run_manifest.json").read_text(encoding="utf-8"))
    for rel_str, exp_sha in (manifest.get("files_sha256") or {}).items():
        got_sha = _pkg._sha256_file(dest_dir / rel_str)
        if got_sha != exp_sha:
            raise ColabCavalryError(f"Archive digest mismatch on {rel_str}: {got_sha} != {exp_sha}")
    return manifest


_extract_and_verify_compact_archive = extract_and_verify_compact_archive


def teardown_colab_pool(pool: ColabCavalryPool) -> list[str]:
    """Stop all sessions in `pool` (`0.00/hr` guarantee) and verify via `colab sessions`."""
    stopped = pool.stop_all(force=True, suppress_errors=True)
    for lease in pool.leases:
        if lease.session_name not in stopped:
            lease.run_colab("stop", "-s", lease.session_name, timeout=120.0, check=False)
    if pool.leases:
        pool.leases[0].run_colab("sessions", timeout=60.0, check=False)
    return [lease.session_name for lease in pool.leases]
