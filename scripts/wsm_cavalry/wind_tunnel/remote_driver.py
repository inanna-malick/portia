"""Layer 2 remote Colab Wind-Tunnel driver reusing `wsm_cavalry.fleet` leases."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import wind_tunnel as _pkg
from ..fleet import ColabCavalryError, ColabCavalryPool, ColabWorkerLease


def _tar_directory(src_dir: Path, dst_tar_gz: Path) -> Path:
    dst_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with _pkg.tarfile.open(dst_tar_gz, "w:gz") as tf:
        for item in sorted(src_dir.rglob("*")):
            if item.name.lower().endswith(".safetensors"):
                continue
            tf.add(item, arcname=item.relative_to(src_dir).as_posix(), recursive=False)
    return dst_tar_gz


def resolve_rebind_source_capture(
    rebind_source_dir: Path | str, scale_tag: str, *, explicit_name: str | None = None
) -> Path:
    """Locate the single portable `captures_*.json` inside `<rebind_source_dir>/<scale_tag>/`."""
    scale_dir = _pkg.Path(rebind_source_dir).expanduser().resolve() / scale_tag
    if not scale_dir.is_dir():
        raise FileNotFoundError(f"Missing rebind capture directory: {scale_dir}")
    if explicit_name and explicit_name.endswith(".json"):
        cand = scale_dir / _pkg.Path(explicit_name).name
        if cand.is_file():
            return cand
    cands = [p for p in sorted(scale_dir.glob("captures_*.json")) if p.is_file()]
    if len(cands) > 1:
        non_rebound = [
            p for p in cands if not p.name.endswith(".rebound.json") and not p.name.startswith("captures_rebound_")
        ]
        cands = non_rebound or cands
    if not cands:
        raise FileNotFoundError(f"No captures_*.json found in {scale_dir}")
    if len(cands) > 1:
        raise ValueError(f"Multiple captures_*.json in {scale_dir}; expected one: {[p.name for p in cands]}")
    return cands[0]


def stage_portable_bundle_tarball(
    out_tarball: Path | str, *, repo_root: Path | None = None,
    portable_bins_dir: Path | str | None = None, scripts_only: bool = False,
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
            argv, stdin=_pkg.subprocess.DEVNULL, capture_output=True, text=True, check=False, shell=False
        )
        if proc.returncode != 0:
            raise ColabCavalryError(f"package_portable_linux_bins.sh failed: {(proc.stderr or proc.stdout).strip()}")
        present = {p.name for p in pkg_dir.iterdir()}
        if not present.issubset({"bin", "grammars", "scripts", "SHA256SUMS"}):
            raise ColabCavalryError(f"Unexpected entries in portable package dir: {sorted(present)}")
        return _tar_directory(pkg_dir, dst_tar)


def sync_bundle_and_banks_to_lease(
    lease: ColabWorkerLease, *, bundle_tarball: Path | str, remote_root: str = _pkg.DEFAULT_REMOTE_ROOT,
    banks_dir: Path | str | None = None, required_banks: Sequence[str] = (), wheelhouse_bundle: Path | str | None = None,
) -> None:
    """Stream runtime bundle, verify `SHA256SUMS`, and sync `banks/*.json` separately."""
    lease.ssh_stream_tar_extract(_pkg.Path(bundle_tarball), remote_root)
    lease.ssh_argv(["env", "-C", remote_root, "sha256sum", "-c", "SHA256SUMS"], timeout=120.0)

    if required_banks:
        src_banks = _pkg.Path(banks_dir).resolve() if banks_dir else _pkg.resolve_repo_root() / "artifacts" / "nursery_bank"
        with _pkg.tempfile.TemporaryDirectory(prefix="portia_wt_banks_") as tmp:
            stage_b = _pkg.Path(tmp) / "banks"
            stage_b.mkdir(parents=True, exist_ok=True)
            for name in dict.fromkeys(required_banks):
                src_f = src_banks / name
                if not src_f.is_file():
                    raise FileNotFoundError(f"Missing required scenario bank: {src_f}")
                _pkg.shutil.copy2(src_f, stage_b / name)
            lease.ssh_stream_tar_extract(_tar_directory(stage_b, _pkg.Path(tmp) / "banks.tar.gz"), f"{remote_root}/banks")

    if wheelhouse_bundle is not None:
        rem_wh = f"{remote_root}/wheelhouse_overlay.zip"
        lease.upload(_pkg.Path(wheelhouse_bundle).resolve(), rem_wh)
        lease.ssh_argv([
            "python3", f"{remote_root}/scripts/gpu_wheelhouse_overlay.py", "restore",
            "--bundle", rem_wh, "--dest-dir", f"{remote_root}/py_overlay", "--verify-imports",
        ])


def _extract_and_verify_compact_archive(archive_path: Path, dest_dir: Path) -> dict[str, Any]:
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


def execute_remote_wind_tunnel(
    lease: ColabWorkerLease, spec: _pkg.HostPipelineSpec, *, local_out_dir: Path | str,
    scripts_only: bool = False, portable_bins_dir: Path | str | None = None, banks_dir: Path | str | None = None,
    rebind_source_dir: Path | str | None = None, frontier_db_path: Path | str | None = None,
    wheelhouse_bundle: Path | str | None = None, teardown_on_exit: bool = False,
) -> dict[str, Any]:
    """Run `spec` on `lease`, unpack results, index reports, and enforce `--teardown-on-exit` (`0.00/hr`)."""
    out_dir = _pkg.Path(local_out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_root = spec.workspace_root
    try:
        cap_file: Path | None = None
        if rebind_source_dir is not None:
            explicit_cap = _pkg.Path(spec.rebind_source_rel_path).name if spec.rebind_source_rel_path else None
            cap_file = _pkg.resolve_rebind_source_capture(rebind_source_dir, spec.scale_tag, explicit_name=explicit_cap)
            spec = replace(spec, rebind_source_rel_path=f"rebind_src/{spec.scale_tag}/{cap_file.name}")
        lease.provision()
        with _pkg.tempfile.TemporaryDirectory(prefix="portia_wt_run_") as tmp:
            tmp_dir = _pkg.Path(tmp)
            bundle_tar = _pkg.stage_portable_bundle_tarball(
                tmp_dir / "bundle.tar.gz", portable_bins_dir=portable_bins_dir, scripts_only=scripts_only
            )
            _pkg.sync_bundle_and_banks_to_lease(
                lease, bundle_tarball=bundle_tar, remote_root=remote_root,
                banks_dir=banks_dir, required_banks=spec.required_static_banks(), wheelhouse_bundle=wheelhouse_bundle,
            )
            if cap_file is not None:
                stage_reb = tmp_dir / f"rebind_{spec.scale_tag}"
                stage_reb.mkdir(parents=True, exist_ok=True)
                _pkg.shutil.copy2(cap_file, stage_reb / cap_file.name)
                if (sib_tok := cap_file.parent / "effective_tokenizer.json").is_file():
                    _pkg.shutil.copy2(sib_tok, stage_reb / sib_tok.name)
                rebind_tar = _tar_directory(stage_reb, tmp_dir / f"rebind_{spec.scale_tag}.tar.gz")
                lease.ssh_stream_tar_extract(rebind_tar, f"{remote_root}/rebind_src/{spec.scale_tag}")
            spec_file = tmp_dir / f"spec_{spec.scale_tag}.json"
            spec_file.write_text(spec.to_json(), encoding="utf-8")
            rem_spec, rem_archive = f"{remote_root}/spec_{spec.scale_tag}.json", f"{remote_root}/results_{spec.scale_tag}.tar.gz"
            lease.upload(spec_file, rem_spec)
            lease.ssh_argv([
                "env", f"PYTHONPATH={remote_root}/py_overlay:{remote_root}/scripts", f"PORTIA_SCRIPTS_DIR={remote_root}/scripts",
                "python3", "-u", "-m", "wsm_cavalry.wind_tunnel", "host-run", "--spec-json", rem_spec, "--out-archive", rem_archive,
            ])
            local_archive = out_dir / f"results_{spec.scale_tag}.tar.gz"
            lease.download(rem_archive, local_archive)
            manifest = _extract_and_verify_compact_archive(local_archive, out_dir)

        if frontier_db_path is not None:
            eff_banks = _pkg.Path(banks_dir).resolve() if banks_dir else _pkg.resolve_repo_root() / "artifacts" / "nursery_bank"
            for run_row in manifest.get("runs") or ():
                rep_path = out_dir / str(run_row["report_rel_path"])
                fail_path, sib_bank = rep_path.with_suffix(".failures.jsonl"), rep_path.with_suffix(".bank.json")
                _pkg.index_eval_report_into_db(
                    frontier_db_path, round_tag=str(run_row["round_tag"]), scale_tag=str(run_row["scale_tag"]),
                    eval_json_path=rep_path, failures_jsonl_path=fail_path if fail_path.is_file() else None,
                    bank_json_path=sib_bank if sib_bank.is_file() else None, default_bank_dir=eff_banks,
                )
        return manifest
    finally:
        if teardown_on_exit:
            if not lease.stop(force=True, suppress_errors=True):
                lease.run_colab("stop", "-s", lease.session_name, timeout=120.0, check=False)
            lease.run_colab("sessions", timeout=60.0, check=False)


def teardown_colab_pool(pool: ColabCavalryPool) -> list[str]:
    """Stop all sessions in `pool` (`0.00/hr` guarantee) and verify via `colab sessions`."""
    stopped = pool.stop_all(force=True, suppress_errors=True)
    for lease in pool.leases:
        if lease.session_name not in stopped:
            lease.run_colab("stop", "-s", lease.session_name, timeout=120.0, check=False)
    if pool.leases:
        pool.leases[0].run_colab("sessions", timeout=60.0, check=False)
    return [lease.session_name for lease in pool.leases]
