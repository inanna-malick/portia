"""Layer 2 Qwen SQL remote Colab Wind-Tunnel driver reusing `wind_tunnel.core` bundle sync & `fleet` leases."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ... import wind_tunnel as _pkg
from ...fleet import ColabWorkerLease
from ..core.bundle_sync import _tar_directory, extract_and_verify_compact_archive


def resolve_rebind_source_capture(
    rebind_source_dir: Path | str,
    scale_tag: str,
    *,
    explicit_name: str | None = None,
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


def execute_remote_wind_tunnel(
    lease: ColabWorkerLease,
    spec: _pkg.HostPipelineSpec,
    *,
    local_out_dir: Path | str,
    scripts_only: bool = False,
    portable_bins_dir: Path | str | None = None,
    banks_dir: Path | str | None = None,
    rebind_source_dir: Path | str | None = None,
    crystal_tapes_dir: Path | str | None = None,
    frontier_db_path: Path | str | None = None,
    wheelhouse_bundle: Path | str | None = None,
    teardown_on_exit: bool = False,
) -> dict[str, Any]:
    """Run Qwen SQL `spec` on `lease`, unpack results, index reports, and enforce `--teardown-on-exit` (`0.00/hr`)."""
    out_dir = _pkg.Path(local_out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_root = spec.workspace_root
    try:
        cap_file: Path | None = None
        tapes_file: Path | None = None
        if crystal_tapes_dir is not None:
            cand_t = _pkg.Path(crystal_tapes_dir).expanduser().resolve() / f"tapes_{spec.scale_tag}.jsonl"
            if not cand_t.is_file():
                raise FileNotFoundError(f"Missing crystal tapes JSONL: {cand_t}")
            tapes_file = cand_t
            spec = replace(spec, crystal_tapes_rel_path=f"crystal_tapes/{cand_t.name}")
        elif rebind_source_dir is not None:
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
                lease,
                bundle_tarball=bundle_tar,
                remote_root=remote_root,
                banks_dir=banks_dir,
                required_banks=spec.required_static_banks(),
                wheelhouse_bundle=wheelhouse_bundle,
            )
            if wheelhouse_bundle is None:
                # Require `llguidance` for `.lark` BPE decoding + best-effort Triton `fla` (~15x Qwen3.5 speedup).
                lease.ssh_argv(
                    [
                        "sh",
                        "-c",
                        "python3 -c 'import llguidance' >/dev/null 2>&1 || python3 -m pip install -q 'llguidance>=1.0.0' && python3 -c 'import llguidance'",
                    ],
                    timeout=180.0,
                )
                lease.run_colab(
                    "ssh",
                    "-s",
                    lease.session_name,
                    "--",
                    "sh",
                    "-c",
                    "python3 -c 'import fla' >/dev/null 2>&1 || python3 -m pip install -q flash-linear-attention >/dev/null 2>&1 || true",
                    timeout=180.0,
                    check=False,
                )
            if tapes_file is not None:
                stage_tp = tmp_dir / f"tapes_{spec.scale_tag}"
                stage_tp.mkdir(parents=True, exist_ok=True)
                _pkg.shutil.copy2(tapes_file, stage_tp / tapes_file.name)
                tapes_tar = _tar_directory(stage_tp, tmp_dir / f"tapes_{spec.scale_tag}.tar.gz")
                lease.ssh_stream_tar_extract(tapes_tar, f"{remote_root}/crystal_tapes")
            elif cap_file is not None:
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
            lease.ssh_argv(
                [
                    "env",
                    f"PYTHONPATH={remote_root}/py_overlay:{remote_root}/scripts",
                    f"PORTIA_SCRIPTS_DIR={remote_root}/scripts",
                    "python3",
                    "-u",
                    "-m",
                    "wsm_cavalry.wind_tunnel",
                    "host-run",
                    "--spec-json",
                    rem_spec,
                    "--out-archive",
                    rem_archive,
                ],
                timeout=7200.0,
            )
            local_archive = out_dir / f"results_{spec.scale_tag}.tar.gz"
            lease.download(rem_archive, local_archive)
            manifest = extract_and_verify_compact_archive(local_archive, out_dir)

        if frontier_db_path is not None:
            eff_banks = (
                _pkg.Path(banks_dir).resolve()
                if banks_dir
                else _pkg.resolve_repo_root() / "artifacts" / "nursery_bank"
            )
            for run_row in manifest.get("runs") or ():
                rep_path = out_dir / str(run_row["report_rel_path"])
                fail_path, sib_bank = rep_path.with_suffix(".failures.jsonl"), rep_path.with_suffix(".bank.json")
                _pkg.index_eval_report_into_db(
                    frontier_db_path,
                    round_tag=str(run_row["round_tag"]),
                    scale_tag=str(run_row["scale_tag"]),
                    eval_json_path=rep_path,
                    failures_jsonl_path=fail_path if fail_path.is_file() else None,
                    bank_json_path=sib_bank if sib_bank.is_file() else None,
                    default_bank_dir=eff_banks,
                )
        return manifest
    finally:
        if teardown_on_exit:
            if not lease.stop(force=True, suppress_errors=True):
                lease.run_colab("stop", "-s", lease.session_name, timeout=120.0, check=False)
            lease.run_colab("sessions", timeout=60.0, check=False)
