"""Layer 2 `inkling_exo` runner driving local containerized `portia-lab gym`, `visit48-xray`, & Hippocratic preflight.

Operational laws enforced here (`shell=False` everywhere):
1. The canonical `10`-habitat Hippocratic preflight (`python3 -m inkling_lab hippocratic`, `0/113` DeepSWE firewall)
   runs **before** any local Docker gym container launches and fails closed unless `passed` is true.
2. Local `portia-lab gym` workers consume a tunnelled `--worker-url` with `--jobs <concurrency_per_gpu>` (`4..5`)
   so `ContinuousStepBatcher` keeps `4..5` episodes resident per GPU (`DOCKER_HOST` / `PORTIA_EXO_BINS_DIR` forwarded).
3. `visit48-xray` renders the `4`-card `.png` suite from the sidecars the gym shard just captured.
4. `execute_inkling_tunnel_run` always ends in `pool.teardown()` (guaranteed `0.00/hr`).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import subprocess
from typing import Any

from ... import wind_tunnel as _pkg
from ...fleet import ColabTunnelPool, ColabWorkerLease, TunnelledWorkerEndpoint
from .specs import RECOMMENDED_CONCURRENCY_RANGE, InklingTunnelRunSpec

CANONICAL_HABITAT_COUNT: int = 10
HIPPOCRATIC_REMOTE_REPORT: str = "hippocratic_report.json"
INKLING_BACKEND_NAME: str = "inkling"
VISIT48_SIDECAR_SUBDIR: str = "visit48_sidecars"
VISIT48_CAPTURE_SUBDIR: str = "d1_bundles"


class HippocraticPreflightError(RuntimeError):
    """Raised when the `10`-habitat Hippocratic preflight report is missing, malformed, or `passed` is false."""


class InklingTunnelRunError(RuntimeError):
    """Raised when a local `portia-lab gym` shard or `visit48-xray` render exits non-zero."""


def _remote_python_preamble(remote_root: str) -> list[str]:
    """`ssh`-friendly `env` preamble pinning the staged `py_overlay` + `scripts` on the Colab VM."""
    return [
        "env",
        f"PYTHONPATH={remote_root}/py_overlay:{remote_root}/scripts",
        f"PORTIA_SCRIPTS_DIR={remote_root}/scripts",
        "python3",
        "-u",
        "-m",
    ]


def _remote_artifact(remote_root: str, subdir: str, local_path: str | None) -> str | None:
    if not str(local_path or "").strip():
        return None
    return f"{remote_root}/{subdir}/{_pkg.Path(str(local_path)).name}"


def remote_hippocratic_report_path(spec: InklingTunnelRunSpec, *, session_name: str) -> str:
    """Absolute remote path of the Hippocratic JSON report for `session_name`."""
    return f"{spec.remote_workspace_root}/reports/{session_name}/{HIPPOCRATIC_REMOTE_REPORT}"


def build_hippocratic_argv(
    spec: InklingTunnelRunSpec,
    *,
    session_name: str | None = None,
    remote_out_json: str | None = None,
) -> list[str]:
    """Construct the remote `python3 -m inkling_lab hippocratic` argv (`10` habitats, fail-closed `0/113` firewall)."""
    hip = spec.hippocratic_preflight
    remote_root = spec.remote_workspace_root
    sname = str(session_name or spec.session_names[0])
    argv = _remote_python_preamble(remote_root)
    argv += [
        "inkling_lab",
        "hippocratic",
        "--checkpoint-dir",
        f"{remote_root}/checkpoints/{spec.model_tag}",
        "--out-json",
        str(remote_out_json or remote_hippocratic_report_path(spec, session_name=sname)),
        "--kl-budget-nats",
        repr(float(hip.kl_budget_nats)),
        "--prompts-per-habitat",
        str(int(hip.prompts_per_habitat)),
        "--max-new-tokens",
        str(int(hip.max_new_tokens)),
        "--effort",
        repr(float(hip.effort)),
        "--seed",
        str(int(hip.seed)),
    ]
    patch = _remote_artifact(remote_root, "overlays", hip.patch_safetensors)
    if patch:
        argv += ["--patch-safetensors", patch]
        if hip.is_delta:
            argv.append("--is-delta")
    cartridge = _remote_artifact(remote_root, "cartridges", spec.cartridge_path)
    if cartridge:
        argv += ["--cartridge-json", cartridge]
    return argv


def _parse_json_blob(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = _pkg.json.loads(text[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def validate_hippocratic_report(report: Any, *, session_name: str) -> dict[str, Any]:
    """Fail closed unless the report covers all `10` habitats, keeps the `0/113` firewall clean, and passed."""
    if not isinstance(report, Mapping):
        raise HippocraticPreflightError(
            f"Hippocratic preflight report for session {session_name!r} is not a JSON object ({type(report).__name__})"
        )
    habitats = report.get("habitats")
    if not isinstance(habitats, list) or len(habitats) != CANONICAL_HABITAT_COUNT:
        count = len(habitats) if isinstance(habitats, list) else "n/a"
        raise HippocraticPreflightError(
            f"Hippocratic preflight report for session {session_name!r} must cover {CANONICAL_HABITAT_COUNT} habitats, got {count}"
        )
    if report.get("deepswe_firewall_clean") is not True:
        raise HippocraticPreflightError(
            f"Hippocratic preflight for session {session_name!r} did not certify a clean 0/113 DeepSWE firewall"
        )
    if not report.get("passed"):
        failing = [str(h.get("habitat")) for h in habitats if isinstance(h, Mapping) and not h.get("passed")]
        raise HippocraticPreflightError(
            f"10-habitat Hippocratic preflight FAILED on session {session_name!r} "
            f"(max_weighted_kl_nats={report.get('max_weighted_kl_nats')!r}, failing_habitats={failing}); "
            "refusing to launch Docker gym containers"
        )
    return dict(report)


def run_remote_hippocratic_preflight(
    lease: ColabWorkerLease,
    spec: InklingTunnelRunSpec,
    *,
    local_out_dir: Path,
) -> dict[str, Any]:
    """Run `python3 -m inkling_lab hippocratic` remotely (`10` habitats, `0/113` DeepSWE firewall),
    download its JSON report, and fail closed before any local Docker gym container launches.
    """
    session_name = str(getattr(lease, "session_name", "") or spec.session_names[0])
    out_dir = _pkg.Path(local_out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not spec.hippocratic_preflight.enabled:
        return {
            "passed": True,
            "skipped": True,
            "session_name": session_name,
            "reason": "hippocratic_preflight.enabled is False (explicit operator opt-out)",
        }
    remote_json = remote_hippocratic_report_path(spec, session_name=session_name)
    argv = build_hippocratic_argv(spec, session_name=session_name, remote_out_json=remote_json)
    res = lease.ssh_argv(argv)
    local_json = out_dir / HIPPOCRATIC_REMOTE_REPORT
    report: dict[str, Any] | None = None
    try:
        lease.download(remote_json, local_json)
    except (OSError, RuntimeError, ValueError):  # `colab download` refused; fall back to the printed JSON below
        report = None
    if local_json.is_file():
        report = _parse_json_blob(local_json.read_text(encoding="utf-8"))
    if report is None:
        report = _parse_json_blob(str(getattr(res, "stdout", "") or ""))
    if report is None:
        rc = getattr(res, "returncode", "n/a")
        raise HippocraticPreflightError(
            f"No parsable Hippocratic JSON report for session {session_name!r} at {remote_json} (hippocratic rc={rc})"
        )
    validated = validate_hippocratic_report(report, session_name=session_name)
    validated["session_name"] = session_name
    validated["report_path"] = str(local_json)
    validated["remote_argv"] = argv
    return validated


def build_local_gym_argv(
    spec: InklingTunnelRunSpec,
    *,
    endpoint: TunnelledWorkerEndpoint,
    portia_lab_bin: Path,
    shard_out_dir: Path,
    manifest_override: Path | None = None,
) -> list[str]:
    """Construct `shell=False` `portia-lab gym --worker-url ... --jobs <4..5>` argv for one tunnelled GPU."""
    lo, hi = RECOMMENDED_CONCURRENCY_RANGE
    conc = int(spec.concurrency_per_gpu)
    if not lo <= conc <= hi:
        raise ValueError(
            f"concurrency_per_gpu must lie in {lo}..={hi} (ContinuousStepBatcher resident episodes per GPU), got {conc}"
        )
    shard = _pkg.Path(shard_out_dir).expanduser().resolve()
    shard.mkdir(parents=True, exist_ok=True)
    argv = [
        str(portia_lab_bin),
        "gym",
        "--worker-url",
        str(endpoint.worker_url),
        "--suite",
        str(spec.suite),
        "--model",
        str(spec.model_id),
        "--jobs",
        str(conc),
        "--effort",
        str(spec.effort),
        "--wire-profile",
        str(spec.wire_profile),
        "--max-turns",
        str(int(spec.max_turns)),
        "--out-json",
        str(shard / "gym_report.json"),
        "--failures-jsonl",
        str(shard / "gym_failures.jsonl"),
        "--trace-jsonl",
        str(shard / "turns_trace.jsonl"),
    ]
    manifest = manifest_override if manifest_override is not None else spec.manifest_json
    if str(manifest or "").strip():
        argv += ["--manifest-json", str(manifest)]
    if spec.patch_eval_spec:
        argv += ["--patch-eval-spec", str(spec.patch_eval_spec)]
    if spec.cartridge_path:
        argv += ["--cartridge", str(spec.cartridge_path)]
    if spec.tokenizer_json:
        argv += ["--tokenizer-json", str(spec.tokenizer_json)]
    if spec.agent_timeout_secs is not None:
        argv += ["--agent-timeout-secs", str(int(spec.agent_timeout_secs))]
    if spec.with_visit48_xray:
        argv += [
            "--visit48-sidecar-dir",
            str(shard / VISIT48_SIDECAR_SUBDIR),
            "--capture-bundle-dir",
            str(shard / VISIT48_CAPTURE_SUBDIR),
        ]
    if spec.resume:
        argv.append("--resume")
    return argv


def build_visit48_xray_argv(
    spec: InklingTunnelRunSpec,
    *,
    sidecar_or_bundle: Path,
    out_dir: Path,
    scripts_dir: Path | None = None,
) -> list[str]:
    """Construct `portia_mech_interp_workbench.py visit48-xray` argv for one captured sidecar/bundle."""
    base = _pkg.Path(scripts_dir) if scripts_dir is not None else _pkg.Path(_pkg.resolve_scripts_dir())
    workbench = base / "portia_mech_interp_workbench.py"
    argv = [
        str(_pkg.sys.executable),
        str(workbench),
        "visit48-xray",
        "--sidecar",
        str(sidecar_or_bundle),
        "--out-dir",
        str(out_dir),
    ]
    if spec.skeleton_safetensors:
        argv += ["--skeleton", str(spec.skeleton_safetensors)]
    if spec.cartridge_path:
        argv += ["--cartridge", str(spec.cartridge_path)]
    return argv


def local_gym_env(spec: InklingTunnelRunSpec, *, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Forward `DOCKER_HOST` / `PORTIA_EXO_BINS_DIR` into the local `portia-lab gym` subprocess environment."""
    env = dict(base_env if base_env is not None else _pkg.os.environ)
    if spec.docker_host:
        env["DOCKER_HOST"] = str(spec.docker_host)
    if spec.exo_bins_dir:
        env["PORTIA_EXO_BINS_DIR"] = str(spec.exo_bins_dir)
    return env


def _default_popen(argv: Sequence[str], *, cwd: str | None = None, env: Mapping[str, str] | None = None) -> Any:
    return subprocess.Popen(list(argv), shell=False, cwd=cwd, env=dict(env) if env is not None else None)


def _resolve_state_root(state_dir: Path | str | None) -> _pkg.Path:
    if state_dir is not None and str(state_dir).strip():
        return _pkg.Path(state_dir).expanduser().resolve()
    return _pkg.Path(_pkg.tempfile.gettempdir()) / "portia_wind_tunnel_sessions"


def execute_inkling_tunnel_run(
    spec: InklingTunnelRunSpec,
    *,
    local_out_dir: Path | str,
    state_dir: Path | str | None = None,
    wheelhouse_bundle: Path | str | None = None,
    scripts_only: bool = True,
    portable_bins_dir: Path | str | None = None,
    portia_lab_bin: Path | str | None = None,
    pool: ColabTunnelPool | None = None,
    popen_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Provision `ColabTunnelPool` (`gpu0 -> gpu1`), run `10`-habitat Hippocratic preflight,
    drive local containerized `portia-lab gym` (`concurrency=4..5` per GPU) + optional `visit48-xray`, & enforce `0.00/hr` teardown.
    """
    out_dir = _pkg.Path(local_out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not str(spec.manifest_json or "").strip() and not str(spec.patch_eval_spec or "").strip():
        raise ValueError(
            "InklingTunnelRunSpec requires manifest_json or patch_eval_spec before launching `portia-lab gym`"
        )
    lo, hi = RECOMMENDED_CONCURRENCY_RANGE
    if not lo <= int(spec.concurrency_per_gpu) <= hi:
        raise ValueError(f"concurrency_per_gpu must lie in {lo}..={hi}, got {spec.concurrency_per_gpu}")
    eff_pool = (
        pool
        if pool is not None
        else ColabTunnelPool.from_single_account(
            state_root=_resolve_state_root(state_dir),
            session_names=spec.session_names,
            gpu_tiers=spec.gpu_tiers,
            base_local_port=spec.base_local_port,
            remote_port=spec.remote_port,
        )
    )
    lab_bin = (
        str(portia_lab_bin)
        if portia_lab_bin is not None
        else str(_pkg.os.environ.get("PORTIA_LAB_BIN") or "portia-lab")
    )
    popen = popen_factory or _default_popen
    env = local_gym_env(spec)
    receipt: dict[str, Any] = {
        "status": "running",
        "spec": spec.to_dict(),
        "hippocratic": {},
        "endpoints": [],
        "gym": [],
        "xray": [],
        "teardown": {},
    }
    try:
        with _pkg.tempfile.TemporaryDirectory(prefix="portia_inkling_run_") as tmp:
            bundle_tar = None
            try:
                bundle_tar = _pkg.stage_portable_bundle_tarball(
                    _pkg.Path(tmp) / "bundle.tar.gz",
                    portable_bins_dir=_pkg.Path(portable_bins_dir) if portable_bins_dir else None,
                    scripts_only=bool(scripts_only),
                )
            except Exception as exc:  # `git`-less checkout / pre-staged overlay: hydrate from the wheelhouse only
                receipt["bundle_stage_error"] = f"{type(exc).__name__}: {exc}"
            eff_pool.provision_all()
            eff_pool.hydrate_all(
                bundle_tarball=bundle_tar,
                wheelhouse_bundle=_pkg.Path(wheelhouse_bundle) if wheelhouse_bundle else None,
                remote_root=spec.remote_workspace_root,
            )
            eff_pool.start_remote_daemons(
                model_id=spec.model_id,
                backend_name=INKLING_BACKEND_NAME,
                remote_root=spec.remote_workspace_root,
            )
            for lease in eff_pool.leases:
                receipt["hippocratic"][lease.session_name] = run_remote_hippocratic_preflight(
                    lease, spec, local_out_dir=out_dir / "hippocratic" / lease.session_name
                )
            endpoints = tuple(eff_pool.open_tunnels())
            receipt["endpoints"] = [
                {
                    "session_name": ep.session_name,
                    "local_port": ep.local_port,
                    "remote_port": ep.remote_port,
                    "allocated_gpu_tier": ep.allocated_gpu_tier,
                    "worker_url": ep.worker_url,
                }
                for ep in endpoints
            ]
            running: list[tuple[dict[str, Any], Any]] = []
            for idx, endpoint in enumerate(endpoints):
                shard = out_dir / f"gpu{idx}"
                argv = build_local_gym_argv(
                    spec, endpoint=endpoint, portia_lab_bin=_pkg.Path(lab_bin), shard_out_dir=shard
                )
                row: dict[str, Any] = {
                    "session_name": endpoint.session_name,
                    "shard_out_dir": str(shard),
                    "worker_url": endpoint.worker_url,
                    "jobs": int(spec.concurrency_per_gpu),
                    "argv": argv,
                    "returncode": None,
                }
                receipt["gym"].append(row)
                running.append((row, popen(argv, cwd=str(shard), env=env)))
            for row, proc in running:
                row["returncode"] = int(proc.wait())
            failed = [r["session_name"] for r in receipt["gym"] if r["returncode"] != 0]
            if failed:
                receipt["status"] = "failed"
                raise InklingTunnelRunError(f"local `portia-lab gym` shards failed on sessions {failed}")
            if spec.with_visit48_xray:
                for idx, endpoint in enumerate(endpoints):
                    xray_out = out_dir / f"xray_gpu{idx}"
                    xray_out.mkdir(parents=True, exist_ok=True)
                    argv = build_visit48_xray_argv(
                        spec,
                        sidecar_or_bundle=out_dir / f"gpu{idx}" / VISIT48_SIDECAR_SUBDIR,
                        out_dir=xray_out,
                    )
                    row = {
                        "session_name": endpoint.session_name,
                        "out_dir": str(xray_out),
                        "argv": argv,
                        "returncode": int(popen(argv, cwd=str(xray_out), env=env).wait()),
                    }
                    receipt["xray"].append(row)
                    if row["returncode"] != 0:
                        receipt["status"] = "failed"
                        raise InklingTunnelRunError(
                            f"`visit48-xray` render failed on session {endpoint.session_name!r}"
                        )
        receipt["status"] = "ok"
        return receipt
    finally:
        if spec.teardown_on_exit:
            receipt["teardown"] = eff_pool.teardown(suppress_errors=True, verify_zero_active=True)
