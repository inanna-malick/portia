"""Layer 1b Qwen SQL GPU-host Wind-Tunnel pipeline runner (`harvest -> rebind -> compile -> preflight -> eval -> xray`)."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ... import wind_tunnel as _pkg
from ..core.host_common import COMPACT_ARCHIVE_DIRS

_CRYSTAL_RUNG_PREFIXES: tuple[str, ...] = (
    "r1_thinking",
    "r2_core_crystal",
    "r3_with_nope",
    "crystal_",
)
_CRYSTAL_EXACT_TAGS: frozenset[str] = frozenset({
    "r1_thinking_3subcone",
    "r2_core_crystal",
    "r3_with_nope",
})


def _is_crystal_compile_rung(spec: _pkg.HostPipelineSpec, rung: _pkg.CompileRungSpec) -> bool:
    if spec.crystal_tapes_rel_path or bool(getattr(spec, "use_crystal", False)):
        return True
    if "crystal" in rung.compilation_mode.lower():
        return True
    return rung.rung_tag in _CRYSTAL_EXACT_TAGS or rung.rung_tag.startswith(_CRYSTAL_RUNG_PREFIXES)


def _resolve_crystal_rung_name(rung: _pkg.CompileRungSpec) -> str:
    tag_low = rung.rung_tag.lower()
    if "nope" in tag_low or "r3_with_nope" in tag_low:
        return "r3_with_nope"
    if "r1_thinking" in tag_low or (rung.enable_stages and set(rung.enable_stages) == {"ThinkingStance"}):
        return "r1_thinking_3subcone"
    return "r2_core_crystal"


def _resolve_jobs_and_sharing(spec: _pkg.HostPipelineSpec) -> tuple[int, str]:
    if spec.worker_transport == "resident-http":
        sharing = "frontier-batch" if spec.worker_sharing in ("auto", "frontier-batch") else spec.worker_sharing
        if spec.jobs is not None:
            return int(spec.jobs), sharing
        default_jobs = 16 if spec.scale_tag.startswith("08b") else 12 if spec.scale_tag.startswith("2b") else 8
        return (default_jobs if sharing == "frontier-batch" else 4), sharing
    sharing = "shared-vram" if spec.worker_sharing == "auto" else spec.worker_sharing
    return (int(spec.jobs) if spec.jobs is not None else 2), sharing


def _build_worker_args(
    spec: _pkg.HostPipelineSpec,
    sup: _pkg.DaemonSupervisor,
    *,
    eff_model: str,
    has_custom_path: bool,
    cartridge_arg: str,
) -> list[str]:
    if spec.worker_transport == "resident-http":
        url = sup.ensure_daemon(
            spec.scale_tag,
            spec.model_id,
            eff_model=eff_model,
            has_custom_path=has_custom_path,
            allow_wind_tunnel=True,
        )
        return ["--worker-url", url]
    stdio = [
        _pkg.sys.executable,
        "-u",
        str(sup.scripts_dir / "portia_qwen_stdio_worker.py"),
        "--model",
        eff_model,
        *(["--model-family", spec.model_id] if has_custom_path else []),
        *(["--cartridge", cartridge_arg] if cartridge_arg != "none" else []),
    ]
    return ["--worker-cmd", _pkg.shlex.join(stdio)]


def _run_harvest_stage(
    spec: _pkg.HostPipelineSpec,
    *,
    ws_root: Path,
    captures_dir: Path,
    sup: _pkg.DaemonSupervisor,
    base_env: Mapping[str, str],
    eff_model: str,
    has_custom_path: bool,
) -> Path:
    cap_stem = spec.calibration_stem() or "cal"
    cap_json = captures_dir / f"captures_{cap_stem}_{spec.scale_tag}.json"
    if cap_json.is_file() and not spec.force:
        return cap_json

    jobs, sharing = _resolve_jobs_and_sharing(spec)
    portia_lab = str(ws_root / "bin" / "portia-lab")
    model_flags = ["--model", eff_model, *(["--model-family", spec.model_id] if has_custom_path else [])]
    proc_bank = captures_dir / f"bank_{cap_stem}.json"
    rollout_json = captures_dir / f"rollout_{cap_stem}_{spec.scale_tag}.json"
    seed_flags = ["--seed", str(spec.harvest_cal_seed)] if spec.harvest_cal_seed is not None else []

    if spec.harvest_cal_bank:
        bank_path = ws_root / "banks" / spec.harvest_cal_bank
        cal_args = ["--load-bank-json", str(bank_path)]
    elif spec.with_on_policy_rollout:
        _pkg._run_host_argv(
            [
                portia_lab,
                "nursery",
                "--app",
                "sql",
                "--dialect",
                spec.dialect,
                "--build-calibration-bank",
                "--calibration-worlds",
                str(spec.harvest_cal_worlds),
                *seed_flags,
                "--channel",
                spec.harvest_cal_channel,
                "--synth-user",
                "deterministic",
                "--save-bank-json",
                str(proc_bank),
                "--bank-only",
            ],
            env=base_env,
            cwd=ws_root,
            timeout=1800.0,
        )
        bank_path, cal_args = proc_bank, ["--load-bank-json", str(proc_bank)]
    else:
        bank_path = proc_bank
        cal_args = [
            "--calibration-worlds",
            str(spec.harvest_cal_worlds),
            "--channel",
            spec.harvest_cal_channel,
            "--synth-user",
            "deterministic",
            "--save-bank-json",
            str(proc_bank),
            *seed_flags,
        ]

    worker_args = _build_worker_args(
        spec, sup, eff_model=eff_model, has_custom_path=has_custom_path, cartridge_arg="none"
    )
    rollout_flags: list[str] = []
    if spec.with_on_policy_rollout:
        _pkg._run_host_argv(
            [
                portia_lab,
                "nursery",
                "--app",
                "sql",
                "--dialect",
                spec.dialect,
                "--record-calibration-rollout",
                "--load-bank-json",
                str(bank_path),
                *model_flags,
                "--cartridge",
                "none",
                "--decode-preset",
                spec.decode_preset,
                "--structural-only",
                "--jobs",
                str(jobs),
                "--worker-sharing",
                sharing,
                *worker_args,
                "--out-json",
                str(rollout_json),
            ],
            env=base_env,
            cwd=ws_root,
            timeout=7200.0,
        )
        rollout_flags = ["--rollout-report", str(rollout_json)]

    eff_think = spec.calibration_thinking_tokens or (
        _pkg.DEFAULT_PROCEDURAL_CAL_THINKING_TOKENS if spec.harvest_cal_worlds is not None else None
    )
    think_flags = ["--calibration-thinking-tokens", str(eff_think)] if eff_think is not None else []
    _pkg._run_host_argv(
        [
            portia_lab,
            "nursery",
            "--app",
            "sql",
            "--dialect",
            spec.dialect,
            *cal_args,
            *model_flags,
            "--cartridge",
            "none",
            "--jobs",
            str(jobs),
            "--worker-sharing",
            sharing,
            *worker_args,
            *rollout_flags,
            *think_flags,
            "--oracle-capture-out",
            str(cap_json),
        ],
        env=base_env,
        cwd=ws_root,
        timeout=14400.0,
    )
    return cap_json


def _run_rebind_stage(
    spec: _pkg.HostPipelineSpec,
    *,
    ws_root: Path,
    captures_dir: Path,
    base_env: Mapping[str, str],
    eff_model: str,
    has_custom_path: bool,
) -> Path:
    assert spec.rebind_source_rel_path is not None
    cap_json = captures_dir / f"captures_rebound_{spec.scale_tag}.json"
    if not cap_json.is_file() or spec.force:
        _pkg._run_host_argv(
            [
                str(ws_root / "bin" / "portia-lab"),
                "nursery",
                "--app",
                "sql",
                "--rebind-capture-from",
                str(ws_root / spec.rebind_source_rel_path),
                "--model",
                eff_model,
                *(["--model-family", spec.model_id] if has_custom_path else []),
                "--oracle-capture-out",
                str(cap_json),
            ],
            env=base_env,
            cwd=ws_root,
            timeout=1800.0,
        )
    return cap_json


def _run_eval_suite(
    spec: _pkg.HostPipelineSpec,
    suite: _pkg.EvalSuiteRunSpec,
    *,
    ws_root: Path,
    supervisor: _pkg.DaemonSupervisor,
    base_env: Mapping[str, str],
    eff_model: str,
    has_custom_path: bool,
    arm_prefix: str,
    cartridge_arg: str,
) -> dict[str, Any]:
    jobs, sharing = _resolve_jobs_and_sharing(spec)
    eff_prefix = (
        f"{arm_prefix}_{spec.dialect}"
        if spec.dialect != "sqlite" and spec.dialect not in arm_prefix
        else arm_prefix
    )
    round_tag = f"{eff_prefix}_{suite.slug}" + ("_canary" if suite.canary_mode == "gate" else "")
    stem = f"{round_tag}_{spec.scale_tag}"
    out_json, out_fail = ws_root / "reports" / f"{stem}.json", ws_root / "reports" / f"{stem}.failures.jsonl"

    if not out_json.is_file() or spec.force:
        worker_args = _build_worker_args(
            spec, supervisor, eff_model=eff_model, has_custom_path=has_custom_path, cartridge_arg=cartridge_arg
        )
        suite_args = (
            [
                "--load-bank-json",
                str(ws_root / "banks" / str(suite.bank_file)),
                *(["--prompt-surface", suite.prompt_surface] if suite.prompt_surface else []),
                "--structural-only",
            ]
            if suite.kind == "static"
            else [
                "--act",
                str(suite.act),
                *(["--episodes", str(suite.episodes)] if suite.episodes is not None else []),
                "--seed",
                str(suite.seed),
                "--channel",
                suite.channel,
                "--synth-user",
                "deterministic",
                "--structural-only",
                *([] if suite.canary_enabled else ["--save-bank-json", str(ws_root / "reports" / f"{stem}.bank.json")]),
            ]
        )
        canary_args = [
            *(
                ["--canary-gate"]
                if suite.canary_mode == "gate"
                else ["--canary-before-full"]
                if suite.canary_mode == "before-full"
                else []
            ),
            *(
                ["--canary-min-pass", str(suite.canary_min_pass)]
                if suite.canary_enabled and suite.canary_min_pass is not None
                else []
            ),
            *(
                ["--canary-max-forced-closes", str(suite.canary_max_forced_closes)]
                if suite.canary_enabled and suite.canary_max_forced_closes is not None
                else []
            ),
        ]
        env = {**base_env, **({"PORTIA_ALLOW_WIND_TUNNEL": "1"} if cartridge_arg != "none" or has_custom_path else {})}
        _pkg._run_host_argv(
            [
                str(ws_root / "bin" / "portia-lab"),
                "nursery",
                "--app",
                "sql",
                "--dialect",
                spec.dialect,
                *suite_args,
                *canary_args,
                "--model",
                eff_model,
                *(["--model-family", spec.model_id] if has_custom_path else []),
                "--cartridge",
                cartridge_arg,
                "--decode-preset",
                spec.decode_preset,
                "--jobs",
                str(jobs),
                "--worker-sharing",
                sharing,
                *worker_args,
                "--out-json",
                str(out_json),
                "--failures-jsonl",
                str(out_fail),
            ],
            env=env,
            cwd=ws_root,
            timeout=5400.0,
        )

    row: dict[str, Any] = {
        "round_tag": round_tag,
        "stem": stem,
        "suite": suite.raw_spec,
        "scale_tag": spec.scale_tag,
        "report_rel_path": out_json.relative_to(ws_root).as_posix(),
    }
    if spec.with_xray:
        if spec.worker_transport == "resident-http":
            supervisor.drain_for_compile_or_xray()
        xray_dir = ws_root / "xrays" / stem
        xray_dir.mkdir(parents=True, exist_ok=True)
        _pkg._run_host_argv(
            [
                _pkg.sys.executable,
                "-u",
                str(supervisor.scripts_dir / "portia_mech_interp_workbench.py"),
                "branch-xray",
                "--eval-json",
                str(out_json),
                "--model",
                eff_model,
                "--cartridge",
                cartridge_arg,
                "--lenses",
                "all",
                "--top-k",
                str(spec.xray_top_k),
                "--out-dir",
                str(xray_dir),
            ],
            env={**base_env, "PORTIA_ALLOW_WIND_TUNNEL": "1"},
            cwd=ws_root,
            timeout=1800.0,
        )
        row["xray_rel_dir"] = xray_dir.relative_to(ws_root).as_posix()
    return row


def run_host_pipeline(
    spec: _pkg.HostPipelineSpec,
    *,
    out_archive: Path | str | None = None,
    supervisor: _pkg.DaemonSupervisor | None = None,
) -> dict[str, Any]:
    """Execute `spec` on the GPU host (`0` `colab` imports, `shell=False`) and optionally pack results."""
    ws_root = _pkg.Path(spec.workspace_root).resolve()
    captures_dir, stage_cache_dir = ws_root / "captures" / spec.scale_tag, ws_root / "stage_cache" / spec.scale_tag
    for d in (*(ws_root / s for s in (*COMPACT_ARCHIVE_DIRS, "logs")), captures_dir, stage_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    sup = supervisor or _pkg.DaemonSupervisor(ws_root)
    snap_dir = _pkg.resolve_cached_hf_snapshot(spec.model_path_override or spec.model_id)
    eff_model, has_custom_path = str(snap_dir), str(snap_dir) != spec.model_id
    base_env = {**_pkg.os.environ, "PORTIA_SCRIPTS_DIR": str(sup.scripts_dir), "PYTHONPATH": sup.pythonpath}
    stage_kw = dict(
        ws_root=ws_root,
        captures_dir=captures_dir,
        base_env=base_env,
        eff_model=eff_model,
        has_custom_path=has_custom_path,
    )

    runs: list[dict[str, Any]] = []
    try:
        cap_json_path = (
            _run_harvest_stage(spec, sup=sup, **stage_kw)
            if spec.has_harvest
            else _run_rebind_stage(spec, **stage_kw)
            if spec.rebind_source_rel_path
            else None
        )
        if not spec.harvest_only:
            eval_targets: list[tuple[str, str]] = []
            if spec.compile_rungs:
                if spec.include_stock_baseline:
                    eval_targets.append((spec.arm_prefix, "none"))
                extracted_tapes_path: Path | None = None
                for rung in spec.compile_rungs:
                    cart_path = ws_root / "cartridges" / f"cartridge_{rung.rung_tag}_{spec.scale_tag}.json"
                    scorecard_path = ws_root / "scorecards" / f"scorecard_{rung.rung_tag}_{spec.scale_tag}.json"
                    if not cart_path.is_file() or spec.force:
                        if rung.fit_device == "cuda" and spec.worker_transport == "resident-http":
                            sup.drain_for_compile_or_xray()
                        if _is_crystal_compile_rung(spec, rung):
                            if spec.crystal_tapes_rel_path:
                                tapes_path = ws_root / spec.crystal_tapes_rel_path
                            else:
                                assert cap_json_path is not None
                                if extracted_tapes_path is None:
                                    cand_tapes = captures_dir / f"tapes_{spec.scale_tag}.jsonl"
                                    if not cand_tapes.is_file() or spec.force:
                                        _pkg._run_host_argv(
                                            [
                                                _pkg.sys.executable,
                                                "-u",
                                                "-m",
                                                "crystal_compiler",
                                                "extract-sql-tapes",
                                                "--capture-json",
                                                str(cap_json_path),
                                                "--out-jsonl",
                                                str(cand_tapes),
                                            ],
                                            env=base_env,
                                            cwd=ws_root,
                                            timeout=1800.0,
                                        )
                                    extracted_tapes_path = cand_tapes
                                tapes_path = extracted_tapes_path
                            comp_argv = [
                                _pkg.sys.executable,
                                "-u",
                                "-m",
                                "crystal_compiler",
                                "compile-sql",
                                "--model",
                                str(snap_dir),
                                "--model-id",
                                spec.model_id,
                                "--tapes-jsonl",
                                str(tapes_path),
                                "--rung",
                                _resolve_crystal_rung_name(rung),
                                "--device",
                                rung.fit_device,
                                "--out-cartridge",
                                str(cart_path),
                                "--out-scorecard",
                                str(scorecard_path),
                            ]
                        else:
                            assert cap_json_path is not None
                            comp_argv = [
                                str(ws_root / "bin" / "portia-cli"),
                                "compile",
                                "--input-json",
                                str(cap_json_path),
                                "--installed-checkpoint",
                                str(snap_dir),
                                "--compilation-mode",
                                rung.compilation_mode,
                                "--fit-device",
                                rung.fit_device,
                                "--stage-observation-cache",
                                str(stage_cache_dir),
                                *(["--scorecard-out-json", str(scorecard_path)] if rung.emit_scorecard else []),
                                *(["--fit-knobs", str(ws_root / rung.fit_knobs_rel_path)] if rung.fit_knobs_rel_path else []),
                                *(arg for st in rung.enable_stages for arg in ("--enable", st)),
                                *(arg for st in rung.disable_stages for arg in ("--disable", st)),
                                "--out-json",
                                str(cart_path),
                            ]
                        comp_env = {**base_env, "PORTIA_STAGE_BATCH_SIZE": base_env.get("PORTIA_STAGE_BATCH_SIZE", "16")}
                        _pkg._run_host_argv(comp_argv, env=comp_env, cwd=ws_root, timeout=3600.0)
                    if rung.preflight_smoke is not None and rung.preflight_smoke.enabled:
                        _pkg.verify_no_expected_omissions(
                            scorecard_path,
                            cart_path,
                            rung.preflight_smoke.expected_stages,
                            forbid_any_omitted_stage=rung.preflight_smoke.forbid_any_omitted_stage,
                            forbid_any_omitted_group=rung.preflight_smoke.forbid_any_omitted_group,
                        )
                    eval_targets.append((rung.rung_tag, str(cart_path)))
            else:
                eval_targets.append((spec.arm_prefix, "none"))
            for arm_pfx, cart_arg in eval_targets:
                for suite in spec.eval_suites:
                    runs.append(
                        _run_eval_suite(
                            spec,
                            suite,
                            ws_root=ws_root,
                            supervisor=sup,
                            base_env=base_env,
                            eff_model=eff_model,
                            has_custom_path=has_custom_path,
                            arm_prefix=arm_pfx,
                            cartridge_arg=cart_arg,
                        )
                    )
    finally:
        if not spec.keep_daemons:
            sup.stop_all()

    meta: dict[str, Any] = {
        "scale_tag": spec.scale_tag,
        "model_id": spec.model_id,
        "resolved_checkpoint_dir": str(snap_dir),
        "runs": runs,
    }
    return _pkg.pack_compact_results_archive(ws_root, out_archive, manifest_extra=meta) if out_archive is not None else meta
