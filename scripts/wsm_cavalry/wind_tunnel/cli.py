"""Unified CLI entrypoint for `wsm_cavalry.wind_tunnel` across `qwen_sql` and `inkling_exo` Star-DAG profiles."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from .. import wind_tunnel as _pkg
from ..fleet import ColabCavalryPool


def _split_csv(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(raw).split(",") if part.strip())


def _parse_rung_spec_arg(
    raw: str,
    *,
    expected_stages: Sequence[str],
    forbid_omitted_stages: bool,
    forbid_omitted_groups: bool,
    emit_scorecard: bool,
) -> _pkg.CompileRungSpec:
    parts = str(raw).split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Invalid --rung {raw!r}; expected '<rung_tag>:<enable_csv>[:<disable_csv>]'")
    tag = parts[0].strip()
    enables = _split_csv(parts[1])
    disables = _split_csv(parts[2]) if len(parts) == 3 else ()
    smoke = _pkg.PreflightSmokeSpec(
        expected_stages=tuple(expected_stages),
        forbid_any_omitted_stage=forbid_omitted_stages,
        forbid_any_omitted_group=forbid_omitted_groups,
    )
    return _pkg.CompileRungSpec(
        rung_tag=tag,
        enable_stages=enables,
        disable_stages=disables,
        emit_scorecard=emit_scorecard,
        preflight_smoke=smoke if smoke.enabled else None,
    )


def _add_common_remote_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sessions", default="wsm-l4", help="Comma-separated Colab session name(s) (<= 2)")
    parser.add_argument("--gpu-tiers", default="A100,L4", help="Comma-separated GPU fallback tiers")
    parser.add_argument("--state-dir", default="", help="Directory for per-session Colab config files")
    parser.add_argument("--remote-root", default=_pkg.DEFAULT_REMOTE_ROOT)
    parser.add_argument("--portable-bins-dir", default="")
    parser.add_argument("--banks-dir", default="")
    parser.add_argument("--wheelhouse-bundle", default="")
    parser.add_argument("--scripts-only", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--keep-warm", action="store_true")
    parser.add_argument("--teardown-on-exit", action="store_true")


def _build_pool_from_args(args: argparse.Namespace) -> ColabCavalryPool:
    sessions = _split_csv(args.sessions)
    tiers = _split_csv(args.gpu_tiers) or ("L4",)
    state_root = (
        _pkg.Path(args.state_dir).expanduser().resolve()
        if str(args.state_dir).strip()
        else _pkg.Path(_pkg.tempfile.gettempdir()) / "portia_wind_tunnel_sessions"
    )
    return ColabCavalryPool.from_single_account(
        state_root=state_root,
        session_names=sessions,
        max_concurrent_sessions=len(sessions),
        gpu_tiers=tiers,
        keep_warm=bool(args.keep_warm and not args.teardown_on_exit),
        reuse_existing=bool(args.reuse_existing),
    )


def _add_eval_options(parser: argparse.ArgumentParser, *, default_suites: str) -> None:
    parser.add_argument("--models", default="08b_post,2b_post", help="Comma-separated scale tags")
    parser.add_argument("--suites", default=default_suites, help="Comma-separated suite names or proc: specs")
    parser.add_argument("--channel", default="colleague", choices=_pkg.VALID_CHANNELS)
    parser.add_argument("--dialect", default="sqlite", choices=_pkg.VALID_DIALECTS)
    parser.add_argument("--decode-preset", default="wind-tunnel-rapid")
    parser.add_argument("--worker-transport", default="resident-http", choices=_pkg.VALID_WORKER_TRANSPORTS)
    parser.add_argument("--worker-sharing", default="auto")
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--no-keep-daemons", action="store_true")
    parser.add_argument("--canary-mode", default="none", choices=_pkg.VALID_CANARY_MODES)
    parser.add_argument("--canary-min-pass", type=int, default=None)
    parser.add_argument("--canary-max-forced-closes", type=int, default=None)
    parser.add_argument("--with-xray", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--frontier-db", default="")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wsm_cavalry.wind_tunnel")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_host = sub.add_parser("host-run", help="Execute a serialized HostPipelineSpec on the local GPU host")
    p_host.add_argument("--spec-json", required=True)
    p_host.add_argument("--out-archive", required=True)

    p_prov = sub.add_parser("provision", help="Provision Colab VM(s) and sync verified runtime bundle")
    _add_common_remote_args(p_prov)
    p_prov.add_argument("--required-banks", default="", help="Comma-separated bank JSON filenames to sync")

    p_r1 = sub.add_parser("rung1", help="Run stock-W_0 baseline Wind-Tunnel evaluations on Colab")
    _add_common_remote_args(p_r1)
    _add_eval_options(p_r1, default_suites="dev12_luna,controls15,transfer36")
    p_r1.add_argument("--arm-prefix", default="wt_stock")

    p_up = sub.add_parser("uplift", help="Harvest, compile WindTunnelRapid rungs, smoke-check, and evaluate")
    _add_common_remote_args(p_up)
    _add_eval_options(p_up, default_suites="dev12_luna")
    p_up.add_argument("--arm-prefix", default="wt_stock")
    p_up.add_argument("--include-stock", action="store_true", help="Co-evaluate stock baseline alongside compiled rungs")
    p_up.add_argument("--rebind-source-dir", default="", help="Local directory with <scale_tag>/captures_*.json to rebind")
    p_up.add_argument("--crystal-tapes-dir", default="", help="Local directory with tapes_<scale_tag>.jsonl for crystal_compiler")
    p_up.add_argument("--cal-bank", default="")
    p_up.add_argument("--cal-worlds", type=int, default=None)
    p_up.add_argument("--cal-seed", default="")
    p_up.add_argument("--cal-channel", default="colleague", choices=_pkg.VALID_CHANNELS)
    p_up.add_argument("--calibration-thinking-tokens", type=int, default=None)
    p_up.add_argument("--harvest-only", action="store_true")
    p_up.add_argument("--rung", action="append", default=[], help="Rung spec '<tag>:<enable_csv>[:<disable_csv>]'")
    p_up.add_argument("--expected-stage", action="append", default=[])
    p_up.add_argument("--forbid-omitted-stages", action="store_true")
    p_up.add_argument("--forbid-omitted-groups", action="store_true")
    p_up.add_argument("--no-scorecard", action="store_true")

    p_ink = sub.add_parser("inkling-exo", help="Run 2-GPU Colab tunnelled Inkling Exo gym + Hippocratic preflight")
    p_ink.add_argument("--sessions", default="portia-inkling-gpu0,portia-inkling-gpu1")
    p_ink.add_argument("--gpu-tiers", default="A100,H100,L4")
    p_ink.add_argument("--state-dir", default="")
    p_ink.add_argument("--remote-root", default=_pkg.DEFAULT_REMOTE_ROOT)
    p_ink.add_argument("--portable-bins-dir", default="", help="Local portable `bin/` tree staged onto each Colab VM")
    p_ink.add_argument("--wheelhouse-bundle", default="")
    p_ink.add_argument("--exo-bins-dir", default="", help="Local `exo-static-bins` dir forwarded as PORTIA_EXO_BINS_DIR")
    p_ink.add_argument("--docker-host", default="", help="Local Docker endpoint forwarded as DOCKER_HOST")
    p_ink.add_argument("--model-tag", default="mini")
    p_ink.add_argument("--model-id", default="")
    p_ink.add_argument("--suite", default="canary5")
    p_ink.add_argument("--manifest-json", default="")
    p_ink.add_argument("--patch-eval-spec", default="")
    p_ink.add_argument("--cartridge", default="")
    p_ink.add_argument("--concurrency-per-gpu", type=int, default=_pkg.DEFAULT_CONCURRENCY_PER_GPU)
    p_ink.add_argument("--base-local-port", type=int, default=18880)
    p_ink.add_argument("--remote-port", type=int, default=18880)
    p_ink.add_argument("--effort", default="xhigh")
    p_ink.add_argument("--wire-profile", default="legacy-json")
    p_ink.add_argument("--max-turns", type=int, default=40)
    p_ink.add_argument("--tokenizer-json", default="", help="Explicit `tokenizer.json` for remote `--worker-url` runs")
    p_ink.add_argument("--warmup-batches", default="1,2,4,5", help="`ContinuousStepBatcher` warmup batch sizes")
    p_ink.add_argument("--skeleton", default="", help="`inkling_skeleton.safetensors` for `visit48-xray` norms")
    p_ink.add_argument("--resume", action="store_true", help="Resume from `<out_json>.episodes.jsonl` ledger")
    p_ink.add_argument("--skip-hippocratic", action="store_true")
    p_ink.add_argument("--with-visit48-xray", action="store_true")
    p_ink.add_argument("--no-teardown", action="store_true")
    p_ink.add_argument("--portia-lab-bin", default="", help="Explicit local `portia-lab` binary (default: $PORTIA_LAB_BIN)")
    p_ink.add_argument("--out-dir", required=True)

    p_daemons = sub.add_parser("daemons", help="Inspect, start, or stop resident Portia HTTP daemons")
    p_daemons.add_argument("action", choices=("status", "start", "stop"))
    p_daemons.add_argument("--backend", default="qwen", choices=("qwen", "inkling"))
    p_daemons.add_argument("--local", action="store_true", help="Operate directly on the current GPU host")
    p_daemons.add_argument("--workspace-root", default=_pkg.DEFAULT_REMOTE_ROOT)
    p_daemons.add_argument("--models", default="08b_post,2b_post")
    p_daemons.add_argument("--sessions", default="wsm-l4")
    p_daemons.add_argument("--state-dir", default="")

    p_td = sub.add_parser("teardown", help="Stop Colab GPU sessions and verify 0.00/hr state")
    p_td.add_argument("--sessions", default="wsm-l4")
    p_td.add_argument("--state-dir", default="")
    return parser


def _cmd_host_run(args: argparse.Namespace) -> int:
    spec_text = _pkg.Path(args.spec_json).read_text(encoding="utf-8")
    spec = _pkg.HostPipelineSpec.from_json(spec_text)
    manifest = _pkg.run_host_pipeline(spec, out_archive=_pkg.Path(args.out_archive))
    print(
        _pkg.json.dumps(
            {"status": "ok", "archive": args.out_archive, "runs": len(manifest.get("runs", ()))},
            sort_keys=True,
        )
    )
    return 0


def _cmd_provision(args: argparse.Namespace) -> int:
    pool = _build_pool_from_args(args)
    bins_dir = _pkg.Path(args.portable_bins_dir) if args.portable_bins_dir else None
    banks_dir = _pkg.Path(args.banks_dir) if args.banks_dir else None
    wh = _pkg.Path(args.wheelhouse_bundle) if args.wheelhouse_bundle else None
    req_banks = _split_csv(args.required_banks)
    try:
        pool.provision_all()
        with _pkg.tempfile.TemporaryDirectory(prefix="portia_wt_prov_") as tmp:
            bundle_tar = _pkg.stage_portable_bundle_tarball(
                _pkg.Path(tmp) / "bundle.tar.gz",
                portable_bins_dir=bins_dir,
                scripts_only=bool(args.scripts_only),
            )
            for lease in pool.leases:
                _pkg.sync_bundle_and_banks_to_lease(
                    lease,
                    bundle_tarball=bundle_tar,
                    remote_root=args.remote_root,
                    banks_dir=banks_dir,
                    required_banks=req_banks,
                    wheelhouse_bundle=wh,
                )
        return 0
    finally:
        if args.teardown_on_exit:
            _pkg.teardown_colab_pool(pool)


def _cmd_sweep(args: argparse.Namespace, *, is_uplift: bool) -> int:
    pool = _build_pool_from_args(args)
    suites = tuple(
        _pkg.EvalSuiteRunSpec.parse(
            s,
            channel=args.channel,
            canary_mode=args.canary_mode,
            canary_min_pass=args.canary_min_pass,
            canary_max_forced_closes=args.canary_max_forced_closes,
        )
        for s in _split_csv(args.suites)
    )
    rungs: tuple[_pkg.CompileRungSpec, ...] = ()
    if is_uplift and not args.harvest_only:
        rungs = tuple(
            _parse_rung_spec_arg(
                r,
                expected_stages=args.expected_stage,
                forbid_omitted_stages=bool(args.forbid_omitted_stages),
                forbid_omitted_groups=bool(args.forbid_omitted_groups),
                emit_scorecard=not bool(args.no_scorecard),
            )
            for r in args.rung
        )
    cal_seed: int | None = None
    cal_seed_tag: str | None = None
    if is_uplift and str(args.cal_seed).strip():
        cal_seed, cal_seed_tag = _pkg.parse_u64_seed(args.cal_seed, label="--cal-seed")

    scales = _split_csv(args.models)
    bins_dir = _pkg.Path(args.portable_bins_dir) if args.portable_bins_dir else None
    banks_dir = _pkg.Path(args.banks_dir) if args.banks_dir else None
    rebind_dir = (
        _pkg.Path(args.rebind_source_dir).expanduser().resolve()
        if is_uplift and str(args.rebind_source_dir).strip()
        else None
    )
    crystal_dir = (
        _pkg.Path(args.crystal_tapes_dir).expanduser().resolve()
        if is_uplift and str(getattr(args, "crystal_tapes_dir", "")).strip()
        else None
    )
    wh = _pkg.Path(args.wheelhouse_bundle) if args.wheelhouse_bundle else None
    db_path = _pkg.Path(args.frontier_db) if args.frontier_db else None

    specs: list[tuple[str, _pkg.HostPipelineSpec]] = []
    for scale_tag in scales:
        rebind_rel = (
            f"rebind_src/{scale_tag}/{_pkg.resolve_rebind_source_capture(rebind_dir, scale_tag).name}"
            if rebind_dir is not None
            else None
        )
        crystal_rel = f"crystal_tapes/tapes_{scale_tag}.jsonl" if crystal_dir is not None else None
        specs.append(
            (
                scale_tag,
                _pkg.HostPipelineSpec(
                    scale_tag=scale_tag,
                    model_id=_pkg.POST_MODELS[scale_tag],
                    workspace_root=args.remote_root,
                    arm_prefix=args.arm_prefix,
                    dialect=args.dialect,
                    decode_preset=args.decode_preset,
                    worker_transport=args.worker_transport,
                    worker_sharing=args.worker_sharing,
                    jobs=args.jobs,
                    keep_daemons=not bool(args.no_keep_daemons),
                    harvest_cal_bank=(args.cal_bank or None) if is_uplift else None,
                    harvest_cal_worlds=args.cal_worlds if is_uplift else None,
                    harvest_cal_seed=cal_seed,
                    harvest_cal_seed_tag=cal_seed_tag,
                    harvest_cal_channel=args.cal_channel if is_uplift else "colleague",
                    calibration_thinking_tokens=args.calibration_thinking_tokens if is_uplift else None,
                    rebind_source_rel_path=rebind_rel,
                    crystal_tapes_rel_path=crystal_rel,
                    harvest_only=bool(args.harvest_only) if is_uplift else False,
                    include_stock_baseline=bool(args.include_stock) if is_uplift else False,
                    compile_rungs=rungs,
                    eval_suites=suites,
                    with_xray=bool(args.with_xray),
                    force=bool(args.force),
                ),
            )
        )

    try:
        for idx, (_scale_tag, spec) in enumerate(specs):
            lease = pool.leases[idx % len(pool.leases)]
            _pkg.execute_remote_wind_tunnel(
                lease,
                spec,
                local_out_dir=_pkg.Path(args.out_dir),
                scripts_only=bool(args.scripts_only or idx > 0),
                portable_bins_dir=bins_dir,
                banks_dir=banks_dir,
                rebind_source_dir=rebind_dir,
                crystal_tapes_dir=crystal_dir,
                frontier_db_path=db_path,
                wheelhouse_bundle=wh,
                teardown_on_exit=False,
            )
        return 0
    finally:
        if args.teardown_on_exit:
            _pkg.teardown_colab_pool(pool)


def _cmd_inkling_exo(args: argparse.Namespace) -> int:
    mtag = str(args.model_tag).strip() or "mini"
    mid = str(args.model_id).strip() or _pkg.INKLING_MODELS.get(mtag, _pkg.INKLING_MODELS["mini"])
    spec = _pkg.InklingTunnelRunSpec(
        model_tag=mtag,
        model_id=mid,
        suite=args.suite,
        manifest_json=args.manifest_json or None,
        patch_eval_spec=args.patch_eval_spec or None,
        cartridge_path=args.cartridge or None,
        session_names=_split_csv(args.sessions),
        gpu_tiers=_split_csv(args.gpu_tiers) or _pkg.INKLING_DEFAULT_GPU_TIERS,
        base_local_port=args.base_local_port,
        remote_port=args.remote_port,
        concurrency_per_gpu=args.concurrency_per_gpu,
        warmup_batches=args.warmup_batches,
        effort=args.effort,
        wire_profile=args.wire_profile,
        max_turns=args.max_turns,
        remote_workspace_root=args.remote_root,
        exo_bins_dir=str(args.exo_bins_dir).strip() or None,
        docker_host=str(args.docker_host).strip() or None,
        tokenizer_json=str(args.tokenizer_json).strip() or None,
        hippocratic_preflight=_pkg.HippocraticPreflightSpec(enabled=not bool(args.skip_hippocratic)),
        with_visit48_xray=bool(args.with_visit48_xray),
        skeleton_safetensors=str(args.skeleton).strip() or None,
        resume=bool(args.resume),
        teardown_on_exit=not bool(args.no_teardown),
    )
    receipt = _pkg.execute_inkling_tunnel_run(
        spec,
        local_out_dir=_pkg.Path(args.out_dir),
        state_dir=_pkg.Path(args.state_dir) if str(args.state_dir).strip() else None,
        wheelhouse_bundle=_pkg.Path(args.wheelhouse_bundle) if str(args.wheelhouse_bundle).strip() else None,
        portable_bins_dir=_pkg.Path(args.portable_bins_dir) if str(args.portable_bins_dir).strip() else None,
        scripts_only=not bool(args.portable_bins_dir),
        portia_lab_bin=_pkg.Path(args.portia_lab_bin) if str(args.portia_lab_bin).strip() else None,
    )
    print(_pkg.json.dumps(receipt, sort_keys=True))
    return 0


def _cmd_daemons(args: argparse.Namespace) -> int:
    backend = _pkg.WORKER_BACKENDS[args.backend]
    if args.local:
        port_map = {"mini": 18880, "small": 18881} if args.backend == "inkling" else None
        sup = _pkg.DaemonSupervisor(_pkg.Path(args.workspace_root), backend=backend, port_map=port_map)
        if args.action == "status":
            print(_pkg.json.dumps(sup.status_snapshot(), indent=2, sort_keys=True))
        elif args.action == "stop":
            stopped = sup.stop_all()
            print(_pkg.json.dumps({"stopped_ports": stopped}, sort_keys=True))
        else:
            model_map = _pkg.INKLING_MODELS if args.backend == "inkling" else _pkg.POST_MODELS
            started = {tag: sup.ensure_daemon(tag, model_map[tag]) for tag in _split_csv(args.models)}
            print(_pkg.json.dumps({"started": started}, sort_keys=True))
        return 0

    state_root = (
        _pkg.Path(args.state_dir).expanduser().resolve()
        if str(args.state_dir).strip()
        else _pkg.Path(_pkg.tempfile.gettempdir()) / "portia_wind_tunnel_sessions"
    )
    sessions = _split_csv(args.sessions)
    pool = ColabCavalryPool.from_single_account(
        state_root=state_root,
        session_names=sessions,
        max_concurrent_sessions=len(sessions),
        reuse_existing=True,
        keep_warm=True,
    )
    pool.provision_all()
    rem = args.workspace_root
    for lease in pool.leases:
        res = lease.ssh_argv(
            [
                "env",
                f"PYTHONPATH={rem}/py_overlay:{rem}/scripts",
                f"PORTIA_SCRIPTS_DIR={rem}/scripts",
                "python3",
                "-u",
                "-m",
                "wsm_cavalry.wind_tunnel",
                "daemons",
                args.action,
                "--backend",
                args.backend,
                "--local",
                "--workspace-root",
                rem,
                "--models",
                args.models,
            ]
        )
        if res.stdout.strip():
            print(res.stdout.strip())
    return 0


def _cmd_teardown(args: argparse.Namespace) -> int:
    sessions = _split_csv(args.sessions)
    state_root = (
        _pkg.Path(args.state_dir).expanduser().resolve()
        if str(args.state_dir).strip()
        else _pkg.Path(_pkg.tempfile.gettempdir()) / "portia_wind_tunnel_sessions"
    )
    pool = ColabCavalryPool.from_single_account(
        state_root=state_root,
        session_names=sessions,
        max_concurrent_sessions=len(sessions),
    )
    stopped = _pkg.teardown_colab_pool(pool)
    print(_pkg.json.dumps({"stopped_sessions": stopped}, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "host-run":
        return _cmd_host_run(args)
    if args.subcommand == "provision":
        return _cmd_provision(args)
    if args.subcommand == "rung1":
        return _cmd_sweep(args, is_uplift=False)
    if args.subcommand == "uplift":
        return _cmd_sweep(args, is_uplift=True)
    if args.subcommand == "inkling-exo":
        return _cmd_inkling_exo(args)
    if args.subcommand == "daemons":
        return _cmd_daemons(args)
    if args.subcommand == "teardown":
        return _cmd_teardown(args)
    raise ValueError(f"Unhandled subcommand: {args.subcommand!r}")
