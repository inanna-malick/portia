from __future__ import annotations

from .. import bench_driver as _pkg
from . import Sequence, argparse, json


def _parse_csv_arg(raw_values: Sequence[str] | None, default_all: Sequence[str]) -> tuple[str, ...]:
    if not raw_values:
        return tuple(default_all)
    tokens: list[str] = []
    for raw in raw_values:
        for part in str(raw).split(","):
            p = part.strip()
            if p:
                tokens.append(p)
    if not tokens or (len(tokens) == 1 and tokens[0].lower() == "all"):
        return tuple(default_all)
    return tuple(tokens)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.wsm_cavalry.bench_driver",
        description="Single-account (<= 2 L4 sessions) Colab Cavalry parallel WSM benchmark dispatcher.",
    )
    parser.add_argument("--campaign-id", default="wsm_p2_cavalry", help="Safe campaign identifier slug.")
    parser.add_argument("--suites", action="append", help="Comma-separated WSM suites or 'all'.")
    parser.add_argument("--models", action="append", help="Comma-separated HuggingFace model hosts or 'all'.")
    parser.add_argument("--arms", action="append", help="Comma-separated evaluation arms or 'all'.")
    parser.add_argument(
        "--sessions",
        default=",".join(_pkg.DEFAULT_SESSION_NAMES),
        help="Comma-separated Colab session names on the single ADC account (max 2, default 'wsm-l4,wsm-l4-2').",
    )
    parser.add_argument(
        "--gpu-tiers",
        default="L4",
        help="Comma-separated ordered GPU fallback tiers (e.g. 'A100,L4' or 'L4').",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=_pkg.MAX_CONCURRENT_COLAB_SESSIONS,
        help=f"Concurrent session workers (1..={_pkg.MAX_CONCURRENT_COLAB_SESSIONS}, default {_pkg.MAX_CONCURRENT_COLAB_SESSIONS}).",
    )
    parser.add_argument(
        "--builder-session",
        default=None,
        help="Optional warm builder session (e.g. 'wsm-l4') to export & fan out pre-built release binaries from.",
    )
    parser.add_argument(
        "--warm-sessions",
        default="",
        help="Comma-separated existing warm sessions to attach to and preserve on exit (e.g. 'wsm-l4').",
    )
    parser.add_argument(
        "--keep-warm",
        action="store_true",
        help="Keep all Colab sessions warm on exit instead of running `colab stop -s <name>`.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for Row A2 `generate_raw_tokens_batch`.")
    parser.add_argument(
        "--serial-row-a2",
        action="store_true",
        help="Disable batched Row A2 generation and use serial StdioQwenWorkerClient inside `portia-lab`.",
    )
    parser.add_argument(
        "--state-root",
        type=_pkg.Path,
        default=_pkg.Path("/tmp/portia_cavalry_state"),
        help="Local directory for isolated per-session `colab --config` state files and binary relay staging.",
    )
    parser.add_argument(
        "--out-dir",
        type=_pkg.Path,
        default=_pkg.Path("artifacts/wsm_cavalry_reports"),
        help="Local directory receiving strictly aggregate `CustodyAggregateReport` JSONs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print the causal DAG execution plan as JSON without invoking `colab`.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _pkg.build_arg_parser().parse_args(argv)
    session_names = tuple(s.strip() for s in str(args.sessions).split(",") if s.strip())
    if not 1 <= len(session_names) <= _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
        raise _pkg.SingleAccountPolicyError(
            f"--sessions specifies {len(session_names)} sessions; OpSec/ToS cap is {_pkg.MAX_CONCURRENT_COLAB_SESSIONS}"
        )
    if not 1 <= int(args.max_workers) <= _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
        raise _pkg.SingleAccountPolicyError(
            f"--max-workers ({args.max_workers}) must be in 1..={_pkg.MAX_CONCURRENT_COLAB_SESSIONS}"
        )
    effective_max_workers = min(int(args.max_workers), len(session_names))
    gpu_tiers = tuple(t.strip() for t in str(args.gpu_tiers).split(",") if t.strip())
    warm_sessions = tuple(s.strip() for s in str(args.warm_sessions).split(",") if s.strip())
    if args.builder_session and args.builder_session.strip():
        warm_sessions = tuple(dict.fromkeys((*warm_sessions, args.builder_session.strip())))

    cfg = _pkg.BenchmarkCampaignConfig(
        campaign_id=args.campaign_id,
        local_out_dir=args.out_dir,
        suites=_pkg._parse_csv_arg(args.suites, _pkg.WSM_SUITES),
        models=_pkg._parse_csv_arg(args.models, _pkg.WSM_MODEL_HOSTS),
        arms=_pkg._parse_csv_arg(args.arms, _pkg.WSM_ARMS),
        max_workers=effective_max_workers,
        batch_size=args.batch_size,
        batched_row_a2=(not args.serial_row_a2),
    )

    if args.dry_run:
        jobs = _pkg.build_benchmark_jobs(cfg)
        plan = {
            "campaign_id": cfg.campaign_id,
            "sessions": session_names[: cfg.max_workers],
            "max_workers": cfg.max_workers,
            "job_count": len(jobs),
            "jobs": [
                {
                    "job_id": j.job_id,
                    "suite": j.suite,
                    "model_host": j.model_host,
                    "arm": j.arm,
                    "row_kind": j.row_kind,
                    "depends_on_job_id": j.depends_on_job_id,
                    "batched_row_a2": j.batched_row_a2,
                    "custody_eval_argv": _pkg.build_custody_eval_argv(j),
                }
                for j in jobs
            ],
        }
        print(json.dumps(plan, indent=2))
        return 0

    pool = _pkg.ColabCavalryPool.from_single_account(
        state_root=args.state_root,
        session_names=session_names[: cfg.max_workers],
        gpu_tiers=gpu_tiers,
        keep_warm=args.keep_warm,
        warm_sessions=warm_sessions,
    )
    with pool:
        if args.builder_session:
            builder_name = args.builder_session.strip()
            builder_lease = next(
                (w for w in pool.leases if w.session_name == builder_name),
                None,
            )
            if builder_lease is None:
                builder_lease = _pkg.ColabWorkerLease(
                    session_name=builder_name,
                    gpu_tier=gpu_tiers[0],
                    config_state_path=_pkg.Path(args.state_root).resolve() / f"{builder_name}.sessions.json",
                    keep_warm=True,
                    reuse_existing=True,
                )
                builder_lease.provision()
            relay_artifact = _pkg.stage_binary_relay_from_builder(
                builder_lease,
                _pkg.Path(args.state_root).resolve() / "relay_staging",
            )
            _pkg.fan_out_binary_relay_to_workers(
                pool.leases,
                relay_artifact,
                skip_sessions=(builder_name,),
            )

        records = _pkg.dispatch_cavalry_campaign(cfg, pool.leases)

    summary_path = cfg.local_out_dir / cfg.campaign_id / "campaign_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_doc = {
        "campaign_id": cfg.campaign_id,
        "total_jobs": len(records),
        "completed": sum(1 for r in records if r.status == "completed"),
        "failed": sum(1 for r in records if r.status == "failed"),
        "skipped_upstream_failure": sum(1 for r in records if r.status == "skipped_upstream_failure"),
        "records": [
            {
                "job_id": r.job_id,
                "suite": r.suite,
                "model_host": r.model_host,
                "arm": r.arm,
                "worker_session": r.worker_session,
                "status": r.status,
                "local_aggregate_json": str(r.local_aggregate_json) if r.local_aggregate_json else None,
                "error": r.error,
            }
            for r in records
        ],
    }
    summary_path.write_text(json.dumps(summary_doc, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary_doc, indent=2))
    return 0 if summary_doc["failed"] == 0 else 1
