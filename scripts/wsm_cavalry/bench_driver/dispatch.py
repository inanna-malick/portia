from __future__ import annotations

from .. import bench_driver as _pkg
from . import (
    Any,
    BenchmarkCampaignConfig,
    BenchmarkJobSpec,
    ColabWorkerLease,
    Path,
    Sequence,
    dataclass,
    deque,
    shlex,
    threading,
    time,
)


@dataclass(frozen=True)
class ArmExecutionRecord:
    """Audit record for a single scheduled `(suite, model, arm)` job."""

    job_id: str
    suite: str
    model_host: str
    arm: str
    worker_session: str | None
    status: str  # "completed" | "failed" | "skipped_upstream_failure"
    started_monotonic: float | None
    finished_monotonic: float | None
    local_aggregate_json: Path | None
    aggregate_report: dict[str, Any] | None = None
    error: str | None = None


def _relay_hashed_stock_verdicts_over_ssh(
    src_lease: ColabWorkerLease,
    dst_lease: ColabWorkerLease,
    remote_custody_root: str,
    rel_verdicts_path: str = "verdicts/stock.json",
) -> None:
    """Relay SHA-256-only `verdicts/stock.json` between two sibling workers' `0700` custody vaults
    over SSH without writing any local host file or calling `colab download`.
    """
    remote_file = f"{remote_custody_root.rstrip('/')}/{rel_verdicts_path.lstrip('/')}"
    read_res = src_lease.ssh_argv(["cat", remote_file], timeout=120.0)
    _pkg.validate_hashed_verdicts_payload(read_res.stdout)
    normalized_bytes_b64_py = (
        "import os, pathlib, sys\n"
        f"root = pathlib.Path({remote_custody_root!r})\n"
        f"dst = root / {rel_verdicts_path!r}\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        "os.chmod(root, 0o700)\n"
        "dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "os.chmod(dst.parent, 0o700)\n"
        "if not dst.exists():\n"
        f"    payload = {read_res.stdout!r}.encode('utf-8')\n"
        "    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)\n"
        "    with os.fdopen(fd, 'wb') as wf:\n"
        "        wf.write(payload)\n"
        "        wf.flush()\n"
        "        os.fsync(wf.fileno())\n"
    )
    dst_lease.ssh_bash(f"set -euo pipefail\npython3 -c {shlex.quote(normalized_bytes_b64_py)}", timeout=120.0)


def _execute_single_job_on_lease(lease: ColabWorkerLease, job: BenchmarkJobSpec) -> dict[str, Any]:
    remote_agg_parent = str(_pkg.Path(job.remote_aggregate_json).parent)
    prep_cmd = (
        "set -euo pipefail\n"
        f"install -d -m 0700 {shlex.quote(job.remote_custody_root)}\n"
        f"mkdir -p {shlex.quote(remote_agg_parent)}\n"
        f"rm -f {shlex.quote(job.remote_aggregate_json)}\n"
    )
    lease.ssh_bash(prep_cmd, timeout=120.0)

    if job.batched_row_a2:
        batch_script = _pkg.build_remote_row_a2_batch_script(job)
        lease.ssh_bash(batch_script, timeout=7200.0)

    eval_argv = _pkg.build_custody_eval_argv(job)
    quoted_eval = " ".join(shlex.quote(x) for x in eval_argv)
    lease.ssh_bash(f"set -euo pipefail\n{quoted_eval}", timeout=7200.0)

    # Anti-cheat custody firewall: ONLY `remote_aggregate_json` (`CustodyAggregateReport`) is EVER downloaded.
    if job.remote_aggregate_json.startswith(job.remote_custody_root.rstrip("/") + "/"):
        raise _pkg.CustodyFirewallViolationError(
            f"Refusing to download path inside sealed custody_root: {job.remote_aggregate_json}"
        )
    lease.download(job.remote_aggregate_json, job.local_aggregate_json, timeout=300.0)
    return _pkg.validate_downloaded_aggregate_report(job.local_aggregate_json)


def dispatch_cavalry_campaign(
    cfg: BenchmarkCampaignConfig,
    leases: Sequence[ColabWorkerLease],
    *,
    allow_cross_worker_hashed_verdict_relay: bool = True,
) -> list[ArmExecutionRecord]:
    """Schedule all `(suite, model, arm)` jobs across `leases` (`<= 2` single-account L4 sessions)
    using `ThreadPoolExecutor` while strictly enforcing causal `stock -> candidate` happens-before ordering.
    """
    if not leases:
        raise ValueError("dispatch_cavalry_campaign requires at least one ColabWorkerLease")
    if len(leases) > _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
        raise _pkg.SingleAccountPolicyError(
            f"dispatch_cavalry_campaign refuses {len(leases)} concurrent leases "
            f"(MAX_CONCURRENT_COLAB_SESSIONS={_pkg.MAX_CONCURRENT_COLAB_SESSIONS})"
        )

    effective_workers = min(len(leases), cfg.max_workers, _pkg.MAX_CONCURRENT_COLAB_SESSIONS)
    active_leases = tuple(leases[:effective_workers])
    lease_by_name = {w.session_name: w for w in active_leases}

    jobs = _pkg.build_benchmark_jobs(cfg)
    job_by_id = {j.job_id: j for j in jobs}
    dependents_by_id: dict[str, list[str]] = {j.job_id: [] for j in jobs}
    ready_roots: deque[str] = _pkg.deque()
    ready_candidates: deque[str] = _pkg.deque()

    for j in jobs:
        if j.depends_on_job_id is None:
            if j.arm == "stock":
                ready_roots.append(j.job_id)
            else:
                ready_candidates.append(j.job_id)
        else:
            dependents_by_id[j.depends_on_job_id].append(j.job_id)

    cond = threading.Condition()
    remaining_count = len(jobs)
    stock_owner_session: dict[str, str] = {}
    verdicts_staged_sessions: dict[tuple[str, str], set[str]] = {}
    records_by_id: dict[str, ArmExecutionRecord] = {}

    def _pop_next_job_for_worker(session_name: str) -> tuple[BenchmarkJobSpec, str | None] | None:
        # 1. Run independent `(suite, model)` `stock` roots first across idle GPUs.
        if ready_roots:
            jid = ready_roots.popleft()
            return job_by_id[jid], None

        # 2. Prefer candidate arms whose `stock` control already ran on THIS worker (`0` SSH relay).
        for idx, cand_id in enumerate(ready_candidates):
            cand = job_by_id[cand_id]
            staged_on = verdicts_staged_sessions.get(cand.group_key, set())
            if cand.depends_on_job_id is None or session_name in staged_on:
                del ready_candidates[idx]
                return cand, None

        # 3. Idle-GPU work stealing: relay 6-field SHA-256 `verdicts/stock.json` from sibling worker over SSH.
        if allow_cross_worker_hashed_verdict_relay and ready_candidates:
            cand_id = ready_candidates.popleft()
            cand = job_by_id[cand_id]
            assert cand.depends_on_job_id is not None
            donor_sess = stock_owner_session[cand.depends_on_job_id]
            return cand, donor_sess

        return None

    def _worker_loop(lease: ColabWorkerLease) -> None:
        nonlocal remaining_count
        sname = lease.session_name
        while True:
            with cond:
                while True:
                    if remaining_count == 0:
                        return
                    picked = _pop_next_job_for_worker(sname)
                    if picked is not None:
                        job, donor_session = picked
                        break
                    # When cross-worker verdict relay is disabled, candidates remain pinned to their stock owner.
                    if not ready_roots and not any(
                        (
                            job_by_id[cid].depends_on_job_id is None
                            or sname in verdicts_staged_sessions.get(job_by_id[cid].group_key, set())
                        )
                        for cid in ready_candidates
                    ):
                        # Wait until either remaining_count hits 0 or an upstream root unlocks local candidates.
                        cond.wait(timeout=0.05)
                    else:
                        cond.wait(timeout=0.05)

            t_start = time.monotonic()
            try:
                if donor_session is not None and donor_session != sname:
                    _pkg._relay_hashed_stock_verdicts_over_ssh(
                        lease_by_name[donor_session],
                        lease,
                        job.remote_custody_root,
                        "verdicts/stock.json",
                    )
                    with cond:
                        verdicts_staged_sessions.setdefault(job.group_key, set()).add(sname)

                agg_report = _pkg._execute_single_job_on_lease(lease, job)
                t_end = time.monotonic()

                with cond:
                    records_by_id[job.job_id] = _pkg.ArmExecutionRecord(
                        job_id=job.job_id,
                        suite=job.suite,
                        model_host=job.model_host,
                        arm=job.arm,
                        worker_session=sname,
                        status="completed",
                        started_monotonic=t_start,
                        finished_monotonic=t_end,
                        local_aggregate_json=job.local_aggregate_json,
                        aggregate_report=agg_report,
                    )
                    remaining_count -= 1
                    if job.arm == "stock":
                        stock_owner_session[job.job_id] = sname
                        verdicts_staged_sessions.setdefault(job.group_key, set()).add(sname)
                    for child_id in dependents_by_id.get(job.job_id, ()):
                        ready_candidates.append(child_id)
                    cond.notify_all()

            except BaseException as exc:
                t_end = time.monotonic()
                err_msg = f"{type(exc).__name__}: {exc}"
                with cond:
                    records_by_id[job.job_id] = _pkg.ArmExecutionRecord(
                        job_id=job.job_id,
                        suite=job.suite,
                        model_host=job.model_host,
                        arm=job.arm,
                        worker_session=sname,
                        status="failed",
                        started_monotonic=t_start,
                        finished_monotonic=t_end,
                        local_aggregate_json=None,
                        error=err_msg,
                    )
                    remaining_count -= 1
                    for child_id in dependents_by_id.get(job.job_id, ()):
                        child = job_by_id[child_id]
                        records_by_id[child_id] = _pkg.ArmExecutionRecord(
                            job_id=child_id,
                            suite=child.suite,
                            model_host=child.model_host,
                            arm=child.arm,
                            worker_session=None,
                            status="skipped_upstream_failure",
                            started_monotonic=None,
                            finished_monotonic=None,
                            local_aggregate_json=None,
                            error=f"Skipped because causal prerequisite {job.job_id!r} failed ({err_msg})",
                        )
                        remaining_count -= 1
                    cond.notify_all()

    with _pkg.ThreadPoolExecutor(max_workers=effective_workers) as executor:
        futs = [executor.submit(_worker_loop, w) for w in active_leases]
        for fut in _pkg.as_completed(futs):
            fut.result()

    return [records_by_id[j.job_id] for j in jobs]
