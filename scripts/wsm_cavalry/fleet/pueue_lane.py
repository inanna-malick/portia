"""Warn-only remote `pueue` GPU task lane with periodic + `finally:` `rsync` outbox drain."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json, shlex, sys, time
from pathlib import Path
from typing import Any

from .commands import (
    ColabCavalryError, ColabCommandError, CommandResult, CommandRunner,
    _default_subprocess_runner, build_rsync_ssh_transport,
)
from .lease import ColabWorkerLease
from .tunnel import probe_local_tunnel_health

DEFAULT_POLL_INTERVAL_S: float = 60.0
DEFAULT_WARN_AFTER_S: float = 1200.0
DEFAULT_STALL_WARN_S: float = 300.0
DEFAULT_SYNC_INTERVAL_S: float = 120.0
DEFAULT_IDLE_FUSE_S: int = 1800


def _resolve_pueue_sh(root: str, var: str = "P", bin_name: str = "pueue") -> str:
    cand = shlex.quote(f"{root}/bin/{bin_name}")
    return f"if [ -x {cand} ]; then {var}={cand}; else {var}=\"$(command -v {bin_name})\"; fi"


def classify_pueue_task(task: Mapping[str, Any]) -> tuple[str, str]:
    """Classify a `pueue status --json` task entry into `('active' | 'success' | 'failed', detail)`."""
    status = task.get("status")
    if isinstance(status, str):
        return ("failed", status) if status in ("Failed", "Killed", "DependencyFailed") else ("active", status)
    if isinstance(status, Mapping):
        if "Done" in status:
            done = status["Done"]
            res = done.get("result", done) if isinstance(done, Mapping) else done
            if res == "Success" or (isinstance(res, Mapping) and "Success" in res):
                return ("success", "Success")
            return ("failed", json.dumps(res, sort_keys=True))
        key = str(next(iter(status), "Unknown"))
        return ("active", key)
    return ("active", str(status))


def _build_idle_fuse_script(
    pueue_bin: str | None, hb_path: str, marker_path: str, idle_fuse_s: int, check_s: int
) -> str:
    fallback_pueue = pueue_bin or "pueue"
    return (
        "import json, os, subprocess, sys, time\n"
        f"PUEUE = sys.argv[1] if len(sys.argv) > 1 else {fallback_pueue!r}\n"
        f"HB, MARK, LIMIT, STEP = {hb_path!r}, {marker_path!r}, {int(idle_fuse_s)}, {max(1, int(check_s))}\n"
        "idle_since = time.time()\n"
        "while True:\n"
        "    time.sleep(STEP)\n"
        "    now = time.time()\n"
        "    st = subprocess.run([PUEUE, 'status', '--json'], capture_output=True, text=True)\n"
        "    if st.returncode != 0: break\n"
        "    tasks = (json.loads(st.stdout or '{}').get('tasks') or {}).values()\n"
        "    active = sum(1 for t in tasks if not (isinstance(t.get('status'), dict) and 'Done' in t['status']) and t.get('status') not in ('Done',))\n"
        "    hb_fresh = os.path.exists(HB) and (now - os.stat(HB).st_mtime) <= LIMIT\n"
        "    smi = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True)\n"
        "    gpu_busy = smi.returncode == 0 and any(int(x.strip() or '0') > 0 for x in smi.stdout.splitlines() if x.strip().isdigit())\n"
        "    if active > 0 or hb_fresh or gpu_busy:\n"
        "        idle_since = now\n"
        "        continue\n"
        "    if (now - idle_since) >= LIMIT:\n"
        "        with open(MARK, 'w', encoding='utf-8') as f:\n"
        "            json.dump({'event': 'pueue_idle_fuse_shutdown', 'idle_seconds': now - idle_since}, f)\n"
        "        subprocess.run([PUEUE, 'shutdown'], check=False)\n"
        "        break\n"
    )


def bootstrap_pueue(
    lease: ColabWorkerLease, *, remote_root: str = "/content/portia_wind_tunnel",
    idle_fuse_s: int = DEFAULT_IDLE_FUSE_S, fuse_check_interval_s: int = 60, timeout: float = 120.0,
) -> dict[str, Any]:
    """Idempotently start `pueued -d`, configure `daemon=2`/`gpu0=1`, and arm the `flock`-guarded idle-only dead-man fuse."""
    root = str(remote_root).rstrip("/") or "/content/portia_wind_tunnel"
    hb_path = f"{root}/.pueue_heartbeat"
    pid_path = f"{root}/.pueue_idle_fuse.pid"
    lock_path = f"{root}/.pueue_idle_fuse.lock"
    mark_path = f"{root}/.pueue_idle_shutdown.json"
    fuse_py = _build_idle_fuse_script(None, hb_path, mark_path, idle_fuse_s, fuse_check_interval_s)
    fuse_script = (
        "set -euo pipefail\n"
        f"FUSE_CODE={shlex.quote(fuse_py)}\n"
        f"mkdir -p {shlex.quote(root)}/outbox && touch {shlex.quote(hb_path)} && rm -f {shlex.quote(mark_path)}\n"
        f"{_resolve_pueue_sh(root, 'PUEUE', 'pueue')}\n"
        f"{_resolve_pueue_sh(root, 'PUEUED', 'pueued')}\n"
        "if ! \"$PUEUE\" status --json >/dev/null 2>&1; then\n"
        "  \"$PUEUED\" -d </dev/null >/dev/null 2>&1\n"
        "  for _ in $(seq 1 100); do \"$PUEUE\" status --json >/dev/null 2>&1 && break; sleep 0.05; done\n"
        "fi\n"
        "\"$PUEUE\" status --json >/dev/null\n"
        "\"$PUEUE\" group add daemon >/dev/null 2>&1 || true; \"$PUEUE\" parallel 2 --group daemon >/dev/null\n"
        "\"$PUEUE\" group add gpu0 >/dev/null 2>&1 || true; \"$PUEUE\" parallel 1 --group gpu0 >/dev/null\n"
        f"exec 9>{shlex.quote(lock_path)}\n"
        "if flock -n 9; then\n"
        "  nohup python3 -u -c \"$FUSE_CODE\" \"$PUEUE\" </dev/null >/dev/null 2>&1 &\n"
        f"  echo \"$!\" > {shlex.quote(pid_path)}\n"
        "fi\n"
        "exec 9>&-\n"
    )
    lease.ssh_argv(["bash", "-lc", fuse_script], timeout=timeout)
    return {
        "remote_root": root,
        "heartbeat_path": hb_path,
        "lock_path": lock_path,
        "pid_path": pid_path,
        "groups": {"daemon": 2, "gpu0": 1},
        "idle_fuse_s": int(idle_fuse_s),
    }


def sync_outbox(
    lease: ColabWorkerLease, *, remote_outbox: str, local_outbox: str | Path,
    control_socket: str | Path | None = None, ssh_bin: str | None = None,
    host_runner: CommandRunner | None = None, timeout: float = 300.0,
) -> CommandResult:
    """Pull remote outbox incrementally over multiplexed `rsync --archive --partial --delay-updates`."""
    dst = Path(local_outbox)
    dst.mkdir(parents=True, exist_ok=True)
    sock = Path(control_socket) if control_socket is not None else lease.ensure_control_socket()
    eff_ssh_bin = str(ssh_bin or lease.ssh_bin or "ssh")
    transport = build_rsync_ssh_transport(lease, control_socket=sock, ssh_bin=eff_ssh_bin)
    argv = [
        "rsync", "--archive", "--partial", "--delay-updates", "-e", transport,
        f"root@localhost:{str(remote_outbox).rstrip('/')}/", f"{str(dst).rstrip('/')}/",
    ]
    res = (host_runner or _default_subprocess_runner)(argv, lease.build_env(), timeout)
    if res.returncode != 0:
        raise ColabCommandError(res.argv, res.returncode, res.stdout, res.stderr, session_name=lease.session_name)
    return res


def wait_stage(
    lease: ColabWorkerLease, task_id: int, *, stage_name: str = "gpu_stage",
    remote_root: str = "/content/portia_wind_tunnel", remote_outbox: str | None = None,
    local_outbox: str | Path | None = None, progress_json: str | None = None,
    health_local_port: int | None = None, poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    warn_after_s: float = DEFAULT_WARN_AFTER_S, stall_warn_s: float = DEFAULT_STALL_WARN_S,
    sync_interval_s: float = DEFAULT_SYNC_INTERVAL_S, control_socket: str | Path | None = None,
    host_runner: CommandRunner | None = None, warn_fn: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.monotonic, sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll `pueue status --json` without wall-clock `SIGKILL`, warning on slow/stalled stages and syncing outbox."""
    root = str(remote_root).rstrip("/") or "/content/portia_wind_tunnel"
    rem_out = str(remote_outbox or f"{root}/outbox")
    hb_path = f"{root}/.pueue_heartbeat"
    emit_warn = warn_fn or getattr(lease, "_warn", lambda m: print(m, file=sys.stderr, flush=True))
    t0 = last_sync = last_prog_change = clock()
    last_mtime: int | None = None
    warnings_emitted: list[str] = []

    def _do_sync() -> None:
        if local_outbox is None:
            return
        try:
            sync_outbox(
                lease, remote_outbox=rem_out, local_outbox=local_outbox,
                control_socket=control_socket, ssh_bin=lease.ssh_bin, host_runner=host_runner,
            )
        except Exception as exc:
            rc = getattr(exc, "returncode", "error")
            detail = (getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or str(exc)).strip()
            msg = f"[WARN] stage={stage_name} session={lease.session_name} task_id={task_id} outbox rsync failed (rc={rc}): {detail}"
            warnings_emitted.append(msg)
            emit_warn(msg)

    probe_cmd = (
        f"{_resolve_pueue_sh(root, 'P', 'pueue')}; "
        f"touch {shlex.quote(hb_path)}; "
        + (f"stat -c %Y {shlex.quote(progress_json)} 2>/dev/null || echo -1; " if progress_json else "echo -1; ")
        + "\"$P\" status --json"
    )
    try:
        while True:
            res = lease.ssh_argv(["bash", "-lc", probe_cmd], timeout=120.0)
            lines = (res.stdout or "").strip().splitlines()
            mtime_val = int(lines[0].strip()) if lines and lines[0].strip().lstrip("-").isdigit() else -1
            payload = json.loads("\n".join(lines[1:]) if len(lines) > 1 else (res.stdout or "{}"))
            task = (payload.get("tasks") or {}).get(str(task_id)) or (payload.get("tasks") or {}).get(task_id)
            if not isinstance(task, Mapping):
                raise ColabCavalryError(f"pueue task {task_id} missing from status on {lease.session_name!r}")
            now = clock()
            if mtime_val >= 0 and mtime_val != last_mtime:
                last_mtime, last_prog_change = mtime_val, now
            state, detail = classify_pueue_task(task)
            if state == "success":
                return {"task_id": int(task_id), "stage_name": stage_name, "elapsed_s": now - t0, "warnings": warnings_emitted}
            if state == "failed":
                log_res = lease.ssh_argv(
                    ["bash", "-lc", f"{_resolve_pueue_sh(root, 'P', 'pueue')}; \"$P\" log {int(task_id)} --lines 80"],
                    timeout=60.0,
                )
                raise ColabCavalryError(f"pueue stage {stage_name!r} (task {task_id}) failed ({detail}): {(log_res.stdout or '').strip()}")
            if health_local_port is not None and probe_local_tunnel_health(health_local_port) is None:
                msg = f"[WARN] stage={stage_name} session={lease.session_name} task_id={task_id} local /health on {health_local_port} unreachable (continuing)"
                warnings_emitted.append(msg); emit_warn(msg)
            if (elapsed := now - t0) >= warn_after_s:
                msg = f"[WARN] stage={stage_name} session={lease.session_name} task_id={task_id} elapsed_s={elapsed:.1f} exceeds warn_after_s={warn_after_s:.1f} (no SIGKILL)"
                warnings_emitted.append(msg); emit_warn(msg)
            if progress_json and (stall := now - last_prog_change) >= stall_warn_s:
                msg = f"[WARN] stage={stage_name} session={lease.session_name} task_id={task_id} progress_stall_s={stall:.1f} exceeds stall_warn_s={stall_warn_s:.1f} (no SIGKILL)"
                warnings_emitted.append(msg); emit_warn(msg)
            if (now - last_sync) >= sync_interval_s:
                _do_sync(); last_sync = now
            sleeper(max(0.0, float(poll_interval_s)))
    finally:
        _do_sync()


def run_gpu_stage(
    lease: ColabWorkerLease, remote_command: Sequence[str], *, stage_name: str = "gpu_stage",
    group: str = "gpu0", working_directory: str | None = None,
    remote_root: str = "/content/portia_wind_tunnel", **wait_kwargs: Any,
) -> dict[str, Any]:
    """Enqueue `remote_command` into `pueue` (`--group gpu0`, `0` wall-clock `SIGKILL`) and wait via `wait_stage`."""
    if not remote_command:
        raise ValueError("run_gpu_stage requires a non-empty remote_command")
    root = str(remote_root).rstrip("/") or "/content/portia_wind_tunnel"
    hb_path = f"{root}/.pueue_heartbeat"
    cwd_flag = f" -w {shlex.quote(working_directory)}" if working_directory else ""
    inner_cmd = " ".join(shlex.quote(str(a)) for a in remote_command)
    add_cmd = (
        "set -euo pipefail; "
        f"mkdir -p {shlex.quote(root)} && touch {shlex.quote(hb_path)}; "
        f"{_resolve_pueue_sh(root, 'P', 'pueue')}; "
        f"\"$P\" add --group {shlex.quote(group)} --label {shlex.quote(stage_name)}{cwd_flag} "
        f"--print-task-id -- {shlex.quote(inner_cmd)}"
    )
    add_res = lease.ssh_argv(["bash", "-lc", add_cmd], timeout=60.0)
    task_id = int((add_res.stdout or "").strip().splitlines()[-1].strip())
    return wait_stage(lease, task_id, stage_name=stage_name, remote_root=root, **wait_kwargs)
