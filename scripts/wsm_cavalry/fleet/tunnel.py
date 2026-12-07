"""Sequential-provision, parallel-hydrated Colab SSH tunnel pool (`scripts.wsm_cavalry.fleet.tunnel`).

Operational laws enforced by `ColabTunnelPool`:
1. Never pass `--high-mem` (`high_mem=False` enforced fail-closed; standard 40 GB `A100` / `H100` / `L4` fallback).
2. Always inject `COLAB_CLI_ASSIGN_RETRIES=0` and `COLAB_CLI_REQUEST_TIMEOUT=90` unless explicitly overridden.
3. `provision_all()` provisions leases **strictly sequentially** (`gpu0` first, *then* `gpu1`): simultaneous
   `colab --auth=adc new` calls collide on `/tun/m/assign` and trigger `HTTP 503` on both.
4. Post-provision hydration, remote `DaemonSupervisor` startup, and OpenSSH `-N -L` tunnels run in parallel.
5. `/lease/heartbeat` keepalives plus guaranteed `0.00/hr` `finally:` / `atexit` teardown (`Active assignments: 0`).
"""
from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json, os, re, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
from typing import Any

from .commands import (
    MAX_CONCURRENT_COLAB_SESSIONS, ColabCavalryError, CommandRunner, SingleAccountPolicyError,
    build_ssh_mux_options, close_ssh_control_master, ensure_control_socket_path, normalize_gpu_tier,
)
from .lease import ColabAccountSlot, ColabWorkerLease
from .pool import ColabCavalryPool
from .relay import BinaryRelayArtifact

DEFAULT_TUNNEL_GPU_TIERS: tuple[str, ...] = ("A100", "H100", "L4")
DEFAULT_TUNNEL_BASE_LOCAL_PORT: int = 18880
DEFAULT_TUNNEL_REMOTE_PORT: int = 18880
DEFAULT_COLAB_ASSIGN_ENV: dict[str, str] = {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "90"}

_ACTIVE_ASSIGNMENTS_RE = re.compile(r"Active\s+assignments\s*:\s*(\d+)", re.IGNORECASE)
_USAGE_TIMEOUT, _SESSIONS_TIMEOUT, _STOP_ALL_TIMEOUT, _TERM_GRACE_SECS = 60.0, 60.0, 120.0, 5.0
_TRANSIENT_ASSIGN_MARKERS = ("503", "service unavailable", "tun/m/assign", "too many requests", "timed out", "timeout")

class ColabTunnelError(ColabCavalryError):
    """Raised when Colab SSH tunnel provisioning, health readiness, or `0.00/hr` teardown verification fails."""

@dataclass(frozen=True)
class TunnelledWorkerEndpoint:
    """Verified local loopback HTTP endpoint forwarded over OpenSSH `ProxyCommand` to a Colab GPU worker."""
    session_name: str
    local_port: int
    remote_port: int
    allocated_gpu_tier: str
    worker_url: str = ""

    def __post_init__(self) -> None:
        sname, lport, rport = str(self.session_name).strip(), int(self.local_port), int(self.remote_port)
        if not sname:
            raise ValueError("TunnelledWorkerEndpoint.session_name must be non-empty")
        if not (1 <= lport <= 65535 and 1 <= rport <= 65535):
            raise ValueError(f"Invalid tunnel ports {self.local_port!r} / {self.remote_port!r}; expected 1..=65535")
        for name, value in (
            ("session_name", sname), ("local_port", lport), ("remote_port", rport),
            ("allocated_gpu_tier", normalize_gpu_tier(self.allocated_gpu_tier)),
            ("worker_url", str(self.worker_url).strip() or f"http://127.0.0.1:{lport}"),
        ):
            object.__setattr__(self, name, value)

def tunnel_session_names(count: int = MAX_CONCURRENT_COLAB_SESSIONS, prefix: str = "portia-inkling") -> tuple[str, ...]:
    n = int(count)
    if not 1 <= n <= MAX_CONCURRENT_COLAB_SESSIONS:
        raise SingleAccountPolicyError(f"tunnel_session_names count must lie in 1..={MAX_CONCURRENT_COLAB_SESSIONS}, got {n}")
    if not (stem := str(prefix).strip().rstrip("-")):
        raise ValueError("tunnel_session_names prefix must be non-empty")
    return tuple(f"{stem}-gpu{idx}" for idx in range(n))

def build_ssh_tunnel_argv(
    lease: ColabWorkerLease, *, local_port: int, remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT,
    ssh_bin: str = "ssh", control_socket: str | Path | None = None,
) -> list[str]:
    mux = build_ssh_mux_options(lease, control_socket=control_socket, master_mode="master")
    return [str(ssh_bin), "-N", "-L", f"{int(local_port)}:127.0.0.1:{int(remote_port)}", "-o", "ExitOnForwardFailure=yes", *mux, "root@localhost"]

def parse_active_assignments_count(usage_output: str) -> int | None:
    return int(m.group(1)) if (m := _ACTIVE_ASSIGNMENTS_RE.search(usage_output or "")) is not None else None

def _listing_mentions(listing_text: str, session_name: str) -> bool:
    return bool(name := str(session_name).strip()) and re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(name)}(?![A-Za-z0-9_.-])", listing_text or "") is not None

def is_transient_assign_error(exc: BaseException) -> bool:
    parts = [str(exc), str(getattr(exc, "stderr", "")), str(getattr(exc, "stdout", ""))]
    for tier_err in (getattr(exc, "tier_errors", None) or {}).values():
        parts.extend([str(tier_err), str(getattr(tier_err, "stderr", "")), str(getattr(tier_err, "stdout", ""))])
    return any(marker in " ".join(parts).lower() for marker in _TRANSIENT_ASSIGN_MARKERS)

def _http_json(url: str, *, data: bytes | None = None, timeout: float) -> dict[str, Any] | None:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None

def _forward_url(local_port: int, path: str, host: str = "127.0.0.1") -> str:
    return f"http://{host}:{int(local_port)}{path if path.startswith('/') else '/' + path}"

def _terminate_process(proc: Any) -> None:
    """`SIGTERM` then `SIGKILL` one OpenSSH tunnel process group (idempotent, never raises)."""
    pid = getattr(proc, "pid", None)
    use_pg = isinstance(pid, int) and pid > 0
    if use_pg:
        try:
            use_pg = os.getpgid(pid) != os.getpgrp()
        except OSError:
            pass

    def _signal(sig: signal.Signals, *, fallback_proc: bool = True) -> None:
        if use_pg:
            try:
                os.killpg(pid, sig)
                return
            except ProcessLookupError:
                if not fallback_proc or proc.poll() is not None:
                    return
            except OSError:
                pass
        if fallback_proc:
            (proc.terminate if sig == signal.SIGTERM else proc.kill)()

    try:
        if proc.poll() is None:
            _signal(signal.SIGTERM)
            try:
                proc.wait(timeout=_TERM_GRACE_SECS)
            except Exception:
                pass
            if proc.poll() is None:
                _signal(signal.SIGKILL)
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            elif use_pg:
                _signal(signal.SIGKILL, fallback_proc=False)
    except Exception:
        pass

def probe_local_tunnel_health(local_port: int, *, host: str = "127.0.0.1", health_path: str = "/health", timeout: float = 1.5) -> dict[str, Any] | None:
    return _http_json(_forward_url(local_port, health_path, host), timeout=timeout)

def post_tunnel_heartbeat(local_port: int, *, host: str = "127.0.0.1", heartbeat_path: str = "/lease/heartbeat", timeout: float = 3.0) -> bool:
    return bool(_http_json(_forward_url(local_port, heartbeat_path, host), data=b"{}", timeout=timeout))

def build_remote_daemon_argv(
    *, backend_name: str = "inkling", scale_tag: str = "gpu_worker", model_id: str = "",
    remote_root: str = "/content/portia_wind_tunnel", extra_worker_args: Sequence[str] = (),
    extra_env: Mapping[str, str] | None = None,
) -> list[str]:
    root, tag = str(remote_root).rstrip("/") or "/content/portia_wind_tunnel", str(scale_tag).strip() or "gpu_worker"
    wrapper = ["env", f"PYTHONPATH={root}/py_overlay:{root}/scripts", f"PORTIA_SCRIPTS_DIR={root}/scripts"]
    if not extra_worker_args and not extra_env:
        return wrapper + ["python3", "-u", "-m", "wsm_cavalry.wind_tunnel", "daemons", "start", "--backend", str(backend_name), "--local", "--workspace-root", root, "--models", tag]
    snippet = (
        "from wsm_cavalry.wind_tunnel.core import WORKER_BACKENDS, DaemonSupervisor\n"
        f"sup = DaemonSupervisor({root!r}, backend=WORKER_BACKENDS[{str(backend_name)!r}])\n"
        f"print(sup.ensure_daemon({tag!r}, {str(model_id)!r}, extra_args={[str(a) for a in extra_worker_args]!r}, extra_env={dict(extra_env or {})!r}))\n"
    )
    return wrapper + ["python3", "-u", "-c", snippet]

class ColabTunnelPool:
    """Wraps `ColabCavalryPool` (`<= 2` sessions): sequential `/tun/m/assign` provisioning, parallel hydration /
    daemon / OpenSSH `-L` tunnel startup, `/lease/heartbeat` keepalives, and `0.00/hr` teardown."""

    def __init__(
        self, pool: ColabCavalryPool, *, base_local_port: int = DEFAULT_TUNNEL_BASE_LOCAL_PORT,
        remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT, health_path: str = "/health",
        heartbeat_path: str | None = "/lease/heartbeat", heartbeat_interval_secs: float = 30.0,
        assign_settle_timeout_secs: float = 75.0, assign_settle_poll_secs: float = 5.0, ssh_bin: str = "ssh",
        popen_factory: Callable[..., Any] | None = None, teardown_on_error: bool = True,
        control_tmp_dir: str | Path = "/tmp", ssh_control_runner: Callable[..., Any] | None = None,
        warn_logger: Callable[[str], None] | None = None,
    ) -> None:
        for lease in pool.leases:
            if lease.high_mem:
                raise ValueError(f"ColabTunnelPool forbids high_mem=True on session {lease.session_name!r}")
            lease.base_env = {**DEFAULT_COLAB_ASSIGN_ENV, **dict(lease.base_env or {})}
            lease.control_tmp_dir, lease.ssh_bin = Path(control_tmp_dir), str(ssh_bin)
            lease.teardown_on_error = bool(teardown_on_error)
            if ssh_control_runner is not None:
                lease.ssh_control_runner = ssh_control_runner
        pool._provision_parallelism = 1
        self._pool, self.base_local_port, self.remote_port = pool, int(base_local_port), int(remote_port)
        self.health_path, self.heartbeat_path = str(health_path) or "/health", (str(heartbeat_path) if heartbeat_path else None)
        self.heartbeat_interval_secs = float(heartbeat_interval_secs)
        self.assign_settle_timeout_secs, self.assign_settle_poll_secs = float(assign_settle_timeout_secs), float(assign_settle_poll_secs)
        self.ssh_bin, self._popen_factory = str(ssh_bin), popen_factory
        self.teardown_on_error, self.control_tmp_dir = bool(teardown_on_error), Path(control_tmp_dir)
        self._ssh_control_runner, self._warn_logger = ssh_control_runner, warn_logger
        self._lock = threading.RLock()
        self._tunnel_procs: dict[str, Any] = {}
        self._control_sockets: dict[str, Path] = {}
        self._outbox_drain_hooks: list[Callable[[], Any]] = []
        self._endpoints: tuple[TunnelledWorkerEndpoint, ...] = ()
        self._hb_stop, self._hb_thread = threading.Event(), None
        self._atexit_cb: Callable[[], None] | None = None
        self._provisioned, self._teardown_receipt = False, None

    @classmethod
    def from_single_account(
        cls, *, state_root: str | Path, session_names: Sequence[str] | None = None,
        session_prefix: str = "portia-inkling", max_concurrent_sessions: int = MAX_CONCURRENT_COLAB_SESSIONS,
        gpu_tiers: Sequence[str] = DEFAULT_TUNNEL_GPU_TIERS, base_local_port: int = DEFAULT_TUNNEL_BASE_LOCAL_PORT,
        remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT, health_path: str = "/health",
        heartbeat_path: str | None = "/lease/heartbeat", heartbeat_interval_secs: float = 30.0,
        reuse_existing: bool = False, keep_warm: bool = False, teardown_on_error: bool = True,
        adc_credentials_path: str | Path | None = None, colab_bin: str | Path | None = None,
        base_env: Mapping[str, str] | None = None, runner: CommandRunner | None = None,
        ssh_bin: str = "ssh", popen_factory: Callable[..., Any] | None = None,
        control_tmp_dir: str | Path = "/tmp", ssh_control_runner: Callable[..., Any] | None = None,
        warn_logger: Callable[[str], None] | None = None,
    ) -> ColabTunnelPool:
        eff_names = tuple(session_names) if session_names is not None else tunnel_session_names(max_concurrent_sessions, prefix=session_prefix)
        slot = ColabAccountSlot(adc_credentials_path=adc_credentials_path, max_concurrent_sessions=len(eff_names), gpu_tiers=tuple(gpu_tiers), session_names=eff_names, high_mem=False)
        cavalry = ColabCavalryPool.from_single_account(
            slot, state_root=state_root, keep_warm=keep_warm, reuse_existing=reuse_existing,
            colab_bin=colab_bin, base_env={**DEFAULT_COLAB_ASSIGN_ENV, **dict(base_env or {})}, runner=runner,
        )
        return cls(
            cavalry, base_local_port=base_local_port, remote_port=remote_port, health_path=health_path,
            heartbeat_path=heartbeat_path, heartbeat_interval_secs=heartbeat_interval_secs, ssh_bin=ssh_bin,
            popen_factory=popen_factory, teardown_on_error=teardown_on_error, control_tmp_dir=control_tmp_dir,
            ssh_control_runner=ssh_control_runner, warn_logger=warn_logger,
        )

    @property
    def pool(self) -> ColabCavalryPool: return self._pool

    @property
    def leases(self) -> tuple[ColabWorkerLease, ...]: return self._pool.leases

    @property
    def endpoints(self) -> tuple[TunnelledWorkerEndpoint, ...]:
        with self._lock:
            return self._endpoints

    def local_port_for_index(self, index: int) -> int: return self.base_local_port + int(index)

    def register_outbox_drain_hook(self, hook: Callable[[], Any]) -> None:
        with self._lock:
            self._outbox_drain_hooks.append(hook)

    def _lease_control_socket(self, lease: Any) -> Path:
        ensure_fn = getattr(lease, "ensure_control_socket", None)
        return ensure_fn() if callable(ensure_fn) else ensure_control_socket_path(lease.session_name, base_tmp_dir=self.control_tmp_dir)

    def control_socket_for(self, session_name: str) -> Path:
        with self._lock:
            if (sock := self._control_sockets.get(session_name)) is None:
                lease = next((ln for ln in self.leases if ln.session_name == session_name), None)
                sock = self._lease_control_socket(lease) if lease is not None else ensure_control_socket_path(session_name, base_tmp_dir=self.control_tmp_dir)
                self._control_sockets[session_name] = sock
            return sock

    def _warn(self, message: str) -> None:
        (self._warn_logger(message) if self._warn_logger is not None else print(message, file=sys.stderr, flush=True))

    def _drain_outboxes(self) -> None:
        with self._lock:
            hooks = list(self._outbox_drain_hooks)
        for hook in hooks:
            try:
                hook()
            except Exception as exc:
                self._warn(f"[WARN] outbox drain hook failed: {exc}")
        for lease in self.leases:
            if callable(drain_fn := getattr(lease, "_run_outbox_drain_hooks", None)):
                drain_fn()

    def _close_control_sockets(self, sockets: Mapping[str, Path]) -> list[str]:
        by_name = {ln.session_name: ln for ln in self.leases}
        for sname, sock in sorted(dict(sockets).items()):
            lease = by_name.get(sname)
            if lease is not None and getattr(lease, "_control_socket", None) == sock:
                lease._control_socket = None
            if self._popen_factory is None or self._ssh_control_runner is not None:
                close_ssh_control_master(sock, ssh_bin=self.ssh_bin, env=lease.build_env() if lease else None, runner=self._ssh_control_runner)
        return sorted(dict(sockets))

    def _any_keep_warm(self) -> bool:
        return any(bool(getattr(ln, "keep_warm", False)) for ln in self.leases)

    def _ensure_atexit_registered(self) -> None:
        with self._lock:
            if self._atexit_cb is None:
                self._atexit_cb = (lambda: self.close_local_only()) if self._any_keep_warm() else (lambda: self.teardown(suppress_errors=True))  # noqa: E731
                atexit.register(self._atexit_cb)

    def _unregister_atexit(self) -> None:
        with self._lock:
            callback, self._atexit_cb = self._atexit_cb, None
        if callback is not None:
            try:
                atexit.unregister(callback)
            except Exception:
                pass

    def _active_assignments(self, lease: ColabWorkerLease) -> int | None:
        res = lease.run_colab("usage", timeout=_USAGE_TIMEOUT, check=False)
        return parse_active_assignments_count(f"{res.stdout or ''}\n{res.stderr or ''}")

    def _session_listing(self, lease: ColabWorkerLease) -> str:
        res = lease.run_colab("sessions", timeout=_SESSIONS_TIMEOUT, check=False)
        return f"{res.stdout or ''}\n{res.stderr or ''}"

    def reconcile_backend_assignments(
        self, *, expected_active: int, settle_timeout: float | None = None, poll_interval: float | None = None
    ) -> int:
        expected = max(0, int(expected_active))
        timeout = self.assign_settle_timeout_secs if settle_timeout is None else float(settle_timeout)
        interval = self.assign_settle_poll_secs if poll_interval is None else float(poll_interval)
        probe = self._pool.leases[0]
        if expected > 0:
            listing = self._session_listing(probe)
            for lease in self._pool.leases:
                if not lease.is_active and _listing_mentions(listing, lease.session_name):
                    lease.reuse_existing = True
        active = self._active_assignments(probe)
        if active is None or active <= expected:
            return expected if active is None else active
        if expected == 0:
            probe.run_colab("stop", "--all", timeout=_STOP_ALL_TIMEOUT, check=False)
        deadline = time.monotonic() + max(0.0, timeout)
        while active > expected and time.monotonic() < deadline:
            time.sleep(max(0.01, interval))
            if (polled := self._active_assignments(probe)) is not None:
                active = polled
        if active > expected:
            raise ColabTunnelError(
                f"Colab still holds Active assignments={active} after {timeout:.0f}s of `/tun/m/assign` settle "
                f"(expected <= {expected}); refusing to issue another `colab new`"
            )
        return active

    def _provision_sequential(
        self, lease: ColabWorkerLease, *, expected_active: int, timeout: float | None, attempts: int
    ) -> None:
        max_attempts = max(1, int(attempts))
        for attempt in range(max_attempts):
            try:
                lease.provision(timeout=timeout)
                return
            except ColabCavalryError as exc:
                if attempt + 1 >= max_attempts or not is_transient_assign_error(exc):
                    raise
                self.reconcile_backend_assignments(expected_active=expected_active)

    def _teardown_provisioned(self, provisioned: Sequence[ColabWorkerLease]) -> list[str]:
        stopped = [ln.session_name for ln in reversed(tuple(provisioned)) if ln.stop(force=True, suppress_errors=True)]
        try:
            self.reconcile_backend_assignments(expected_active=0)
            if self._active_assignments(self._pool.leases[0]) == 0:
                self._unregister_atexit()
        except ColabCavalryError:
            pass
        return stopped

    def provision_all(self, *, timeout: float | None = 300.0, attempts: int = 2) -> tuple[ColabWorkerLease, ...]:
        with self._lock:
            if self._provisioned:
                return self._pool.leases
            self._teardown_receipt = None
            self._ensure_atexit_registered()
            provisioned: list[ColabWorkerLease] = []
            try:
                for lease in self._pool.leases:
                    self._provision_sequential(lease, expected_active=len(provisioned), timeout=timeout, attempts=attempts)
                    provisioned.append(lease)
            except BaseException:
                self._teardown_provisioned(provisioned)
                raise
            self._pool._entered = self._provisioned = True
            return self._pool.leases

    def _for_each_lease(self, work: Callable[[ColabWorkerLease], None]) -> None:
        errors: list[Exception] = []
        with ThreadPoolExecutor(max_workers=max(1, len(self.leases))) as executor:
            for fut in as_completed([executor.submit(work, lease) for lease in self.leases]):
                try:
                    fut.result()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def hydrate_all(
        self, *, bundle_tarball: Path | str | None = None, wheelhouse_bundle: Path | str | None = None,
        binary_relay: BinaryRelayArtifact | None = None, remote_root: str = "/content/portia_wind_tunnel",
        timeout: float = 600.0,
    ) -> None:
        if bundle_tarball is None and wheelhouse_bundle is None and binary_relay is None:
            return
        root = str(remote_root).rstrip("/")
        wheelhouse_path = Path(wheelhouse_bundle).expanduser() if wheelhouse_bundle else None
        bundle_path = Path(bundle_tarball).expanduser() if bundle_tarball else None

        def _hydrate(lease: ColabWorkerLease) -> None:
            if binary_relay is not None:
                from .. import fleet as _fleet

                _fleet.hydrate_worker_from_binary_relay(lease, binary_relay, timeout=timeout)
            if bundle_path is not None:
                lease.ssh_argv(["mkdir", "-p", root], timeout=60.0)
                lease.ssh_stream_tar_extract(bundle_path, root, timeout=timeout)
                lease.ssh_argv(["env", "-C", root, "sha256sum", "-c", "SHA256SUMS"], timeout=120.0)
            if wheelhouse_path is not None:
                remote_zip = f"{root}/wheelhouse_overlay.zip"
                lease.upload(wheelhouse_path, remote_zip, timeout=timeout)
                lease.ssh_argv(
                    ["python3", f"{root}/scripts/gpu_wheelhouse_overlay.py", "restore", "--bundle", remote_zip,
                     "--dest-dir", f"{root}/py_overlay", "--verify-imports"], timeout=timeout,
                )

        self._for_each_lease(_hydrate)

    def start_remote_daemons(
        self, *, model_id: str, backend_name: str = "inkling", scale_tag: str = "gpu_worker",
        remote_root: str = "/content/portia_wind_tunnel", extra_worker_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None, timeout: float = 360.0,
    ) -> None:
        argv = build_remote_daemon_argv(
            backend_name=backend_name, scale_tag=scale_tag, model_id=model_id, remote_root=remote_root,
            extra_worker_args=extra_worker_args, extra_env=extra_env,
        )
        self._for_each_lease(lambda lease: lease.ssh_argv(argv, timeout=timeout))

    def _spawn_tunnel(self, argv: Sequence[str], lease: ColabWorkerLease) -> Any:
        return (self._popen_factory or subprocess.Popen)(
            list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=lease.build_env(), shell=False, start_new_session=True,
        )

    def _await_tunnel_ready(self, endpoint: TunnelledWorkerEndpoint, proc: Any, *, deadline: float, poll_interval: float) -> None:
        while probe_local_tunnel_health(endpoint.local_port, health_path=self.health_path) is None:
            if proc is not None and proc.poll() is not None:
                raise ColabTunnelError(f"OpenSSH tunnel for {endpoint.session_name!r} exited (rc={proc.returncode}) before {self.health_path} on 127.0.0.1:{endpoint.local_port} became ready")
            if time.monotonic() >= deadline:
                raise ColabTunnelError(f"Timed out waiting for {self.health_path} on 127.0.0.1:{endpoint.local_port} ({endpoint.session_name!r} OpenSSH `-L` forward)")
            time.sleep(max(0.01, float(poll_interval)))

    @staticmethod
    def _kill_tunnels(procs: Mapping[str, Any]) -> list[str]:
        for proc in dict(procs).values():
            _terminate_process(proc)
        return sorted(dict(procs))

    def open_tunnels(self, *, ready_timeout: float = 45.0, poll_interval: float = 0.25) -> tuple[TunnelledWorkerEndpoint, ...]:
        with self._lock:
            if self._teardown_receipt is not None:
                raise ColabTunnelError("Cannot open OpenSSH tunnels on an already torn-down ColabTunnelPool")
            stale_procs, self._tunnel_procs = dict(self._tunnel_procs), {}
            stale_socks, self._control_sockets = dict(self._control_sockets), {}
            if stale_procs:
                self._endpoints = ()
            self._ensure_atexit_registered()
        if stale_procs or stale_socks:
            self._stop_heartbeats()
            self._close_control_sockets(stale_socks)
            self._kill_tunnels(stale_procs)
        endpoints, procs, socks = [], {}, {}
        try:
            for index, lease in enumerate(self._pool.leases):
                local_port = self.local_port_for_index(index)
                sock = socks[lease.session_name] = self._lease_control_socket(lease)
                argv = build_ssh_tunnel_argv(lease, local_port=local_port, remote_port=self.remote_port, ssh_bin=self.ssh_bin, control_socket=sock)
                procs[lease.session_name] = self._spawn_tunnel(argv, lease)
                endpoints.append(TunnelledWorkerEndpoint(session_name=lease.session_name, local_port=local_port, remote_port=self.remote_port, allocated_gpu_tier=lease.allocated_gpu_tier or lease.candidate_gpu_tiers[0]))
            deadline = time.monotonic() + max(0.0, float(ready_timeout))
            for endpoint in endpoints:
                self._await_tunnel_ready(endpoint, procs[endpoint.session_name], deadline=deadline, poll_interval=float(poll_interval))
        except BaseException:
            self._close_control_sockets(socks)
            self._kill_tunnels(procs)
            raise
        with self._lock:
            displaced, self._tunnel_procs = dict(self._tunnel_procs), procs
            displaced_socks, self._control_sockets = dict(self._control_sockets), socks
            self._endpoints = tuple(endpoints)
        if displaced or displaced_socks:
            self._close_control_sockets(displaced_socks)
            self._kill_tunnels(displaced)
        self._start_heartbeats()
        return tuple(endpoints)

    def send_heartbeats_once(self, *, timeout: float = 5.0) -> dict[str, bool]:
        if self.heartbeat_path is None:
            return {}
        return {ep.session_name: post_tunnel_heartbeat(ep.local_port, heartbeat_path=self.heartbeat_path, timeout=timeout) for ep in self.endpoints}

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(max(0.05, self.heartbeat_interval_secs)):
            try:
                self.send_heartbeats_once()
            except Exception:
                pass

    def _start_heartbeats(self) -> None:
        if self.heartbeat_path is None or not self._endpoints:
            return
        with self._lock:
            if self._hb_thread is None:
                self._hb_stop.clear()
                self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="colab-tunnel-heartbeat", daemon=True)
                self._hb_thread.start()

    def _stop_heartbeats(self) -> None:
        with self._lock:
            self._hb_stop.set()
            thread, self._hb_thread = self._hb_thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_TERM_GRACE_SECS)

    def close_local_only(self, *, stop_cold_leases: bool = False) -> dict[str, Any]:
        with self._lock:
            procs, self._tunnel_procs = dict(self._tunnel_procs), {}
            socks, self._control_sockets = dict(self._control_sockets), {}
            self._endpoints = ()
        self._stop_heartbeats()
        closed_set, killed = set(self._close_control_sockets(socks)), self._kill_tunnels(procs)
        stopped = self._pool.stop_all(force=False, suppress_errors=True) if stop_cold_leases else []
        preserved: list[str] = []
        for ln in self.leases:
            if ln.session_name not in stopped:
                preserved.append(ln.session_name)
                if callable(close_mux := getattr(ln, "close_control_master", None)) and close_mux():
                    closed_set.add(ln.session_name)
                if callable(unreg := getattr(ln, "_unregister_atexit_guard", None)):
                    unreg()
        self._unregister_atexit()
        return {"terminated_tunnels": killed, "closed_control_sockets": sorted(closed_set), "preserved_sessions": preserved, "stopped_sessions": stopped}

    def teardown(self, *, force: bool = True, suppress_errors: bool = False, verify_zero_active: bool = True) -> dict[str, Any]:
        self._drain_outboxes()
        if not force and self._any_keep_warm():
            return self.close_local_only(stop_cold_leases=True)
        with self._lock:
            if self._teardown_receipt is not None:
                return dict(self._teardown_receipt)
            procs, self._tunnel_procs = dict(self._tunnel_procs), {}
            socks, self._control_sockets = dict(self._control_sockets), {}
            self._endpoints = ()
        self._stop_heartbeats()
        errors, closed_socks = [], self._close_control_sockets(socks)
        receipt: dict[str, Any] = {"hourly_rate": "0.00/hr", "terminated_tunnels": self._kill_tunnels(procs), "closed_control_sockets": closed_socks, "stopped_sessions": []}
        try:
            receipt["stopped_sessions"] = self._pool.stop_all(force=bool(force), suppress_errors=True)
        except Exception as exc:
            errors.append(f"stop_all failed: {exc}")
        probe, active = self._pool.leases[0], None
        try:
            active = self._active_assignments(probe)
            if verify_zero_active and active:
                active = self.reconcile_backend_assignments(expected_active=0)
            listing = self._session_listing(probe)
            receipt["remaining_sessions"] = [ln.session_name for ln in self._pool.leases if _listing_mentions(listing, ln.session_name)]
        except Exception as exc:
            errors.append(str(exc))
            receipt.setdefault("remaining_sessions", [])
        receipt["active_assignments"] = active
        receipt["zero_active_verified"] = None if not verify_zero_active else (active == 0)
        if verify_zero_active and active is None:
            errors.append("Colab usage output did not report Active assignments; `0.00/hr` teardown unverified")
        elif receipt["zero_active_verified"] is False:
            errors.append(f"Colab still reports Active assignments: {active}; `0.00/hr` teardown violated")
        errors = list(dict.fromkeys(errors))
        if errors and not suppress_errors:
            raise ColabTunnelError("; ".join(errors))
        if errors:
            receipt["errors"] = errors
        else:
            with self._lock:
                self._provisioned, self._teardown_receipt = False, dict(receipt)
            if receipt["zero_active_verified"] is True or not verify_zero_active:
                self._unregister_atexit()
        return receipt

    def teardown_all(self, *, suppress_errors: bool = False, verify_zero_active: bool = True) -> dict[str, Any]:
        return self.teardown(force=True, suppress_errors=suppress_errors, verify_zero_active=verify_zero_active)

    def __enter__(self) -> ColabTunnelPool:
        self.provision_all()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._drain_outboxes()
        if self._any_keep_warm() or (exc_type is not None and not self.teardown_on_error):
            local_rec = self.close_local_only(stop_cold_leases=(exc_type is None or self.teardown_on_error))
            if exc_type is not None:
                self._warn(f"[WARN] Host exception ({exc_type.__name__}: {exc}); preserving live Colab session_name={local_rec['preserved_sessions']} for inspection/reattach.")
            return False
        self.teardown(force=True, suppress_errors=(exc_type is not None))
        return False
