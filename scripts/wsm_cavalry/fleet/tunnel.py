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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import threading
from typing import Any
import urllib.request

from .. import fleet as _pkg

DEFAULT_TUNNEL_GPU_TIERS: tuple[str, ...] = ("A100", "H100", "L4")
DEFAULT_TUNNEL_BASE_LOCAL_PORT: int = 18880
DEFAULT_TUNNEL_REMOTE_PORT: int = 18880
DEFAULT_COLAB_ASSIGN_ENV: dict[str, str] = {
    "COLAB_CLI_ASSIGN_RETRIES": "0",
    "COLAB_CLI_REQUEST_TIMEOUT": "90",
}

_ACTIVE_ASSIGNMENTS_RE = re.compile(r"Active\s+assignments\s*:\s*(\d+)", re.IGNORECASE)
_USAGE_TIMEOUT, _SESSIONS_TIMEOUT, _STOP_ALL_TIMEOUT, _TERM_GRACE_SECS = 60.0, 60.0, 120.0, 5.0
# `/tun/m/assign` collisions surface as `HTTP 503`, an unnamed server-side reservation, or a CLI timeout.
_TRANSIENT_ASSIGN_MARKERS = ("503", "service unavailable", "tun/m/assign", "too many requests", "timed out", "timeout")

class ColabTunnelError(_pkg.ColabCavalryError):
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
            ("allocated_gpu_tier", _pkg.normalize_gpu_tier(self.allocated_gpu_tier)),
            ("worker_url", str(self.worker_url).strip() or f"http://127.0.0.1:{lport}"),
        ):
            object.__setattr__(self, name, value)

def tunnel_session_names(
    count: int = _pkg.MAX_CONCURRENT_COLAB_SESSIONS, prefix: str = "portia-inkling"
) -> tuple[str, ...]:
    """Generate canonical `<prefix>-gpu0`, `<prefix>-gpu1` session names (`1 <= count <= 2`)."""
    n = int(count)
    if not 1 <= n <= _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
        raise _pkg.SingleAccountPolicyError(
            f"tunnel_session_names count must lie in 1..={_pkg.MAX_CONCURRENT_COLAB_SESSIONS}, got {n}"
        )
    stem = str(prefix).strip().rstrip("-")
    if not stem:
        raise ValueError("tunnel_session_names prefix must be non-empty")
    return tuple(f"{stem}-gpu{idx}" for idx in range(n))

def build_ssh_proxy_command(lease: _pkg.ColabWorkerLease) -> str:
    """Render the `colab --auth=<mode> [--config <cfg>] ssh --proxy-mode -s <session>` ProxyCommand string."""
    return _pkg.shlex.join(lease.build_argv("ssh", "--proxy-mode", "-s", lease.session_name))

def build_ssh_tunnel_argv(
    lease: _pkg.ColabWorkerLease, *, local_port: int,
    remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT, ssh_bin: str = "ssh",
) -> list[str]:
    """Construct `shell=False` OpenSSH local-forward argv (`-N -L <local_port>:127.0.0.1:<remote_port>`)."""
    return [
        str(ssh_bin), "-N", "-L", f"{int(local_port)}:127.0.0.1:{int(remote_port)}",
        "-o", "ExitOnForwardFailure=yes", "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        "-o", f"ProxyCommand={build_ssh_proxy_command(lease)}", "root@localhost",
    ]

def parse_active_assignments_count(usage_output: str) -> int | None:
    """Extract `Active assignments: <N>` from `colab --auth=adc usage` output when present."""
    match = _ACTIVE_ASSIGNMENTS_RE.search(usage_output or "")
    return int(match.group(1)) if match is not None else None

def _listing_mentions(listing_text: str, session_name: str) -> bool:
    """True when a `colab sessions` listing mentions `session_name` (live server-side runtime)."""
    name = str(session_name).strip()
    return bool(name) and name in (listing_text or "")

def is_transient_assign_error(exc: BaseException) -> bool:
    """True when `exc` (or any per-tier `ColabProvisionError` cause) looks like a `/tun/m/assign` collision."""
    parts = [str(exc), str(getattr(exc, "stderr", "")), str(getattr(exc, "stdout", ""))]
    for tier_err in (getattr(exc, "tier_errors", None) or {}).values():
        parts.extend([str(tier_err), str(getattr(tier_err, "stderr", "")), str(getattr(tier_err, "stdout", ""))])
    return any(marker in " ".join(parts).lower() for marker in _TRANSIENT_ASSIGN_MARKERS)

def _http_json(url: str, *, data: bytes | None = None, timeout: float) -> dict[str, Any] | None:
    """`GET`/`POST`-JSON one forwarded loopback URL; `None` on any transport or decode failure."""
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = _pkg.json.loads(resp.read().decode("utf-8") or "{}")
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None

def _forward_url(local_port: int, path: str, host: str = "127.0.0.1") -> str:
    return f"http://{host}:{int(local_port)}{path if path.startswith('/') else '/' + path}"

def _terminate_process(proc: Any) -> None:
    """`SIGTERM` then `SIGKILL` one OpenSSH tunnel `Popen` (idempotent, never raises)."""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=_TERM_GRACE_SECS)
            except BaseException:
                pass
            if proc.poll() is None:
                proc.kill()
    except BaseException:
        pass

def probe_local_tunnel_health(
    local_port: int, *, host: str = "127.0.0.1", health_path: str = "/health", timeout: float = 1.5
) -> dict[str, Any] | None:
    """GET `/health` through the OpenSSH `-L` forward; `None` while the tunnel is not serving yet."""
    return _http_json(_forward_url(local_port, health_path, host), timeout=timeout)

def post_tunnel_heartbeat(
    local_port: int, *, host: str = "127.0.0.1", heartbeat_path: str = "/lease/heartbeat", timeout: float = 3.0
) -> bool:
    """`POST` JSON `{}` to the forwarded `/lease/heartbeat` keepalive; `False` on any transport/JSON error."""
    return bool(_http_json(_forward_url(local_port, heartbeat_path, host), data=b"{}", timeout=timeout))

def build_remote_daemon_argv(
    *, backend_name: str = "inkling", scale_tag: str = "gpu_worker", model_id: str = "",
    remote_root: str = "/content/portia_wind_tunnel",
    extra_worker_args: Sequence[str] = (), extra_env: Mapping[str, str] | None = None,
) -> list[str]:
    """Build the remote `wsm_cavalry.wind_tunnel daemons start --backend <b> --local` argv (`shell=False`)."""
    root = str(remote_root).rstrip("/") or "/content/portia_wind_tunnel"
    tag = str(scale_tag).strip() or "gpu_worker"
    wrapper = ["env", f"PYTHONPATH={root}/py_overlay:{root}/scripts", f"PORTIA_SCRIPTS_DIR={root}/scripts"]
    if not extra_worker_args and not extra_env:
        return wrapper + [
            "python3", "-u", "-m", "wsm_cavalry.wind_tunnel", "daemons", "start",
            "--backend", str(backend_name), "--local", "--workspace-root", root, "--models", tag,
        ]
    snippet = (
        "from wsm_cavalry.wind_tunnel.core import WORKER_BACKENDS, DaemonSupervisor\n"
        f"sup = DaemonSupervisor({root!r}, backend=WORKER_BACKENDS[{str(backend_name)!r}])\n"
        f"print(sup.ensure_daemon({tag!r}, {str(model_id)!r}, "
        f"extra_args={[str(a) for a in extra_worker_args]!r}, extra_env={dict(extra_env or {})!r}))\n"
    )
    return wrapper + ["python3", "-u", "-c", snippet]

class ColabTunnelPool:
    """Wraps `ColabCavalryPool` (`<= 2` sessions): sequential `/tun/m/assign` provisioning, parallel hydration /
    daemon / OpenSSH `-L` tunnel startup, `/lease/heartbeat` keepalives, and `0.00/hr` teardown."""

    def __init__(
        self, pool: _pkg.ColabCavalryPool, *, base_local_port: int = DEFAULT_TUNNEL_BASE_LOCAL_PORT,
        remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT, health_path: str = "/health",
        heartbeat_path: str | None = "/lease/heartbeat", heartbeat_interval_secs: float = 30.0,
        assign_settle_timeout_secs: float = 75.0, assign_settle_poll_secs: float = 5.0, ssh_bin: str = "ssh",
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        for lease in pool.leases:
            if lease.high_mem:
                raise ValueError(
                    f"ColabTunnelPool forbids high_mem=True on session {lease.session_name!r}; "
                    "use standard 40 GB A100/H100 or 22.5 GiB L4 shapes"
                )
            lease.base_env = {**DEFAULT_COLAB_ASSIGN_ENV, **dict(lease.base_env or {})}
        pool._provision_parallelism = 1
        self._pool, self.base_local_port, self.remote_port = pool, int(base_local_port), int(remote_port)
        self.health_path = str(health_path) or "/health"
        self.heartbeat_path = str(heartbeat_path) if heartbeat_path else None
        self.heartbeat_interval_secs = float(heartbeat_interval_secs)
        self.assign_settle_timeout_secs = float(assign_settle_timeout_secs)
        self.assign_settle_poll_secs = float(assign_settle_poll_secs)
        self.ssh_bin = str(ssh_bin)
        self._popen_factory = popen_factory
        self._lock = threading.RLock()
        self._tunnel_procs: dict[str, Any] = {}
        self._endpoints: tuple[TunnelledWorkerEndpoint, ...] = ()
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._atexit_cb: Callable[[], None] | None = None
        self._provisioned = False
        self._teardown_receipt: dict[str, Any] | None = None

    @classmethod
    def from_single_account(
        cls, *, state_root: str | Path, session_names: Sequence[str] | None = None,
        session_prefix: str = "portia-inkling", max_concurrent_sessions: int = _pkg.MAX_CONCURRENT_COLAB_SESSIONS,
        gpu_tiers: Sequence[str] = DEFAULT_TUNNEL_GPU_TIERS, base_local_port: int = DEFAULT_TUNNEL_BASE_LOCAL_PORT,
        remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT, health_path: str = "/health",
        heartbeat_path: str | None = "/lease/heartbeat", heartbeat_interval_secs: float = 30.0,
        reuse_existing: bool = False, keep_warm: bool = False, adc_credentials_path: str | Path | None = None,
        colab_bin: str | Path | None = None, base_env: Mapping[str, str] | None = None,
        runner: _pkg.CommandRunner | None = None, ssh_bin: str = "ssh",
        popen_factory: Callable[..., Any] | None = None,
    ) -> ColabTunnelPool:
        eff_names = tuple(session_names) if session_names is not None else tunnel_session_names(
            max_concurrent_sessions, prefix=session_prefix
        )
        slot = _pkg.ColabAccountSlot(
            adc_credentials_path=adc_credentials_path, max_concurrent_sessions=len(eff_names),
            gpu_tiers=tuple(gpu_tiers), session_names=eff_names, high_mem=False,
        )
        return cls(
            _pkg.ColabCavalryPool.from_single_account(
                slot, state_root=state_root, keep_warm=keep_warm, reuse_existing=reuse_existing,
                colab_bin=colab_bin, base_env={**DEFAULT_COLAB_ASSIGN_ENV, **dict(base_env or {})}, runner=runner,
            ),
            base_local_port=base_local_port, remote_port=remote_port, health_path=health_path,
            heartbeat_path=heartbeat_path, heartbeat_interval_secs=heartbeat_interval_secs,
            ssh_bin=ssh_bin, popen_factory=popen_factory,
        )

    @property
    def pool(self) -> _pkg.ColabCavalryPool:
        return self._pool

    @property
    def leases(self) -> tuple[_pkg.ColabWorkerLease, ...]:
        return self._pool.leases

    @property
    def endpoints(self) -> tuple[TunnelledWorkerEndpoint, ...]:
        with self._lock:
            return self._endpoints

    def local_port_for_index(self, index: int) -> int:
        return self.base_local_port + int(index)

    def _active_assignments(self, lease: _pkg.ColabWorkerLease) -> int | None:
        res = lease.run_colab("usage", timeout=_USAGE_TIMEOUT, check=False)
        return parse_active_assignments_count(f"{res.stdout or ''}\n{res.stderr or ''}")

    def _session_listing(self, lease: _pkg.ColabWorkerLease) -> str:
        res = lease.run_colab("sessions", timeout=_SESSIONS_TIMEOUT, check=False)
        return f"{res.stdout or ''}\n{res.stderr or ''}"

    def reconcile_backend_assignments(
        self, *, expected_active: int, settle_timeout: float | None = None, poll_interval: float | None = None
    ) -> int:
        """Settle transient `/tun/m/assign` collisions (`HTTP 503` / timeout) before retrying `colab new`.

        Google can hold an *unnamed* reservation invisible in local `sessions.json` (`Active assignments >
        expected_active` in `colab --auth=adc usage`) for ~30-60s. Named sessions that did land are adopted; at
        `expected_active == 0` the account is flushed with the CLI-supported `colab stop --all`, otherwise `usage` is
        polled until it settles. Returns the observed `Active assignments` count (`expected_active` when unparseable).
        """
        expected = max(0, int(expected_active))
        timeout = self.assign_settle_timeout_secs if settle_timeout is None else float(settle_timeout)
        interval = self.assign_settle_poll_secs if poll_interval is None else float(poll_interval)
        probe = self._pool.leases[0]
        if expected > 0:
            listing = self._session_listing(probe)
            for lease in self._pool.leases:
                if not lease.is_active and _listing_mentions(listing, lease.session_name):
                    # The reservation DID land server-side under our name: adopt it instead of a second `new`.
                    lease.reuse_existing = True
        active = self._active_assignments(probe)
        if active is None or active <= expected:
            return expected if active is None else active
        if expected == 0:
            # `colab stop --all` is the CLI-supported flush for unnamed ghost reservations (`colab stop --help`).
            probe.run_colab("stop", "--all", timeout=_STOP_ALL_TIMEOUT, check=False)
        deadline = _pkg.time.monotonic() + max(0.0, timeout)
        while active > expected:
            if _pkg.time.monotonic() >= deadline:
                break
            _pkg.time.sleep(max(0.01, interval))
            polled = self._active_assignments(probe)
            active = active if polled is None else polled
        if active > expected:
            raise ColabTunnelError(
                f"Colab still holds Active assignments={active} after {timeout:.0f}s of `/tun/m/assign` settle "
                f"(expected <= {expected}); refusing to issue another `colab new`"
            )
        return active

    def _provision_sequential(
        self, lease: _pkg.ColabWorkerLease, *, expected_active: int, timeout: float | None, attempts: int
    ) -> None:
        max_attempts = max(1, int(attempts))
        for attempt in range(max_attempts):
            try:
                lease.provision(timeout=timeout)
                return
            except _pkg.ColabCavalryError as exc:
                if attempt + 1 >= max_attempts or not is_transient_assign_error(exc):
                    raise
                self.reconcile_backend_assignments(expected_active=expected_active)

    def _teardown_provisioned(self, provisioned: Sequence[_pkg.ColabWorkerLease]) -> list[str]:
        stopped = [ln.session_name for ln in reversed(tuple(provisioned)) if ln.stop(force=True, suppress_errors=True)]
        try:
            self.reconcile_backend_assignments(expected_active=0)
        except _pkg.ColabCavalryError:
            pass
        return stopped

    def provision_all(self, *, timeout: float | None = 300.0, attempts: int = 2) -> tuple[_pkg.ColabWorkerLease, ...]:
        """Provision `gpu0` to completion FIRST, then `gpu1` (`0` concurrent `colab new` calls); collisions are
        reconciled before retrying `new`, and any failure immediately tears already-provisioned leases down.
        """
        with self._lock:
            if self._provisioned:
                return self._pool.leases
            provisioned: list[_pkg.ColabWorkerLease] = []
            try:
                for lease in self._pool.leases:
                    self._provision_sequential(
                        lease, expected_active=len(provisioned), timeout=timeout, attempts=attempts
                    )
                    provisioned.append(lease)
            except BaseException:
                self._teardown_provisioned(provisioned)
                raise
            self._pool._entered = self._provisioned = True
            return self._pool.leases

    def _for_each_lease(self, work: Callable[[_pkg.ColabWorkerLease], None]) -> None:
        """Fan `work` out across every lease in parallel; re-raise the first failure after joining all."""
        errors: list[BaseException] = []
        with _pkg.ThreadPoolExecutor(max_workers=max(1, len(self.leases))) as executor:
            futures = [executor.submit(work, lease) for lease in self.leases]
            for fut in _pkg.as_completed(futures):
                try:
                    fut.result()
                except BaseException as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def hydrate_all(
        self, *, bundle_tarball: Path | str | None = None, wheelhouse_bundle: Path | str | None = None,
        binary_relay: _pkg.BinaryRelayArtifact | None = None, remote_root: str = "/content/portia_wind_tunnel",
        timeout: float = 600.0,
    ) -> None:
        """Run bundle tarball / `gpu_wheelhouse_overlay.py restore` / binary relay hydration in parallel."""
        if bundle_tarball is None and wheelhouse_bundle is None and binary_relay is None:
            return
        root = str(remote_root).rstrip("/")
        wheelhouse_bundle = _pkg.Path(wheelhouse_bundle).expanduser() if wheelhouse_bundle else None
        bundle_tarball = _pkg.Path(bundle_tarball).expanduser() if bundle_tarball else None

        def _hydrate(lease: _pkg.ColabWorkerLease) -> None:
            if binary_relay is not None:
                _pkg.hydrate_worker_from_binary_relay(lease, binary_relay, timeout=timeout)
            if bundle_tarball is not None:
                lease.ssh_argv(["mkdir", "-p", root], timeout=60.0)
                lease.ssh_stream_tar_extract(bundle_tarball, root, timeout=timeout)
                lease.ssh_argv(["env", "-C", root, "sha256sum", "-c", "SHA256SUMS"], timeout=120.0)
            if wheelhouse_bundle is not None:
                remote_zip = f"{root}/wheelhouse_overlay.zip"
                lease.upload(wheelhouse_bundle, remote_zip, timeout=timeout)
                lease.ssh_argv(
                    ["python3", f"{root}/scripts/gpu_wheelhouse_overlay.py", "restore", "--bundle", remote_zip,
                     "--dest-dir", f"{root}/py_overlay", "--verify-imports"],
                    timeout=timeout,
                )

        self._for_each_lease(_hydrate)

    def start_remote_daemons(
        self, *, model_id: str, backend_name: str = "inkling", scale_tag: str = "gpu_worker",
        remote_root: str = "/content/portia_wind_tunnel", extra_worker_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None, timeout: float = 360.0,
    ) -> None:
        """Start remote `DaemonSupervisor` workers (`daemons start --backend <b> --local`) in parallel."""
        argv = build_remote_daemon_argv(
            backend_name=backend_name, scale_tag=scale_tag, model_id=model_id, remote_root=remote_root,
            extra_worker_args=extra_worker_args, extra_env=extra_env,
        )
        self._for_each_lease(lambda lease: lease.ssh_argv(argv, timeout=timeout))

    def _spawn_tunnel(self, argv: Sequence[str], lease: _pkg.ColabWorkerLease) -> Any:
        factory = self._popen_factory or _pkg.subprocess.Popen
        return factory(
            list(argv), stdin=_pkg.subprocess.DEVNULL, stdout=_pkg.subprocess.DEVNULL,
            stderr=_pkg.subprocess.DEVNULL, env=lease.build_env(), shell=False, start_new_session=True,
        )

    def _await_tunnel_ready(
        self, endpoint: TunnelledWorkerEndpoint, proc: Any, *, deadline: float, poll_interval: float
    ) -> None:
        while probe_local_tunnel_health(endpoint.local_port, health_path=self.health_path) is None:
            if proc is not None and proc.poll() is not None:
                raise ColabTunnelError(
                    f"OpenSSH tunnel for {endpoint.session_name!r} exited (rc={proc.returncode}) before "
                    f"{self.health_path} on 127.0.0.1:{endpoint.local_port} became ready"
                )
            if _pkg.time.monotonic() >= deadline:
                raise ColabTunnelError(
                    f"Timed out waiting for {self.health_path} on 127.0.0.1:{endpoint.local_port} "
                    f"({endpoint.session_name!r} OpenSSH `-L` forward)"
                )
            _pkg.time.sleep(max(0.01, float(poll_interval)))

    @staticmethod
    def _kill_tunnels(procs: Mapping[str, Any]) -> list[str]:
        for proc in dict(procs).values():
            _terminate_process(proc)
        return sorted(dict(procs))

    def open_tunnels(
        self, *, ready_timeout: float = 45.0, poll_interval: float = 0.25
    ) -> tuple[TunnelledWorkerEndpoint, ...]:
        """Spawn every OpenSSH `-N -L` tunnel concurrently, await `/health` per local port, start keepalives."""
        endpoints: list[TunnelledWorkerEndpoint] = []
        procs: dict[str, Any] = {}
        try:
            for index, lease in enumerate(self._pool.leases):
                local_port = self.local_port_for_index(index)
                argv = build_ssh_tunnel_argv(
                    lease, local_port=local_port, remote_port=self.remote_port, ssh_bin=self.ssh_bin
                )
                procs[lease.session_name] = self._spawn_tunnel(argv, lease)
                endpoints.append(
                    TunnelledWorkerEndpoint(
                        session_name=lease.session_name, local_port=local_port, remote_port=self.remote_port,
                        allocated_gpu_tier=lease.allocated_gpu_tier or lease.candidate_gpu_tiers[0],
                    )
                )
            deadline = _pkg.time.monotonic() + max(0.0, float(ready_timeout))
            for endpoint in endpoints:
                self._await_tunnel_ready(
                    endpoint, procs[endpoint.session_name], deadline=deadline, poll_interval=float(poll_interval)
                )
        except BaseException:
            self._kill_tunnels(procs)
            raise
        with self._lock:
            self._tunnel_procs = procs
            self._endpoints = tuple(endpoints)
        self._start_heartbeats()
        return tuple(endpoints)

    def send_heartbeats_once(self, *, timeout: float = 5.0) -> dict[str, bool]:
        """`POST /lease/heartbeat` once across all live forwarded endpoints (`False` per dead tunnel)."""
        if self.heartbeat_path is None:
            return {}
        return {
            endpoint.session_name: post_tunnel_heartbeat(
                endpoint.local_port, heartbeat_path=self.heartbeat_path, timeout=timeout
            )
            for endpoint in self.endpoints
        }

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(max(0.05, self.heartbeat_interval_secs)):
            try:
                self.send_heartbeats_once()
            except BaseException:
                pass

    def _start_heartbeats(self) -> None:
        if self.heartbeat_path is None or not self._endpoints:
            return
        with self._lock:
            if self._hb_thread is not None:
                return
            self._hb_stop.clear()
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="colab-tunnel-heartbeat", daemon=True)
            self._hb_thread.start()
            if self._atexit_cb is None:
                self._atexit_cb = lambda: self.teardown(suppress_errors=True)  # noqa: E731 - atexit trampoline
                _pkg.atexit.register(self._atexit_cb)

    def _stop_heartbeats(self) -> None:
        with self._lock:
            self._hb_stop.set()
            thread, self._hb_thread = self._hb_thread, None
            callback, self._atexit_cb = self._atexit_cb, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_TERM_GRACE_SECS)
        if callback is not None:
            try:
                _pkg.atexit.unregister(callback)
            except BaseException:
                pass

    def teardown(self, *, suppress_errors: bool = False, verify_zero_active: bool = True) -> dict[str, Any]:
        """Stop heartbeats, terminate SSH tunnels, `stop_all(force=True)`, and verify `Active assignments: 0`."""
        with self._lock:
            if self._teardown_receipt is not None:
                return dict(self._teardown_receipt)
            procs, self._tunnel_procs = dict(self._tunnel_procs), {}
            self._endpoints = ()
        self._stop_heartbeats()
        errors: list[str] = []
        receipt: dict[str, Any] = {
            "hourly_rate": "0.00/hr", "terminated_tunnels": self._kill_tunnels(procs), "stopped_sessions": [],
        }
        try:
            receipt["stopped_sessions"] = self._pool.stop_all(force=True, suppress_errors=True)
        except BaseException as exc:
            errors.append(f"stop_all failed: {exc}")
        probe, active = self._pool.leases[0], None
        try:
            active = self._active_assignments(probe)
            if verify_zero_active and active:
                active = self.reconcile_backend_assignments(expected_active=0)
            listing = self._session_listing(probe)
            receipt["remaining_sessions"] = [
                ln.session_name for ln in self._pool.leases if _listing_mentions(listing, ln.session_name)
            ]
        except BaseException as exc:
            errors.append(str(exc))
            receipt.setdefault("remaining_sessions", [])
        receipt["active_assignments"] = active
        receipt["zero_active_verified"] = None if not verify_zero_active or active is None else active == 0
        if receipt["zero_active_verified"] is False:
            errors.append(f"Colab still reports Active assignments: {active}; `0.00/hr` teardown violated")
        errors = list(dict.fromkeys(errors))
        if errors and not suppress_errors:
            raise ColabTunnelError("; ".join(errors))
        if errors:
            receipt["errors"] = errors
        with self._lock:
            self._teardown_receipt = dict(receipt)
        return receipt

    def __enter__(self) -> ColabTunnelPool:
        self.provision_all()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.teardown(suppress_errors=(exc_type is not None))
        return False
