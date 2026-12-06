"""Sequential-provision, parallel-hydrated Colab SSH tunnel pool (`scripts.wsm_cavalry.fleet.tunnel`).

Operational laws enforced by `ColabTunnelPool`:
1. Never pass `--high-mem` (`high_mem=False` enforced fail-closed; standard 40 GB `A100` / `H100` / `L4` fallback).
2. Always inject `COLAB_CLI_ASSIGN_RETRIES=0` and `COLAB_CLI_REQUEST_TIMEOUT=90` unless explicitly overridden.
3. `provision_all()` provisions leases **strictly sequentially** (`gpu0` to completion first, *then* `gpu1`) because
   simultaneous `colab --auth=adc new` calls collide on `/tun/m/assign` and trigger `HTTP 503` on both.
4. Post-provision hydration (`gpu_wheelhouse_overlay.py restore` / script & binary bundles), remote `DaemonSupervisor`
   startup, and supervised OpenSSH `-N -L <local_port>:127.0.0.1:<remote_port>` tunnels run in parallel across leases.
5. Periodic `/lease/heartbeat` keepalives and guaranteed `0.00/hr` `finally:` / `atexit` teardown (`Active assignments: 0`).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import threading
from typing import Any

from .. import fleet as _pkg

DEFAULT_TUNNEL_GPU_TIERS: tuple[str, ...] = ("A100", "H100", "L4")
DEFAULT_TUNNEL_BASE_LOCAL_PORT: int = 18880
DEFAULT_TUNNEL_REMOTE_PORT: int = 18880
DEFAULT_COLAB_ASSIGN_ENV: dict[str, str] = {
    "COLAB_CLI_ASSIGN_RETRIES": "0",
    "COLAB_CLI_REQUEST_TIMEOUT": "90",
}

_ACTIVE_ASSIGNMENTS_RE = re.compile(r"Active\s+assignments\s*:\s*(\d+)", re.IGNORECASE)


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
        sname = str(self.session_name).strip()
        if not sname:
            raise ValueError("TunnelledWorkerEndpoint.session_name must be non-empty")
        lport = int(self.local_port)
        rport = int(self.remote_port)
        if not (1 <= lport <= 65535):
            raise ValueError(f"Invalid local_port {self.local_port!r}; expected 1..=65535")
        if not (1 <= rport <= 65535):
            raise ValueError(f"Invalid remote_port {self.remote_port!r}; expected 1..=65535")
        tier = _pkg.normalize_gpu_tier(self.allocated_gpu_tier)
        url = str(self.worker_url).strip() or f"http://127.0.0.1:{lport}"
        object.__setattr__(self, "session_name", sname)
        object.__setattr__(self, "local_port", lport)
        object.__setattr__(self, "remote_port", rport)
        object.__setattr__(self, "allocated_gpu_tier", tier)
        object.__setattr__(self, "worker_url", url)


def tunnel_session_names(
    count: int = _pkg.MAX_CONCURRENT_COLAB_SESSIONS,
    prefix: str = "portia-inkling",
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
    argv = lease.build_argv("ssh", "--proxy-mode", "-s", lease.session_name)
    return _pkg.shlex.join(argv)


def build_ssh_tunnel_argv(
    lease: _pkg.ColabWorkerLease,
    *,
    local_port: int,
    remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT,
    ssh_bin: str = "ssh",
) -> list[str]:
    """Construct `shell=False` OpenSSH local-forward argv (`-N -L <local_port>:127.0.0.1:<remote_port>`)."""
    proxy_cmd = build_ssh_proxy_command(lease)
    return [
        str(ssh_bin),
        "-N",
        "-L",
        f"{int(local_port)}:127.0.0.1:{int(remote_port)}",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "root@localhost",
    ]


def parse_active_assignments_count(usage_output: str) -> int | None:
    """Extract `Active assignments: <N>` from `colab --auth=adc usage` output when present."""
    match = _ACTIVE_ASSIGNMENTS_RE.search(usage_output or "")
    return int(match.group(1)) if match is not None else None


class ColabTunnelPool:
    """Wraps `ColabCavalryPool` (`<= 2` sessions) with sequential `/tun/m/assign` provisioning,
    parallel hydration/daemon/OpenSSH `-L` tunnel startup, `/lease/heartbeat` keepalives, and `0.00/hr` teardown.
    """

    def __init__(
        self,
        pool: _pkg.ColabCavalryPool,
        *,
        base_local_port: int = DEFAULT_TUNNEL_BASE_LOCAL_PORT,
        remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT,
        health_path: str = "/health",
        heartbeat_path: str | None = "/lease/heartbeat",
        heartbeat_interval_secs: float = 30.0,
        assign_settle_timeout_secs: float = 75.0,
        assign_settle_poll_secs: float = 5.0,
        ssh_bin: str = "ssh",
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        for lease in pool.leases:
            if lease.high_mem:
                raise ValueError(
                    f"ColabTunnelPool forbids high_mem=True on session {lease.session_name!r}; "
                    "use standard 40 GB A100/H100 or 22.5 GiB L4 shapes"
                )
            merged_env = dict(DEFAULT_COLAB_ASSIGN_ENV)
            if lease.base_env is not None:
                merged_env.update(lease.base_env)
            lease.base_env = merged_env

        pool._provision_parallelism = 1
        self._pool = pool
        self.base_local_port = int(base_local_port)
        self.remote_port = int(remote_port)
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

    @classmethod
    def from_single_account(
        cls,
        *,
        state_root: str | Path,
        session_names: Sequence[str] | None = None,
        session_prefix: str = "portia-inkling",
        max_concurrent_sessions: int = _pkg.MAX_CONCURRENT_COLAB_SESSIONS,
        gpu_tiers: Sequence[str] = DEFAULT_TUNNEL_GPU_TIERS,
        base_local_port: int = DEFAULT_TUNNEL_BASE_LOCAL_PORT,
        remote_port: int = DEFAULT_TUNNEL_REMOTE_PORT,
        health_path: str = "/health",
        heartbeat_path: str | None = "/lease/heartbeat",
        heartbeat_interval_secs: float = 30.0,
        reuse_existing: bool = False,
        keep_warm: bool = False,
        adc_credentials_path: str | Path | None = None,
        colab_bin: str | Path | None = None,
        base_env: Mapping[str, str] | None = None,
        runner: _pkg.CommandRunner | None = None,
        ssh_bin: str = "ssh",
        popen_factory: Callable[..., Any] | None = None,
    ) -> ColabTunnelPool:
        eff_names = (
            tuple(session_names)
            if session_names is not None
            else tunnel_session_names(max_concurrent_sessions, prefix=session_prefix)
        )
        eff_env = dict(DEFAULT_COLAB_ASSIGN_ENV)
        if base_env is not None:
            eff_env.update(base_env)
        slot = _pkg.ColabAccountSlot(
            adc_credentials_path=adc_credentials_path,
            max_concurrent_sessions=len(eff_names),
            gpu_tiers=tuple(gpu_tiers),
            session_names=eff_names,
            high_mem=False,
        )
        cavalry_pool = _pkg.ColabCavalryPool.from_single_account(
            slot,
            state_root=state_root,
            keep_warm=keep_warm,
            reuse_existing=reuse_existing,
            colab_bin=colab_bin,
            base_env=eff_env,
            runner=runner,
        )
        return cls(
            cavalry_pool,
            base_local_port=base_local_port,
            remote_port=remote_port,
            health_path=health_path,
            heartbeat_path=heartbeat_path,
            heartbeat_interval_secs=heartbeat_interval_secs,
            ssh_bin=ssh_bin,
            popen_factory=popen_factory,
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

    def reconcile_backend_assignments(
        self,
        *,
        expected_active: int,
        settle_timeout: float | None = None,
        poll_interval: float | None = None,
    ) -> int:
        """@scaffold (Brick 2): Query `colab --auth=adc usage` / `sessions` and wait or stop transient
        server-side `/tun/m/assign` reservations (`Active assignments > expected_active`) before retrying `new`.
        """
        raise NotImplementedError("@scaffold: implement reconcile_backend_assignments in Brick 2")

    def provision_all(self, *, timeout: float | None = 300.0) -> tuple[_pkg.ColabWorkerLease, ...]:
        """@scaffold (Brick 2): Provision `gpu0` to completion FIRST, then `gpu1` sequentially."""
        raise NotImplementedError("@scaffold: implement sequential provision_all in Brick 2")

    def hydrate_all(
        self,
        *,
        bundle_tarball: Path | str | None = None,
        wheelhouse_bundle: Path | str | None = None,
        binary_relay: _pkg.BinaryRelayArtifact | None = None,
        remote_root: str = "/content/portia_wind_tunnel",
        timeout: float = 600.0,
    ) -> None:
        """@scaffold (Brick 2): Run parallel bundle/wheelhouse/relay hydration across provisioned leases."""
        raise NotImplementedError("@scaffold: implement parallel hydrate_all in Brick 2")

    def start_remote_daemons(
        self,
        *,
        model_id: str,
        backend_name: str = "inkling",
        scale_tag: str = "gpu_worker",
        remote_root: str = "/content/portia_wind_tunnel",
        extra_worker_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
        timeout: float = 360.0,
    ) -> None:
        """@scaffold (Brick 2): Start remote `DaemonSupervisor` workers in parallel across leases."""
        raise NotImplementedError("@scaffold: implement parallel start_remote_daemons in Brick 2")

    def open_tunnels(
        self,
        *,
        ready_timeout: float = 45.0,
        poll_interval: float = 0.25,
    ) -> tuple[TunnelledWorkerEndpoint, ...]:
        """@scaffold (Brick 2): Open parallel supervised OpenSSH `-L` tunnels, probe `/health`, & start heartbeats."""
        raise NotImplementedError("@scaffold: implement parallel open_tunnels in Brick 2")

    def send_heartbeats_once(self, *, timeout: float = 5.0) -> dict[str, bool]:
        """@scaffold (Brick 2): POST `heartbeat_path` across active `endpoints`."""
        raise NotImplementedError("@scaffold: implement send_heartbeats_once in Brick 2")

    def teardown(
        self,
        *,
        suppress_errors: bool = False,
        verify_zero_active: bool = True,
    ) -> dict[str, Any]:
        """@scaffold (Brick 2): Stop heartbeats, terminate SSH tunnels, stop Colab leases, & verify `0.00/hr`."""
        raise NotImplementedError("@scaffold: implement 0.00/hr teardown in Brick 2")

    def __enter__(self) -> ColabTunnelPool:
        self.provision_all()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.teardown(suppress_errors=(exc_type is not None))
        return False
