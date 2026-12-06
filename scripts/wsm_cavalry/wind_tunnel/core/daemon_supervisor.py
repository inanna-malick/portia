"""Layer 1a resident HTTP worker supervision (`WorkerBackendSpec` across Qwen & Inkling) and VRAM management."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ... import wind_tunnel as _pkg


class DaemonSupervisionError(RuntimeError):
    """Raised when resident HTTP daemon startup, health verification, or teardown fails."""


@dataclass(frozen=True)
class WorkerBackendSpec:
    """Frozen specification for a resident Portia HTTP worker backend (`Qwen` or `Inkling`)."""

    name: str
    worker_script: str
    min_free_vram_mib: int
    health_path: str = "/health"
    heartbeat_path: str | None = "/lease/heartbeat"
    default_env: Mapping[str, str] = field(default_factory=dict)
    default_extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        bname, script = str(self.name).strip(), str(self.worker_script).strip()
        if not bname or not script:
            raise ValueError("WorkerBackendSpec requires non-empty name and worker_script")
        if _pkg.Path(script).name != script:
            raise ValueError(f"WorkerBackendSpec.worker_script must be a basename, got {script!r}")
        if int(self.min_free_vram_mib) < 0:
            raise ValueError(f"min_free_vram_mib must be >= 0, got {self.min_free_vram_mib!r}")
        hpath = str(self.health_path).strip() or "/health"
        hb_raw = str(self.heartbeat_path).strip() if self.heartbeat_path is not None else ""
        hb_path = (hb_raw if hb_raw.startswith("/") else "/" + hb_raw) if hb_raw else None
        object.__setattr__(self, "name", bname)
        object.__setattr__(self, "worker_script", script)
        object.__setattr__(self, "min_free_vram_mib", int(self.min_free_vram_mib))
        object.__setattr__(self, "health_path", hpath if hpath.startswith("/") else "/" + hpath)
        object.__setattr__(self, "heartbeat_path", hb_path)
        object.__setattr__(self, "default_env", MappingProxyType({str(k): str(v) for k, v in (self.default_env or {}).items()}))
        object.__setattr__(self, "default_extra_args", tuple(str(a) for a in self.default_extra_args))


QWEN_HTTP_BACKEND = WorkerBackendSpec(
    name="qwen_http",
    worker_script="portia_qwen_http_worker.py",
    min_free_vram_mib=12288,
    health_path="/health",
    heartbeat_path="/lease/heartbeat",
    default_env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
)

# `MmapLazyCompressedExperts` keeps `26.4B Inkling-2-Mini` compressed at `14.59 GiB` (`0.0` BF16 bit-drift),
# so `18432 MiB` (`18 GiB`) fits cleanly on `22.5 GiB` Colab `L4` as well as `40 GB` `A100` / `H100`.
INKLING_HTTP_BACKEND = WorkerBackendSpec(
    name="inkling_http",
    worker_script="portia_inkling_stdio_worker.py",
    min_free_vram_mib=18432,
    health_path="/health",
    heartbeat_path="/lease/heartbeat",
    default_env={
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PORTIA_PIN_COMPRESSED_GPU": "1",
        "PORTIA_EXPERT_GPU_CACHE_MB": "4096",
    },
)

WORKER_BACKENDS: Mapping[str, WorkerBackendSpec] = MappingProxyType(
    {
        "qwen": QWEN_HTTP_BACKEND,
        "qwen_http": QWEN_HTTP_BACKEND,
        "inkling": INKLING_HTTP_BACKEND,
        "inkling_http": INKLING_HTTP_BACKEND,
    }
)


def verify_worker_proc_cmdline(
    pid: int, port: int, *, proc_root: Path | None = None, backend: WorkerBackendSpec = QWEN_HTTP_BACKEND
) -> bool:
    """Verify `/proc/<pid>/cmdline` NUL-separated argv belongs to `backend.worker_script` on `port`."""
    try:
        pid_int, port_int = int(pid), int(port)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0 or port_int <= 0:
        return False
    try:
        raw = ((proc_root or _pkg.Path("/proc")) / str(pid_int) / "cmdline").read_bytes()
    except OSError:
        return False
    if not raw:
        return False
    port_bytes = str(port_int).encode("ascii")
    padded = raw + b"\x00"
    if (b"--http-port\x00" + port_bytes + b"\x00") not in padded and (b"--http-port=" + port_bytes + b"\x00") not in padded:
        return False
    tokens = [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00") if tok]
    return any(_pkg.Path(tok).name == backend.worker_script for tok in tokens)


def _proc_matches_model_path(
    pid: int, port: int, expected_model: str, *, proc_root: Path | None = None, backend: WorkerBackendSpec = QWEN_HTTP_BACKEND
) -> bool:
    kw: dict[str, Any] = {"proc_root": proc_root}
    if backend != QWEN_HTTP_BACKEND:
        kw["backend"] = backend
    if not _pkg.verify_worker_proc_cmdline(pid, port, **kw):
        return False
    try:
        raw = ((proc_root or _pkg.Path("/proc")) / str(int(pid)) / "cmdline").read_bytes() + b"\x00"
    except OSError:
        return False
    enc = expected_model.encode("utf-8")
    return any(p in raw for p in (b"--model-path\x00" + enc + b"\x00", b"--model-path=" + enc + b"\x00", b"--model\x00" + enc + b"\x00", b"--model=" + enc + b"\x00"))


def probe_daemon_health(
    port: int, *, host: str = "127.0.0.1", health_path: str = "/health", timeout: float = 1.5
) -> dict[str, Any] | None:
    """Query `http://<host>:<port><health_path>` and return its JSON payload, or `None` when unreachable."""
    path_seg = health_path if health_path.startswith("/") else f"/{health_path}"
    try:
        with _pkg.urllib.request.urlopen(f"http://{host}:{int(port)}{path_seg}", timeout=timeout) as resp:
            payload = _pkg.json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def post_daemon_heartbeat(
    port: int, *, host: str = "127.0.0.1", heartbeat_path: str = "/lease/heartbeat", timeout: float = 3.0
) -> bool:
    """POST `{}` to `http://<host>:<port><heartbeat_path>`; `True` when the worker lease is refreshed.

    Both resident workers (`portia_qwen_http_worker.py`, `portia_inkling_stdio_worker.py`) answer
    `POST /lease/heartbeat` with `{"status": "ok", ...}`, clearing an idle-only soft-drain. A `GET /health`
    never extends the lease, so long preflights must keep heartbeating.
    """
    path_seg = heartbeat_path if heartbeat_path.startswith("/") else f"/{heartbeat_path}"
    try:
        request = _pkg.urllib.request.Request(
            f"http://{host}:{int(port)}{path_seg}",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _pkg.urllib.request.urlopen(request, timeout=timeout) as resp:
            code = getattr(resp, "status", None)
            if isinstance(code, int) and not 200 <= code <= 299:
                return False
            payload = _pkg.json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    return payload.get("status") == "ok" or bool(payload)


def query_free_vram_mib(*, nvidia_smi_bin: str = "nvidia-smi", timeout: float = 15.0) -> int:
    """Read free GPU VRAM in MiB via `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`."""
    proc = _pkg.subprocess.run(
        [nvidia_smi_bin, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        stdin=_pkg.subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=False, shell=False,
    )
    if proc.returncode != 0:
        raise DaemonSupervisionError(f"nvidia-smi failed (rc={proc.returncode}): {(proc.stderr or proc.stdout or '').strip()}")
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise DaemonSupervisionError("nvidia-smi returned empty memory.free output")
    return int(float(lines[0].split(",")[0].strip()))


class DaemonSupervisor:
    """Manages resident Portia HTTP worker processes (`WorkerBackendSpec`) with owned `Popen` handles & `/proc` checks."""

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        backend: WorkerBackendSpec = QWEN_HTTP_BACKEND,
        scripts_dir: Path | str | None = None,
        pythonpath: str | None = None,
        host: str = "127.0.0.1",
        port_map: Mapping[str, int] | None = None,
        proc_root: Path | None = None,
    ) -> None:
        self.workspace_root = _pkg.Path(workspace_root)
        self.backend = backend
        self.scripts_dir = _pkg.Path(scripts_dir) if scripts_dir is not None else self.workspace_root / "scripts"
        self.pythonpath = pythonpath if pythonpath is not None else f"{self.workspace_root / 'py_overlay'}:{self.scripts_dir}"
        self.host = host
        self.port_map: dict[str, int] = dict(port_map or _pkg.HTTP_DAEMON_PORTS)
        self.proc_root = proc_root or _pkg.Path("/proc")
        self._owned_procs: dict[int, Any] = {}
        self._owned_models: dict[int, str] = {}

    def port_for_scale(self, scale_tag: str) -> int:
        if scale_tag not in self.port_map:
            raise DaemonSupervisionError(f"No HTTP daemon port configured for scale {scale_tag!r}; known={sorted(self.port_map)}")
        return int(self.port_map[scale_tag])

    def daemon_url(self, scale_tag: str) -> str:
        return f"http://{self.host}:{self.port_for_scale(scale_tag)}"

    @staticmethod
    def _is_health_ready(health: Mapping[str, Any] | None) -> bool:
        if not isinstance(health, Mapping) or health.get("status") != "ok":
            return False
        if "executable_ready" in health and not health.get("executable_ready"):
            return False
        raw_pid = health.get("worker_pid")
        return isinstance(raw_pid, int) and raw_pid > 0

    def _probe_health(self, port: int) -> dict[str, Any] | None:
        if self.backend.health_path != "/health":
            return _pkg.probe_daemon_health(port, host=self.host, health_path=self.backend.health_path)
        return _pkg.probe_daemon_health(port, host=self.host)

    def _verify_cmdline(self, pid: int, port: int) -> bool:
        if self.backend != QWEN_HTTP_BACKEND:
            return _pkg.verify_worker_proc_cmdline(pid, port, proc_root=self.proc_root, backend=self.backend)
        return _pkg.verify_worker_proc_cmdline(pid, port, proc_root=self.proc_root)

    def send_heartbeat(self, scale_tag: str, *, timeout: float = 3.0) -> bool:
        """Refresh the `scale_tag` worker lease via `self.backend.heartbeat_path` (`True` when no lease is used)."""
        if not self.backend.heartbeat_path:
            return True
        return _pkg.post_daemon_heartbeat(
            self.port_for_scale(scale_tag), host=self.host, heartbeat_path=self.backend.heartbeat_path, timeout=timeout
        )

    def stop_port(self, port: int, *, wait_timeout: float = 15.0) -> bool:
        """Stop an owned `Popen` handle or a `/proc/<pid>/cmdline`-verified warm worker on `port`."""
        port_int = int(port)
        self._owned_models.pop(port_int, None)
        owned = self._owned_procs.pop(port_int, None)
        if owned is not None:
            if owned.poll() is None:
                owned.terminate()
                try:
                    owned.wait(timeout=wait_timeout)
                except _pkg.subprocess.TimeoutExpired:
                    owned.kill()
                    owned.wait(timeout=5.0)
            return True

        health = self._probe_health(port_int)
        if health is None:
            return False
        raw_pid = health.get("worker_pid")
        if not isinstance(raw_pid, int) or raw_pid <= 0:
            raise DaemonSupervisionError(f"HTTP daemon on port {port_int} reported invalid worker_pid={raw_pid!r}")
        if not self._verify_cmdline(raw_pid, port_int):
            raise DaemonSupervisionError(f"Refusing to terminate PID {raw_pid} on port {port_int}: /proc/{raw_pid}/cmdline mismatch")
        try:
            _pkg.os.kill(raw_pid, _pkg.signal.SIGTERM)
        except ProcessLookupError:
            return True

        deadline = _pkg.time.monotonic() + wait_timeout
        while _pkg.time.monotonic() < deadline:
            if not (self.proc_root / str(raw_pid)).exists() or self._probe_health(port_int) is None:
                return True
            _pkg.time.sleep(0.2)
        return True

    def stop_all(self, ports: Sequence[int] | None = None) -> list[int]:
        target_ports = [int(p) for p in ports] if ports is not None else sorted(set(self.port_map.values()) | set(self._owned_procs.keys()))
        return [port for port in target_ports if self.stop_port(port)]

    def drain_for_scale(self, scale_tag: str, *, target_port: int | None = None) -> list[int]:
        port = int(target_port) if target_port is not None else self.port_for_scale(scale_tag)
        free_mib = _pkg.query_free_vram_mib()
        drained: list[int] = []
        if self.backend != QWEN_HTTP_BACKEND:
            # Non-Qwen backends (`INKLING_HTTP_BACKEND`) gate on their own compressed-weights budget, so
            # `21000 MiB` free on a `22.5 GiB` Colab `L4` never drains co-resident ports.
            if free_mib < self.backend.min_free_vram_mib:
                drained.extend(cp for cp in sorted(set(self.port_map.values())) if cp != port and self.stop_port(cp))
            return drained
        if scale_tag == "4b_post" and free_mib < _pkg.MIN_FREE_VRAM_MIB_FOR_4B:
            drained.extend(cp for cp in sorted(set(self.port_map.values())) if cp != port and self.stop_port(cp))
        elif scale_tag in ("08b_post", "2b_post") and free_mib < _pkg.MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B:
            port_4b = self.port_map.get("4b_post")
            if port_4b is not None and port_4b != port and self.stop_port(port_4b):
                drained.append(port_4b)
        return drained

    def drain_for_compile_or_xray(self, *, min_free_mib: int | None = None) -> list[int]:
        threshold = int(min_free_mib if min_free_mib is not None else _pkg.MIN_FREE_VRAM_MIB_FOR_COMPILE)
        return [] if _pkg.query_free_vram_mib() >= threshold else self.stop_all()

    def ensure_daemon(
        self,
        scale_tag: str,
        model_id: str,
        *,
        eff_model: str | None = None,
        has_custom_path: bool = False,
        allow_wind_tunnel: bool = True,
        extra_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
        startup_timeout: float = 240.0,
        poll_interval: float = 0.5,
    ) -> str:
        """Ensure a healthy resident HTTP worker (`self.backend`) is serving `scale_tag` on `127.0.0.1:<port>`."""
        port = self.port_for_scale(scale_tag)
        effective_model = eff_model if eff_model is not None else model_id

        existing = self._probe_health(port)
        if self._is_health_ready(existing):
            if not has_custom_path and self.backend == QWEN_HTTP_BACKEND:
                return f"http://{self.host}:{port}"
            assert existing is not None
            owned = self._owned_procs.get(port)
            if (
                owned is not None and owned.poll() is None and self._owned_models.get(port) == str(effective_model)
            ) or _proc_matches_model_path(
                int(existing["worker_pid"]), port, str(effective_model), proc_root=self.proc_root, backend=self.backend
            ):
                return f"http://{self.host}:{port}"
            self.stop_port(port)
        elif port in self._owned_procs:
            self.stop_port(port)

        self.drain_for_scale(scale_tag, target_port=port)
        blob_dir = self.workspace_root / "daemon_blobs" / scale_tag
        log_path = self.workspace_root / "logs" / f"http_daemon_{scale_tag}.log"
        blob_dir.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        env = dict(_pkg.os.environ)
        for k, v in self.backend.default_env.items():
            env.setdefault(k, v)
        env["PORTIA_SCRIPTS_DIR"] = str(self.scripts_dir)
        env["PYTHONPATH"] = self.pythonpath
        if allow_wind_tunnel:
            env["PORTIA_ALLOW_WIND_TUNNEL"] = "1"
        if extra_env:
            env.update({str(k): str(v) for k, v in extra_env.items()})

        cmd: list[str] = [
            _pkg.sys.executable, "-u", str(self.scripts_dir / self.backend.worker_script),
            "--model-path", str(effective_model), "--http-host", "127.0.0.1",
            "--http-port", str(port), "--blob-dir", str(blob_dir),
            *(["--model-family", str(model_id)] if has_custom_path else []),
            *self.backend.default_extra_args, *(str(a) for a in extra_args),
        ]
        with log_path.open("a", encoding="utf-8") as lf:
            proc = _pkg.subprocess.Popen(
                cmd, stdin=_pkg.subprocess.DEVNULL, stdout=lf, stderr=_pkg.subprocess.STDOUT,
                start_new_session=True, close_fds=True, env=env, shell=False,
            )
        self._owned_procs[port] = proc
        self._owned_models[port] = str(effective_model)

        deadline = _pkg.time.monotonic() + startup_timeout
        while _pkg.time.monotonic() < deadline:
            if proc.poll() is not None:
                self._owned_procs.pop(port, None)
                self._owned_models.pop(port, None)
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise DaemonSupervisionError(f"HTTP daemon {scale_tag} exited early (rc={proc.returncode}):\n{tail}")
            if self._is_health_ready(self._probe_health(port)):
                return f"http://{self.host}:{port}"
            _pkg.time.sleep(poll_interval)

        self.stop_port(port)
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise DaemonSupervisionError(f"Timed out waiting for HTTP daemon on 127.0.0.1:{port}:\n{tail}")

    def status_snapshot(self) -> dict[str, Any]:
        try:
            free_mib: int | None = _pkg.query_free_vram_mib()
        except DaemonSupervisionError:
            free_mib = None
        daemons = {f"{tag}@:{port}": (self._probe_health(port) or "stopped") for tag, port in sorted(self.port_map.items())}
        return {"backend": self.backend.name, "free_vram_mib": free_mib, "daemons": daemons}
