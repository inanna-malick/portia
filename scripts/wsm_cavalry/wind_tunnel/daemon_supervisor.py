"""Layer 1a resident Qwen HTTP worker supervision and VRAM budget management on a GPU host."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import wind_tunnel as _pkg


class DaemonSupervisionError(RuntimeError):
    """Raised when resident HTTP daemon startup, health verification, or teardown fails."""


def verify_worker_proc_cmdline(pid: int, port: int, *, proc_root: Path | None = None) -> bool:
    """Verify `/proc/<pid>/cmdline` NUL-separated argv belongs to `portia_qwen_http_worker.py` on `port`."""
    try:
        pid_int = int(pid)
        port_int = int(port)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0 or port_int <= 0:
        return False

    cmdline_path = (proc_root or _pkg.Path("/proc")) / str(pid_int) / "cmdline"
    try:
        raw = cmdline_path.read_bytes()
    except OSError:
        return False
    if not raw:
        return False

    port_bytes = str(port_int).encode("ascii")
    has_port_pair = (b"--http-port\x00" + port_bytes + b"\x00") in (raw + b"\x00") or (
        b"--http-port=" + port_bytes + b"\x00"
    ) in (raw + b"\x00")
    if not has_port_pair:
        return False

    tokens = [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00") if tok]
    has_worker_script = any(_pkg.Path(tok).name == "portia_qwen_http_worker.py" for tok in tokens)
    return has_worker_script


def _proc_matches_model_path(pid: int, port: int, expected_model: str, *, proc_root: Path | None = None) -> bool:
    if not _pkg.verify_worker_proc_cmdline(pid, port, proc_root=proc_root):
        return False
    try:
        raw = ((proc_root or _pkg.Path("/proc")) / str(int(pid)) / "cmdline").read_bytes() + b"\x00"
    except OSError:
        return False
    enc = expected_model.encode("utf-8")
    return (b"--model-path\x00" + enc + b"\x00") in raw or (b"--model-path=" + enc + b"\x00") in raw


def probe_daemon_health(
    port: int,
    *,
    host: str = "127.0.0.1",
    timeout: float = 1.5,
) -> dict[str, Any] | None:
    """Query `http://<host>:<port>/health` and return its JSON payload, or `None` when unreachable."""
    url = f"http://{host}:{int(port)}/health"
    try:
        with _pkg.urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = _pkg.json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def query_free_vram_mib(*, nvidia_smi_bin: str = "nvidia-smi", timeout: float = 15.0) -> int:
    """Read free GPU VRAM in MiB via `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`."""
    argv = [
        nvidia_smi_bin,
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ]
    proc = _pkg.subprocess.run(
        argv,
        stdin=_pkg.subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        shell=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise DaemonSupervisionError(f"nvidia-smi failed (rc={proc.returncode}): {detail}")
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise DaemonSupervisionError("nvidia-smi returned empty memory.free output")
    first_cell = lines[0].split(",")[0].strip()
    return int(float(first_cell))


class DaemonSupervisor:
    """Manages co-resident `portia_qwen_http_worker.py` processes with owned `Popen` handles and `/proc` checks."""

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        scripts_dir: Path | str | None = None,
        pythonpath: str | None = None,
        host: str = "127.0.0.1",
        port_map: Mapping[str, int] | None = None,
        proc_root: Path | None = None,
    ) -> None:
        self.workspace_root = _pkg.Path(workspace_root)
        self.scripts_dir = (
            _pkg.Path(scripts_dir) if scripts_dir is not None else self.workspace_root / "scripts"
        )
        if pythonpath is not None:
            self.pythonpath = pythonpath
        else:
            overlay = self.workspace_root / "py_overlay"
            self.pythonpath = f"{overlay}:{self.scripts_dir}"
        self.host = host
        self.port_map: dict[str, int] = dict(port_map or _pkg.HTTP_DAEMON_PORTS)
        self.proc_root = proc_root or _pkg.Path("/proc")
        self._owned_procs: dict[int, Any] = {}
        self._owned_models: dict[int, str] = {}

    def port_for_scale(self, scale_tag: str) -> int:
        if scale_tag not in self.port_map:
            raise DaemonSupervisionError(
                f"No HTTP daemon port configured for scale {scale_tag!r}; known={sorted(self.port_map)}"
            )
        return int(self.port_map[scale_tag])

    def daemon_url(self, scale_tag: str) -> str:
        return f"http://{self.host}:{self.port_for_scale(scale_tag)}"

    @staticmethod
    def _is_health_ready(health: Mapping[str, Any] | None) -> bool:
        if not isinstance(health, Mapping):
            return False
        if health.get("status") != "ok" or not health.get("executable_ready"):
            return False
        raw_pid = health.get("worker_pid")
        return isinstance(raw_pid, int) and raw_pid > 0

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

        health = _pkg.probe_daemon_health(port_int, host=self.host)
        if health is None:
            return False
        raw_pid = health.get("worker_pid")
        if not isinstance(raw_pid, int) or raw_pid <= 0:
            raise DaemonSupervisionError(
                f"HTTP daemon on port {port_int} reported invalid worker_pid={raw_pid!r}"
            )
        if not _pkg.verify_worker_proc_cmdline(raw_pid, port_int, proc_root=self.proc_root):
            raise DaemonSupervisionError(
                f"Refusing to terminate PID {raw_pid} on port {port_int}: /proc/{raw_pid}/cmdline mismatch"
            )
        try:
            _pkg.os.kill(raw_pid, _pkg.signal.SIGTERM)
        except ProcessLookupError:
            return True

        deadline = _pkg.time.monotonic() + wait_timeout
        while _pkg.time.monotonic() < deadline:
            if not (self.proc_root / str(raw_pid)).exists():
                return True
            if _pkg.probe_daemon_health(port_int, host=self.host) is None:
                return True
            _pkg.time.sleep(0.2)
        return True

    def stop_all(self, ports: Sequence[int] | None = None) -> list[int]:
        """Stop owned and warm daemons across `ports` (defaulting to all configured ports)."""
        target_ports = (
            [int(p) for p in ports]
            if ports is not None
            else sorted(set(self.port_map.values()) | set(self._owned_procs.keys()))
        )
        stopped: list[int] = []
        for port in target_ports:
            if self.stop_port(port):
                stopped.append(port)
        return stopped

    def drain_for_scale(self, scale_tag: str, *, target_port: int | None = None) -> list[int]:
        """Drain sibling daemons when free VRAM falls below the threshold for `scale_tag`."""
        port = int(target_port) if target_port is not None else self.port_for_scale(scale_tag)
        free_mib = _pkg.query_free_vram_mib()
        drained: list[int] = []
        if scale_tag == "4b_post" and free_mib < _pkg.MIN_FREE_VRAM_MIB_FOR_4B:
            for cand_port in sorted(set(self.port_map.values())):
                if cand_port != port and self.stop_port(cand_port):
                    drained.append(cand_port)
        elif scale_tag in ("08b_post", "2b_post") and free_mib < _pkg.MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B:
            port_4b = self.port_map.get("4b_post")
            if port_4b is not None and port_4b != port and self.stop_port(port_4b):
                drained.append(port_4b)
        return drained

    def drain_for_compile_or_xray(
        self,
        *,
        min_free_mib: int | None = None,
    ) -> list[int]:
        """Drain resident daemons when free VRAM is below `14336 MiB` before CUDA fit or `branch-xray`."""
        threshold = int(min_free_mib if min_free_mib is not None else _pkg.MIN_FREE_VRAM_MIB_FOR_COMPILE)
        free_mib = _pkg.query_free_vram_mib()
        if free_mib >= threshold:
            return []
        return self.stop_all()

    def ensure_daemon(
        self,
        scale_tag: str,
        model_id: str,
        *,
        eff_model: str | None = None,
        has_custom_path: bool = False,
        allow_wind_tunnel: bool = True,
        startup_timeout: float = 240.0,
        poll_interval: float = 0.5,
    ) -> str:
        """Ensure a healthy resident HTTP worker is serving `scale_tag` on `127.0.0.1:<port>`."""
        port = self.port_for_scale(scale_tag)
        effective_model = eff_model if eff_model is not None else model_id

        existing = _pkg.probe_daemon_health(port, host=self.host)
        if self._is_health_ready(existing):
            if not has_custom_path:
                return f"http://{self.host}:{port}"
            assert existing is not None
            owned = self._owned_procs.get(port)
            if (
                owned is not None
                and owned.poll() is None
                and self._owned_models.get(port) == str(effective_model)
            ) or _proc_matches_model_path(
                int(existing["worker_pid"]), port, str(effective_model), proc_root=self.proc_root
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
        env["PORTIA_SCRIPTS_DIR"] = str(self.scripts_dir)
        env["PYTHONPATH"] = self.pythonpath
        if allow_wind_tunnel:
            env["PORTIA_ALLOW_WIND_TUNNEL"] = "1"

        cmd: list[str] = [
            _pkg.sys.executable,
            "-u",
            str(self.scripts_dir / "portia_qwen_http_worker.py"),
            "--model-path",
            str(effective_model),
            "--http-host",
            "127.0.0.1",
            "--http-port",
            str(port),
            "--blob-dir",
            str(blob_dir),
        ]
        if has_custom_path:
            cmd.extend(["--model-family", str(model_id)])

        with log_path.open("a", encoding="utf-8") as lf:
            proc = _pkg.subprocess.Popen(
                cmd,
                stdin=_pkg.subprocess.DEVNULL,
                stdout=lf,
                stderr=_pkg.subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                env=env,
                shell=False,
            )
        self._owned_procs[port] = proc
        self._owned_models[port] = str(effective_model)

        deadline = _pkg.time.monotonic() + startup_timeout
        while _pkg.time.monotonic() < deadline:
            if proc.poll() is not None:
                self._owned_procs.pop(port, None)
                self._owned_models.pop(port, None)
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise DaemonSupervisionError(
                    f"HTTP daemon {scale_tag} exited early (rc={proc.returncode}):\n{tail}"
                )
            health = _pkg.probe_daemon_health(port, host=self.host)
            if self._is_health_ready(health):
                return f"http://{self.host}:{port}"
            _pkg.time.sleep(poll_interval)

        self.stop_port(port)
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise DaemonSupervisionError(
            f"Timed out waiting for HTTP daemon on 127.0.0.1:{port}:\n{tail}"
        )

    def status_snapshot(self) -> dict[str, Any]:
        """Collect current VRAM and per-port health status."""
        try:
            free_mib: int | None = _pkg.query_free_vram_mib()
        except DaemonSupervisionError:
            free_mib = None
        daemons: dict[str, Any] = {}
        for tag, port in sorted(self.port_map.items()):
            health = _pkg.probe_daemon_health(port, host=self.host)
            daemons[f"{tag}@:{port}"] = health if health is not None else "stopped"
        return {"free_vram_mib": free_mib, "daemons": daemons}
