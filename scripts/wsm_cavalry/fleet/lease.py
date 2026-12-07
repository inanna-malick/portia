"""Account configuration and the lifecycle of a single Colab worker lease."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import sys
import threading
from typing import Any

from .. import fleet as _pkg


@dataclass(frozen=True)
class ColabAccountSlot:
    """Single-account Colab slot configuration (`max_concurrent_sessions <= 2`, e.g. `wsm-l4` + `wsm-l4-2`)."""

    account_id: str = "default"
    auth_mode: str = "adc"
    adc_credentials_path: Path | str | None = None
    config_state_dir: Path | str | None = None
    max_concurrent_sessions: int = _pkg.MAX_CONCURRENT_COLAB_SESSIONS
    gpu_tiers: tuple[str, ...] = ("L4",)
    session_prefix: str = "wsm-l4"
    session_names: tuple[str, ...] | None = None
    warm_sessions: tuple[str, ...] = ()
    high_mem: bool = False

    def __post_init__(self) -> None:
        if not str(self.account_id).strip():
            raise ValueError("ColabAccountSlot.account_id must be non-empty")
        object.__setattr__(self, "auth_mode", _pkg.normalize_auth_mode(self.auth_mode))
        n_conc = int(self.max_concurrent_sessions)
        if not 1 <= n_conc <= _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
            raise _pkg.SingleAccountPolicyError(
                f"ColabAccountSlot.max_concurrent_sessions must be in 1..={_pkg.MAX_CONCURRENT_COLAB_SESSIONS}, got {n_conc}"
            )
        object.__setattr__(self, "max_concurrent_sessions", n_conc)
        if not self.gpu_tiers:
            raise ValueError("ColabAccountSlot.gpu_tiers must contain at least one GPU tier")
        object.__setattr__(self, "gpu_tiers", tuple(_pkg.normalize_gpu_tier(t) for t in self.gpu_tiers))
        if self.session_names is not None:
            names = tuple(str(s).strip() for s in self.session_names if str(s).strip())
            if not 1 <= len(names) <= _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
                raise _pkg.SingleAccountPolicyError(
                    f"session_names length ({len(names)}) exceeds MAX_CONCURRENT_COLAB_SESSIONS ({_pkg.MAX_CONCURRENT_COLAB_SESSIONS})"
                )
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate session names in ColabAccountSlot: {names!r}")
            object.__setattr__(self, "session_names", names)
            object.__setattr__(self, "max_concurrent_sessions", len(names))
        object.__setattr__(
            self,
            "warm_sessions",
            tuple(str(s).strip() for s in self.warm_sessions if str(s).strip()),
        )

    def resolved_session_names(self) -> tuple[str, ...]:
        if self.session_names is not None:
            return self.session_names
        return _pkg.default_session_names(self.max_concurrent_sessions, self.session_prefix)


@dataclass
class ColabWorkerLease:
    """Isolated handle to one Colab GPU runtime session (`ContextManager` + `atexit` fail-safe)."""

    session_name: str
    gpu_tier: str = "L4"
    auth_mode: str = "adc"
    adc_credentials_path: Path | str | None = None
    config_state_path: Path | str | None = None
    gpu_fallback_tiers: Sequence[str] | None = None
    account_id: str = "default"
    keep_warm: bool = False
    teardown_on_error: bool = True
    reuse_existing: bool = False
    high_mem: bool = False
    colab_bin: Path | str | None = None
    ca_bundle_path: Path = _pkg.NIXOS_CA_BUNDLE
    base_env: Mapping[str, str] | None = None
    runner: _pkg.CommandRunner | None = None
    ssh_stream_threshold_bytes: int = _pkg.SSH_STREAM_THRESHOLD_BYTES
    ssh_max_retries_on_429: int = 3
    ssh_retry_backoff_seconds: float = 1.0
    use_control_master: bool = False
    control_tmp_dir: Path | str = "/tmp"
    ssh_bin: str = "ssh"
    ssh_control_runner: Callable[..., Any] | None = field(default=None, repr=False, compare=False)
    warn_logger: Callable[[str], None] | None = field(default=None, repr=False, compare=False)

    allocated_gpu_tier: str | None = field(default=None, init=False)
    _control_socket: Path | None = field(default=None, init=False, repr=False)
    _outbox_drain_hooks: list[Callable[[], Any]] = field(default_factory=list, init=False, repr=False)
    _active: bool = field(default=False, init=False, repr=False)
    _stopped: bool = field(default=False, init=False, repr=False)
    _atexit_registered: bool = field(default=False, init=False, repr=False)
    _atexit_cb: Callable[[], None] | None = field(default=None, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        sname = str(self.session_name).strip()
        if not sname:
            raise ValueError("ColabWorkerLease.session_name must be non-empty")
        self.session_name = sname
        self.gpu_tier = _pkg.normalize_gpu_tier(self.gpu_tier)
        self.auth_mode = _pkg.normalize_auth_mode(self.auth_mode)
        self.account_id = str(self.account_id).strip() or "default"
        if self.gpu_fallback_tiers is not None:
            tiers = tuple(_pkg.normalize_gpu_tier(t) for t in self.gpu_fallback_tiers)
            if not tiers:
                raise ValueError("gpu_fallback_tiers must not be empty when specified")
            self.gpu_fallback_tiers = tiers
        if self.config_state_path is not None:
            cfg_str = str(self.config_state_path).strip()
            if not cfg_str:
                raise ValueError("config_state_path must not be empty when specified")
            self.config_state_path = _pkg.Path(cfg_str).expanduser().resolve()
        if self.adc_credentials_path is not None:
            adc_str = str(self.adc_credentials_path).strip()
            if not adc_str:
                raise ValueError("adc_credentials_path must not be empty when specified")
            self.adc_credentials_path = _pkg.Path(adc_str).expanduser().resolve()

    @property
    def candidate_gpu_tiers(self) -> tuple[str, ...]:
        if self.gpu_fallback_tiers is not None:
            return tuple(self.gpu_fallback_tiers)
        return (self.gpu_tier,)

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active and not self._stopped

    def build_env(self, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
        return _pkg.build_colab_subprocess_env(
            base_env=self.base_env,
            adc_credentials_path=self.adc_credentials_path,
            ca_bundle_path=self.ca_bundle_path,
            extra_env=extra_env,
        )

    def build_argv(self, subcommand: str, *args: str) -> list[str]:
        """Build `colab [GLOBAL_FLAGS] <subcommand> ...` keeping global flags strictly before `subcommand`."""
        colab_exe = str(_pkg.resolve_colab_binary(self.colab_bin))
        argv: list[str] = [colab_exe, "--auth", self.auth_mode]
        if self.config_state_path is not None:
            _pkg.Path(self.config_state_path).parent.mkdir(parents=True, exist_ok=True)
            argv.extend(["--config", str(self.config_state_path)])
        argv.append(subcommand)
        argv.extend(str(a) for a in args)
        return argv

    def run_colab(
        self,
        subcommand: str,
        *args: str,
        timeout: float | None = None,
        extra_env: Mapping[str, str] | None = None,
        stdin_file: Path | None = None,
        stdout_file: Path | None = None,
        check: bool = True,
    ) -> _pkg.CommandResult:
        argv = self.build_argv(subcommand, *args)
        env = self.build_env(extra_env=extra_env)
        exec_fn = self.runner or _pkg._default_subprocess_runner
        cfg_lock = _pkg._get_config_lock(
            _pkg.Path(self.config_state_path) if self.config_state_path is not None else None
        )
        if subcommand in ("new", "stop", "sessions", "restart-kernel"):
            with cfg_lock:
                res = _pkg._invoke_runner(
                    exec_fn,
                    argv,
                    env,
                    timeout,
                    stdin_file=stdin_file,
                    stdout_file=stdout_file,
                )
        else:
            res = _pkg._invoke_runner(
                exec_fn,
                argv,
                env,
                timeout,
                stdin_file=stdin_file,
                stdout_file=stdout_file,
            )
        if check and res.returncode != 0:
            raise _pkg.ColabCommandError(
                argv,
                res.returncode,
                res.stdout,
                res.stderr,
                session_name=self.session_name,
            )
        return res

    def _register_atexit_guard(self) -> None:
        with self._lock:
            if self.keep_warm or self._atexit_registered:
                return

            def _cleanup() -> None:
                try:
                    self.stop(suppress_errors=True)
                except Exception:
                    pass

            self._atexit_cb = _cleanup
            _pkg.atexit.register(_cleanup)
            self._atexit_registered = True

    def _unregister_atexit_guard(self) -> None:
        with self._lock:
            if self._atexit_registered and self._atexit_cb is not None:
                try:
                    _pkg.atexit.unregister(self._atexit_cb)
                except Exception:
                    pass
                self._atexit_cb = None
                self._atexit_registered = False

    def provision(self, *, timeout: float | None = 300.0) -> ColabWorkerLease:
        """Provision the Colab GPU session with automatic GPU tier fallback (`["A100", "L4"]`)."""
        with self._lock:
            if self._active and not self._stopped:
                return self
            self._stopped = False

            if self.reuse_existing:
                status_res = self.run_colab("status", "-s", self.session_name, timeout=60.0, check=False)
                if status_res.returncode == 0:
                    self.allocated_gpu_tier = self.candidate_gpu_tiers[0]
                    self._active = True
                    self._register_atexit_guard()
                    return self

            tier_errors: dict[str, Exception] = {}
            for tier in self.candidate_gpu_tiers:
                new_args: list[str] = ["-s", self.session_name, "--gpu", tier]
                if self.high_mem:
                    new_args.append("--high-mem")
                try:
                    self.run_colab("new", *new_args, timeout=timeout, check=True)
                    self.allocated_gpu_tier = tier
                    self._active = True
                    self._register_atexit_guard()
                    return self
                except _pkg.ColabCommandError as err:
                    tier_errors[tier] = err

            raise _pkg.ColabProvisionError(self.session_name, tier_errors)

    def register_outbox_drain_hook(self, hook: Callable[[], Any]) -> None:
        with self._lock:
            self._outbox_drain_hooks.append(hook)

    def _warn(self, message: str) -> None:
        if self.warn_logger is not None:
            self.warn_logger(message)
        else:
            print(message, file=sys.stderr, flush=True)

    def _run_outbox_drain_hooks(self) -> None:
        with self._lock:
            hooks = list(self._outbox_drain_hooks)
        for hook in hooks:
            try:
                hook()
            except Exception as exc:
                self._warn(f"[WARN] outbox drain hook failed for {self.session_name!r}: {exc}")

    def ensure_control_socket(self) -> Path:
        with self._lock:
            if self._control_socket is None:
                self._control_socket = _pkg.ensure_control_socket_path(
                    self.session_name, base_tmp_dir=self.control_tmp_dir
                )
            return self._control_socket

    def close_control_master(self) -> bool:
        with self._lock:
            sock, self._control_socket = self._control_socket, None
        if sock is None:
            return False
        eff_runner = self.ssh_control_runner if self.ssh_control_runner is not None else self.runner
        return _pkg.close_ssh_control_master(
            sock, ssh_bin=self.ssh_bin, env=self.build_env(), runner=eff_runner
        )

    def mux_ssh_argv(
        self,
        remote_argv: Sequence[str],
        *,
        stdin_file: Path | None = None,
        stdout_file: Path | None = None,
        timeout: float | None = 1800.0,
        check: bool = True,
    ) -> _pkg.CommandResult:
        if not remote_argv:
            raise ValueError("mux_ssh_argv requires a non-empty command argv")
        sock = self.ensure_control_socket()
        argv = [
            self.ssh_bin,
            *_pkg.build_ssh_mux_options(self, control_socket=sock, master_mode="auto"),
            "root@localhost",
            "--",
            _pkg.shlex.join(str(a) for a in remote_argv),
        ]
        env = self.build_env()
        exec_fn = self.runner or _pkg._default_subprocess_runner
        res = _pkg._invoke_runner(exec_fn, argv, env, timeout, stdin_file=stdin_file, stdout_file=stdout_file)
        if check and res.returncode != 0:
            raise _pkg.ColabCommandError(
                argv, res.returncode, res.stdout, res.stderr, session_name=self.session_name
            )
        return res

    def stop(self, *, force: bool = False, suppress_errors: bool = False, timeout: float | None = 120.0) -> bool:
        """Release the Colab VM unless `keep_warm=True` (unless `force=True`). Idempotent."""
        with self._lock:
            if self.keep_warm and not force:
                self.close_control_master()
                return False
            self.close_control_master()
            if self._stopped or not self._active:
                self._unregister_atexit_guard()
                return False
            self._stopped = True
            self._active = False
            self._unregister_atexit_guard()

        res = self.run_colab("stop", "-s", self.session_name, timeout=timeout, check=False)
        if res.returncode != 0 and not suppress_errors:
            raise _pkg.ColabCommandError(
                res.argv,
                res.returncode,
                res.stdout,
                res.stderr,
                session_name=self.session_name,
            )
        return res.returncode == 0

    def status(self, *, timeout: float | None = 60.0) -> _pkg.CommandResult:
        return self.run_colab("status", "-s", self.session_name, timeout=timeout, check=True)

    def upload(self, local_path: str | Path, remote_path: str, *, timeout: float | None = 600.0) -> _pkg.CommandResult:
        """Upload `local_path` to `remote_path`.

        Automatically switches from `colab upload` (Jupyter `/api/contents/`, which throws HTTP 500
        above ~30 MB) to byte-exact `colab ssh` streaming whenever `file_size > ssh_stream_threshold_bytes`.
        """
        src = _pkg.Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local upload source file does not exist: {src}")
        if src.stat().st_size > self.ssh_stream_threshold_bytes:
            remote_parent = str(_pkg.Path(remote_path).parent)
            sink_cmd = (
                f"mkdir -p {_pkg.shlex.quote(remote_parent)} && cat > {_pkg.shlex.quote(remote_path)}"
            )
            return self.ssh_argv(["bash", "-lc", sink_cmd], stdin_file=src, timeout=timeout)
        return self.run_colab("upload", "-s", self.session_name, str(src), remote_path, timeout=timeout, check=True)

    def download(self, remote_path: str, local_path: str | Path, *, timeout: float | None = 600.0) -> Path:
        dst = _pkg.Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self.run_colab("download", "-s", self.session_name, remote_path, str(dst), timeout=timeout, check=True)
        return dst

    def ssh_stream_tar_extract(
        self,
        local_tarball_path: str | Path,
        remote_target_dir: str,
        *,
        timeout: float | None = 600.0,
    ) -> _pkg.CommandResult:
        """Stream a compressed `.tar.gz` archive over `colab ssh -s <name> -- tar -xzf - -C <dir>`
        with zero Jupyter `/api/contents/` size ceiling.
        """
        src = _pkg.Path(local_tarball_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local tarball does not exist: {src}")
        self.ssh_bash(f"mkdir -p {_pkg.shlex.quote(remote_target_dir)}", timeout=60.0)
        return self.ssh_argv(
            ["tar", "-xzf", "-", "-C", remote_target_dir],
            stdin_file=src,
            timeout=timeout,
        )

    def ssh_stream_tar_download(
        self,
        remote_source_dir: str,
        local_tarball_path: str | Path,
        *,
        timeout: float | None = 900.0,
    ) -> Path:
        """Stream `tar -czf - -C <remote_source_dir> .` over `colab ssh` directly into `local_tarball_path`."""
        dst = _pkg.Path(local_tarball_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self.ssh_argv(
            ["tar", "-czf", "-", "-C", remote_source_dir, "."],
            stdout_file=dst,
            timeout=timeout,
        )
        return dst

    def ssh_argv(
        self,
        remote_argv: Sequence[str],
        *,
        stdin_file: Path | None = None,
        stdout_file: Path | None = None,
        timeout: float | None = 1800.0,
    ) -> _pkg.CommandResult:
        if not remote_argv:
            raise ValueError("ssh_argv requires a non-empty command argv (interactive `colab ssh` is forbidden)")
        if self.use_control_master:
            return self.mux_ssh_argv(remote_argv, stdin_file=stdin_file, stdout_file=stdout_file, timeout=timeout)
        attempt = 0
        while True:
            res = self.run_colab(
                "ssh",
                "-s",
                self.session_name,
                "--",
                *[str(a) for a in remote_argv],
                stdin_file=stdin_file,
                stdout_file=stdout_file,
                timeout=timeout,
                check=False,
            )
            if res.returncode == 0:
                return res
            combined = f"{res.stdout}\n{res.stderr}"
            if "429" in combined and attempt < self.ssh_max_retries_on_429:
                attempt += 1
                if self.ssh_retry_backoff_seconds > 0:
                    _pkg.time.sleep(self.ssh_retry_backoff_seconds * attempt)
                continue
            raise _pkg.ColabCommandError(
                res.argv,
                res.returncode,
                res.stdout,
                res.stderr,
                session_name=self.session_name,
            )

    def ssh_bash(self, script: str, *, timeout: float | None = 1800.0) -> _pkg.CommandResult:
        """Execute a non-interactive `bash -lc <script>` command in `/content` on the remote VM."""
        return self.ssh_argv(["bash", "-lc", script], timeout=timeout)

    def exec_file(
        self,
        local_script_path: str | Path,
        *,
        env_vars: Mapping[str, str] | None = None,
        timeout: float = 0.0,
        call_timeout: float | None = 3600.0,
    ) -> _pkg.CommandResult:
        src = _pkg.Path(local_script_path)
        if not src.is_file():
            raise FileNotFoundError(f"colab exec script does not exist: {src}")
        args: list[str] = ["-s", self.session_name, "-f", str(src), "--timeout", str(timeout)]
        if env_vars:
            for k, v in sorted(env_vars.items()):
                args.extend(["--env", f"{k}={v}"])
        return self.run_colab("exec", *args, timeout=call_timeout, check=True)

    def __enter__(self) -> ColabWorkerLease:
        return self.provision()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._run_outbox_drain_hooks()
        if exc_type is not None and (self.keep_warm or not self.teardown_on_error):
            self.close_control_master()
            self._unregister_atexit_guard()
            self._warn(
                f"[WARN] Host exception ({exc_type.__name__}: {exc}); preserving live Colab "
                f"session_name={self.session_name!r} for inspection/reattach."
            )
            return False
        self.stop(suppress_errors=(exc_type is not None))
        return False
