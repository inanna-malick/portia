"""Single-account, multi-session (`<= 2`) Google Colab GPU fleet manager and binary relay (`scripts.wsm_cavalry.fleet`).

Wraps `~/.local/bin/colab` with:
- Automatic NixOS `SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt` injection when `/etc/ssl/certs/ca-bundle.crt` exists,
- Strict OpSec / ToS single-account enforcement (`MAX_CONCURRENT_COLAB_SESSIONS = 2`, e.g. `wsm-l4` + `wsm-l4-2` on
  the single ambient ADC identity; multi-account credential multiplexing from one IP is rejected fail-closed),
- Per-session `--config <session>.sessions.json` isolation so concurrent CLI invocations never clobber local state,
- Validated GPU tier selection (`T4`, `L4`, `G4`, `H100`, `A100`) and ordered quota fallback (e.g. `["A100", "L4"]`),
- Context-manager and `atexit` fail-safe teardown (`keep_warm=False` stops sessions on exit/exception; `keep_warm=True` preserves warm nodes),
- Byte-exact `colab ssh -- tar -xzf -` binary streaming for `> 10 MB` payloads (bypassing Jupyter `/api/contents/` HTTP `500` on `96 MB` `portia-lab` binaries) for `< 25s` Node-0 (`wsm-l4`) -> Node-1 (`wsm-l4-2`) fan-out.
"""
from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from typing import Any

NIXOS_CA_BUNDLE: Path = Path("/etc/ssl/certs/ca-bundle.crt")
SUPPORTED_COLAB_GPU_TIERS: tuple[str, ...] = ("T4", "L4", "G4", "H100", "A100")
SUPPORTED_AUTH_MODES: tuple[str, ...] = ("adc", "oauth2")

# Hard OpSec / ToS ceiling: never exceed 2 concurrent sessions or multiplex multiple Google accounts from 1 IP.
MAX_CONCURRENT_COLAB_SESSIONS: int = 2
DEFAULT_SESSION_NAMES: tuple[str, str] = ("wsm-l4", "wsm-l4-2")

# Jupyter's `/api/contents/` (`colab upload`) throws HTTP 500 above ~30 MB (e.g. 96 MB `portia-lab`).
# Any file or relay bundle strictly above 10 MiB streams over `colab ssh` instead.
SSH_STREAM_THRESHOLD_BYTES: int = 10 * 1024 * 1024

DEFAULT_REMOTE_PORTIA_DIR: str = "/content/portia"
DEFAULT_REMOTE_RELAY_DIR: str = "/content/.portia_cavalry_relay"
DEFAULT_REMOTE_CUSTODY_VAULT: str = "/content/custody_vault"


class ColabCavalryError(RuntimeError):
    """Base error raised by Colab fleet operations."""


class SingleAccountPolicyError(ColabCavalryError, ValueError):
    """Raised when a configuration attempts multi-account rotation or `> 2` concurrent sessions."""


class ColabCommandError(ColabCavalryError):
    """Raised when a `colab` CLI subprocess exits with a non-zero status."""

    def __init__(
        self,
        argv: Sequence[str],
        returncode: int,
        stdout: str,
        stderr: str,
        *,
        session_name: str | None = None,
    ) -> None:
        self.argv = tuple(argv)
        self.returncode = int(returncode)
        self.stdout = stdout
        self.stderr = stderr
        self.session_name = session_name
        prefix = f"[session={session_name}] " if session_name else ""
        detail = (stderr or stdout or "").strip()
        super().__init__(
            f"{prefix}colab command failed (rc={returncode}): {' '.join(shlex.quote(a) for a in argv)}"
            + (f" :: {detail}" if detail else "")
        )


class ColabProvisionError(ColabCavalryError):
    """Raised when all candidate GPU tiers fail during `colab new`."""

    def __init__(self, session_name: str, tier_errors: Mapping[str, Exception]) -> None:
        self.session_name = session_name
        self.tier_errors = dict(tier_errors)
        summary = "; ".join(f"{tier}: {err}" for tier, err in self.tier_errors.items())
        super().__init__(f"Failed to provision Colab session {session_name!r} across tiers ({summary})")


@dataclass(frozen=True)
class CommandResult:
    """Captured result of a non-interactive `colab` CLI invocation."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    elapsed_seconds: float


CommandRunner = Callable[..., CommandResult]


def default_session_names(count: int = MAX_CONCURRENT_COLAB_SESSIONS, prefix: str = "wsm-l4") -> tuple[str, ...]:
    """Generate canonical single-account session names (`('wsm-l4',)` or `('wsm-l4', 'wsm-l4-2')`)."""
    n = int(count)
    if not 1 <= n <= MAX_CONCURRENT_COLAB_SESSIONS:
        raise SingleAccountPolicyError(
            f"max_concurrent_sessions must lie in 1..={MAX_CONCURRENT_COLAB_SESSIONS} (got {n}); "
            "refusing > 2 concurrent Colab sessions on a single account"
        )
    stem = str(prefix).strip()
    if not stem:
        raise ValueError("session prefix must be non-empty")
    return tuple(stem if idx == 0 else f"{stem}-{idx + 1}" for idx in range(n))


def _default_subprocess_runner(
    argv: Sequence[str],
    env: Mapping[str, str],
    timeout: float | None = None,
    *,
    stdin_file: Path | None = None,
    stdout_file: Path | None = None,
) -> CommandResult:
    """Execute `argv` non-interactively (`stdin=DEVNULL` unless streaming `stdin_file`), supporting
    zero-copy file-descriptor streaming for `colab ssh -- tar -xzf -` / `tar -czf -`.
    """
    t0 = time.monotonic()
    if stdin_file is not None or stdout_file is not None:
        in_fh = stdin_file.open("rb") if stdin_file is not None else None
        out_fh = stdout_file.open("wb") if stdout_file is not None else None
        try:
            proc_bin = subprocess.run(
                list(argv),
                env=dict(env),
                stdin=in_fh if in_fh is not None else subprocess.DEVNULL,
                stdout=out_fh if out_fh is not None else subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        finally:
            if in_fh is not None:
                in_fh.close()
            if out_fh is not None:
                out_fh.flush()
                out_fh.close()
        elapsed = time.monotonic() - t0
        stdout_txt = (
            ""
            if stdout_file is not None
            else (proc_bin.stdout or b"").decode("utf-8", errors="replace")
        )
        stderr_txt = (proc_bin.stderr or b"").decode("utf-8", errors="replace")
        return CommandResult(
            argv=tuple(argv),
            returncode=int(proc_bin.returncode),
            stdout=stdout_txt,
            stderr=stderr_txt,
            elapsed_seconds=elapsed,
        )

    proc = subprocess.run(
        list(argv),
        env=dict(env),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t0
    return CommandResult(
        argv=tuple(argv),
        returncode=int(proc.returncode),
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
        elapsed_seconds=elapsed,
    )


def _invoke_runner(
    runner: CommandRunner,
    argv: Sequence[str],
    env: Mapping[str, str],
    timeout: float | None,
    *,
    stdin_file: Path | None = None,
    stdout_file: Path | None = None,
) -> CommandResult:
    if stdin_file is None and stdout_file is None:
        return runner(argv, env, timeout)
    try:
        sig = inspect.signature(runner)
        accepts_stream_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD or name in ("stdin_file", "stdout_file")
            for name, p in sig.parameters.items()
        )
    except (TypeError, ValueError):
        accepts_stream_kw = False
    if accepts_stream_kw:
        return runner(
            argv,
            env,
            timeout,
            stdin_file=stdin_file,
            stdout_file=stdout_file,
        )
    return runner(argv, env, timeout)


def resolve_colab_binary(explicit_path: str | Path | None = None) -> Path:
    """Locate the `colab` CLI binary (`shutil.which("colab")` or `~/.local/bin/colab`)."""
    if explicit_path is not None:
        return Path(explicit_path).expanduser()
    found = shutil.which("colab")
    if found:
        return Path(found)
    return Path.home() / ".local" / "bin" / "colab"


def normalize_gpu_tier(raw_tier: str) -> str:
    """Validate and uppercase a Colab GPU tier (`T4`, `L4`, `G4`, `H100`, `A100`).

    Prevents `colab new --gpu <typo>` from silently falling back to `A100`.
    """
    tier = str(raw_tier).strip().upper()
    if tier not in SUPPORTED_COLAB_GPU_TIERS:
        raise ValueError(
            f"Unsupported Colab GPU tier {raw_tier!r}; expected one of {SUPPORTED_COLAB_GPU_TIERS}"
        )
    return tier


def normalize_auth_mode(raw_auth: str) -> str:
    """Validate `--auth` strategy (`adc` or `oauth2`)."""
    mode = str(raw_auth).strip().lower()
    if mode not in SUPPORTED_AUTH_MODES:
        raise ValueError(
            f"Unsupported Colab auth_mode {raw_auth!r}; expected one of {SUPPORTED_AUTH_MODES}"
        )
    return mode


def build_colab_subprocess_env(
    *,
    base_env: Mapping[str, str] | None = None,
    adc_credentials_path: str | Path | None = None,
    ca_bundle_path: Path = NIXOS_CA_BUNDLE,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct environment variables for a `colab` CLI subprocess on the single authenticated ADC account.

    Automatically injects `SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt` whenever
    `ca_bundle_path` exists on disk (critical NixOS TLS fix).
    """
    env: dict[str, str] = dict(os.environ if base_env is None else base_env)
    if ca_bundle_path.exists():
        env["SSL_CERT_FILE"] = str(ca_bundle_path)
    if adc_credentials_path is not None:
        cred_str = str(adc_credentials_path).strip()
        if not cred_str:
            raise ValueError("adc_credentials_path must not be empty when provided")
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(Path(cred_str).expanduser().resolve())
    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


_CONFIG_LOCKS_GUARD = threading.Lock()
_CONFIG_FILE_LOCKS: dict[str, threading.RLock] = {}


def _get_config_lock(config_path: Path | None) -> threading.RLock:
    key = str(config_path.resolve()) if config_path is not None else "__default_colab_config__"
    with _CONFIG_LOCKS_GUARD:
        lock = _CONFIG_FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _CONFIG_FILE_LOCKS[key] = lock
        return lock


@dataclass(frozen=True)
class ColabAccountSlot:
    """Single-account Colab slot configuration (`max_concurrent_sessions <= 2`, e.g. `wsm-l4` + `wsm-l4-2`)."""

    account_id: str = "default"
    auth_mode: str = "adc"
    adc_credentials_path: Path | str | None = None
    config_state_dir: Path | str | None = None
    max_concurrent_sessions: int = MAX_CONCURRENT_COLAB_SESSIONS
    gpu_tiers: tuple[str, ...] = ("L4",)
    session_prefix: str = "wsm-l4"
    session_names: tuple[str, ...] | None = None
    warm_sessions: tuple[str, ...] = ()
    high_mem: bool = False

    def __post_init__(self) -> None:
        if not str(self.account_id).strip():
            raise ValueError("ColabAccountSlot.account_id must be non-empty")
        object.__setattr__(self, "auth_mode", normalize_auth_mode(self.auth_mode))
        n_conc = int(self.max_concurrent_sessions)
        if not 1 <= n_conc <= MAX_CONCURRENT_COLAB_SESSIONS:
            raise SingleAccountPolicyError(
                f"ColabAccountSlot.max_concurrent_sessions must be in 1..={MAX_CONCURRENT_COLAB_SESSIONS}, got {n_conc}"
            )
        object.__setattr__(self, "max_concurrent_sessions", n_conc)
        if not self.gpu_tiers:
            raise ValueError("ColabAccountSlot.gpu_tiers must contain at least one GPU tier")
        object.__setattr__(self, "gpu_tiers", tuple(normalize_gpu_tier(t) for t in self.gpu_tiers))
        if self.session_names is not None:
            names = tuple(str(s).strip() for s in self.session_names if str(s).strip())
            if not 1 <= len(names) <= MAX_CONCURRENT_COLAB_SESSIONS:
                raise SingleAccountPolicyError(
                    f"session_names length ({len(names)}) exceeds MAX_CONCURRENT_COLAB_SESSIONS ({MAX_CONCURRENT_COLAB_SESSIONS})"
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
        return default_session_names(self.max_concurrent_sessions, self.session_prefix)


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
    reuse_existing: bool = False
    high_mem: bool = False
    colab_bin: Path | str | None = None
    ca_bundle_path: Path = NIXOS_CA_BUNDLE
    base_env: Mapping[str, str] | None = None
    runner: CommandRunner | None = None
    ssh_stream_threshold_bytes: int = SSH_STREAM_THRESHOLD_BYTES
    ssh_max_retries_on_429: int = 3
    ssh_retry_backoff_seconds: float = 1.0

    allocated_gpu_tier: str | None = field(default=None, init=False)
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
        self.gpu_tier = normalize_gpu_tier(self.gpu_tier)
        self.auth_mode = normalize_auth_mode(self.auth_mode)
        self.account_id = str(self.account_id).strip() or "default"
        if self.gpu_fallback_tiers is not None:
            tiers = tuple(normalize_gpu_tier(t) for t in self.gpu_fallback_tiers)
            if not tiers:
                raise ValueError("gpu_fallback_tiers must not be empty when specified")
            self.gpu_fallback_tiers = tiers
        if self.config_state_path is not None:
            cfg_str = str(self.config_state_path).strip()
            if not cfg_str:
                raise ValueError("config_state_path must not be empty when specified")
            self.config_state_path = Path(cfg_str).expanduser().resolve()
        if self.adc_credentials_path is not None:
            adc_str = str(self.adc_credentials_path).strip()
            if not adc_str:
                raise ValueError("adc_credentials_path must not be empty when specified")
            self.adc_credentials_path = Path(adc_str).expanduser().resolve()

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
        return build_colab_subprocess_env(
            base_env=self.base_env,
            adc_credentials_path=self.adc_credentials_path,
            ca_bundle_path=self.ca_bundle_path,
            extra_env=extra_env,
        )

    def build_argv(self, subcommand: str, *args: str) -> list[str]:
        """Build `colab [GLOBAL_FLAGS] <subcommand> ...` keeping global flags strictly before `subcommand`."""
        colab_exe = str(resolve_colab_binary(self.colab_bin))
        argv: list[str] = [colab_exe, "--auth", self.auth_mode]
        if self.config_state_path is not None:
            Path(self.config_state_path).parent.mkdir(parents=True, exist_ok=True)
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
    ) -> CommandResult:
        argv = self.build_argv(subcommand, *args)
        env = self.build_env(extra_env=extra_env)
        exec_fn = self.runner or _default_subprocess_runner
        cfg_lock = _get_config_lock(
            Path(self.config_state_path) if self.config_state_path is not None else None
        )
        if subcommand in ("new", "stop", "sessions", "restart-kernel"):
            with cfg_lock:
                res = _invoke_runner(
                    exec_fn,
                    argv,
                    env,
                    timeout,
                    stdin_file=stdin_file,
                    stdout_file=stdout_file,
                )
        else:
            res = _invoke_runner(
                exec_fn,
                argv,
                env,
                timeout,
                stdin_file=stdin_file,
                stdout_file=stdout_file,
            )
        if check and res.returncode != 0:
            raise ColabCommandError(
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
            atexit.register(_cleanup)
            self._atexit_registered = True

    def _unregister_atexit_guard(self) -> None:
        with self._lock:
            if self._atexit_registered and self._atexit_cb is not None:
                try:
                    atexit.unregister(self._atexit_cb)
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
                except ColabCommandError as err:
                    tier_errors[tier] = err

            raise ColabProvisionError(self.session_name, tier_errors)

    def stop(self, *, force: bool = False, suppress_errors: bool = False, timeout: float | None = 120.0) -> bool:
        """Release the Colab VM unless `keep_warm=True` (unless `force=True`). Idempotent."""
        with self._lock:
            if self.keep_warm and not force:
                return False
            if self._stopped or not self._active:
                self._unregister_atexit_guard()
                return False
            self._stopped = True
            self._active = False
            self._unregister_atexit_guard()

        res = self.run_colab("stop", "-s", self.session_name, timeout=timeout, check=False)
        if res.returncode != 0 and not suppress_errors:
            raise ColabCommandError(
                res.argv,
                res.returncode,
                res.stdout,
                res.stderr,
                session_name=self.session_name,
            )
        return res.returncode == 0

    def status(self, *, timeout: float | None = 60.0) -> CommandResult:
        return self.run_colab("status", "-s", self.session_name, timeout=timeout, check=True)

    def upload(self, local_path: str | Path, remote_path: str, *, timeout: float | None = 600.0) -> CommandResult:
        """Upload `local_path` to `remote_path`.

        Automatically switches from `colab upload` (Jupyter `/api/contents/`, which throws HTTP 500
        above ~30 MB) to byte-exact `colab ssh` streaming whenever `file_size > ssh_stream_threshold_bytes`.
        """
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local upload source file does not exist: {src}")
        if src.stat().st_size > self.ssh_stream_threshold_bytes:
            remote_parent = str(Path(remote_path).parent)
            sink_cmd = (
                f"mkdir -p {shlex.quote(remote_parent)} && cat > {shlex.quote(remote_path)}"
            )
            return self.ssh_argv(["bash", "-lc", sink_cmd], stdin_file=src, timeout=timeout)
        return self.run_colab("upload", "-s", self.session_name, str(src), remote_path, timeout=timeout, check=True)

    def download(self, remote_path: str, local_path: str | Path, *, timeout: float | None = 600.0) -> Path:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self.run_colab("download", "-s", self.session_name, remote_path, str(dst), timeout=timeout, check=True)
        return dst

    def ssh_stream_tar_extract(
        self,
        local_tarball_path: str | Path,
        remote_target_dir: str,
        *,
        timeout: float | None = 600.0,
    ) -> CommandResult:
        """Stream a compressed `.tar.gz` archive over `colab ssh -s <name> -- tar -xzf - -C <dir>`
        with zero Jupyter `/api/contents/` size ceiling.
        """
        src = Path(local_tarball_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local tarball does not exist: {src}")
        self.ssh_bash(f"mkdir -p {shlex.quote(remote_target_dir)}", timeout=60.0)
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
        dst = Path(local_tarball_path)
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
    ) -> CommandResult:
        if not remote_argv:
            raise ValueError("ssh_argv requires a non-empty command argv (interactive `colab ssh` is forbidden)")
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
                    time.sleep(self.ssh_retry_backoff_seconds * attempt)
                continue
            raise ColabCommandError(
                res.argv,
                res.returncode,
                res.stdout,
                res.stderr,
                session_name=self.session_name,
            )

    def ssh_bash(self, script: str, *, timeout: float | None = 1800.0) -> CommandResult:
        """Execute a non-interactive `bash -lc <script>` command in `/content` on the remote VM."""
        return self.ssh_argv(["bash", "-lc", script], timeout=timeout)

    def exec_file(
        self,
        local_script_path: str | Path,
        *,
        env_vars: Mapping[str, str] | None = None,
        timeout: float = 0.0,
        call_timeout: float | None = 3600.0,
    ) -> CommandResult:
        src = Path(local_script_path)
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
        self.stop(suppress_errors=(exc_type is not None))
        return False


@dataclass(frozen=True)
class BinaryRelayArtifact:
    """Verified local staging bundle exported from warm builder Node 0 for `< 25s` sibling fan-out."""

    local_tarball_path: Path
    tarball_sha256: str
    manifest: dict[str, Any]
    remote_portia_dir: str = DEFAULT_REMOTE_PORTIA_DIR


def stage_binary_relay_from_builder(
    builder_lease: ColabWorkerLease,
    local_staging_dir: str | Path,
    *,
    remote_portia_dir: str = DEFAULT_REMOTE_PORTIA_DIR,
    remote_relay_dir: str = DEFAULT_REMOTE_RELAY_DIR,
    remote_src_tarball: str = "/content/portia_src.tar.gz",
    tensor_vm_bundle_dirs: Sequence[str] = (),
    ensure_release_binaries_built: bool = False,
    timeout: float | None = 900.0,
) -> BinaryRelayArtifact:
    """Export `/content/portia/target/release/{portia-cli,portia-lab}` + `TensorVmBundle`s + `portia_src.tar.gz`
    from warm builder Node 0 (`wsm-l4`) via streaming `colab ssh -- tar -czf -` into a local relay tarball.
    """
    staging_root = Path(local_staging_dir).expanduser().resolve()
    staging_root.mkdir(parents=True, exist_ok=True)
    remote_payload_dir = f"{remote_relay_dir.rstrip('/')}/payload"

    bundle_json = json.dumps([str(p) for p in tensor_vm_bundle_dirs])
    build_clause = (
        f"if [ ! -x {shlex.quote(remote_portia_dir)}/target/release/portia-lab ] || "
        f"[ ! -x {shlex.quote(remote_portia_dir)}/target/release/portia-cli ]; then "
        f"(cd {shlex.quote(remote_portia_dir)} && CARGO_BUILD_JOBS=4 cargo build --release --bin portia-cli --bin portia-lab); "
        "fi\n"
        if ensure_release_binaries_built
        else ""
    )

    remote_pack_py = (
        "import hashlib, json, os, pathlib, shutil, subprocess\n"
        f"portia_dir = pathlib.Path({remote_portia_dir!r})\n"
        f"relay_dir = pathlib.Path({remote_relay_dir!r})\n"
        f"src_tar_hint = pathlib.Path({remote_src_tarball!r})\n"
        f"bundle_dirs = json.loads({bundle_json!r})\n"
        "if relay_dir.exists(): shutil.rmtree(relay_dir)\n"
        "payload_dir = relay_dir / 'payload'\n"
        "(payload_dir / 'target' / 'release').mkdir(parents=True, exist_ok=True)\n"
        "(payload_dir / 'tensor_vm_bundles').mkdir(parents=True, exist_ok=True)\n"
        "def sha256_f(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        while c := f.read(1048576): h.update(c)\n"
        "    return h.hexdigest()\n"
        "files_meta = {}\n"
        "for bin_name in ('portia-cli', 'portia-lab'):\n"
        "    src_b = portia_dir / 'target' / 'release' / bin_name\n"
        "    if not src_b.is_file():\n"
        "        raise FileNotFoundError(f'Missing release binary on builder node: {src_b}')\n"
        "    dst_b = payload_dir / 'target' / 'release' / bin_name\n"
        "    shutil.copy2(src_b, dst_b)\n"
        "    os.chmod(dst_b, 0o755)\n"
        "    files_meta[f'target/release/{bin_name}'] = sha256_f(dst_b)\n"
        "dst_src_tar = payload_dir / 'portia_src.tar.gz'\n"
        "if src_tar_hint.is_file():\n"
        "    shutil.copy2(src_tar_hint, dst_src_tar)\n"
        "else:\n"
        "    subprocess.run([\n"
        "        'tar', '-czf', str(dst_src_tar),\n"
        "        '--exclude=target', '--exclude=.git', '--exclude=.venv', '--exclude=__pycache__',\n"
        "        '-C', str(portia_dir), '.'\n"
        "    ], check=True)\n"
        "files_meta['portia_src.tar.gz'] = sha256_f(dst_src_tar)\n"
        "resolved_bundles = list(bundle_dirs)\n"
        "default_vm_root = portia_dir / 'artifacts' / 'tensor_vm_bundles'\n"
        "if not resolved_bundles and default_vm_root.is_dir():\n"
        "    for child in sorted(default_vm_root.iterdir()):\n"
        "        if child.is_dir() and (child / 'manifest.json').is_file() and (child / 'tables.safetensors').is_file():\n"
        "            resolved_bundles.append(str(child))\n"
        "bundles_meta = {}\n"
        "for b_raw in resolved_bundles:\n"
        "    bp = pathlib.Path(b_raw)\n"
        "    slug = bp.name\n"
        "    out_b = payload_dir / 'tensor_vm_bundles' / slug\n"
        "    out_b.mkdir(parents=True, exist_ok=True)\n"
        "    for req_f in ('manifest.json', 'tables.safetensors'):\n"
        "        sf = bp / req_f\n"
        "        if not sf.is_file():\n"
        "            raise FileNotFoundError(f'TensorVmBundle {bp} missing {req_f}')\n"
        "        df = out_b / req_f\n"
        "        shutil.copy2(sf, df)\n"
        "        rel_k = f'tensor_vm_bundles/{slug}/{req_f}'\n"
        "        files_meta[rel_k] = sha256_f(df)\n"
        "    bundles_meta[slug] = {\n"
        "        'manifest_sha256': files_meta[f'tensor_vm_bundles/{slug}/manifest.json'],\n"
        "        'tables_safetensors_sha256': files_meta[f'tensor_vm_bundles/{slug}/tables.safetensors'],\n"
        "    }\n"
        "manifest = {\n"
        "    'schema': 'portia-cavalry-binary-relay-v1',\n"
        "    'builder_session': " + repr(builder_lease.session_name) + ",\n"
        "    'remote_portia_dir': str(portia_dir),\n"
        "    'files_sha256': files_meta,\n"
        "    'tensor_vm_bundles': bundles_meta,\n"
        "}\n"
        "(payload_dir / 'relay_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding='utf-8')\n"
    )
    remote_script = (
        "set -euo pipefail\n"
        + build_clause
        + f"python3 -c {shlex.quote(remote_pack_py)}\n"
    )
    builder_lease.ssh_bash(remote_script, timeout=timeout)

    local_tarball = staging_root / "portia_binary_relay.tar.gz"
    builder_lease.ssh_stream_tar_download(remote_payload_dir, local_tarball, timeout=timeout)

    if not local_tarball.is_file() or local_tarball.stat().st_size == 0:
        raise ColabCavalryError(f"Builder SSH tar stream produced empty/missing relay tarball at {local_tarball}")

    manifest_data = verify_local_binary_relay_tarball(local_tarball)
    return BinaryRelayArtifact(
        local_tarball_path=local_tarball,
        tarball_sha256=_sha256_file(local_tarball),
        manifest=manifest_data,
        remote_portia_dir=remote_portia_dir,
    )


def verify_local_binary_relay_tarball(tarball_path: str | Path) -> dict[str, Any]:
    """Validate `relay_manifest.json` and per-member SHA-256 digests inside a local relay tarball."""
    tpath = Path(tarball_path)
    if not tpath.is_file():
        raise FileNotFoundError(f"Binary relay tarball not found: {tpath}")

    with tempfile.TemporaryDirectory(prefix="portia_relay_verify_") as tmp_s:
        tmp_dir = Path(tmp_s)
        with tarfile.open(tpath, "r:gz") as tf:
            for member in tf.getmembers():
                norm_name = Path(member.name)
                if norm_name.is_absolute() or ".." in norm_name.parts:
                    raise ColabCavalryError(f"Unsafe path in binary relay tarball: {member.name!r}")
            try:
                tf.extractall(tmp_dir, filter="data")
            except TypeError:
                tf.extractall(tmp_dir)

        manifest_file = tmp_dir / "relay_manifest.json"
        if not manifest_file.is_file():
            raise ColabCavalryError(f"Binary relay tarball {tpath} missing relay_manifest.json")
        manifest: dict[str, Any] = json.loads(manifest_file.read_text(encoding="utf-8"))
        files_sha256 = manifest.get("files_sha256")
        if not isinstance(files_sha256, dict):
            raise ColabCavalryError("relay_manifest.json missing 'files_sha256' object")

        for req_key in ("target/release/portia-cli", "target/release/portia-lab", "portia_src.tar.gz"):
            if req_key not in files_sha256:
                raise ColabCavalryError(f"relay_manifest.json missing required artifact {req_key!r}")

        for rel_path, expected_sha in files_sha256.items():
            extracted = tmp_dir / rel_path
            if not extracted.is_file():
                raise ColabCavalryError(f"Relay tarball missing declared file {rel_path!r}")
            actual_sha = _sha256_file(extracted)
            if actual_sha != expected_sha:
                raise ColabCavalryError(
                    f"SHA-256 mismatch in binary relay tarball for {rel_path!r}: {actual_sha} != {expected_sha}"
                )
        return manifest


def hydrate_worker_from_binary_relay(
    worker_lease: ColabWorkerLease,
    artifact: BinaryRelayArtifact,
    *,
    remote_relay_dir: str = DEFAULT_REMOTE_RELAY_DIR,
    remote_custody_vault: str = DEFAULT_REMOTE_CUSTODY_VAULT,
    timeout: float | None = 300.0,
) -> None:
    """Stream `portia_binary_relay.tar.gz` over `colab ssh -s <name> -- tar -xzf - -C ...` to a sibling
    Colab GPU node (zero `/api/contents/` size cap!), verify SHA-256 digests, install `0755` release
    binaries + `TensorVmBundle`s, and seal the `0700` custody vault.
    """
    remote_unpack_dir = f"{remote_relay_dir.rstrip('/')}/unpacked"
    worker_lease.ssh_bash(
        f"rm -rf {shlex.quote(remote_unpack_dir)} && "
        f"mkdir -p {shlex.quote(remote_unpack_dir)} && "
        f"install -d -m 0700 {shlex.quote(remote_custody_vault)}",
        timeout=60.0,
    )
    worker_lease.ssh_stream_tar_extract(
        artifact.local_tarball_path,
        remote_unpack_dir,
        timeout=timeout,
    )

    install_py = (
        "import hashlib, json, os, pathlib, shutil, subprocess\n"
        f"unpack_dir = pathlib.Path({remote_unpack_dir!r})\n"
        f"portia_dir = pathlib.Path({artifact.remote_portia_dir!r})\n"
        "def sha256_f(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        while c := f.read(1048576): h.update(c)\n"
        "    return h.hexdigest()\n"
        "manifest = json.loads((unpack_dir / 'relay_manifest.json').read_text(encoding='utf-8'))\n"
        "for rel_p, exp_s in manifest['files_sha256'].items():\n"
        "    got_s = sha256_f(unpack_dir / rel_p)\n"
        "    if got_s != exp_s:\n"
        "        raise RuntimeError(f'Relay member SHA-256 mismatch on {rel_p}: {got_s} != {exp_s}')\n"
        "portia_dir.mkdir(parents=True, exist_ok=True)\n"
        "subprocess.run(['tar', '-xzf', str(unpack_dir / 'portia_src.tar.gz'), '-C', str(portia_dir)], check=True)\n"
        "rel_bin_dir = portia_dir / 'target' / 'release'\n"
        "rel_bin_dir.mkdir(parents=True, exist_ok=True)\n"
        "for bin_name in ('portia-cli', 'portia-lab'):\n"
        "    dst_b = rel_bin_dir / bin_name\n"
        "    shutil.copy2(unpack_dir / 'target' / 'release' / bin_name, dst_b)\n"
        "    os.chmod(dst_b, 0o755)\n"
        "vm_src = unpack_dir / 'tensor_vm_bundles'\n"
        "if vm_src.is_dir():\n"
        "    vm_dst = portia_dir / 'artifacts' / 'tensor_vm_bundles'\n"
        "    vm_dst.mkdir(parents=True, exist_ok=True)\n"
        "    for child in sorted(vm_src.iterdir()):\n"
        "        if child.is_dir():\n"
        "            target_c = vm_dst / child.name\n"
        "            if target_c.exists(): shutil.rmtree(target_c)\n"
        "            shutil.copytree(child, target_c)\n"
        "subprocess.run([str(rel_bin_dir / 'portia-lab'), '--help'], stdout=subprocess.DEVNULL, check=True)\n"
    )
    worker_lease.ssh_bash(f"set -euo pipefail\npython3 -c {shlex.quote(install_py)}", timeout=timeout)


def fan_out_binary_relay_to_workers(
    worker_leases: Sequence[ColabWorkerLease],
    artifact: BinaryRelayArtifact,
    *,
    skip_sessions: Sequence[str] = (),
    max_parallel_uploads: int | None = None,
    timeout: float | None = 300.0,
) -> list[str]:
    """Hydrate sibling `L4` worker node(s) concurrently from `artifact`, skipping warm builder Node 0."""
    skip_set = {s.strip() for s in skip_sessions if s.strip()}
    builder_sess = str(artifact.manifest.get("builder_session") or "").strip()
    if builder_sess:
        skip_set.add(builder_sess)

    targets = [w for w in worker_leases if w.session_name not in skip_set]
    if not targets:
        return []

    max_workers = max(1, min(len(targets), MAX_CONCURRENT_COLAB_SESSIONS, max_parallel_uploads or len(targets)))
    hydrated: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_sess = {
            pool.submit(hydrate_worker_from_binary_relay, w, artifact, timeout=timeout): w.session_name
            for w in targets
        }
        for fut in as_completed(fut_to_sess):
            sess = fut_to_sess[fut]
            fut.result()
            hydrated.append(sess)
    hydrated.sort()
    return hydrated


class ColabCavalryPool:
    """Single-account, multi-session (`max_concurrent_sessions <= 2`, e.g. `wsm-l4` + `wsm-l4-2`)
    Colab GPU worker pool with strict OpSec / ToS anti-ban guards and fail-safe `colab stop` teardown.
    """

    def __init__(
        self,
        leases: Sequence[ColabWorkerLease],
        *,
        provision_parallelism: int | None = None,
    ) -> None:
        if not leases:
            raise ValueError("ColabCavalryPool requires at least one ColabWorkerLease")
        if len(leases) > MAX_CONCURRENT_COLAB_SESSIONS:
            raise SingleAccountPolicyError(
                f"ColabCavalryPool refuses {len(leases)} concurrent sessions "
                f"(MAX_CONCURRENT_COLAB_SESSIONS={MAX_CONCURRENT_COLAB_SESSIONS})"
            )

        seen_names: set[str] = set()
        seen_configs: set[Path] = set()
        seen_accounts: set[str] = set()
        seen_adc_paths: set[Path | None] = set()

        for lease in leases:
            if lease.session_name in seen_names:
                raise ValueError(f"Duplicate session_name in ColabCavalryPool: {lease.session_name!r}")
            seen_names.add(lease.session_name)
            seen_accounts.add(lease.account_id)
            adc_resolved = (
                Path(lease.adc_credentials_path).resolve()
                if lease.adc_credentials_path is not None
                else None
            )
            seen_adc_paths.add(adc_resolved)
            if lease.config_state_path is not None:
                cfg_p = Path(lease.config_state_path).resolve()
                if cfg_p in seen_configs:
                    raise ValueError(
                        f"Concurrent ColabWorkerLeases must not share config_state_path {cfg_p}; "
                        "isolate one sessions.json per session"
                    )
                seen_configs.add(cfg_p)

        if len(seen_accounts) > 1 or len(seen_adc_paths) > 1:
            raise SingleAccountPolicyError(
                "Multi-account Colab multiplexing from the same machine/IP is forbidden by OpSec/ToS policy; "
                f"observed accounts={sorted(seen_accounts)!r}, adc_credentials={sorted(str(p) for p in seen_adc_paths)!r}"
            )

        self._leases: tuple[ColabWorkerLease, ...] = tuple(leases)
        self._provision_parallelism = provision_parallelism
        self._entered = False
        self._lock = threading.RLock()

    @classmethod
    def from_single_account(
        cls,
        slot: ColabAccountSlot | None = None,
        *,
        state_root: str | Path,
        session_names: Sequence[str] | None = None,
        max_concurrent_sessions: int = MAX_CONCURRENT_COLAB_SESSIONS,
        gpu_tiers: Sequence[str] = ("L4",),
        keep_warm: bool = False,
        warm_sessions: Sequence[str] = (),
        reuse_existing: bool = False,
        adc_credentials_path: str | Path | None = None,
        colab_bin: str | Path | None = None,
        ca_bundle_path: Path = NIXOS_CA_BUNDLE,
        base_env: Mapping[str, str] | None = None,
        runner: CommandRunner | None = None,
    ) -> ColabCavalryPool:
        """Build a `<= 2`-session single-account pool (e.g. `wsm-l4` + `wsm-l4-2`) with isolated `--config` files."""
        effective_slot = slot or ColabAccountSlot(
            adc_credentials_path=adc_credentials_path,
            max_concurrent_sessions=max_concurrent_sessions,
            gpu_tiers=tuple(gpu_tiers),
            session_names=tuple(session_names) if session_names is not None else None,
            warm_sessions=tuple(warm_sessions),
        )
        root = (
            Path(effective_slot.config_state_dir).expanduser().resolve()
            if effective_slot.config_state_dir is not None
            else Path(state_root).expanduser().resolve()
        )
        root.mkdir(parents=True, exist_ok=True)
        warm_set = set(effective_slot.warm_sessions) | {
            str(s).strip() for s in warm_sessions if str(s).strip()
        }

        leases: list[ColabWorkerLease] = []
        for sess_name in effective_slot.resolved_session_names():
            is_warm_pin = sess_name in warm_set
            cfg_file = root / f"{sess_name}.sessions.json"
            leases.append(
                ColabWorkerLease(
                    session_name=sess_name,
                    gpu_tier=effective_slot.gpu_tiers[0],
                    auth_mode=effective_slot.auth_mode,
                    adc_credentials_path=effective_slot.adc_credentials_path,
                    config_state_path=cfg_file,
                    gpu_fallback_tiers=effective_slot.gpu_tiers,
                    account_id=effective_slot.account_id,
                    keep_warm=(keep_warm or is_warm_pin),
                    reuse_existing=(reuse_existing or is_warm_pin),
                    high_mem=effective_slot.high_mem,
                    colab_bin=colab_bin,
                    ca_bundle_path=ca_bundle_path,
                    base_env=base_env,
                    runner=runner,
                )
            )
        return cls(leases)

    @classmethod
    def from_account_slots(
        cls,
        account_slots: Sequence[ColabAccountSlot],
        *,
        state_root: str | Path,
        keep_warm: bool = False,
        reuse_existing: bool = False,
        colab_bin: str | Path | None = None,
        ca_bundle_path: Path = NIXOS_CA_BUNDLE,
        base_env: Mapping[str, str] | None = None,
        runner: CommandRunner | None = None,
    ) -> ColabCavalryPool:
        """Validate single-account policy (`len(account_slots) == 1`, `max_concurrent_sessions <= 2`) and build pool."""
        if not account_slots:
            raise ValueError("from_account_slots requires exactly one ColabAccountSlot")
        if len(account_slots) > 1:
            raise SingleAccountPolicyError(
                f"Refusing {len(account_slots)} Google accounts from the same machine/IP; "
                "use a single authenticated ADC account with max_concurrent_sessions <= 2"
            )
        return cls.from_single_account(
            account_slots[0],
            state_root=state_root,
            keep_warm=keep_warm,
            reuse_existing=reuse_existing,
            colab_bin=colab_bin,
            ca_bundle_path=ca_bundle_path,
            base_env=base_env,
            runner=runner,
        )

    @property
    def leases(self) -> tuple[ColabWorkerLease, ...]:
        return self._leases

    def __len__(self) -> int:
        return len(self._leases)

    def provision_all(self, *, timeout: float | None = 300.0) -> tuple[ColabWorkerLease, ...]:
        """Provision all leases concurrently (`<= 2`); on failure, immediately stop newly booted leases."""
        with self._lock:
            if self._entered:
                return self._leases
            max_w = max(1, min(len(self._leases), self._provision_parallelism or len(self._leases)))
            provisioned: list[ColabWorkerLease] = []
            errors: list[BaseException] = []

            with ThreadPoolExecutor(max_workers=max_w) as pool:
                fut_map = {
                    pool.submit(lease.provision, timeout=timeout): lease for lease in self._leases
                }
                for fut in as_completed(fut_map):
                    lease = fut_map[fut]
                    try:
                        fut.result()
                        provisioned.append(lease)
                    except BaseException as exc:
                        errors.append(exc)

            if errors:
                for ok_lease in provisioned:
                    ok_lease.stop(suppress_errors=True)
                raise errors[0]

            self._entered = True
            return self._leases

    def stop_all(self, *, force: bool = False, suppress_errors: bool = False) -> list[str]:
        """Stop all active leases where `keep_warm=False` (or all if `force=True`)."""
        with self._lock:
            self._entered = False
            max_w = max(1, len(self._leases))
            stopped_names: list[str] = []
            first_err: BaseException | None = None
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                fut_map = {
                    pool.submit(
                        lease.stop,
                        force=force,
                        suppress_errors=suppress_errors,
                    ): lease.session_name
                    for lease in self._leases
                }
                for fut in as_completed(fut_map):
                    sname = fut_map[fut]
                    try:
                        if fut.result():
                            stopped_names.append(sname)
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
            if first_err is not None and not suppress_errors:
                raise first_err
            stopped_names.sort()
            return stopped_names

    def __enter__(self) -> ColabCavalryPool:
        self.provision_all()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop_all(suppress_errors=(exc_type is not None))
        return False
