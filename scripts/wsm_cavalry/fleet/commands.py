"""Colab subprocess policy, command results and configuration locks."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import threading

from .. import fleet as _pkg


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
            f"{prefix}colab command failed (rc={returncode}): {' '.join(_pkg.shlex.quote(a) for a in argv)}"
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
    if not 1 <= n <= _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
        raise _pkg.SingleAccountPolicyError(
            f"max_concurrent_sessions must lie in 1..={_pkg.MAX_CONCURRENT_COLAB_SESSIONS} (got {n}); "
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
    t0 = _pkg.time.monotonic()
    if stdin_file is not None or stdout_file is not None:
        in_fh = stdin_file.open("rb") if stdin_file is not None else None
        out_fh = stdout_file.open("wb") if stdout_file is not None else None
        try:
            proc_bin = _pkg.subprocess.run(
                list(argv),
                env=dict(env),
                stdin=in_fh if in_fh is not None else _pkg.subprocess.DEVNULL,
                stdout=out_fh if out_fh is not None else _pkg.subprocess.PIPE,
                stderr=_pkg.subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        finally:
            if in_fh is not None:
                in_fh.close()
            if out_fh is not None:
                out_fh.flush()
                out_fh.close()
        elapsed = _pkg.time.monotonic() - t0
        stdout_txt = (
            ""
            if stdout_file is not None
            else (proc_bin.stdout or b"").decode("utf-8", errors="replace")
        )
        stderr_txt = (proc_bin.stderr or b"").decode("utf-8", errors="replace")
        return _pkg.CommandResult(
            argv=tuple(argv),
            returncode=int(proc_bin.returncode),
            stdout=stdout_txt,
            stderr=stderr_txt,
            elapsed_seconds=elapsed,
        )

    proc = _pkg.subprocess.run(
        list(argv),
        env=dict(env),
        stdin=_pkg.subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = _pkg.time.monotonic() - t0
    return _pkg.CommandResult(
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
        sig = _pkg.inspect.signature(runner)
        accepts_stream_kw = any(
            p.kind == _pkg.inspect.Parameter.VAR_KEYWORD or name in ("stdin_file", "stdout_file")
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
        return _pkg.Path(explicit_path).expanduser()
    found = _pkg.shutil.which("colab")
    if found:
        return _pkg.Path(found)
    return _pkg.Path.home() / ".local" / "bin" / "colab"


def normalize_gpu_tier(raw_tier: str) -> str:
    """Validate and uppercase a Colab GPU tier (`T4`, `L4`, `G4`, `H100`, `A100`).

    Prevents `colab new --gpu <typo>` from silently falling back to `A100`.
    """
    tier = str(raw_tier).strip().upper()
    if tier not in _pkg.SUPPORTED_COLAB_GPU_TIERS:
        raise ValueError(
            f"Unsupported Colab GPU tier {raw_tier!r}; expected one of {_pkg.SUPPORTED_COLAB_GPU_TIERS}"
        )
    return tier


def normalize_auth_mode(raw_auth: str) -> str:
    """Validate `--auth` strategy (`adc` or `oauth2`)."""
    mode = str(raw_auth).strip().lower()
    if mode not in _pkg.SUPPORTED_AUTH_MODES:
        raise ValueError(
            f"Unsupported Colab auth_mode {raw_auth!r}; expected one of {_pkg.SUPPORTED_AUTH_MODES}"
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
    env: dict[str, str] = dict(_pkg.os.environ if base_env is None else base_env)
    if ca_bundle_path.exists():
        env["SSL_CERT_FILE"] = str(ca_bundle_path)
    if adc_credentials_path is not None:
        cred_str = str(adc_credentials_path).strip()
        if not cred_str:
            raise ValueError("adc_credentials_path must not be empty when provided")
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(_pkg.Path(cred_str).expanduser().resolve())
    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


def _sha256_file(path: Path) -> str:
    h = _pkg.hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


_CONFIG_LOCKS_GUARD = threading.Lock()
_CONFIG_FILE_LOCKS: dict[str, threading.RLock] = {}


def _get_config_lock(config_path: Path | None) -> threading.RLock:
    key = str(config_path.resolve()) if config_path is not None else "__default_colab_config__"
    with _pkg._CONFIG_LOCKS_GUARD:
        lock = _pkg._CONFIG_FILE_LOCKS.get(key)
        if lock is None:
            lock = _pkg.threading.RLock()
            _pkg._CONFIG_FILE_LOCKS[key] = lock
        return lock
