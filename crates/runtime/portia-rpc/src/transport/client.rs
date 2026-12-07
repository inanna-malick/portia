//! Unix domain socket `JSON-RPC 2.0` client and detached background daemon auto-launcher
//! for `portia-cli session`.
//!
//! Hardened for macOS (`zsh`, `/var/folders/...`, `SUN_LEN = 104`): uses `geteuid()` directly,
//! enforces `<= 103`-byte socket paths up front, serializes concurrent auto-spawns via `flock`,
//! detaches background daemons via `process_group(0)`, captures early-exit `stderr` via an
//! unlinked anonymous temp file, reaps timed-out children (`kill` + `wait`), and bounds `"ping"`
//! health-probe socket timeouts to `1500ms`.

use super::flock::{
    socket_sidecar_lock_path, validate_unix_socket_path_len, AdvisoryFlockGuard,
};
use crate::protocol::{read_jsonl_rpc_message, JsonRpcOutcome, JsonRpcResponse};
use crate::types::{OpenSessionArgs, RpcServerCliArgs};
use anyhow::{anyhow, bail, Context, Result};
use portia_core::{CartridgeRequestSpec, ModelSourceSpec};
use serde_json::{json, Value};
use std::ffi::{OsStr, OsString};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const PING_PROBE_TIMEOUT: Duration = Duration::from_millis(1500);

#[cfg(any(target_os = "linux", target_os = "android"))]
mod peer_cred {
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;

    pub(super) fn stream_peer_effective_uid(stream: &UnixStream) -> std::io::Result<u32> {
        let mut cred = nix::libc::ucred {
            pid: 0,
            uid: nix::libc::uid_t::MAX,
            gid: nix::libc::gid_t::MAX,
        };
        let expected_len =
            nix::libc::socklen_t::try_from(std::mem::size_of::<nix::libc::ucred>())
                .map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "invalid libc::ucred layout size",
                    )
                })?;
        let mut len = expected_len;
        // SAFETY: `stream.as_raw_fd()` is a live Unix domain stream socket FD and `cred` is a
        // properly aligned `libc::ucred` stack buffer of `expected_len` bytes, using the exact
        // target-arch `libc::{SOL_SOCKET, SO_PEERCRED}` constants (e.g. `21` on `powerpc64`).
        let rc = unsafe {
            nix::libc::getsockopt(
                stream.as_raw_fd(),
                nix::libc::SOL_SOCKET,
                nix::libc::SO_PEERCRED,
                (&raw mut cred).cast::<nix::libc::c_void>(),
                &raw mut len,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        if len != expected_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unexpected SO_PEERCRED length {len} (expected {expected_len})"),
            ));
        }
        #[allow(clippy::useless_conversion)]
        Ok(u32::from(cred.uid))
    }
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly",
))]
mod peer_cred {
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;

    pub(super) fn stream_peer_effective_uid(stream: &UnixStream) -> std::io::Result<u32> {
        let mut uid: nix::libc::uid_t = nix::libc::uid_t::MAX;
        let mut gid: nix::libc::gid_t = nix::libc::gid_t::MAX;
        // SAFETY: `stream.as_raw_fd()` is a live Unix domain stream socket FD and `uid`/`gid`
        // point to valid writable `libc::{uid_t, gid_t}` stack slots.
        let rc = unsafe { nix::libc::getpeereid(stream.as_raw_fd(), &raw mut uid, &raw mut gid) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        #[allow(clippy::useless_conversion)]
        Ok(u32::from(uid))
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly",
)))]
mod peer_cred {
    use std::os::unix::net::UnixStream;

    pub(super) fn stream_peer_effective_uid(_stream: &UnixStream) -> std::io::Result<u32> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "Unix domain socket peer-credential verification is unsupported on this OS",
        ))
    }
}

/// Startup configuration forwarded when `session open` auto-spawns a background `rpc --unix-socket` daemon.
#[derive(Debug, Clone, Default)]
pub struct DaemonSpawnConfig {
    pub default_model: Option<ModelSourceSpec>,
    pub default_cartridge: CartridgeRequestSpec,
    pub worker_cmd: Option<String>,
    pub model_family: Option<String>,
    pub allow_cartridge_model_mismatch: bool,
}

impl DaemonSpawnConfig {
    fn wire_model_id(&self) -> Result<Option<String>> {
        self.default_model
            .as_ref()
            .map(|model| {
                let Some(checkpoint) = model.local_checkpoint_dir() else {
                    return Ok(model.worker_model_id());
                };
                let path = checkpoint.as_path();
                let raw = path
                    .to_str()
                    .context("--model must be UTF-8 for session.open")?;
                if raw.trim() != raw {
                    bail!("--model {path:?} cannot round-trip through session.open");
                }
                Ok(raw.to_owned())
            })
            .transpose()
    }

    /// Project the same worker selection onto a session request to an already-running daemon.
    pub fn to_open_session_args(&self, db: String) -> Result<OpenSessionArgs> {
        let anchored = self.anchored_cartridge()?;
        let cartridge = anchored.cli_arg().map(|arg| -> Result<String> {
            let raw = arg.into_string().map_err(|_| anyhow!("--cartridge must be UTF-8 for session.open"))?;
            if CartridgeRequestSpec::from_optional_str(Some(&raw)) != anchored {
                bail!("--cartridge {raw:?} cannot round-trip through session.open");
            }
            Ok(raw)
        }).transpose()?;
        Ok(OpenSessionArgs {
            db,
            model: self.wire_model_id()?,
            cartridge,
            worker_cmd: self.worker_cmd.clone(),
            model_family: self.model_family.clone(),
            allow_cartridge_model_mismatch: self.allow_cartridge_model_mismatch.then_some(true),
            ..OpenSessionArgs::default()
        })
    }

    fn anchored_cartridge(&self) -> Result<CartridgeRequestSpec> {
        let cwd = std::env::current_dir().context("failed resolving client working directory")?;
        Ok(self.default_cartridge.clone().anchor_client_path(&cwd)?)
    }

    pub(super) fn daemon_argv(&self, socket_path: &Path) -> Result<Vec<OsString>> {
        fn option(flag: &str, value: impl AsRef<OsStr>) -> OsString {
            let mut arg = OsString::from(flag);
            arg.push("=");
            arg.push(value);
            arg
        }

        let mut args = vec![OsString::from("rpc"), option("--unix-socket", socket_path)];
        if let Some(model) = self.wire_model_id()? {
            args.push(option("--resolved-default-model", model));
        }
        if let Some(arg) = self.anchored_cartridge()?.cli_arg() {
            args.push(option("--default-cartridge", arg));
        }
        if let Some(cmd) = &self.worker_cmd {
            args.push(option("--worker-cmd", cmd));
        }
        if let Some(family) = &self.model_family {
            args.push(option("--model-family", family));
        }
        if self.allow_cartridge_model_mismatch {
            args.push("--allow-cartridge-model-mismatch".into());
        }
        Ok(args)
    }
}

impl TryFrom<DaemonSpawnConfig> for RpcServerCliArgs {
    type Error = anyhow::Error;

    fn try_from(config: DaemonSpawnConfig) -> Result<Self> {
        Ok(Self {
            default_model: config
                .wire_model_id()?
                .unwrap_or_else(|| Self::DEFAULT_MODEL.to_owned()),
            default_cartridge: config.anchored_cartridge()?,
            worker_cmd: config.worker_cmd,
            model_family: config.model_family,
            allow_cartridge_model_mismatch: config.allow_cartridge_model_mismatch,
        })
    }
}

/// Return the effective POSIX UID of the current process (`0` subprocesses, immune to `$UID`).
#[must_use]
pub fn current_effective_uid() -> u32 {
    // SAFETY: POSIX `geteuid()` is async-signal-safe, takes no arguments, and always succeeds.
    #[allow(clippy::useless_conversion)]
    u32::from(unsafe { nix::libc::geteuid() })
}

fn verify_unix_stream_peer_uid(
    stream: &UnixStream,
    socket_path: &Path,
    expected_uid: u32,
) -> Result<()> {
    let actual_uid = peer_cred::stream_peer_effective_uid(stream).with_context(|| {
        format!(
            "failed verifying peer credentials (SO_PEERCRED) on Portia session socket {:?}",
            socket_path
        )
    })?;
    if actual_uid != expected_uid {
        bail!(
            "refusing to talk to untrusted listener on {:?}: socket peer UID {actual_uid} does not match current effective UID {expected_uid}",
            socket_path
        );
    }
    Ok(())
}

/// Resolve `--socket <PATH>`, falling back to `$PORTIA_SESSION_SOCKET`, then `/tmp/portia-session-$UID.sock`.
#[must_use]
pub fn resolve_default_session_socket_path(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(env_sock) = std::env::var("PORTIA_SESSION_SOCKET") {
        let trimmed = env_sock.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from(format!("/tmp/portia-session-{}.sock", current_effective_uid()))
}

pub(super) fn rpc_call_unix_socket_with_expected_uid(
    socket_path: &Path,
    method: &str,
    params: Value,
    io_timeout: Option<Duration>,
    expected_uid: u32,
) -> Result<Value> {
    validate_unix_socket_path_len(socket_path)?;
    let mut stream = UnixStream::connect(socket_path).with_context(|| {
        format!(
            "failed connecting to Portia session daemon at {:?} (run `portia-cli session open --db ...` or `portia-cli rpc --unix-socket {:?}`)",
            socket_path, socket_path
        )
    })?;
    verify_unix_stream_peer_uid(&stream, socket_path, expected_uid)?;
    if let Some(dur) = io_timeout {
        let _ = stream.set_read_timeout(Some(dur));
        let _ = stream.set_write_timeout(Some(dur));
    }
    let req = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params,
    }))?;
    stream.write_all(req.as_bytes())?;
    stream.write_all(b"\n")?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let raw_line = read_jsonl_rpc_message(&mut reader)?
        .ok_or_else(|| anyhow!("unexpected EOF reading RPC response for {method:?}"))?;
    let parsed: JsonRpcResponse = serde_json::from_str(&raw_line)
        .with_context(|| format!("invalid JSON-RPC response on {method:?}: {raw_line:?}"))?;
    match parsed.outcome {
        JsonRpcOutcome::Result(val) => Ok(val),
        JsonRpcOutcome::Error(err) => {
            if let Some(ref data) = err.data {
                bail!("RPC error ({}): {} | data={data}", err.code, err.message);
            }
            bail!("RPC error ({}): {}", err.code, err.message)
        }
    }
}

fn rpc_call_unix_socket_with_timeout(
    socket_path: &Path,
    method: &str,
    params: Value,
    io_timeout: Option<Duration>,
) -> Result<Value> {
    rpc_call_unix_socket_with_expected_uid(
        socket_path,
        method,
        params,
        io_timeout,
        current_effective_uid(),
    )
}

/// Execute one synchronous `JSON-RPC 2.0` call against `socket_path` and return the unwrapped `result`.
pub fn rpc_call_unix_socket(socket_path: &Path, method: &str, params: Value) -> Result<Value> {
    rpc_call_unix_socket_with_timeout(socket_path, method, params, None)
}

fn ping_daemon_bounded(socket_path: &Path) -> bool {
    rpc_call_unix_socket_with_timeout(socket_path, "ping", json!({}), Some(PING_PROBE_TIMEOUT))
        .is_ok()
}

fn open_unlinked_stderr_capture(socket_path: &Path) -> Option<(File, Stdio)> {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let parent = socket_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("/tmp"));
    let tmp_path = parent.join(format!(
        ".portia-daemon-stderr-{}-{}-{n}.log",
        current_effective_uid(),
        std::process::id()
    ));
    let reader_file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(&tmp_path)
        .ok()?;
    let writer_file = reader_file.try_clone().ok();
    let _ = std::fs::remove_file(&tmp_path);
    Some((reader_file, Stdio::from(writer_file?)))
}

fn read_captured_stderr(file: Option<&mut File>) -> String {
    let Some(f) = file else {
        return String::new();
    };
    let _ = f.seek(SeekFrom::Start(0));
    let mut buf = Vec::new();
    let _ = f.take(16 * 1024).read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).trim().to_string()
}

/// Ensure a live `portia-cli rpc --unix-socket <socket_path>` daemon responds to `"ping"`.
/// If not listening yet, spawns `std::env::current_exe()? rpc --unix-socket <socket_path>` detached
/// in its own process group and waits up to `5s` for `"ping"` readiness.
pub fn ensure_daemon_listening_or_spawn(
    socket_path: &Path,
    cfg: &DaemonSpawnConfig,
) -> Result<bool> {
    validate_unix_socket_path_len(socket_path)?;
    let args = cfg.daemon_argv(socket_path)?;
    if ping_daemon_bounded(socket_path) {
        return Ok(false);
    }

    let spawn_lock_path = socket_sidecar_lock_path(socket_path, ".spawn.lock");
    let _spawn_lock = AdvisoryFlockGuard::acquire(&spawn_lock_path)?;
    if ping_daemon_bounded(socket_path) {
        return Ok(false);
    }

    let exe = std::env::current_exe().context("failed resolving current portia-cli executable")?;
    let mut cmd = Command::new(&exe);
    cmd.args(args);

    let (mut stderr_reader, stderr_stdio) = match open_unlinked_stderr_capture(socket_path) {
        Some((rf, st)) => (Some(rf), st),
        None => (None, Stdio::null()),
    };
    cmd.current_dir("/")
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_stdio);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed spawning background RPC daemon {:?}", exe))?;

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if ping_daemon_bounded(socket_path) {
            return Ok(true);
        }
        if let Some(status) = child.try_wait()? {
            if ping_daemon_bounded(socket_path) {
                return Ok(false);
            }
            let detail = read_captured_stderr(stderr_reader.as_mut());
            if detail.is_empty() {
                bail!(
                    "background RPC daemon exited prematurely with status {status} while binding {:?}",
                    socket_path
                );
            }
            bail!(
                "background RPC daemon exited prematurely with status {status} while binding {:?}: {detail}",
                socket_path
            );
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let detail = read_captured_stderr(stderr_reader.as_mut());
            if detail.is_empty() {
                bail!(
                    "timed out after 5s waiting for background RPC daemon at {:?}",
                    socket_path
                );
            }
            bail!(
                "timed out after 5s waiting for background RPC daemon at {:?}: {detail}",
                socket_path
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}
