//! Local Unix domain socket listener (`--unix-socket <PATH>`) for [`SessionFleetServer`].
//!
//! Enforces Darwin's `SUN_LEN <= 103`-byte path limit up front, refuses to unlink regular files,
//! directories, or symlinks (`symlink_metadata` + `FileTypeExt::is_socket()`), serializes stale
//! socket recovery + `bind` via POSIX `flock` on `<sock>.lock`, and verifies `(dev, ino)` before
//! unlinking on shutdown.

use super::protocol::{
    read_next_rpc_frame, write_jsonl_rpc_response, write_jsonl_rpc_wire_reply, JsonRpcResponse,
    RpcFrameReadOutcome, JSONRPC_INVALID_REQUEST, JSONRPC_PARSE_ERROR,
};
use super::server::SessionFleetServer;
use super::types::RpcServerCliArgs;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Maximum UTF-8/OS byte length of a portable Unix domain socket path: Darwin's `sockaddr_un.sun_path`
/// (`SUN_LEN`) is `104` bytes including the trailing NUL byte (`103` path bytes max).
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 103;

const LOCK_EX: std::os::raw::c_int = 2;
const LOCK_UN: std::os::raw::c_int = 8;

unsafe extern "C" {
    fn flock(fd: std::os::raw::c_int, operation: std::os::raw::c_int) -> std::os::raw::c_int;
}

/// Advisory `flock(LOCK_EX)` file guard used to serialize daemon auto-spawn and socket bind.
pub(crate) struct AdvisoryFlockGuard {
    file: File,
}

impl AdvisoryFlockGuard {
    pub(crate) fn acquire(lock_path: &Path) -> Result<Self> {
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed creating lock parent directory {:?}", parent)
                })?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(lock_path)
            .with_context(|| format!("failed opening advisory lockfile {:?}", lock_path))?;
        loop {
            // SAFETY: `file.as_raw_fd()` is a live open file descriptor owned by `file`.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                return Ok(Self { file });
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err)
                .with_context(|| format!("flock(LOCK_EX) failed on {:?}", lock_path));
        }
    }
}

impl Drop for AdvisoryFlockGuard {
    fn drop(&mut self) {
        // SAFETY: `self.file.as_raw_fd()` remains valid until `self.file` drops after `Drop::drop`.
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

#[must_use]
pub(crate) fn socket_sidecar_lock_path(socket_path: &Path, suffix: &str) -> PathBuf {
    let mut os = socket_path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Validate `socket_path` is non-empty and fits Darwin's `104`-byte `sockaddr_un.sun_path` (`<= 103` bytes).
pub fn validate_unix_socket_path_len(socket_path: &Path) -> Result<()> {
    let raw_bytes = socket_path.as_os_str().as_encoded_bytes();
    if raw_bytes.is_empty() {
        bail!("Unix domain socket path must not be empty");
    }
    if raw_bytes.len() > MAX_UNIX_SOCKET_PATH_BYTES {
        bail!(
            "Unix domain socket path {:?} is {} bytes, exceeding Darwin/macOS SUN_LEN limit of 104 bytes ({} path bytes + NUL); use a shorter path such as /tmp/portia-<id>.sock",
            socket_path,
            raw_bytes.len(),
            MAX_UNIX_SOCKET_PATH_BYTES
        );
    }
    Ok(())
}

struct SocketCleanupGuard {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

impl Drop for SocketCleanupGuard {
    fn drop(&mut self) {
        if let Ok(meta) = std::fs::symlink_metadata(&self.path) {
            if meta.file_type().is_socket() && meta.dev() == self.dev && meta.ino() == self.ino {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}

fn probe_active_listener(socket_path: &Path) -> bool {
    let Ok(stream) = UnixStream::connect(socket_path) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    true
}

fn prepare_socket_path_for_bind(socket_path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(socket_path) {
        Ok(meta) => {
            let ft = meta.file_type();
            if !ft.is_socket() {
                let kind = if ft.is_symlink() {
                    "symlink (or dangling symlink)"
                } else if ft.is_dir() {
                    "directory"
                } else {
                    "non-socket file"
                };
                bail!(
                    "refusing to unlink or overwrite {kind} at --unix-socket path {:?}",
                    socket_path
                );
            }
            if probe_active_listener(socket_path) {
                bail!(
                    "Unix domain socket {:?} already has an active listener",
                    socket_path
                );
            }
            std::fs::remove_file(socket_path)
                .with_context(|| format!("failed removing stale socket {:?}", socket_path))?;
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed inspecting socket path {:?}", socket_path));
        }
    }
    Ok(())
}

fn handle_client_stream(
    stream: UnixStream,
    server: &Arc<SessionFleetServer>,
    shutdown_flag: &Arc<AtomicBool>,
    socket_path: &Path,
) {
    let Ok(write_half) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut writer = BufWriter::new(write_half);

    loop {
        match read_next_rpc_frame(&mut reader) {
            Ok(RpcFrameReadOutcome::Eof) | Err(_) => break,
            Ok(RpcFrameReadOutcome::OversizedFrame { limit_bytes }) => {
                let err_resp = JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    format!("JSON-RPC frame exceeded maximum size ({limit_bytes} bytes)"),
                );
                let _ = write_jsonl_rpc_response(&mut writer, &err_resp);
                break;
            }
            Ok(RpcFrameReadOutcome::InvalidUtf8) => {
                let err_resp = JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    "JSON-RPC frame contained invalid UTF-8 bytes",
                );
                let _ = write_jsonl_rpc_response(&mut writer, &err_resp);
                break;
            }
            Ok(RpcFrameReadOutcome::Frame(raw_json)) => {
                let maybe_reply = server.handle_raw_wire_line(&raw_json);
                let should_shutdown = server.shutdown_requested();
                if let Some(reply) = maybe_reply {
                    if write_jsonl_rpc_wire_reply(&mut writer, &reply).is_err() {
                        break;
                    }
                }
                if should_shutdown {
                    if !shutdown_flag.swap(true, Ordering::SeqCst) {
                        let _ = UnixStream::connect(socket_path);
                    }
                    break;
                }
            }
        }
    }
}

/// Bind `socket_path` (`0600`) and serve concurrent/sequential newline-delimited `JSON-RPC 2.0`
/// clients against a shared [`SessionFleetServer`] until `"daemon.shutdown"`.
pub fn serve_unix_socket(socket_path: &Path, defaults: RpcServerCliArgs) -> Result<()> {
    validate_unix_socket_path_len(socket_path)?;
    if let Some(parent) = socket_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed creating socket parent directory {:?}", parent)
            })?;
        }
    }

    let bind_lock_path = socket_sidecar_lock_path(socket_path, ".lock");
    let (listener, cleanup_guard) = {
        let _bind_lock = AdvisoryFlockGuard::acquire(&bind_lock_path)?;
        prepare_socket_path_for_bind(socket_path)?;
        let listener = UnixListener::bind(socket_path)
            .with_context(|| format!("failed binding Unix domain socket {:?}", socket_path))?;
        std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed setting 0600 permissions on {:?}", socket_path))?;
        let bound_meta = std::fs::symlink_metadata(socket_path)
            .with_context(|| format!("failed reading bound socket metadata {:?}", socket_path))?;
        let guard = SocketCleanupGuard {
            path: socket_path.to_path_buf(),
            dev: bound_meta.dev(),
            ino: bound_meta.ino(),
        };
        (listener, guard)
    };
    let _cleanup = cleanup_guard;

    let server = Arc::new(SessionFleetServer::new(defaults));
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let sock_buf = socket_path.to_path_buf();

    std::thread::scope(|scope| -> Result<()> {
        for incoming in listener.incoming() {
            if shutdown_flag.load(Ordering::SeqCst) {
                break;
            }
            let stream = match incoming {
                Ok(s) => s,
                Err(err) => {
                    if shutdown_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    return Err(err).context("failed accepting Unix socket connection");
                }
            };
            let srv = Arc::clone(&server);
            let flag = Arc::clone(&shutdown_flag);
            let path_clone = sock_buf.clone();
            scope.spawn(move || {
                handle_client_stream(stream, &srv, &flag, &path_clone);
            });
        }
        Ok(())
    })?;

    server.shutdown_all();
    Ok(())
}

#[cfg(test)]
#[path = "unix_socket_tests.rs"]
mod tests;
