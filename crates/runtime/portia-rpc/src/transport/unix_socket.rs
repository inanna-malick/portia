//! `tokio` Unix domain socket listener (`--unix-socket <PATH>`) for [`crate::server::SessionFleetServer`].
//!
//! Enforces Darwin's `SUN_LEN <= 103`-byte path limit up front, refuses to unlink regular files,
//! directories, or symlinks (`symlink_metadata` + `FileTypeExt::is_socket()`), serializes stale
//! socket recovery + `bind` via POSIX `flock` on `<sock>.lock`, coordinates clean `"daemon.shutdown"`
//! cancellation across accept and idle client tasks via `tokio::sync::watch` + `JoinSet` (`0`
//! loopback self-connect wakeup hacks), offloads synchronous DB/worker dispatch onto
//! `tokio::task::spawn_blocking`, and verifies `(dev, ino)` before unlinking on shutdown.

use super::flock::{
    socket_sidecar_lock_path, validate_unix_socket_path_len, AdvisoryFlockGuard,
};
use crate::protocol::{
    read_next_rpc_frame_async, write_jsonl_rpc_response_async, write_jsonl_rpc_wire_reply_async,
    JsonRpcResponse, RpcFrameReadOutcome, JSONRPC_INVALID_REQUEST, JSONRPC_PARSE_ERROR,
};
use crate::server::SessionFleetServer;
use crate::types::RpcServerCliArgs;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener as StdUnixListener, UnixStream as StdUnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{BufReader, BufWriter};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use tokio::task::JoinSet;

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
    StdUnixStream::connect(socket_path).is_ok()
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

fn bind_guarded_std_listener(socket_path: &Path) -> Result<(StdUnixListener, SocketCleanupGuard)> {
    validate_unix_socket_path_len(socket_path)?;
    if let Some(parent) = socket_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed creating socket parent directory {:?}", parent)
            })?;
        }
    }

    let bind_lock_path = socket_sidecar_lock_path(socket_path, ".lock");
    let _bind_lock = AdvisoryFlockGuard::acquire(&bind_lock_path)?;
    prepare_socket_path_for_bind(socket_path)?;
    let listener = StdUnixListener::bind(socket_path)
        .with_context(|| format!("failed binding Unix domain socket {:?}", socket_path))?;
    std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("failed setting 0600 permissions on {:?}", socket_path))?;
    listener
        .set_nonblocking(true)
        .with_context(|| format!("failed setting nonblocking mode on {:?}", socket_path))?;
    let bound_meta = std::fs::symlink_metadata(socket_path)
        .with_context(|| format!("failed reading bound socket metadata {:?}", socket_path))?;
    let guard = SocketCleanupGuard {
        path: socket_path.to_path_buf(),
        dev: bound_meta.dev(),
        ino: bound_meta.ino(),
    };
    Ok((listener, guard))
}

async fn handle_client_stream_async(
    stream: UnixStream,
    server: Arc<SessionFleetServer>,
    shutdown_tx: watch::Sender<bool>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let frame_outcome = tokio::select! {
            biased;
            _ = shutdown_rx.changed() => break,
            res = read_next_rpc_frame_async(&mut reader) => res,
        };

        match frame_outcome {
            Ok(RpcFrameReadOutcome::Eof) | Err(_) => break,
            Ok(RpcFrameReadOutcome::OversizedFrame { limit_bytes }) => {
                let err_resp = JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    format!("JSON-RPC frame exceeded maximum size ({limit_bytes} bytes)"),
                );
                let _ = write_jsonl_rpc_response_async(&mut writer, &err_resp).await;
                break;
            }
            Ok(RpcFrameReadOutcome::InvalidUtf8) => {
                let err_resp = JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    "JSON-RPC frame contained invalid UTF-8 bytes",
                );
                let _ = write_jsonl_rpc_response_async(&mut writer, &err_resp).await;
                break;
            }
            Ok(RpcFrameReadOutcome::Frame(raw_json)) => {
                let srv = Arc::clone(&server);
                let Ok((maybe_reply, should_shutdown)) = tokio::task::spawn_blocking(move || {
                    let reply = srv.handle_raw_wire_line(&raw_json);
                    let shut = srv.shutdown_requested();
                    (reply, shut)
                })
                .await
                else {
                    break;
                };
                if let Some(reply) = maybe_reply {
                    if write_jsonl_rpc_wire_reply_async(&mut writer, &reply)
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                if should_shutdown {
                    let _ = shutdown_tx.send_replace(true);
                    break;
                }
            }
        }
    }
}

async fn serve_bound_listener_async(
    std_listener: StdUnixListener,
    defaults: RpcServerCliArgs,
) -> Result<()> {
    let listener =
        UnixListener::from_std(std_listener).context("failed registering tokio UnixListener")?;
    let server = Arc::new(SessionFleetServer::new(defaults));
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    let mut client_tasks: JoinSet<()> = JoinSet::new();
    let mut last_backoff_warn: Option<std::time::Instant> = None;

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        tokio::select! {
            biased;
            _ = shutdown_rx.changed() => break,
            Some(_) = client_tasks.join_next(), if !client_tasks.is_empty() => {}
            accept_res = listener.accept() => {
                let (stream, _addr) = match accept_res {
                    Ok(pair) => pair,
                    Err(err) => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                        if matches!(
                            err.raw_os_error(),
                            Some(nix::libc::EBADF | nix::libc::EINVAL | nix::libc::ENOTSOCK)
                        ) {
                            return Err(err).context("failed accepting Unix socket connection");
                        }
                        if matches!(
                            err.kind(),
                            std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock
                        ) {
                            continue;
                        }
                        if matches!(
                            err.kind(),
                            std::io::ErrorKind::ConnectionAborted
                                | std::io::ErrorKind::ConnectionReset
                                | std::io::ErrorKind::TimedOut
                        ) {
                            continue;
                        }
                        let now = std::time::Instant::now();
                        if last_backoff_warn
                            .is_none_or(|prev| now.duration_since(prev) >= Duration::from_secs(5))
                        {
                            last_backoff_warn = Some(now);
                            eprintln!(
                                "portia-rpc: transient accept error on Unix socket (backing off 50ms): {err}"
                            );
                        }
                        tokio::select! {
                            biased;
                            _ = shutdown_rx.changed() => break,
                            _ = tokio::time::sleep(Duration::from_millis(50)) => {}
                        }
                        continue;
                    }
                };
                let srv = Arc::clone(&server);
                let shut_tx = shutdown_tx.clone();
                let shut_rx = shutdown_rx.clone();
                client_tasks.spawn(async move {
                    handle_client_stream_async(stream, srv, shut_tx, shut_rx).await;
                });
            }
        }
    }

    while client_tasks.join_next().await.is_some() {}

    let srv_shutdown = Arc::clone(&server);
    tokio::task::spawn_blocking(move || {
        srv_shutdown.shutdown_all();
    })
    .await
    .context("failed joining fleet shutdown task")?;

    Ok(())
}

/// Asynchronously bind `socket_path` (`0600`) and serve concurrent newline-delimited `JSON-RPC 2.0`
/// clients against a shared [`SessionFleetServer`] until `"daemon.shutdown"`.
pub async fn serve_unix_socket_async(socket_path: &Path, defaults: RpcServerCliArgs) -> Result<()> {
    let sock_buf = socket_path.to_path_buf();
    let (std_listener, _cleanup) =
        tokio::task::spawn_blocking(move || bind_guarded_std_listener(&sock_buf))
            .await
            .context("failed joining Unix socket bind task")??;
    serve_bound_listener_async(std_listener, defaults).await
}

fn run_on_fresh_multi_thread_runtime(
    std_listener: StdUnixListener,
    defaults: RpcServerCliArgs,
) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("failed building tokio runtime for Unix socket RPC server")?;
    rt.block_on(serve_bound_listener_async(std_listener, defaults))
}

/// Bind `socket_path` (`0600`) and serve concurrent/sequential newline-delimited `JSON-RPC 2.0`
/// clients against a shared [`SessionFleetServer`] until `"daemon.shutdown"`.
pub fn serve_unix_socket(socket_path: &Path, defaults: RpcServerCliArgs) -> Result<()> {
    let (std_listener, _cleanup) = bind_guarded_std_listener(socket_path)?;
    match tokio::runtime::Handle::try_current() {
        Ok(handle)
            if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
        {
            tokio::task::block_in_place(|| {
                handle.block_on(serve_bound_listener_async(std_listener, defaults))
            })
        }
        Ok(_) => std::thread::spawn(move || {
            run_on_fresh_multi_thread_runtime(std_listener, defaults)
        })
        .join()
        .map_err(|_| anyhow::anyhow!("Unix socket RPC server thread panicked"))?,
        Err(_) => run_on_fresh_multi_thread_runtime(std_listener, defaults),
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
