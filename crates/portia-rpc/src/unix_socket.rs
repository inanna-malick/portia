//! Local Unix domain socket listener (`--unix-socket <PATH>`) for [`SessionFleetServer`].

use super::protocol::{read_jsonl_rpc_message, write_jsonl_rpc_response};
use super::server::SessionFleetServer;
use super::types::RpcServerCliArgs;
use anyhow::{bail, Context, Result};
use std::io::{BufReader, BufWriter};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct SocketCleanupGuard {
    path: PathBuf,
}

impl Drop for SocketCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn handle_client_stream(
    stream: UnixStream,
    server: &Arc<Mutex<SessionFleetServer>>,
    shutdown_flag: &Arc<AtomicBool>,
    socket_path: &Path,
) {
    let Ok(write_half) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut writer = BufWriter::new(write_half);

    while let Ok(Some(raw_json)) = read_jsonl_rpc_message(&mut reader) {
        let (maybe_resp, should_shutdown) = {
            let mut guard = server
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let resp = guard.handle_raw_line(&raw_json);
            (resp, guard.shutdown_requested())
        };
        if let Some(resp) = maybe_resp {
            if write_jsonl_rpc_response(&mut writer, &resp).is_err() {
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

/// Bind `socket_path` (`0600`) and serve concurrent/sequential newline-delimited `JSON-RPC 2.0`
/// clients against a shared [`SessionFleetServer`] until `"daemon.shutdown"`.
pub fn serve_unix_socket(socket_path: &Path, defaults: RpcServerCliArgs) -> Result<()> {
    if socket_path.exists() {
        if UnixStream::connect(socket_path).is_ok() {
            bail!(
                "Unix domain socket {:?} already has an active listener",
                socket_path
            );
        }
        std::fs::remove_file(socket_path)
            .with_context(|| format!("failed removing stale socket {:?}", socket_path))?;
    }
    if let Some(parent) = socket_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed creating socket parent directory {:?}", parent)
            })?;
        }
    }

    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("failed binding Unix domain socket {:?}", socket_path))?;
    let _cleanup = SocketCleanupGuard {
        path: socket_path.to_path_buf(),
    };
    std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("failed setting 0600 permissions on {:?}", socket_path))?;

    let server = Arc::new(Mutex::new(SessionFleetServer::new(defaults)));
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

    server
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .shutdown_all();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::rpc_call_unix_socket;
    use serde_json::json;

    #[test]
    fn unix_socket_server_handles_requests_and_shuts_down_cleanly() {
        let td = tempfile::tempdir().unwrap();
        let sock = td.path().join("portia-test.sock");
        let sock_bg = sock.clone();
        let handle = std::thread::spawn(move || {
            serve_unix_socket(
                &sock_bg,
                RpcServerCliArgs {
                    default_model: "0.8b-base".to_string(),
                    default_cartridge: None,
                    worker_cmd: None,
                    model_family: None,
                    allow_cartridge_model_mismatch: false,
                },
            )
            .unwrap();
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            if let Ok(pong) = rpc_call_unix_socket(&sock, "ping", json!({})) {
                assert_eq!(pong, json!({"pong": true}));
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for Unix socket listener"
            );
            std::thread::sleep(std::time::Duration::from_millis(15));
        }

        let listed = rpc_call_unix_socket(&sock, "session.list", json!({})).unwrap();
        assert_eq!(listed, json!({"count": 0, "sessions": []}));

        let shut = rpc_call_unix_socket(&sock, "daemon.shutdown", json!({})).unwrap();
        assert_eq!(shut["status"], json!("shutting_down"));
        handle.join().unwrap();
        assert!(!sock.exists(), "socket file must be unlinked on shutdown");
    }
}
