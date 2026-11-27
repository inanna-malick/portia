//! Unix domain socket transport (`--unix-socket <PATH>`), POSIX `flock` + `SUN_LEN` guards,
//! and auto-spawning `JSON-RPC 2.0` client for `portia-rpc`.

pub mod client;
pub mod flock;
pub mod unix_socket;

pub use client::{
    current_effective_uid, ensure_daemon_listening_or_spawn, resolve_default_session_socket_path,
    rpc_call_unix_socket, DaemonSpawnConfig,
};
pub use flock::{validate_unix_socket_path_len, MAX_UNIX_SOCKET_PATH_BYTES};
pub use unix_socket::{serve_unix_socket, serve_unix_socket_async};
