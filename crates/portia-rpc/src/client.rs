//! Unix domain socket `JSON-RPC 2.0` client and detached background daemon auto-launcher
//! for `portia-cli session`.

use super::protocol::{read_jsonl_rpc_message, JsonRpcOutcome, JsonRpcResponse};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufReader, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Startup configuration forwarded when `session open` auto-spawns a background `rpc --unix-socket` daemon.
#[derive(Debug, Clone, Default)]
pub struct DaemonSpawnConfig {
    pub default_model: Option<String>,
    pub default_cartridge: Option<PathBuf>,
    pub worker_cmd: Option<String>,
    pub model_family: Option<String>,
    pub allow_cartridge_model_mismatch: bool,
}

fn current_effective_uid() -> u32 {
    if let Ok(meta) = std::fs::metadata("/proc/self") {
        return meta.uid();
    }
    if let Ok(uid_str) = std::env::var("UID") {
        if let Ok(uid) = uid_str.trim().parse::<u32>() {
            return uid;
        }
    }
    if let Ok(out) = Command::new("id").arg("-u").output() {
        if out.status.success() {
            if let Ok(uid) = String::from_utf8_lossy(&out.stdout).trim().parse::<u32>() {
                return uid;
            }
        }
    }
    0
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

/// Execute one synchronous `JSON-RPC 2.0` call against `socket_path` and return the unwrapped `result`.
pub fn rpc_call_unix_socket(socket_path: &Path, method: &str, params: Value) -> Result<Value> {
    let mut stream = UnixStream::connect(socket_path).with_context(|| {
        format!(
            "failed connecting to Portia session daemon at {:?} (run `portia-cli session open --db ...` or `portia-cli rpc --unix-socket {:?}`)",
            socket_path, socket_path
        )
    })?;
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
            bail!("RPC error ({}): {}", err.code, err.message)
        }
    }
}

/// Ensure a live `portia-cli rpc --unix-socket <socket_path>` daemon responds to `"ping"`.
/// If not listening yet, spawns `std::env::current_exe()? rpc --unix-socket <socket_path>` detached
/// in the background and waits up to `5s` for `"ping"` readiness.
pub fn ensure_daemon_listening_or_spawn(
    socket_path: &Path,
    cfg: &DaemonSpawnConfig,
) -> Result<bool> {
    if rpc_call_unix_socket(socket_path, "ping", json!({})).is_ok() {
        return Ok(false);
    }

    let exe = std::env::current_exe().context("failed resolving current portia-cli executable")?;
    let mut cmd = Command::new(&exe);
    cmd.arg("rpc").arg("--unix-socket").arg(socket_path);
    if let Some(ref model) = cfg.default_model {
        cmd.arg("--default-model").arg(model);
    }
    if let Some(ref cart) = cfg.default_cartridge {
        cmd.arg("--default-cartridge").arg(cart);
    }
    if let Some(ref wcmd) = cfg.worker_cmd {
        cmd.arg("--worker-cmd").arg(wcmd);
    }
    if let Some(ref fam) = cfg.model_family {
        cmd.arg("--model-family").arg(fam);
    }
    if cfg.allow_cartridge_model_mismatch {
        cmd.arg("--allow-cartridge-model-mismatch");
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed spawning background RPC daemon {:?}", exe))?;

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if rpc_call_unix_socket(socket_path, "ping", json!({})).is_ok() {
            return Ok(true);
        }
        if let Some(status) = child.try_wait()? {
            if rpc_call_unix_socket(socket_path, "ping", json!({})).is_ok() {
                return Ok(false);
            }
            bail!(
                "background RPC daemon exited prematurely with status {status} while binding {:?}",
                socket_path
            );
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            bail!(
                "timed out after 5s waiting for background RPC daemon at {:?}",
                socket_path
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}
