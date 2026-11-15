//! Bounded `8 MiB` JSONL stdout line framing, 32-line stderr tail ring buffer,
//! legacy single-layer capture merging, and Nix/CUDA library path setup for
//! [`crate::stdio_client::StdioQwenWorkerClient`].

use crate::protocol::CapturedLayerState;
use anyhow::{Context, Result};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_compiler::wire_layer::LayerMap;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{ChildStderr, ChildStdout, Command};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Default per-RPC timeout (`300s`, overridable via `PORTIA_WORKER_TIMEOUT_SECS`).
pub const DEFAULT_WORKER_RPC_TIMEOUT_SECS: u64 = 300;
/// Maximum single JSONL line accepted from the Python worker stdout (`8 MiB`).
pub const MAX_WORKER_LINE_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const WORKER_STDOUT_CHANNEL_BOUND: usize = 64;
pub(crate) const MAX_STDERR_TAIL_LINES: usize = 32;

pub(crate) fn default_worker_rpc_timeout() -> Duration {
    if let Ok(raw) = std::env::var("PORTIA_WORKER_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            if secs > 0 {
                return Duration::from_secs(secs);
            }
        }
    }
    Duration::from_secs(DEFAULT_WORKER_RPC_TIMEOUT_SECS)
}

pub(crate) fn apply_runtime_ld_library_path(cmd: &mut Command) {
    let mut dirs: Vec<String> = Vec::new();
    for env_key in ["PORTIA_EXTRA_LD_LIBRARY_PATH", "NIX_LD_LIBRARY_PATH"] {
        if let Ok(raw) = std::env::var(env_key) {
            for entry in raw.split(':').map(str::trim).filter(|s| !s.is_empty()) {
                if Path::new(entry).is_dir() && !dirs.iter().any(|d| d == entry) {
                    dirs.push(entry.to_string());
                }
            }
        }
    }
    if Path::new("/run/opengl-driver/lib").is_dir()
        && !dirs.iter().any(|d| d == "/run/opengl-driver/lib")
    {
        dirs.push("/run/opengl-driver/lib".to_string());
    }
    if !dirs.is_empty() {
        let prefix = dirs.join(":");
        let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let combined = if existing.is_empty() {
            prefix
        } else {
            format!("{prefix}:{existing}")
        };
        cmd.env("LD_LIBRARY_PATH", combined);
    }
}

pub(crate) fn load_manifest_mode_grammars_and_banks(
    cartridge_path: &Path,
) -> Result<(BTreeMap<Mode, GrammarCartridgeSpec>, BTreeSet<CartridgeBank>)> {
    let raw = std::fs::read_to_string(cartridge_path).with_context(|| {
        format!("failed to read cartridge manifest JSON at {}", cartridge_path.display())
    })?;
    let bundle = WireCartridgeManifestJson::from_json_str(&raw).with_context(|| {
        format!("invalid cartridge manifest JSON at {}", cartridge_path.display())
    })?;
    let banks = bundle.banks.keys().map(|k| k.bank()).collect();
    Ok((bundle.mode_grammars, banks))
}

pub(crate) fn merge_legacy_capture(
    mut layers: LayerMap<CapturedLayerState>,
    legacy: Option<Vec<f32>>,
    fallback_layer: Option<usize>,
) -> LayerMap<CapturedLayerState> {
    if layers.is_empty() {
        if let (Some(vec), Some(layer)) = (legacy, fallback_layer) {
            layers.insert(
                LayerIndex(layer),
                CapturedLayerState {
                    pre_mlp: vec.into_iter().map(f64::from).collect(),
                    residual: None,
                },
            );
        }
    }
    layers
}

pub(crate) fn spawn_stdout_line_reader(stdout: ChildStdout) -> Receiver<std::io::Result<String>> {
    let (tx, rx) = mpsc::sync_channel(WORKER_STDOUT_CHANNEL_BOUND);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match (&mut reader)
                .take((MAX_WORKER_LINE_BYTES + 1) as u64)
                .read_line(&mut line)
            {
                Ok(0) => break,
                Ok(_) => {
                    let body_len = line.strip_suffix('\n').map_or(line.len(), |s| {
                        s.strip_suffix('\r').map_or(s.len(), str::len)
                    });
                    if body_len > MAX_WORKER_LINE_BYTES {
                        let _ = tx.send(Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "worker stdout line exceeded MAX_WORKER_LINE_BYTES ({MAX_WORKER_LINE_BYTES} bytes)"
                            ),
                        )));
                        break;
                    }
                    if tx.send(Ok(line)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        }
    });
    rx
}

pub(crate) fn spawn_stderr_drain(stderr: ChildStderr) -> Arc<Mutex<Vec<String>>> {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let buf_clone = Arc::clone(&buf);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let trimmed = line.trim_end().to_string();
                    if !trimmed.is_empty() {
                        if let Ok(mut guard) = buf_clone.lock() {
                            if guard.len() >= MAX_STDERR_TAIL_LINES {
                                guard.remove(0);
                            }
                            guard.push(trimmed);
                        }
                    }
                }
            }
        }
    });
    buf
}
