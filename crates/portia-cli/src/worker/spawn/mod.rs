//! Subprocess lifecycle, Python/venv resolution, and cartridge provenance handshake
//! on [`StdioQwenWorkerClient`].

mod geometry_capture;
mod stdio_transport;

use super::protocol::{is_unpatched_base_cartridge_sentinel, WorkerRequest, WorkerResponse};
use crate::model_identity::{
    default_cartridge_filename, inspect_runtime_provenance, normalize_model_identifier,
    resolve_model_family, ModelIdentityError, RuntimeProvenance, WorkerLaunchOptions,
};
use anyhow::{bail, Context, Result};
use portia_core::{CartridgeBank, Mode};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(super) const DEFAULT_WORKER_RPC_TIMEOUT_SECS: u64 = 300;
/// Maximum single JSONL line accepted from the Python worker stdout (`64 MiB`).
pub const MAX_WORKER_LINE_BYTES: usize = 64 * 1024 * 1024;
pub(super) const WORKER_STDOUT_CHANNEL_BOUND: usize = 64;

/// Live OS-pipe client that spawns `scripts/portia_qwen_stdio_worker.py` (or any compatible
/// JSON-over-stdio worker) and drives [`portia_core::relay::RelayMachine`] token-by-token.
pub struct StdioQwenWorkerClient {
    pub(super) child: Child,
    pub(super) stdin: ChildStdin,
    pub(super) stdout_rx: Receiver<std::io::Result<String>>,
    pub(super) stderr_log: Arc<Mutex<Vec<String>>>,
    pub(super) rpc_timeout: Duration,
    pub(super) capture_layer: Option<usize>,
    pub(super) captured_pre_mlp_trace: Vec<Vec<f32>>,
    pub(super) manifest_mode_grammars: BTreeMap<Mode, portia_core::GrammarCartridgeSpec>,
    pub(super) mounted_cartridge: super::protocol::MountedCartridgeState,
    pub(super) trace_file: Option<std::fs::File>,
    pub(super) trace_task_id: u64,
    pub provenance: RuntimeProvenance,
}

pub(super) fn load_manifest_mode_grammars_and_banks(
    cartridge_path: &Path,
) -> Result<(
    BTreeMap<Mode, portia_core::GrammarCartridgeSpec>,
    BTreeSet<CartridgeBank>,
)> {
    let raw = std::fs::read_to_string(cartridge_path).with_context(|| {
        format!("failed to read cartridge manifest JSON at {}", cartridge_path.display())
    })?;
    let bundle = portia_compiler::wire::WireCartridgeManifestJson::from_json_str(&raw)
        .with_context(|| {
            format!("invalid cartridge manifest JSON at {}", cartridge_path.display())
        })?;
    let banks = bundle.banks.keys().map(|k| k.bank()).collect();
    Ok((bundle.mode_grammars, banks))
}

fn apply_runtime_ld_library_path(cmd: &mut Command) {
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
        let combined = if existing.is_empty() { prefix } else { format!("{prefix}:{existing}") };
        cmd.env("LD_LIBRARY_PATH", combined);
    }
}

fn run_uv_sync_redirecting_stdout_to_stderr(root: &Path, locked: bool) -> bool {
    let mut cmd = Command::new("uv");
    cmd.arg("sync");
    if locked {
        cmd.arg("--locked");
    }
    cmd.current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::from(std::io::stderr()))
        .stderr(Stdio::inherit());
    cmd.status().is_ok_and(|s| s.success())
}

fn ensure_pinned_worker_venv_if_needed() {
    if std::env::var("PORTIA_PYTHON").ok().is_some_and(|s| !s.trim().is_empty()) {
        return;
    }
    let Some(root) = candidate_asset_roots()
        .into_iter()
        .find(|r| r.join("pyproject.toml").is_file() && r.join("uv.lock").is_file())
    else {
        return;
    };
    let venv_py = root.join(".venv/bin/python");
    let has_transformers_v5 = venv_py.is_file() && {
        let mut cmd = Command::new(&venv_py);
        cmd.arg("-c")
            .arg("import transformers; assert int(transformers.__version__.split('.')[0]) >= 5")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        apply_runtime_ld_library_path(&mut cmd);
        cmd.status().is_ok_and(|st| st.success())
    };
    if !has_transformers_v5 {
        eprintln!(
            "[portia-cli] syncing pinned Python environment (.venv) from {:?}/uv.lock via `uv sync --locked`...",
            root
        );
        if !run_uv_sync_redirecting_stdout_to_stderr(&root, true) {
            let _ = run_uv_sync_redirecting_stdout_to_stderr(&root, false);
        }
    }
}

impl StdioQwenWorkerClient {
    pub fn spawn_default(model: &str, cartridge: Option<&Path>) -> Result<Self> {
        Self::spawn_default_with_options(model, cartridge, &WorkerLaunchOptions::default())
    }

    pub fn spawn_default_with_options(
        model: &str,
        cartridge: Option<&Path>,
        options: &WorkerLaunchOptions,
    ) -> Result<Self> {
        let preflight_cart = resolve_worker_cartridge_path(model, cartridge, options)?;
        let provenance = inspect_runtime_provenance(model, &preflight_cart, options)?;
        ensure_pinned_worker_venv_if_needed();
        let (python_bin, args) = resolve_worker_argv_with_options(model, cartridge, options)?;
        let unpatched_base_trunk = is_unpatched_base_cartridge_sentinel(&preflight_cart);
        let mut manifest_mode_grammars = BTreeMap::new();
        let mut manifest_available_banks = BTreeSet::new();
        if let Some(idx) = args.iter().position(|a| a == "--cartridge-json") {
            if let Some(cart_arg) = args.get(idx + 1) {
                let cart_path = Path::new(cart_arg);
                if !is_unpatched_base_cartridge_sentinel(cart_path) && cart_path.is_file() {
                    let (grammars, banks) = load_manifest_mode_grammars_and_banks(cart_path)?;
                    manifest_mode_grammars = grammars;
                    manifest_available_banks = banks;
                }
            }
        }
        let mounted_cartridge = if unpatched_base_trunk {
            super::protocol::MountedCartridgeState::UnpatchedBaseTrunk
        } else {
            super::protocol::MountedCartridgeState::LoadedManifest {
                available_banks: manifest_available_banks,
            }
        };
        let mut cmd = Command::new(&python_bin);
        cmd.args(&args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        apply_runtime_ld_library_path(&mut cmd);
        let mut child = cmd.spawn().with_context(|| {
            format!("failed to spawn default stdio worker {:?} with args {:?}", python_bin, args)
        })?;
        let stdin = child.stdin.take().context("missing child stdin")?;
        let stdout = child.stdout.take().context("missing child stdout")?;
        let stderr = child.stderr.take().context("missing child stderr")?;
        let mut worker = Self {
            child,
            stdin,
            stdout_rx: stdio_transport::spawn_stdout_line_reader(stdout),
            stderr_log: stdio_transport::spawn_stderr_drain(stderr),
            rpc_timeout: stdio_transport::default_worker_rpc_timeout(),
            capture_layer: None,
            captured_pre_mlp_trace: Vec::new(),
            manifest_mode_grammars,
            mounted_cartridge,
            trace_file: None,
            trace_task_id: 0,
            provenance,
        };
        if let Some(path) = &options.trace_jsonl {
            worker.set_trace_jsonl(path)?;
        }
        match worker.query_stdio_worker(&WorkerRequest::RuntimeMetadata)? {
            WorkerResponse::RuntimeMetadata {
                mut provenance,
                available_banks,
            } => {
                if provenance.cartridge_sha256 != worker.provenance.cartridge_sha256 {
                    bail!("cartridge changed between preflight validation and worker mounting");
                }
                provenance.requested_model = model.to_string();
                worker.provenance = provenance;
                if !unpatched_base_trunk && !available_banks.is_empty() {
                    worker.mounted_cartridge = super::protocol::MountedCartridgeState::LoadedManifest {
                        available_banks,
                    };
                }
            }
            other => bail!("expected runtime_metadata handshake, got {other:?}"),
        }
        worker.trace_record(serde_json::json!({"event":"worker_ready"}))?;
        Ok(worker)
    }

    pub fn spawn_shell(cmd_line: &str) -> Result<Self> {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(cmd_line).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        apply_runtime_ld_library_path(&mut cmd);
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn stdio worker {:?}", cmd_line))?;
        let stdin = child.stdin.take().context("missing child stdin")?;
        let stdout = child.stdout.take().context("missing child stdout")?;
        let stderr = child.stderr.take().context("missing child stderr")?;
        Ok(Self {
            child,
            stdin,
            stdout_rx: stdio_transport::spawn_stdout_line_reader(stdout),
            stderr_log: stdio_transport::spawn_stderr_drain(stderr),
            rpc_timeout: stdio_transport::default_worker_rpc_timeout(),
            capture_layer: None,
            captured_pre_mlp_trace: Vec::new(),
            manifest_mode_grammars: BTreeMap::new(),
            mounted_cartridge: super::protocol::MountedCartridgeState::ShellWorkerAllBanks,
            trace_file: None,
            trace_task_id: 0,
            provenance: RuntimeProvenance::default(),
        })
    }
}

impl Drop for StdioQwenWorkerClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn resolve_default_cartridge_label_for_model(model: &str, cartridge: Option<&Path>) -> String {
    if let Some(p) = cartridge {
        if is_unpatched_base_cartridge_sentinel(p) {
            return "none (Base W_0)".to_string();
        }
        return p.display().to_string();
    }
    if let Ok(env_cart) = std::env::var("PORTIA_CARTRIDGE_JSON") {
        let trimmed = env_cart.trim();
        if !trimmed.is_empty() {
            if is_unpatched_base_cartridge_sentinel(Path::new(trimmed)) {
                return "none (Base W_0, env)".to_string();
            }
            return format!("{trimmed} (env)");
        }
    }
    let normalized = normalize_model_identifier(model);
    let family = resolve_model_family(&normalized, None).ok().flatten();
    if let Some(default_file) = default_cartridge_filename(family.as_deref()) {
        format!("{default_file} (default)")
    } else {
        "unconfigured (pass --cartridge)".to_string()
    }
}

pub fn resolve_default_cartridge_label(cartridge: Option<&Path>) -> String {
    resolve_default_cartridge_label_for_model("Qwen/Qwen3.5-0.8B-Base", cartridge)
}

fn push_unique_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !roots.iter().any(|existing| existing == &candidate) {
        roots.push(candidate);
    }
}

pub(super) fn candidate_asset_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(env_home) = std::env::var("PORTIA_HOME") {
        let trimmed = env_home.trim();
        if !trimmed.is_empty() {
            push_unique_root(&mut roots, PathBuf::from(trimmed));
        }
    }
    push_unique_root(
        &mut roots,
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    );
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            push_unique_root(&mut roots, ancestor.to_path_buf());
        }
        if let Ok(canon_exe) = std::fs::canonicalize(&exe) {
            if canon_exe != exe {
                for ancestor in canon_exe.ancestors().skip(1) {
                    push_unique_root(&mut roots, ancestor.to_path_buf());
                }
            }
        }
    }
    if let Some(workspace_root) = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
    {
        push_unique_root(&mut roots, workspace_root);
    }
    roots
}

pub(super) fn resolve_explicit_cartridge_against_roots(explicit: &Path) -> PathBuf {
    if is_unpatched_base_cartridge_sentinel(explicit) || explicit.is_file() || explicit.is_absolute()
    {
        return explicit.to_path_buf();
    }
    candidate_asset_roots()
        .into_iter()
        .map(|r| r.join(explicit))
        .find(|p| p.is_file())
        .unwrap_or_else(|| explicit.to_path_buf())
}

fn resolve_worker_cartridge_path_with_roots(
    roots: &[PathBuf],
    model: &str,
    cartridge: Option<&Path>,
    options: &WorkerLaunchOptions,
) -> Result<PathBuf> {
    let normalized_model = normalize_model_identifier(model);
    let family = resolve_model_family(&normalized_model, options.model_family.as_deref())?;
    let explicit = cartridge.map(Path::to_path_buf).or_else(|| {
        std::env::var("PORTIA_CARTRIDGE_JSON")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| PathBuf::from(s.trim()))
    });
    if let Some(exp_path) = explicit {
        if is_unpatched_base_cartridge_sentinel(&exp_path) || exp_path.is_file() {
            return Ok(exp_path);
        }
        if exp_path.is_relative() {
            if let Some(found) = roots.iter().map(|r| r.join(&exp_path)).find(|p| p.is_file()) {
                return Ok(found);
            }
        }
        return Err(
            ModelIdentityError::missing_cartridge(normalized_model, family.as_deref(), Some(&exp_path))
                .into(),
        );
    }
    if let Some(name) = default_cartridge_filename(family.as_deref()) {
        if let Some(found) = roots
            .iter()
            .map(|r| r.join("artifacts").join(name))
            .find(|p| p.is_file())
        {
            return Ok(found);
        }
    }
    Err(ModelIdentityError::missing_cartridge(normalized_model, family.as_deref(), None).into())
}

fn resolve_worker_cartridge_path(
    model: &str,
    cartridge: Option<&Path>,
    options: &WorkerLaunchOptions,
) -> Result<PathBuf> {
    resolve_worker_cartridge_path_with_roots(&candidate_asset_roots(), model, cartridge, options)
}

pub fn resolve_default_worker_argv(
    model: &str,
    cartridge: Option<&Path>,
) -> Result<(String, Vec<String>)> {
    resolve_worker_argv_with_options(model, cartridge, &WorkerLaunchOptions::default())
}

fn resolve_worker_argv_with_options(
    model: &str,
    cartridge: Option<&Path>,
    options: &WorkerLaunchOptions,
) -> Result<(String, Vec<String>)> {
    let roots = candidate_asset_roots();
    let normalized_model = normalize_model_identifier(model);
    let python_bin = std::env::var("PORTIA_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            roots
                .iter()
                .map(|r| r.join(".venv/bin/python"))
                .find(|p| p.is_file())
                .map(|p| p.to_string_lossy().into_owned())
        })
        .or_else(|| {
            std::env::var("VIRTUAL_ENV")
                .ok()
                .map(|v| PathBuf::from(v.trim()).join("bin/python"))
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "python3".to_string());

    let worker_script = std::env::var("PORTIA_WORKER_SCRIPT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            roots
                .iter()
                .map(|r| r.join("scripts/portia_qwen_stdio_worker.py"))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| PathBuf::from("scripts/portia_qwen_stdio_worker.py"));

    let resolved_cart =
        resolve_worker_cartridge_path_with_roots(&roots, model, cartridge, options)?;
    let mut args = vec![
        worker_script.to_string_lossy().into_owned(),
        "--model-path".to_string(),
        normalized_model,
        "--cartridge-json".to_string(),
        resolved_cart.to_string_lossy().into_owned(),
    ];
    if let Some(family) = &options.model_family {
        args.extend(["--model-family".into(), normalize_model_identifier(family)]);
    }
    if options.allow_cartridge_model_mismatch {
        args.push("--allow-cartridge-model-mismatch".into());
    }
    Ok((python_bin, args))
}

pub fn resolve_default_worker_command(model: &str, cartridge: Option<&Path>) -> Result<String> {
    let (python_bin, args) = resolve_default_worker_argv(model, cartridge)?;
    let mut parts = vec![python_bin];
    for a in args {
        parts.push(if a.starts_with("--") { a } else { format!("{:?}", a) });
    }
    Ok(parts.join(" "))
}
