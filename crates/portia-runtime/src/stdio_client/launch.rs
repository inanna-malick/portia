//! Default Python worker asset discovery, `.venv` `uv sync` bootstrap, and provenance-verified
//! worker launcher (`spawn_default`, `spawn_default_with_options`, `spawn_configured_worker`).

use super::http_client::{is_http_worker_url, ConfiguredWorkerClient, HttpInklingWorkerClient};
use super::mount_state::{is_unpatched_base_cartridge_sentinel, MountedCartridgeState};
use super::pipes::{apply_runtime_ld_library_path, SiteAwareCartridgeProbe};
use super::StdioQwenWorkerClient;
use crate::error::{Result, RuntimeError, WorkerLaunchError};
use portia_compiler::model_identity::{
    default_cartridge_filename, inspect_runtime_provenance,
    inspect_runtime_provenance_and_manifest, is_inkling_model_identifier,
    normalize_model_identifier, resolve_model_family, ModelIdentityError, RuntimeProvenance,
    SnapshotProvenanceError, WorkerLaunchOptions,
};
use portia_core::{CartridgeBank, GrammarCartridgeSpec, Mode};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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
    if std::env::var("PORTIA_PYTHON")
        .ok()
        .is_some_and(|s| !s.trim().is_empty())
    {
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
        if !run_uv_sync_redirecting_stdout_to_stderr(&root, true)
            && !run_uv_sync_redirecting_stdout_to_stderr(&root, false)
        {
            eprintln!(
                "[portia-cli] warning: `uv sync` failed in {:?}; set PORTIA_PYTHON explicitly if worker startup fails",
                root
            );
        }
    }
}

fn push_unique_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !roots.contains(&candidate) {
        roots.push(candidate);
    }
}

fn candidate_asset_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(env_home) = std::env::var("PORTIA_HOME") {
        let trimmed = env_home.trim();
        if !trimmed.is_empty() {
            push_unique_root(&mut roots, PathBuf::from(trimmed));
        }
    }
    push_unique_root(&mut roots, std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            push_unique_root(&mut roots, ancestor.to_path_buf());
        }
        if let Ok(canon) = std::fs::canonicalize(&exe).ok().filter(|c| c != &exe).ok_or(()) {
            for ancestor in canon.ancestors().skip(1) {
                push_unique_root(&mut roots, ancestor.to_path_buf());
            }
        }
    }
    if let Some(ws) = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().and_then(Path::parent) {
        push_unique_root(&mut roots, ws.to_path_buf());
    }
    roots
}

#[must_use]
pub fn resolve_explicit_cartridge_against_roots(explicit: &Path) -> PathBuf {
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

fn is_local_inkling_checkpoint_dir(path: &Path) -> bool {
    let cfg_path = path.join("config.json");
    let Ok(bytes) = std::fs::read(cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    if val
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|mt| mt.trim().to_ascii_lowercase().starts_with("inkling"))
    {
        return true;
    }
    val.get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|item| {
                item.as_str()
                    .is_some_and(|s| s.to_ascii_lowercase().contains("inkling"))
            })
        })
}

fn resolve_worker_cartridge_path_with_roots(
    roots: &[PathBuf],
    model: &str,
    cartridge: Option<&Path>,
    options: &WorkerLaunchOptions,
) -> Result<PathBuf> {
    let normalized_model = normalize_model_identifier(model);
    let family = resolve_model_family(&normalized_model, options.model_family.as_deref())
        .map_err(RuntimeError::from_env_error)?;
    let explicit = cartridge.map(Path::to_path_buf).or_else(|| {
        std::env::var("PORTIA_CARTRIDGE_JSON")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| PathBuf::from(s.trim()))
    });
    if let Some(exp) = explicit {
        if is_unpatched_base_cartridge_sentinel(&exp) || exp.is_file() {
            return Ok(exp);
        }
        if exp.is_relative() {
            if let Some(found) = roots.iter().map(|r| r.join(&exp)).find(|p| p.is_file()) {
                return Ok(found);
            }
        }
        return Err(ModelIdentityError::missing_cartridge(normalized_model, family.as_deref(), Some(&exp)).into());
    }
    if let Some(found) = default_cartridge_filename(family.as_deref())
        .and_then(|name| roots.iter().map(|r| r.join("artifacts").join(name)).find(|p| p.is_file()))
    {
        return Ok(found);
    }
    if is_inkling_model_identifier(&normalized_model)
        || family.as_deref().is_some_and(is_inkling_model_identifier)
        || is_local_inkling_checkpoint_dir(Path::new(&normalized_model))
    {
        return Ok(PathBuf::from("none"));
    }
    Err(ModelIdentityError::missing_cartridge(normalized_model, family.as_deref(), None).into())
}

#[must_use]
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
    } else if is_inkling_model_identifier(&normalized)
        || family.as_deref().is_some_and(is_inkling_model_identifier)
    {
        "none (Base W_0, default)".to_string()
    } else {
        "unconfigured (pass --cartridge)".to_string()
    }
}

#[must_use]
pub fn resolve_default_cartridge_label(cartridge: Option<&Path>) -> String {
    resolve_default_cartridge_label_for_model("Qwen/Qwen3.5-0.8B-Base", cartridge)
}

pub fn resolve_default_worker_argv(
    model: &str,
    cartridge: Option<&Path>,
) -> Result<(String, Vec<String>)> {
    resolve_worker_argv_with_options(model, cartridge, &WorkerLaunchOptions::default())
}

fn build_worker_argv_with_resolved(
    roots: &[PathBuf],
    normalized_model: String,
    resolved_family: Option<&str>,
    resolved_cart: &Path,
    options: &WorkerLaunchOptions,
) -> (String, Vec<String>) {
    let python_bin = std::env::var("PORTIA_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| roots.iter().map(|r| r.join(".venv/bin/python")).find(|p| p.is_file()).map(|p| p.to_string_lossy().into_owned()))
        .or_else(|| std::env::var("VIRTUAL_ENV").ok().map(|v| PathBuf::from(v.trim()).join("bin/python")).filter(|p| p.is_file()).map(|p| p.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "python3".to_string());
    let default_script_rel = if is_inkling_model_identifier(&normalized_model)
        || options
            .model_family
            .as_deref()
            .is_some_and(is_inkling_model_identifier)
        || resolved_family.is_some_and(is_inkling_model_identifier)
        || is_local_inkling_checkpoint_dir(Path::new(&normalized_model))
    {
        "scripts/portia_inkling_stdio_worker.py"
    } else {
        "scripts/portia_qwen_stdio_worker.py"
    };
    let worker_script = std::env::var("PORTIA_WORKER_SCRIPT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            roots
                .iter()
                .map(|r| r.join(default_script_rel))
                .find(|p| p.is_file())
        })
        .unwrap_or_else(|| PathBuf::from(default_script_rel));
    let mut args = vec![
        worker_script.to_string_lossy().into_owned(),
        "--model-path".into(),
        normalized_model,
        "--cartridge-json".into(),
        resolved_cart.to_string_lossy().into_owned(),
    ];
    if let Some(family) = &options.model_family {
        args.extend(["--model-family".into(), normalize_model_identifier(family)]);
    }
    if options.allow_cartridge_model_mismatch {
        args.push("--allow-cartridge-model-mismatch".into());
    }
    (python_bin, args)
}

fn resolve_worker_argv_with_options(
    model: &str,
    cartridge: Option<&Path>,
    options: &WorkerLaunchOptions,
) -> Result<(String, Vec<String>)> {
    let roots = candidate_asset_roots();
    let normalized_model = normalize_model_identifier(model);
    let resolved_family = resolve_model_family(&normalized_model, options.model_family.as_deref())
        .ok()
        .flatten();
    let resolved_cart = resolve_worker_cartridge_path_with_roots(&roots, model, cartridge, options)?;
    Ok(build_worker_argv_with_resolved(
        &roots,
        normalized_model,
        resolved_family.as_deref(),
        &resolved_cart,
        options,
    ))
}

pub fn resolve_default_worker_command(model: &str, cartridge: Option<&Path>) -> Result<String> {
    let (python_bin, args) = resolve_default_worker_argv(model, cartridge)?;
    let mut parts = vec![python_bin];
    for a in args {
        parts.push(if a.starts_with("--") { a } else { format!("{a:?}") });
    }
    Ok(parts.join(" "))
}

pub(super) fn inspect_runtime_provenance_and_site_manifest(
    model: &str,
    cartridge: &Path,
    options: &WorkerLaunchOptions,
) -> Result<(
    RuntimeProvenance,
    BTreeMap<Mode, GrammarCartridgeSpec>,
    BTreeSet<CartridgeBank>,
)> {
    match inspect_runtime_provenance_and_manifest(model, cartridge, options) {
        Ok((prov, Some(bundle))) => {
            let banks = bundle.banks.keys().map(|k| k.bank()).collect();
            Ok((prov, bundle.mode_grammars, banks))
        }
        Ok((prov, None)) => Ok((prov, BTreeMap::new(), BTreeSet::new())),
        Err(first_err) => {
            if is_unpatched_base_cartridge_sentinel(cartridge) {
                return Err(RuntimeError::from_env_error(first_err));
            }
            let Ok(bytes) = std::fs::read(cartridge) else {
                return Err(RuntimeError::from_env_error(first_err));
            };
            let Ok(raw_str) = std::str::from_utf8(&bytes) else {
                return Err(RuntimeError::from_env_error(first_err));
            };
            let Ok(probe) = SiteAwareCartridgeProbe::from_json_str(raw_str) else {
                return Err(RuntimeError::from_env_error(first_err));
            };
            if !probe.has_nonzero_visit_sites() {
                return Err(RuntimeError::from_env_error(first_err));
            }
            let mut prov = inspect_runtime_provenance(model, Path::new("none"), options)
                .map_err(RuntimeError::from_env_error)?;
            let artifact_family = probe
                .model_family()
                .map_err(|err| WorkerLaunchError::InvalidCartridgeManifest {
                    path: cartridge.to_path_buf(),
                    detail: err.to_string(),
                })?
                .map(str::to_string);
            if !options.allow_cartridge_model_mismatch {
                if prov.resolved_model_family.is_none() {
                    return Err(ModelIdentityError::UnknownModelFamily {
                        model: model.into(),
                    }
                    .into());
                }
                if artifact_family != prov.resolved_model_family {
                    return Err(ModelIdentityError::CartridgeModelMismatch {
                        requested: prov.resolved_model_family,
                        cartridge: artifact_family,
                        path: cartridge.display().to_string(),
                    }
                    .into());
                }
                if let (Some(runtime_rev), Some(cart_rev)) = (
                    prov.checkpoint_revision.as_deref(),
                    probe
                        .header
                        .as_ref()
                        .and_then(|h| h.checkpoint_revision.as_deref()),
                ) {
                    if !cart_rev.trim().is_empty()
                        && !runtime_rev.eq_ignore_ascii_case(cart_rev.trim())
                    {
                        return Err(RuntimeError::from_env_error(
                            SnapshotProvenanceError::CartridgeRevisionMismatch {
                                runtime_rev: runtime_rev.to_string(),
                                cartridge_rev: cart_rev.to_string(),
                                path: cartridge.display().to_string(),
                            },
                        ));
                    }
                }
                if let (Some(runtime_key), Some(cart_key)) = (
                    prov.compatibility_key.as_deref(),
                    probe.checkpoint_compatibility.as_ref(),
                ) {
                    cart_key
                        .verify_compatible_with(runtime_key)
                        .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)
                        .map_err(RuntimeError::from_env_error)?;
                }
            }
            prov.cartridge_path = Some(cartridge.display().to_string());
            prov.cartridge_sha256 = Some(format!("{:x}", Sha256::digest(&bytes)));
            prov.cartridge_model_family = artifact_family;
            let banks = probe.available_banks();
            Ok((prov, probe.0.mode_grammars, banks))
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
        let roots = candidate_asset_roots();
        let preflight_cart =
            resolve_worker_cartridge_path_with_roots(&roots, model, cartridge, options)?;
        let (provenance, manifest_mode_grammars, manifest_available_banks) =
            inspect_runtime_provenance_and_site_manifest(model, &preflight_cart, options)?;
        ensure_pinned_worker_venv_if_needed();
        let (python_bin, args) = build_worker_argv_with_resolved(
            &roots,
            normalize_model_identifier(model),
            provenance.resolved_model_family.as_deref(),
            &preflight_cart,
            options,
        );
        let unpatched_base_trunk = is_unpatched_base_cartridge_sentinel(&preflight_cart);
        let mounted_cartridge = if unpatched_base_trunk {
            MountedCartridgeState::UnpatchedBaseTrunk
        } else {
            MountedCartridgeState::LoadedManifest {
                available_banks: manifest_available_banks,
            }
        };
        let mut worker = Self::spawn_argv(
            &python_bin,
            &args,
            mounted_cartridge,
            manifest_mode_grammars,
            provenance,
        )?;
        if let Some(path) = &options.trace_jsonl {
            worker.set_trace_jsonl(path)?;
        }
        worker.handshake_runtime_metadata(model)?;
        worker.trace_record(serde_json::json!({"event": "worker_ready"}))?;
        Ok(worker)
    }
}

/// Return `true` when `model` or `options` selects an `Inkling` worker family requiring
/// fail-closed `RuntimeMetadata` handshake verification.
#[must_use]
pub fn is_inkling_worker_model(model: &str, options: &WorkerLaunchOptions) -> bool {
    let normalized_model = normalize_model_identifier(model);
    let resolved_family = resolve_model_family(&normalized_model, options.model_family.as_deref())
        .ok()
        .flatten();
    is_inkling_model_identifier(&normalized_model)
        || options
            .model_family
            .as_deref()
            .is_some_and(is_inkling_model_identifier)
        || resolved_family.as_deref().is_some_and(is_inkling_model_identifier)
        || is_local_inkling_checkpoint_dir(Path::new(&normalized_model))
}

/// Connect to a `:18880` HTTP worker (`--worker-url http://...` or `http://` in `--worker-cmd`),
/// loading explicit `--cartridge` manifest metadata when provided and verifying `RuntimeMetadata`.
pub fn connect_configured_http_worker(
    model: &str,
    cartridge: Option<&Path>,
    raw_url: &str,
    cartridge_label: &str,
    read_only: bool,
    options: &WorkerLaunchOptions,
) -> Result<HttpInklingWorkerClient> {
    eprintln!(
        "[portia-cli] status=connecting_http_worker model={} url={} cartridge={} read_only={}",
        model.trim(),
        raw_url.trim(),
        cartridge_label,
        read_only
    );
    let startup_provenance = RuntimeProvenance {
        requested_model: model.to_string(),
        model_mismatch_override: options.allow_cartridge_model_mismatch,
        ..Default::default()
    };
    let startup_trace = |event: &str, error: Option<String>| -> Result<()> {
        if let Some(path) = &options.trace_jsonl {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            serde_json::to_writer(
                &mut file,
                &serde_json::json!({
                    "event": event,
                    "provenance": startup_provenance,
                    "error": error,
                }),
            )?;
            file.write_all(b"\n")?;
        }
        Ok(())
    };
    startup_trace("worker_starting", None)?;
    let result: Result<HttpInklingWorkerClient> = (|| {
        let mut client = HttpInklingWorkerClient::new_unhandshaken(
            raw_url,
            MountedCartridgeState::ShellWorkerAllBanks,
            BTreeMap::new(),
            startup_provenance.clone(),
        )?;
        if let Some(cart_path) = cartridge {
            client.load_manifest_from_cartridge_path(cart_path)?;
        }
        if let Some(path) = &options.trace_jsonl {
            client.set_trace_jsonl(path)?;
        }
        if is_inkling_worker_model(model, options) {
            client.handshake_runtime_metadata(model)?;
        } else {
            let _ = client.try_handshake_runtime_metadata(model)?;
        }
        client.trace_record(serde_json::json!({"event": "worker_ready"}))?;
        Ok(client)
    })();
    if let Err(error) = &result {
        startup_trace("worker_initialization_failed", Some(error.to_string()))?;
    }
    result
}

/// Spawn or connect any configured worker (`--worker-url http://...`, `http://` in `--worker-cmd`,
/// shell/SSH `--worker-cmd`, or default local Python stdio worker).
pub fn spawn_configured_worker_any(
    model: &str,
    cartridge: Option<&Path>,
    worker_cmd: Option<&str>,
    worker_url: Option<&str>,
    cartridge_label: &str,
    read_only: bool,
    options: &WorkerLaunchOptions,
) -> Result<ConfiguredWorkerClient> {
    if let Some(url) = worker_url.map(str::trim).filter(|s| !s.is_empty()) {
        let http = connect_configured_http_worker(
            model,
            cartridge,
            url,
            cartridge_label,
            read_only,
            options,
        )?;
        return Ok(ConfiguredWorkerClient::Http(http));
    }
    if let Some(cmd_url) = worker_cmd
        .map(str::trim)
        .filter(|s| !s.is_empty() && is_http_worker_url(s))
    {
        let http = connect_configured_http_worker(
            model,
            cartridge,
            cmd_url,
            cartridge_label,
            read_only,
            options,
        )?;
        return Ok(ConfiguredWorkerClient::Http(http));
    }
    let stdio = spawn_configured_worker(
        model,
        cartridge,
        worker_cmd,
        cartridge_label,
        read_only,
        options,
    )?;
    Ok(ConfiguredWorkerClient::Stdio(stdio))
}

/// Spawn either a custom `--worker-cmd` shell worker or the default provenance-verified Python
/// worker, logging `"worker_starting"` / `"worker_initialization_failed"` trace events.
pub fn spawn_configured_worker(
    model: &str,
    cartridge: Option<&Path>,
    worker_cmd: Option<&str>,
    cartridge_label: &str,
    read_only: bool,
    options: &WorkerLaunchOptions,
) -> Result<StdioQwenWorkerClient> {
    eprintln!(
        "[portia-cli] status=starting_worker model={} worker=stdio cartridge={} read_only={}",
        model.trim(),
        cartridge_label,
        read_only
    );
    let startup_provenance = RuntimeProvenance {
        requested_model: model.to_string(),
        model_mismatch_override: options.allow_cartridge_model_mismatch,
        ..Default::default()
    };
    let startup_trace = |event: &str, error: Option<String>| -> Result<()> {
        if let Some(path) = &options.trace_jsonl {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            serde_json::to_writer(
                &mut file,
                &serde_json::json!({
                    "event": event,
                    "provenance": startup_provenance,
                    "error": error,
                }),
            )?;
            file.write_all(b"\n")?;
        }
        Ok(())
    };
    startup_trace("worker_starting", None)?;
    let result: Result<StdioQwenWorkerClient> = (|| {
        if let Some(custom_cmd) = worker_cmd {
            let mut worker = StdioQwenWorkerClient::spawn_shell(custom_cmd)?;
            worker.provenance = startup_provenance.clone();
            if let Some(cart_path) = cartridge {
                worker.load_manifest_from_cartridge_path(cart_path)?;
            }
            if let Some(path) = &options.trace_jsonl {
                worker.set_trace_jsonl(path)?;
            }
            if is_inkling_worker_model(model, options) {
                worker.handshake_runtime_metadata(model)?;
            } else {
                let _ = worker.try_handshake_runtime_metadata(model)?;
            }
            worker.trace_record(serde_json::json!({"event": "worker_ready"}))?;
            Ok(worker)
        } else {
            let mut worker =
                StdioQwenWorkerClient::spawn_default_with_options(model, cartridge, options)?;
            worker.reset_session()?;
            Ok(worker)
        }
    })();
    if let Err(error) = &result {
        startup_trace("worker_initialization_failed", Some(error.to_string()))?;
    }
    result
}
