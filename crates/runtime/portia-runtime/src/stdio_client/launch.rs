//! Default Python worker asset discovery, `.venv` `uv sync` bootstrap, and provenance-verified
//! worker launcher (`spawn_default`, `spawn_default_with_options`, `spawn_configured_worker`).

use super::http_client::{ConfiguredWorkerClient, HttpInklingWorkerClient};
use super::mount_state::{
    is_unpatched_base_or_stock_sentinel, resolve_effective_cartridge_request_spec,
    MountedCartridgeState,
};
use super::pipes::apply_runtime_ld_library_path;
use super::StdioQwenWorkerClient;
use crate::error::{Result, RuntimeError};
use portia_arch::model_identity::{default_cartridge_filename, is_inkling_model_identifier, normalize_model_identifier, resolve_model_family, ModelIdentityError, RuntimeProvenance, WorkerLaunchOptions};
use portia_arch::model_identity::{inspect_cartridge, InspectedCartridge};
use portia_core::{
    CartridgeBank, CartridgeRequestSpec, GrammarCartridgeSpec, Mode, ModelFamily,
    WorkerEndpointSpec,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn normalize_launch_options_family(options: &WorkerLaunchOptions) -> WorkerLaunchOptions {
    let mut normalized = options.clone();
    if let Some(ref raw_fam) = options.model_family {
        if let Ok(parsed) = ModelFamily::parse_flexible(raw_fam) {
            normalized.model_family = Some(parsed.canonical_id());
        }
    }
    normalized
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
    if is_unpatched_base_or_stock_sentinel(explicit) || explicit.is_file() || explicit.is_absolute()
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

fn resolve_worker_cartridge_path_from_spec(
    roots: &[PathBuf],
    model: &str,
    effective_spec: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<PathBuf> {
    let normalized_model = normalize_model_identifier(model);
    let norm_opts = normalize_launch_options_family(options);
    let family = resolve_model_family(&normalized_model, norm_opts.model_family.as_deref())
        .map_err(RuntimeError::from_env_error)?;
    match effective_spec {
        CartridgeRequestSpec::UnpatchedBase => Ok(PathBuf::from("none")),
        CartridgeRequestSpec::ExplicitFile(exp) => {
            if is_unpatched_base_or_stock_sentinel(exp) {
                return Ok(PathBuf::from("none"));
            }
            if exp.is_file() {
                return Ok(exp.clone());
            }
            if exp.is_relative() {
                if let Some(found) = roots.iter().map(|r| r.join(exp)).find(|p| p.is_file()) {
                    return Ok(found);
                }
            }
            Err(ModelIdentityError::missing_cartridge(
                normalized_model,
                family.as_deref(),
                Some(exp),
            )
            .into())
        }
        CartridgeRequestSpec::AutoDefaultForModel => {
            if let Some(found) = default_cartridge_filename(family.as_deref()).and_then(|name| {
                roots
                    .iter()
                    .map(|r| r.join("artifacts").join(name))
                    .find(|p| p.is_file())
            }) {
                return Ok(found);
            }
            if is_inkling_model_identifier(&normalized_model)
                || family.as_deref().is_some_and(is_inkling_model_identifier)
                || is_local_inkling_checkpoint_dir(Path::new(&normalized_model))
            {
                return Ok(PathBuf::from("none"));
            }
            Err(ModelIdentityError::missing_cartridge(normalized_model, family.as_deref(), None)
                .into())
        }
    }
}

fn resolve_worker_cartridge_path_with_roots(
    roots: &[PathBuf],
    model: &str,
    cartridge: Option<&Path>,
    options: &WorkerLaunchOptions,
) -> Result<PathBuf> {
    let effective_spec = resolve_effective_cartridge_request_spec(
        &CartridgeRequestSpec::from_optional_cli_path(cartridge),
    );
    resolve_worker_cartridge_path_from_spec(roots, model, &effective_spec, options)
}

#[must_use]
pub fn resolve_default_cartridge_label_for_model(model: &str, cartridge: Option<&Path>) -> String {
    match CartridgeRequestSpec::from_optional_cli_path(cartridge) {
        CartridgeRequestSpec::UnpatchedBase => return "none (Base W_0)".to_string(),
        CartridgeRequestSpec::ExplicitFile(p) => return p.display().to_string(),
        CartridgeRequestSpec::AutoDefaultForModel => {}
    }
    if let Ok(env_cart) = std::env::var("PORTIA_CARTRIDGE_JSON") {
        let trimmed = env_cart.trim();
        if !trimmed.is_empty() {
            if is_unpatched_base_or_stock_sentinel(Path::new(trimmed)) {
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
    let norm_opts = normalize_launch_options_family(options);
    let resolved_family =
        resolve_model_family(&normalized_model, norm_opts.model_family.as_deref())
            .map_err(RuntimeError::from_env_error)?;
    let resolved_cart =
        resolve_worker_cartridge_path_with_roots(&roots, model, cartridge, &norm_opts)?;
    Ok(build_worker_argv_with_resolved(
        &roots,
        normalized_model,
        resolved_family.as_deref(),
        &resolved_cart,
        &norm_opts,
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

/// Single-read resolved cartridge identity shared across worker launch argv, `CustomShellStdio`
/// fail-closed digest handshakes, startup banners, and evaluation/capture receipts.
#[derive(Debug, Clone)]
pub struct ResolvedWorkerCartridge {
    pub effective_spec: CartridgeRequestSpec,
    pub resolved_path: PathBuf,
    pub display_label: String,
    pub expected_mounted: bool,
    pub expected_sha256: Option<String>,
    pub inspected: InspectedCartridge,
    pub mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    pub available_banks: BTreeSet<CartridgeBank>,
}

impl ResolvedWorkerCartridge {
    #[inline]
    #[must_use]
    pub const fn provenance(&self) -> &RuntimeProvenance {
        self.inspected.provenance()
    }

    #[must_use]
    pub fn mounted_cartridge_state(&self) -> MountedCartridgeState {
        match &self.inspected {
            InspectedCartridge::UnpatchedBase { .. } => MountedCartridgeState::UnpatchedBaseTrunk,
            InspectedCartridge::Layer { .. } | InspectedCartridge::Site { .. } => {
                MountedCartridgeState::LoadedManifest {
                    available_banks: self.available_banks.clone(),
                }
            }
        }
    }

    #[must_use]
    pub fn report_cartridge_path(&self) -> Option<String> {
        match &self.inspected {
            InspectedCartridge::UnpatchedBase { .. } => None,
            InspectedCartridge::Layer { provenance, .. }
            | InspectedCartridge::Site { provenance, .. } => provenance
                .cartridge_path
                .clone()
                .or_else(|| Some(self.resolved_path.display().to_string())),
        }
    }
}

/// Resolve `request_spec` (honoring `PORTIA_CARTRIDGE_JSON` and shipped model defaults) and inspect
/// the resolved cartridge once so worker launch, handshake expectations, and report metadata cannot drift.
pub fn resolve_and_inspect_worker_cartridge(
    model: &str,
    request_spec: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<ResolvedWorkerCartridge> {
    let roots = candidate_asset_roots();
    resolve_and_inspect_worker_cartridge_with_roots(&roots, model, request_spec, options)
}

fn resolve_and_inspect_worker_cartridge_with_roots(
    roots: &[PathBuf],
    model: &str,
    request_spec: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<ResolvedWorkerCartridge> {
    let norm_opts = normalize_launch_options_family(options);
    let effective_spec = resolve_effective_cartridge_request_spec(request_spec);
    let resolved_path =
        resolve_worker_cartridge_path_from_spec(roots, model, &effective_spec, &norm_opts)?;
    let mut inspected = inspect_cartridge(model, &resolved_path, &norm_opts)
        .map_err(RuntimeError::from_env_error)?;
    let (expected_mounted, expected_sha256, mode_grammars, available_banks) = match &mut inspected {
        InspectedCartridge::UnpatchedBase { provenance } => {
            provenance.cartridge_mounted = false;
            (false, None, BTreeMap::new(), BTreeSet::new())
        }
        InspectedCartridge::Layer {
            provenance,
            manifest,
        } => {
            let mounted = !manifest.banks.is_empty() || !manifest.permanent_static.is_empty();
            provenance.cartridge_mounted = mounted;
            let sha = provenance.cartridge_sha256.clone();
            let banks = manifest
                .banks
                .keys()
                .map(|k| k.bank())
                .filter(|b| *b != CartridgeBank::Base)
                .collect();
            (mounted, sha, manifest.mode_grammars.clone(), banks)
        }
        InspectedCartridge::Site {
            provenance,
            manifest,
        } => {
            let mounted = !manifest.banks.is_empty()
                || !manifest.permanent_static.is_empty()
                || !manifest.vocab_patches.is_empty();
            provenance.cartridge_mounted = mounted;
            let sha = provenance.cartridge_sha256.clone();
            let banks = manifest
                .banks
                .keys()
                .map(|k| k.bank())
                .filter(|b| *b != CartridgeBank::Base)
                .collect();
            (mounted, sha, manifest.mode_grammars.clone(), banks)
        }
    };
    let display_label = match (&request_spec, &effective_spec) {
        (CartridgeRequestSpec::UnpatchedBase, _) => "none (Base W_0)".to_string(),
        (_, CartridgeRequestSpec::UnpatchedBase) => "none (Base W_0, env)".to_string(),
        (CartridgeRequestSpec::ExplicitFile(p), _) => p.display().to_string(),
        (CartridgeRequestSpec::AutoDefaultForModel, CartridgeRequestSpec::ExplicitFile(p)) => {
            format!("{} (env)", p.display())
        }
        (CartridgeRequestSpec::AutoDefaultForModel, CartridgeRequestSpec::AutoDefaultForModel) => {
            if is_unpatched_base_or_stock_sentinel(&resolved_path) {
                "none (Base W_0, default)".to_string()
            } else {
                let fname = resolved_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_else(|| resolved_path.to_str().unwrap_or("cartridge.json"));
                format!("{fname} (default)")
            }
        }
    };
    Ok(ResolvedWorkerCartridge {
        effective_spec,
        resolved_path,
        display_label,
        expected_mounted,
        expected_sha256,
        inspected,
        mode_grammars,
        available_banks,
    })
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
        let norm_opts = normalize_launch_options_family(options);
        let req_spec = CartridgeRequestSpec::from_optional_cli_path(cartridge);
        let resolved =
            resolve_and_inspect_worker_cartridge_with_roots(&roots, model, &req_spec, &norm_opts)?;
        Self::spawn_default_from_resolved(&roots, model, &resolved, &norm_opts)
    }

    fn spawn_default_from_resolved(
        roots: &[PathBuf],
        model: &str,
        resolved: &ResolvedWorkerCartridge,
        norm_opts: &WorkerLaunchOptions,
    ) -> Result<Self> {
        ensure_pinned_worker_venv_if_needed();
        let (python_bin, args) = build_worker_argv_with_resolved(
            roots,
            normalize_model_identifier(model),
            resolved.provenance().resolved_model_family.as_deref(),
            &resolved.resolved_path,
            norm_opts,
        );
        let mut worker = Self::spawn_argv(
            &python_bin,
            &args,
            resolved.mounted_cartridge_state(),
            resolved.mode_grammars.clone(),
            resolved.provenance().clone(),
        )?;
        worker.expected_handshake_cartridge =
            Some((resolved.expected_mounted, resolved.expected_sha256.clone()));
        if let Some(path) = &norm_opts.trace_jsonl {
            worker.set_trace_jsonl(path)?;
        }
        worker.handshake_runtime_metadata(model)?;
        worker.trace_record(serde_json::json!({"event": "worker_ready"}))?;
        Ok(worker)
    }
}

/// Return `true` when `model` or `options` selects an `Inkling` worker family requiring
/// fail-closed `RuntimeMetadata` handshake verification, failing closed when an explicit
/// `options.model_family` is invalid or contradicts `model`.
pub fn is_inkling_worker_model(model: &str, options: &WorkerLaunchOptions) -> Result<bool> {
    let normalized_model = normalize_model_identifier(model);
    let norm_opts = normalize_launch_options_family(options);
    let resolved_family =
        resolve_model_family(&normalized_model, norm_opts.model_family.as_deref())
            .map_err(RuntimeError::from_env_error)?;
    Ok(is_inkling_model_identifier(&normalized_model)
        || norm_opts
            .model_family
            .as_deref()
            .is_some_and(is_inkling_model_identifier)
        || resolved_family
            .as_deref()
            .is_some_and(is_inkling_model_identifier)
        || is_local_inkling_checkpoint_dir(Path::new(&normalized_model)))
}

/// Connect to a `:18880` HTTP worker (`--worker-url http://...` or `http://` in `--worker-cmd`),
/// loading explicit `--cartridge` manifest metadata when provided (or unmounting any previously
/// hot-mounted cartridge on Inkling `"stock"` / `None` runs) and verifying `RuntimeMetadata`.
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
        let is_inkling = is_inkling_worker_model(model, options)?;
        let mut client = HttpInklingWorkerClient::new_unhandshaken(
            raw_url,
            MountedCartridgeState::ShellWorkerAllBanks,
            BTreeMap::new(),
            startup_provenance.clone(),
        )?;
        if let Some(path) = &options.trace_jsonl {
            client.set_trace_jsonl(path)?;
        }
        if is_inkling {
            client.handshake_runtime_metadata(model)?;
        } else {
            let _ = client.try_handshake_runtime_metadata(model)?;
        }
        let effective_spec = resolve_effective_cartridge_request_spec(
            &CartridgeRequestSpec::from_optional_cli_path(cartridge),
        );
        match &effective_spec {
            CartridgeRequestSpec::UnpatchedBase => {
                client.sync_cartridge_spec_over_http(model, &CartridgeRequestSpec::UnpatchedBase)?;
            }
            CartridgeRequestSpec::ExplicitFile(_) => {
                client.sync_cartridge_spec_over_http(model, &effective_spec)?;
            }
            CartridgeRequestSpec::AutoDefaultForModel if is_inkling => {
                client.sync_cartridge_spec_over_http(model, &CartridgeRequestSpec::UnpatchedBase)?;
            }
            CartridgeRequestSpec::AutoDefaultForModel => {}
        }
        client.trace_record(serde_json::json!({"event": "worker_ready"}))?;
        Ok(client)
    })();
    if let Err(error) = &result {
        startup_trace("worker_initialization_failed", Some(error.to_string()))?;
    }
    result
}

/// Connect or spawn a worker from pre-validated [`CartridgeRequestSpec`] and [`WorkerEndpointSpec`]
/// sum types (`|Type| == |ValidStates|`).
pub fn connect_worker_from_specs(
    model: &str,
    cartridge_req: &CartridgeRequestSpec,
    endpoint: &WorkerEndpointSpec,
    cartridge_label: &str,
    read_only: bool,
    options: &WorkerLaunchOptions,
) -> Result<ConfiguredWorkerClient> {
    let normalized_spec =
        CartridgeRequestSpec::from_optional_cli_path(cartridge_req.as_sentinel_or_path());
    let cartridge = normalized_spec.as_sentinel_or_path();
    match endpoint {
        WorkerEndpointSpec::ResidentHttp(url) => {
            let http = connect_configured_http_worker(
                model,
                cartridge,
                url,
                cartridge_label,
                read_only,
                options,
            )?;
            Ok(ConfiguredWorkerClient::Http(http))
        }
        WorkerEndpointSpec::CustomShellStdio(cmd) => {
            let stdio = spawn_configured_worker(
                model,
                cartridge,
                Some(cmd.as_str()),
                cartridge_label,
                read_only,
                options,
            )?;
            Ok(ConfiguredWorkerClient::Stdio(stdio))
        }
        WorkerEndpointSpec::ManagedLocalStdio => {
            let stdio =
                spawn_configured_worker(model, cartridge, None, cartridge_label, read_only, options)?;
            Ok(ConfiguredWorkerClient::Stdio(stdio))
        }
    }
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
    let cartridge_req = CartridgeRequestSpec::from_optional_cli_path(cartridge);
    let endpoint = WorkerEndpointSpec::try_from_cli(worker_url, worker_cmd)?;
    connect_worker_from_specs(
        model,
        &cartridge_req,
        &endpoint,
        cartridge_label,
        read_only,
        options,
    )
}

/// Spawn a stdio worker from a pre-resolved [`ResolvedWorkerCartridge`] (enforcing fail-closed
/// `RuntimeMetadata` `(cartridge_mounted, cartridge_sha256)` parity across both default and
/// `CustomShellStdio` workers on both Qwen and Inkling).
pub fn spawn_configured_worker_with_resolved(
    model: &str,
    resolved: &ResolvedWorkerCartridge,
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
    let startup_provenance = resolved.provenance().clone();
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
            let _ = is_inkling_worker_model(model, options)?;
            let mut worker = StdioQwenWorkerClient::spawn_shell(custom_cmd)?;
            worker.provenance = resolved.provenance().clone();
            worker.mounted_cartridge = resolved.mounted_cartridge_state();
            worker.manifest_mode_grammars = resolved.mode_grammars.clone();
            worker.expected_handshake_cartridge =
                Some((resolved.expected_mounted, resolved.expected_sha256.clone()));
            if let Some(path) = &options.trace_jsonl {
                worker.set_trace_jsonl(path)?;
            }
            worker.handshake_runtime_metadata(model)?;
            worker.trace_record(serde_json::json!({"event": "worker_ready"}))?;
            Ok(worker)
        } else {
            let roots = candidate_asset_roots();
            let norm_opts = normalize_launch_options_family(options);
            let mut worker =
                StdioQwenWorkerClient::spawn_default_from_resolved(&roots, model, resolved, &norm_opts)?;
            worker.reset_session()?;
            Ok(worker)
        }
    })();
    if let Err(error) = &result {
        startup_trace("worker_initialization_failed", Some(error.to_string()))?;
    }
    result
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
    let startup_provenance = RuntimeProvenance {
        requested_model: model.to_string(),
        model_mismatch_override: options.allow_cartridge_model_mismatch,
        ..Default::default()
    };
    let req_spec = CartridgeRequestSpec::from_optional_cli_path(cartridge);
    let resolved = match resolve_and_inspect_worker_cartridge(model, &req_spec, options) {
        Ok(r) => r,
        Err(error) => {
            eprintln!(
                "[portia-cli] status=starting_worker model={} worker=stdio cartridge={} read_only={}",
                model.trim(),
                cartridge_label,
                read_only
            );
            if let Some(path) = &options.trace_jsonl {
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)?;
                for (ev, err_msg) in [
                    ("worker_starting", None),
                    ("worker_initialization_failed", Some(error.to_string())),
                ] {
                    serde_json::to_writer(
                        &mut file,
                        &serde_json::json!({
                            "event": ev,
                            "provenance": startup_provenance,
                            "error": err_msg,
                        }),
                    )?;
                    file.write_all(b"\n")?;
                }
            }
            return Err(error);
        }
    };
    spawn_configured_worker_with_resolved(
        model,
        &resolved,
        worker_cmd,
        cartridge_label,
        read_only,
        options,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stdio_client::hash_local_file_sha256;
    use crate::stdio_client::mount_state::resolve_cartridge_request_spec_with_env;
    use std::io::{BufRead, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvVarGuard {
        key: &'static str,
        prev: Option<String>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, val: Option<&str>) -> Self {
            let prev = std::env::var(key).ok();
            match val {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
            Self { key, prev }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    fn write_sample_inkling_cartridge(path: &Path) -> String {
        let w_down_orient: Vec<Vec<f64>> = (0..64)
            .map(|r| if r % 2 == 0 { vec![0.15, 0.15] } else { vec![0.0, 0.0] })
            .collect();
        let cart_json = serde_json::json!({
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 2,
            "banks": {
                "OrientTrunk": {
                    "12@1": [{
                        "slot_lo": 32,
                        "slot_hi": 34,
                        "w_gate": [vec![0.2f64; 64], vec![-0.2f64; 64]],
                        "w_up": [vec![0.3f64; 64], vec![0.3f64; 64]],
                        "w_down": w_down_orient,
                        "pass_scale": [1.0, 1.0, 0.0]
                    }]
                }
            }
        });
        std::fs::write(path, serde_json::to_vec_pretty(&cart_json).unwrap()).unwrap();
        hash_local_file_sha256(path).unwrap().0
    }

    struct MockHttpWorkerHandle {
        url: String,
        reloads: Arc<Mutex<Vec<Option<String>>>>,
        addr: std::net::SocketAddr,
        join_handle: std::thread::JoinHandle<()>,
    }

    fn spawn_mock_http_worker(initial_mounted: bool) -> MockHttpWorkerHandle {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reloads: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let reloads_srv = Arc::clone(&reloads);
        let blobs: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let cur_sha: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let cur_mounted = Arc::new(Mutex::new(initial_mounted));

        let handle = std::thread::spawn(move || {
            for stream_res in listener.incoming() {
                let Ok(mut stream) = stream_res else {
                    break;
                };
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let parts: Vec<&str> = req_line.split_whitespace().collect();
                if parts.len() < 2 {
                    continue;
                }
                let method = parts[0].to_string();
                let path = parts[1].to_string();
                let mut content_len = 0usize;
                loop {
                    let mut hdr = String::new();
                    if reader.read_line(&mut hdr).unwrap_or(0) == 0 || hdr == "\r\n" || hdr == "\n"
                    {
                        break;
                    }
                    if let Some((k, v)) = hdr.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 && reader.read_exact(&mut body).is_err() {
                    continue;
                }
                if path == "/shutdown" {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    );
                    break;
                }
                if let Some(sha) = path.strip_prefix("/blobs/") {
                    match method.as_str() {
                        "HEAD" => {
                            let has = blobs.lock().unwrap().contains_key(sha);
                            let resp = if has {
                                "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            } else {
                                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            };
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        "PUT" => {
                            blobs.lock().unwrap().insert(sha.to_string(), body);
                            let resp = "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"stored\":true}";
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        _ => {}
                    }
                    continue;
                }

                let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let op = val.get("op").and_then(|v| v.as_str()).unwrap_or("");
                let out_json = match op {
                    "runtime_metadata" => {
                        let sha_now = cur_sha.lock().unwrap().clone();
                        let mounted_now = *cur_mounted.lock().unwrap();
                        serde_json::json!({
                            "status": "runtime_metadata",
                            "provenance": {
                                "requested_model": "thinkingmachines/Inkling-2-Mini",
                                "cartridge_mounted": mounted_now,
                                "cartridge_sha256": sha_now,
                            },
                            "available_banks": if sha_now.is_some() { vec!["OrientTrunk"] } else { Vec::<&str>::new() }
                        })
                    }
                    "reload_cartridge_bundle" => {
                        let req_blob = val
                            .get("cartridge_blob_sha256")
                            .and_then(|v| v.as_str())
                            .map(str::to_owned);
                        reloads_srv.lock().unwrap().push(req_blob.clone());
                        *cur_mounted.lock().unwrap() = req_blob.is_some();
                        *cur_sha.lock().unwrap() = req_blob.clone();
                        serde_json::json!({
                            "status": "runtime_metadata",
                            "provenance": {
                                "requested_model": "thinkingmachines/Inkling-2-Mini",
                                "cartridge_mounted": req_blob.is_some(),
                                "cartridge_sha256": req_blob,
                            },
                            "available_banks": if req_blob.is_some() { vec!["OrientTrunk"] } else { Vec::<&str>::new() }
                        })
                    }
                    _ => serde_json::json!({"status": "error", "message": "unexpected op"}),
                };
                let out_str = out_json.to_string();
                let http_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    out_str.len(),
                    out_str
                );
                let _ = stream.write_all(http_resp.as_bytes());
            }
        });

        MockHttpWorkerHandle {
            url: format!("http://{addr}/rpc"),
            reloads,
            addr,
            join_handle: handle,
        }
    }

    #[test]
    fn unpatched_base_always_sends_reload_cartridge_bundle_none_and_env_parity_across_stdio_and_http(
    ) {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = tempfile::tempdir().unwrap();
        let cart_path = tmp.path().join("parity_cart.json");
        let expected_sha = write_sample_inkling_cartridge(&cart_path);

        // Pure unit check on `resolve_cartridge_request_spec_with_env`:
        assert_eq!(
            resolve_cartridge_request_spec_with_env(
                &CartridgeRequestSpec::AutoDefaultForModel,
                Some("none")
            ),
            CartridgeRequestSpec::UnpatchedBase
        );
        assert_eq!(
            resolve_cartridge_request_spec_with_env(
                &CartridgeRequestSpec::AutoDefaultForModel,
                Some("stock")
            ),
            CartridgeRequestSpec::UnpatchedBase
        );
        assert_eq!(
            resolve_cartridge_request_spec_with_env(
                &CartridgeRequestSpec::AutoDefaultForModel,
                Some(cart_path.to_str().unwrap())
            ),
            CartridgeRequestSpec::ExplicitFile(cart_path.clone())
        );

        // Verify `resolve_worker_argv_with_options` / `spawn_default_with_options` normalizes
        // `options.model_family` alias (`"2b-base"` -> `"Qwen/Qwen3.5-2B-Base"`):
        let alias_opts = WorkerLaunchOptions {
            model_family: Some("2b-base".to_string()),
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        };
        {
            let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", Some("none"));
            let (_py, argv) = resolve_worker_argv_with_options(
                "Qwen/Qwen3.5-2B-Base",
                None,
                &alias_opts,
            )
            .unwrap();
            let fam_idx = argv.iter().position(|a| a == "--model-family").unwrap();
            assert_eq!(argv[fam_idx + 1], "Qwen/Qwen3.5-2B-Base");
            let cart_idx = argv.iter().position(|a| a == "--cartridge-json").unwrap();
            assert_eq!(argv[cart_idx + 1], "none");
        }

        // Start mock HTTP worker with `initial_mounted = false`:
        // - Connecting with `UnpatchedBase` when `cartridge_mounted == false` MUST NOT send a
        //   redundant `ReloadCartridgeBundle(None)` (which would clear or trip `DaemonBusyError`
        //   on warm episode KV slots during `flight resume/fork/deflate/xray` and `--jobs N`).
        // - Connecting after a cartridge is mounted (`cartridge_mounted == true`) MUST send
        //   `ReloadCartridgeBundle(None)` to unmount it cleanly.
        let MockHttpWorkerHandle {
            url,
            reloads,
            addr,
            join_handle: handle,
        } = spawn_mock_http_worker(false);
        let inkling_opts = WorkerLaunchOptions {
            model_family: Some("inkling".to_string()),
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        };
        let shell_cmd_unmounted = "python3 -u -c 'import json, sys\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get(\"op\") == \"runtime_metadata\":\n        print(json.dumps({\"status\":\"runtime_metadata\",\"provenance\":{\"requested_model\":\"thinkingmachines/Inkling-2-Mini\",\"cartridge_mounted\":False},\"available_banks\":[]}), flush=True)\n    else:\n        print(json.dumps({\"status\":\"ok\"}), flush=True)\n'";
        let shell_cmd_mounted = format!(
            "python3 -u -c 'import json, sys\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get(\"op\") == \"runtime_metadata\":\n        print(json.dumps({{\"status\":\"runtime_metadata\",\"provenance\":{{\"requested_model\":\"thinkingmachines/Inkling-2-Mini\",\"cartridge_mounted\":True,\"cartridge_sha256\":{expected_sha:?}}},\"available_banks\":[\"OrientTrunk\"]}}), flush=True)\n    else:\n        print(json.dumps({{\"status\":\"ok\"}}), flush=True)\n'"
        );

        // 1. Explicit `UnpatchedBase` (`--cartridge none`) on an already-unmounted HTTP worker
        //    preserves warm KV slots with zero redundant `ReloadCartridgeBundle(None)` RPCs:
        {
            let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", None);
            let http_none = connect_configured_http_worker(
                "thinkingmachines/Inkling-2-Mini",
                Some(Path::new("none")),
                &url,
                "none",
                false,
                &inkling_opts,
            )
            .unwrap();
            assert!(http_none.mounted_cartridge().is_unpatched_base_trunk());
            assert!(reloads.lock().unwrap().is_empty());

            // Qwen `CustomShellStdio` must also handshake `RuntimeMetadata` fail-closed on
            // `AutoDefaultForModel` and reject silent `unknown_op` / digest mismatches:
            let qwen_unknown_op_cmd = "python3 -u -c 'import json, sys\nfor line in sys.stdin:\n    req = json.loads(line)\n    print(json.dumps({\"status\":\"unknown_op\",\"op\":str(req.get(\"op\"))}), flush=True)\n'";
            let qwen_err = spawn_configured_worker(
                "Qwen/Qwen3.5-0.8B-Base",
                None,
                Some(qwen_unknown_op_cmd),
                "default",
                false,
                &WorkerLaunchOptions::default(),
            );
            assert!(
                qwen_err.is_err(),
                "Qwen CustomShellStdio must fail closed when runtime_metadata handshake is unsupported"
            );
        }

        // 2. `PORTIA_CARTRIDGE_JSON=/path/to/cart.json` under `AutoDefaultForModel` (`cartridge: None`)
        //    resolves identically across Default Stdio argv, CustomShellStdio, and ResidentHttp, and
        //    rejects remote shell workers whose `RuntimeMetadata` lacks the expected cartridge digest:
        {
            let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", cart_path.to_str());
            let (_py, stdio_argv) = resolve_worker_argv_with_options(
                "thinkingmachines/Inkling-2-Mini",
                None,
                &inkling_opts,
            )
            .unwrap();
            let c_idx = stdio_argv
                .iter()
                .position(|a| a == "--cartridge-json")
                .unwrap();
            assert_eq!(Path::new(&stdio_argv[c_idx + 1]), cart_path.as_path());

            let mismatch_err = spawn_configured_worker(
                "thinkingmachines/Inkling-2-Mini",
                None,
                Some(shell_cmd_unmounted),
                "env-cart",
                false,
                &inkling_opts,
            );
            assert!(
                mismatch_err.is_err(),
                "CustomShellStdio must reject unmounted remote worker when cartridge is expected"
            );

            let shell_worker = spawn_configured_worker(
                "thinkingmachines/Inkling-2-Mini",
                None,
                Some(&shell_cmd_mounted),
                "env-cart",
                false,
                &inkling_opts,
            )
            .unwrap();
            let http_worker = connect_configured_http_worker(
                "thinkingmachines/Inkling-2-Mini",
                None,
                &url,
                "env-cart",
                false,
                &inkling_opts,
            )
            .unwrap();
            assert_eq!(
                shell_worker.mounted_cartridge(),
                http_worker.mounted_cartridge()
            );
            assert!(shell_worker.has_manifest_bank(CartridgeBank::OrientTrunk));
            assert_eq!(
                reloads.lock().unwrap().as_slice(),
                &[Some(expected_sha.clone())]
            );
        }

        // 3. `PORTIA_CARTRIDGE_JSON=none` unmounts the mounted cartridge (`ReloadCartridgeBundle(None)`),
        //    and a subsequent `PORTIA_CARTRIDGE_JSON=stock` on the now-unmounted worker skips redundant reload:
        for sentinel in ["none", "stock"] {
            let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", Some(sentinel));
            let (_py, stdio_argv) = resolve_worker_argv_with_options(
                "thinkingmachines/Inkling-2-Mini",
                None,
                &inkling_opts,
            )
            .unwrap();
            let c_idx = stdio_argv
                .iter()
                .position(|a| a == "--cartridge-json")
                .unwrap();
            assert_eq!(stdio_argv[c_idx + 1], "none");

            let unexpected_mount_err = spawn_configured_worker(
                "thinkingmachines/Inkling-2-Mini",
                None,
                Some(&shell_cmd_mounted),
                sentinel,
                false,
                &inkling_opts,
            );
            assert!(
                unexpected_mount_err.is_err(),
                "CustomShellStdio must reject mounted remote worker when {sentinel} was requested"
            );

            let shell_worker = spawn_configured_worker(
                "thinkingmachines/Inkling-2-Mini",
                None,
                Some(shell_cmd_unmounted),
                sentinel,
                false,
                &inkling_opts,
            )
            .unwrap();
            let http_worker = connect_configured_http_worker(
                "thinkingmachines/Inkling-2-Mini",
                None,
                &url,
                sentinel,
                false,
                &inkling_opts,
            )
            .unwrap();
            assert!(shell_worker.mounted_cartridge().is_unpatched_base_trunk());
            assert_eq!(
                shell_worker.mounted_cartridge(),
                http_worker.mounted_cartridge()
            );
        }
        assert_eq!(
            reloads.lock().unwrap().as_slice(),
            &[Some(expected_sha), None]
        );

        if let Ok(mut stop_sock) = std::net::TcpStream::connect(addr) {
            let _ = stop_sock.write_all(
                b"POST /shutdown HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
            );
        }
        let _ = handle.join();
    }
}
