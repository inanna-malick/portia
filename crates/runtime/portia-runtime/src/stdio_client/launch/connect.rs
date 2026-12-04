use super::*;

impl StdioQwenWorkerClient {
    pub fn spawn_default(model: &str, cartridge: &CartridgeRequestSpec) -> Result<Self> {
        Self::spawn_default_with_options(
            model,
            cartridge,
            &WorkerLaunchOptions::default(),
        )
    }

    pub fn spawn_default_with_options(
        model: &str,
        cartridge: &CartridgeRequestSpec,
        options: &WorkerLaunchOptions,
    ) -> Result<Self> {
        let roots = candidate_asset_roots();
        let norm_opts = normalize_launch_options_family(options);
        let resolved =
            resolve_and_inspect_worker_cartridge_with_roots(&roots, model, cartridge, &norm_opts)?;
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
            resolved.provenance().resolved_model_family.as_ref(),
            resolved.resolved_path.as_deref(),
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
        || resolved_family.as_ref().is_some_and(ModelFamily::is_inkling)
        || is_local_inkling_checkpoint_dir(Path::new(&normalized_model)))
}

/// Connect to a `:18880` HTTP worker (`--worker-url http://...` or `http://` in `--worker-cmd`),
/// loading explicit `--cartridge` manifest metadata when provided (or unmounting any previously
/// hot-mounted cartridge on Inkling `"stock"` / `None` runs) and verifying `RuntimeMetadata`.
pub fn connect_configured_http_worker(
    model: &str,
    cartridge: &CartridgeRequestSpec,
    raw_url: &str,
    cartridge_label: &str,
    read_only: bool,
    options: &WorkerLaunchOptions,
) -> Result<HttpInklingWorkerClient> {
    let resolved = resolve_and_inspect_worker_cartridge(model, cartridge, options)?;
    connect_http_with_resolved(model, &resolved, raw_url, cartridge_label, read_only, options)
}

fn connect_http_with_resolved(
    model: &str,
    resolved: &ResolvedWorkerCartridge,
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
        resolved_model_family: resolved.provenance().resolved_model_family.clone(),
        compatibility_key: resolved.provenance().compatibility_key.clone(),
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
        client.handshake_runtime_metadata(model)?;
        let require_qwen_identity = |client: &HttpInklingWorkerClient| -> Result<()> {
            if !is_inkling && (!client.is_executable_ready()
                || !client.provenance.actual_model_loaded
                || client.provenance.measured_hello.is_none()
                || client.mount_epoch().is_none()
                || client.worker_pid().is_none_or(|pid| pid == 0)
                || (client.provenance.model_mismatch_override && !options.allow_cartridge_model_mismatch))
            {
                return Err(crate::error::WorkerLaunchError::MeasuredHelloMismatch {
                    detail: "resident Qwen requires an executable, measured checkpoint with a worker PID and mount epoch".into()
                }.into());
            }
            Ok(())
        };
        require_qwen_identity(&client)?;
        client.sync_resolved_cartridge(model, resolved)?;
        require_qwen_identity(&client)?;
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
    match endpoint {
        WorkerEndpointSpec::ResidentHttp(url) => {
            let http = connect_configured_http_worker(
                model,
                cartridge_req,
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
                cartridge_req,
                Some(cmd.as_str()),
                cartridge_label,
                read_only,
                options,
            )?;
            Ok(ConfiguredWorkerClient::Stdio(stdio))
        }
        WorkerEndpointSpec::ManagedLocalStdio => {
            let stdio = spawn_configured_worker(
                model,
                cartridge_req,
                None,
                cartridge_label,
                read_only,
                options,
            )?;
            Ok(ConfiguredWorkerClient::Stdio(stdio))
        }
    }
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
            let mut worker = StdioQwenWorkerClient::spawn_default_from_resolved(
                &roots, model, resolved, &norm_opts,
            )?;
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
    cartridge: &CartridgeRequestSpec,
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
    let resolved = match resolve_and_inspect_worker_cartridge(model, cartridge, options) {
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


/// Open one physical Qwen worker with the exact cartridge inspected during preflight.
pub fn connect_qwen_worker_endpoint(
    model: &str,
    resolved: &ResolvedWorkerCartridge,
    endpoint: &WorkerEndpointSpec,
    options: &WorkerLaunchOptions,
) -> Result<crate::stdio_client::pipes::PhysicalQwenWorker> {
    use crate::stdio_client::pipes::PhysicalQwenWorker;
    let cmd = match endpoint {
        WorkerEndpointSpec::ResidentHttp(url) => return connect_http_with_resolved(
            model, resolved, url, &resolved.display_label, false, options
        ).map(PhysicalQwenWorker::from),
        WorkerEndpointSpec::ManagedLocalStdio => None,
        WorkerEndpointSpec::CustomShellStdio(cmd) => Some(cmd.as_str()),
    };
    spawn_configured_worker_with_resolved(model, resolved, cmd, &resolved.display_label, false, options)
        .map(PhysicalQwenWorker::from)
}
