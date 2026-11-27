use super::*;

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
                client
                    .sync_cartridge_spec_over_http(model, &CartridgeRequestSpec::UnpatchedBase)?;
            }
            CartridgeRequestSpec::ExplicitFile(_) => {
                client.sync_cartridge_spec_over_http(model, &effective_spec)?;
            }
            CartridgeRequestSpec::AutoDefaultForModel if is_inkling => {
                client
                    .sync_cartridge_spec_over_http(model, &CartridgeRequestSpec::UnpatchedBase)?;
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
            let stdio = spawn_configured_worker(
                model,
                cartridge,
                None,
                cartridge_label,
                read_only,
                options,
            )?;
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
