use super::*;
use crate::flight_cmd::PatchEvalArmBinding;
use crate::gym_cmd::manifest::load_gym_manifest_with_digest;

fn parse_cuda_visible_devices_shards() -> Vec<String> {
    let Ok(raw) = std::env::var("CUDA_VISIBLE_DEVICES") else {
        return Vec::new();
    };
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "-1")
        .map(str::to_owned)
        .collect()
}

/// Execute `portia-lab gym` (`--import-from-deepswe` offline manifest export or containerized task sweep).
pub fn run_gym_command(cfg: &GymRunConfig) -> Result<GymSweepReport, GymError> {
    run_gym_command_with_binding(cfg, None)
}

pub(crate) fn run_gym_command_with_binding(
    cfg: &GymRunConfig,
    arm: Option<&PatchEvalArmBinding>,
) -> Result<GymSweepReport, GymError> {
    if let Some(ref deepswe_root) = cfg.import_from_deepswe {
        let manifest = import_deepswe_manifest(deepswe_root, cfg.deepswe_split_json.as_deref())?;
        if let Some(ref manifest_out) = cfg.manifest_json {
            if let Some(parent) = manifest_out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let pretty = serde_json::to_string_pretty(&manifest)?;
            std::fs::write(manifest_out, pretty)?;
        }
        let selected = manifest.select_tasks_with_vault_guard(&cfg.suite, cfg.unseal_blind_83)?;
        return Ok(GymSweepReport {
            schema_version: GYM_SWEEP_REPORT_SCHEMA_VERSION.to_string(),
            model: cfg.model.clone(),
            suite: cfg.suite.clone(),
            total_tasks: selected.len(),
            passed_tasks: 0,
            pass_rate: 0.0,
            episodes: Vec::new(),
            errored_tasks: Vec::new(),
        });
    }

    let manifest_path = cfg
        .manifest_json
        .as_deref()
        .ok_or_else(|| GymManifestError::Io {
            path: "<missing --manifest-json>".to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "portia-lab gym requires --manifest-json <PATH> or --import-from-deepswe <DIR>",
            ),
        })?;

    let (manifest, manifest_sha256) = load_gym_manifest_with_digest(manifest_path)?;
    let all_tasks = manifest.select_tasks_with_vault_guard(&cfg.suite, cfg.unseal_blind_83)?;
    let ordered_task_ids: Vec<String> = all_tasks.iter().map(|t| t.task_id.clone()).collect();

    let binding = if cfg.out_json.is_some() || arm.is_some() {
        let binding = PatchEvalArmBinding::from_manifest_digest(
            cfg,
            arm.and_then(|b| b.arm_name.as_deref()),
            manifest_sha256,
        )?;
        if arm.is_some_and(|expected| expected != &binding) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "the task manifest or cartridge changed after A/B run preparation",
            )
            .into());
        }
        Some(binding)
    } else {
        None
    };
    let _report_lease = cfg
        .out_json
        .as_deref()
        .zip(binding.as_ref())
        .map(|(out, binding)| binding.reserve(out, cfg.resume))
        .transpose()?;
    let completed_by_id = if cfg.resume {
        match cfg.out_json.as_deref() {
            Some(out_p) => {
                load_resumable_completed_episodes(&episodes_jsonl_path_for_out_json(out_p))
                    .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?
            }
            None => std::collections::BTreeMap::new(),
        }
    } else {
        std::collections::BTreeMap::new()
    };
    if let Some(task_id) = completed_by_id.keys().find(|id| !ordered_task_ids.contains(id)) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("completed ledger task {task_id:?} is outside the bound suite"),
        ).into());
    }

    let tasks: Vec<DeepSweTaskSpec> = all_tasks
        .into_iter()
        .filter(|t| !completed_by_id.contains_key(&t.task_id))
        .collect();

    if tasks.is_empty() {
        let skipped_report = assemble_gym_sweep_report(
            &cfg.model,
            &cfg.suite,
            &ordered_task_ids,
            &completed_by_id,
            &std::collections::BTreeMap::new(),
        );
        if let Some(ref out_p) = cfg.out_json {
            write_json_atomic_persist(out_p, &skipped_report)
                .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
        }
        return Ok(skipped_report);
    }

    if cfg.agent_timeout_secs_override == Some(0) {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "--agent-timeout-secs must be > 0",
        )));
    }

    let load_tokenizer = || {
        super::episode::resolve_bound_plain_bpe_encoder(
            &cfg.model,
            cfg.tokenizer_json.as_deref(),
            binding.as_ref(),
        )
    };
    let explicit_tokenizer = cfg.tokenizer_json.is_some().then(load_tokenizer).transpose()?;

    // Episode-0 fail-closed preflight BEFORE spawning/connecting any GPU worker!
    run_on_lab_runtime(async {
        preflight_gym_containers(&tasks, cfg.deepswe_tasks_dir.as_deref())
            .await
            .map_err(anyhow::Error::new)
    })
    .map_err(|err| match err.downcast::<GymError>() {
        Ok(gym_err) => gym_err,
        Err(other) => GymError::Io(std::io::Error::other(other.to_string())),
    })?;

    let verified_bins_dir = resolve_and_verify_exo_static_bins_dir()?;
    let (bpe_encoder, tok_harness, _tok_path) = match explicit_tokenizer {
        Some(tokenizer) => tokenizer,
        None => load_tokenizer()?,
    };
    let tok_harness_arc = Arc::new(tok_harness);
    let raw_eff_jobs = cfg.jobs.max(1).min(tasks.len().max(1));

    let artifacts_root = match &cfg.out_json {
        Some(out_p) => {
            let out_parent = out_p
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            out_parent.join("gym_patches")
        }
        None => tempfile::tempdir()?.keep(),
    };
    std::fs::create_dir_all(&artifacts_root)?;

    let mut cfg_with_sweep = cfg.clone();
    if cfg_with_sweep.sweep_id.is_none() {
        cfg_with_sweep.sweep_id = Some(Uuid::new_v4().to_string());
    }
    let sweep_lease = SweepLeaseId::from_seed_or_random(cfg_with_sweep.sweep_id.as_deref());
    let cfg_arc = Arc::new(cfg_with_sweep);
    let bins_arc = Arc::new(verified_bins_dir);
    let artifacts_arc = Arc::new(artifacts_root);

    let endpoint_spec = cfg.worker_endpoint_spec().map_err(|e| {
        GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            e.to_string(),
        ))
    })?;
    let (http_url_opt, custom_stdio_cmd_opt) = match endpoint_spec {
        WorkerEndpointSpec::ManagedLocalStdio => (None, None),
        WorkerEndpointSpec::CustomShellStdio(cmd) => (None, Some(cmd)),
        WorkerEndpointSpec::ResidentHttp(url) => (Some(url), None),
    };
    let cuda_shards = parse_cuda_visible_devices_shards();
    let has_multi_gpu_sharding =
        http_url_opt.is_none() && custom_stdio_cmd_opt.is_none() && cuda_shards.len() >= 2;
    let share_single_worker =
        http_url_opt.is_some() || (raw_eff_jobs > 1 && !has_multi_gpu_sharding);
    let eff_jobs = if share_single_worker && http_url_opt.is_none() {
        raw_eff_jobs.min(2)
    } else {
        raw_eff_jobs
    };

    let report: GymSweepReport = run_on_lab_runtime(async {
        let trace_deck = Arc::new(
            GymTraceDeck::open(
                cfg_arc.turns_stream_jsonl.as_deref(),
                cfg_arc.sqlite_trace_db.as_deref(),
            )
            .await?,
        );

        let workers: Vec<(usize, ConfiguredWorkerClient)> = if let Some(ref http_url) = http_url_opt
        {
            let cfg_http = Arc::clone(&cfg_arc);
            let url_owned = http_url.clone();
            let base_http = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: cfg_http.trace_jsonl.clone(),
                };
                let cart_spec = cfg_http.cartridge_request_spec();
                let cart_path = cart_spec.as_sentinel_or_path();
                let cart_label =
                    resolve_default_cartridge_label_for_model(&cfg_http.model, cart_path);
                let client = connect_configured_http_worker(
                    &cfg_http.model,
                    cart_path,
                    &url_owned,
                    &cart_label,
                    false,
                    &launch_opts,
                )?;
                Ok(client)
            })
            .await
            .map_err(|e| anyhow::anyhow!("HTTP worker connect panicked: {e}"))??;

            (0..eff_jobs)
                .map(|slot| {
                    (
                        slot,
                        ConfiguredWorkerClient::Http(
                            base_http.fork_kv_slot(sweep_lease.gym_job_root_slot(slot)),
                        ),
                    )
                })
                .collect()
        } else if share_single_worker {
            let cfg_shared = Arc::clone(&cfg_arc);
            let stdio_cmd_shared = custom_stdio_cmd_opt.clone();
            let single_stdio = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: cfg_shared.trace_jsonl.clone(),
                };
                let cart_spec = cfg_shared.cartridge_request_spec();
                let cart_path = cart_spec.as_sentinel_or_path();
                let cart_label =
                    resolve_default_cartridge_label_for_model(&cfg_shared.model, cart_path);
                let w = spawn_configured_worker(
                    &cfg_shared.model,
                    cart_path,
                    stdio_cmd_shared.as_deref(),
                    &cart_label,
                    false,
                    &launch_opts,
                )?;
                Ok(w)
            })
            .await
            .map_err(|e| anyhow::anyhow!("shared stdio worker spawn panicked: {e}"))??;

            let shared_arc = Arc::new(Mutex::new(single_stdio));
            (0..eff_jobs)
                .map(|slot| {
                    (
                        slot,
                        ConfiguredWorkerClient::SharedStdio(SharedStdioWorkerHandle::new(
                            Arc::clone(&shared_arc),
                            sweep_lease.gym_job_root_slot(slot),
                        )),
                    )
                })
                .collect()
        } else {
            let cfg_spawn = Arc::clone(&cfg_arc);
            let stdio_cmd_spawn = custom_stdio_cmd_opt.clone();
            let shards = cuda_shards.clone();
            let actual_pool_jobs = if shards.len() >= 2 {
                eff_jobs.min(shards.len())
            } else {
                eff_jobs
            };
            prewarm_workers(actual_pool_jobs, move |slot, total_jobs| {
                let slot_trace =
                    worker_slot_trace_jsonl(cfg_spawn.trace_jsonl.as_deref(), slot, total_jobs);
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: slot_trace,
                };
                let cart_spec = cfg_spawn.cartridge_request_spec();
                let cart_path = cart_spec.as_sentinel_or_path();
                let cart_label =
                    resolve_default_cartridge_label_for_model(&cfg_spawn.model, cart_path);
                let w = if shards.len() >= 2 {
                    let gpu_id = &shards[slot % shards.len()];
                    let (py_bin, argv) =
                        portia_runtime::resolve_default_worker_argv(&cfg_spawn.model, cart_path)?;
                    let mut cmd_str = format!("CUDA_VISIBLE_DEVICES={gpu_id} {py_bin:?}");
                    for arg in argv {
                        cmd_str.push(' ');
                        cmd_str.push_str(&format!("{arg:?}"));
                    }
                    let mut w = spawn_configured_worker(
                        &cfg_spawn.model,
                        cart_path,
                        Some(&cmd_str),
                        &cart_label,
                        false,
                        &launch_opts,
                    )?;
                    w.set_remote_worker(false);
                    w
                } else {
                    spawn_configured_worker(
                        &cfg_spawn.model,
                        cart_path,
                        stdio_cmd_spawn.as_deref(),
                        &cart_label,
                        false,
                        &launch_opts,
                    )?
                };
                Ok(ConfiguredWorkerClient::Stdio(w))
            })
            .await?
        };

        if let Some(binding) = &binding {
            for (_, worker) in &workers {
                let provenance = worker.provenance();
                if provenance.cartridge_sha256 != binding.cartridge_sha256
                    || binding.checkpoint_revision.as_ref().is_some_and(|revision| {
                        provenance.checkpoint_revision.as_ref() != Some(revision)
                    })
                {
                    anyhow::bail!("worker cartridge or checkpoint revision disagrees with the gym run binding");
                }
            }
        }

        let cfg_work = Arc::clone(&cfg_arc);
        let bpe_work = Arc::clone(&bpe_encoder);
        let tok_work = Arc::clone(&tok_harness_arc);
        let bins_work = Arc::clone(&bins_arc);
        let art_work = Arc::clone(&artifacts_arc);
        let deck_work = Arc::clone(&trace_deck);
        let lease_work = sweep_lease.clone();

        let (final_rep, _returned_workers) = execute_fault_isolated_gym_tasks(
            workers,
            ordered_task_ids,
            completed_by_id,
            tasks,
            cfg_arc.model.clone(),
            cfg_arc.suite.clone(),
            cfg_arc.out_json.clone(),
            cfg_arc.failures_jsonl.clone(),
            cfg_arc.resume,
            move |worker, slot, task| {
                let cfg_ref = Arc::clone(&cfg_work);
                let bpe_ref = Arc::clone(&bpe_work);
                let tok_ref = Arc::clone(&tok_work);
                let bins_ref = Arc::clone(&bins_work);
                let art_ref = Arc::clone(&art_work);
                let deck_ref = Arc::clone(&deck_work);
                let prefix_opt = Some(lease_work.gym_job_slot_prefix(slot));
                run_on_lab_runtime(async move {
                    let pkt = run_single_gym_task_with_worker(
                        worker,
                        task,
                        &cfg_ref,
                        bpe_ref,
                        Some(tok_ref.as_ref()),
                        Some(bins_ref.as_path()),
                        &art_ref,
                        Some(deck_ref.as_ref()),
                        prefix_opt,
                    )
                    .await?;
                    Ok(pkt)
                })
            },
        )
        .await?;

        Ok(final_rep)
    })
    .map_err(|err| match err.downcast::<GymError>() {
        Ok(gym_err) => gym_err,
        Err(other) => GymError::Io(std::io::Error::other(other.to_string())),
    })?;

    Ok(report)
}
