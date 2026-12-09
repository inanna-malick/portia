use super::*;

fn lock_existing_flight_run_dir(run_dir: &Path) -> Result<Option<FlightLockGuard>> {
    if run_dir.is_dir() {
        Ok(Some(FlightLockGuard::try_acquire(run_dir, false)?))
    } else {
        Ok(None)
    }
}

/// Execute a parsed [`FlightSubcommand`] and print its `< 180`-token summary card or JSON receipt.
pub fn execute_flight_subcommand(subcmd: FlightSubcommand) -> Result<()> {
    match subcmd {
        FlightSubcommand::Start {
            run_dir,
            flight_id,
            manifest_json,
            task_id,
            deepswe_tasks_dir,
            workspace,
            base_rev,
            prompt,
            test_cmd,
            arm,
            profile,
            pause_every,
            break_on,
            steps,
            keep_warm,
            unseal_blind_83,
            max_turns,
            model,
            cartridge,
            skeleton,
            worker_url,
            worker_cmd,
            tokenizer_json,
            effort,
            wire_profile,
            thinking_budget_policy,
            seed,
        } => {
            let _ = WorkerEndpointSpec::try_from_cli(worker_url.as_deref(), worker_cmd.as_deref())?;
            let parsed_arm: Option<D1ExperimentArm> = arm
                .as_deref()
                .map(str::parse::<D1ExperimentArm>)
                .transpose()?;
            let cartridge = FlightSessionState::start_cartridge(
                parsed_arm, CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref())
            )?;
            let preset =
                parse_hardware_profile_preset(&profile).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut resource_profile = RunResourceProfile::from_preset(preset);
            if wire_profile == portia_core::exo::ExoWireProfile::TmlNativeTools
                && resource_profile.max_orient_thinking_tokens
                    == portia_core::exo::DEFAULT_MAX_ORIENT_THINKING_TOKENS
            {
                resource_profile.max_orient_thinking_tokens =
                    portia_core::exo::DEFAULT_EXO_MAX_TURN_TOKENS;
            }
            resource_profile.thinking_budget_policy = thinking_budget_policy;
            resource_profile.breakpoints.pause_every_turns = pause_every;
            resource_profile.breakpoints.catastrophe_max_turns = max_turns.max(1);
            apply_break_on_spec(&mut resource_profile.breakpoints, &break_on)
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            let parsed_effort = TmlReasoningEffort::parse_preset_or_decimal(&effort)
                .ok_or_else(|| anyhow::anyhow!("invalid --effort {effort:?}"))?;
            let (bpe_encoder, _tok_harness, _tok_path) =
                resolve_plain_bpe_encoder(&model, tokenizer_json.as_deref())?;

            let card = if let Some(ws_root) = workspace {
                let _flight_lock = FlightLockGuard::try_acquire(&run_dir, true)?;
                let goal_prompt = prompt.unwrap_or_else(|| {
                    "Inspect the workspace and fix the failing behavior cleanly.".to_string()
                });
                let eff_fid = flight_id.unwrap_or_else(|| {
                    run_dir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("local-flight")
                        .to_string()
                });
                let sandbox_dest = run_dir.join("workspace");
                let ws_source = FlightWorkspaceSource::SourceRepoToClone(ws_root);
                let disposable_ws =
                    DisposableSandboxDir::from_flight_workspace_source(&ws_source, &sandbox_dest)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                verify_sandbox_vcs_ownership(disposable_ws.as_path())
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let eff_base_rev = base_rev.as_deref().unwrap_or("");
                let base_rev_raw =
                    reset_local_git_workspace_to_base_rev(&disposable_ws, eff_base_rev)?;
                let base_git_rev =
                    GitCommitSha::try_new(&base_rev_raw).map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut worker = connect_flight_worker(
                    &model,
                    &cartridge,
                    worker_url.as_deref(),
                    worker_cmd.as_deref(),
                )?;
                run_on_lab_runtime(async move {
                    let sandbox_root = disposable_ws.as_path().to_path_buf();
                    let sandbox = JjSandbox::init_or_attach(
                        InProcessGuestPort::new(disposable_ws),
                        WorkspaceLease::default(),
                    )
                    .await?;
                    let target = FlightTargetSpec::LocalWorkspace {
                        workspace_root: sandbox_root,
                        prompt: goal_prompt.clone(),
                        base_git_rev,
                        test_cmd,
                    };
                    let mut session = FlightSession::boot(
                        &run_dir,
                        eff_fid,
                        target,
                        &goal_prompt,
                        &model,
                        cartridge,
                        skeleton,
                        parsed_effort,
                        wire_profile,
                        wire_profile.default_sampling_params(),
                        Some(seed),
                        resource_profile,
                        keep_warm,
                        parsed_arm,
                        &mut worker,
                        sandbox,
                        bpe_encoder,
                    )
                    .await?;
                    session.state.worker_url = worker_url;
                    session.state.worker_cmd = worker_cmd;
                    session.state.tokenizer_json = tokenizer_json;
                    session.state.save_atomic()?;
                    if steps != Some(0) {
                        session.step_until_pause(&mut worker, steps).await?;
                    }
                    if !keep_warm && session.scheduler.is_root_terminal() {
                        cleanup_episode_kv_slots(
                            &mut worker,
                            Some(&session.state.kv_slot_prefix),
                            &session.state.turn_records,
                        );
                        session.state.status = FlightStatusKind::Stopped;
                        session.state.save_atomic()?;
                    } else {
                        worker.retain_owned_kv_slots_on_drop();
                    }
                    Ok(render_flight_status_card(&session.state))
                })?
            } else {
                let manifest_path = manifest_json.ok_or_else(|| {
                    anyhow::anyhow!(
                        "`portia-lab flight start` requires either `--workspace <DIR>` or `--manifest-json <PATH> --task-id <ID>`"
                    )
                })?;
                let tid = task_id.ok_or_else(|| {
                    anyhow::anyhow!("`--manifest-json` requires `--task-id <TASK_ID>`")
                })?;
                let manifest = load_gym_manifest_json(&manifest_path)?;
                let selected = manifest.select_tasks_with_vault_guard(
                    &GymSuiteFilter::SingleTask(tid.clone()),
                    unseal_blind_83,
                )?;
                let task = selected
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("task {tid:?} not found in manifest"))?;
                let verified_bins = resolve_and_verify_exo_static_bins_dir()?;
                let eff_fid = flight_id.unwrap_or_else(|| task.task_id.clone());
                let _flight_lock = FlightLockGuard::try_acquire(&run_dir, true)?;

                run_on_lab_runtime(async {
                    preflight_gym_containers(
                        std::slice::from_ref(&task),
                        deepswe_tasks_dir.as_deref(),
                    )
                    .await
                    .map_err(anyhow::Error::new)
                })?;

                let mut worker = connect_flight_worker(
                    &model,
                    &cartridge,
                    worker_url.as_deref(),
                    worker_cmd.as_deref(),
                )?;
                run_on_lab_runtime(async move {
                    let mut agent_spec = task.agent_visible_spec();
                    let container_id =
                        launch_warm_deepswe_container(&agent_spec, &eff_fid, &verified_bins)
                            .await?;
                    let mut container_guard = ContainerDropGuard::new(container_id.clone());

                    let init_base = base_rev
                        .as_deref()
                        .or(agent_spec.base_commit.as_deref())
                        .unwrap_or("");
                    let resolved_base = reset_container_workspace_to_base_rev(
                        container_id.as_str(),
                        &agent_spec.workdir,
                        init_base,
                    )
                    .await?;
                    let guest_client = ContainerGuestClient::connect_docker_exec(
                        container_id.as_str(),
                        &agent_spec.workdir,
                        Path::new("/opt/exo/bin/portia-exo-guest"),
                    )
                    .await?;
                    let sandbox =
                        JjSandbox::init_or_attach(guest_client, WorkspaceLease::default()).await?;

                    agent_spec.base_commit = Some(resolved_base.clone());
                    let mut task_with_rev = task;
                    task_with_rev.base_git_rev = Some(resolved_base);
                    let goal_md = agent_spec.user_prompt;
                    let target = FlightTargetSpec::DeepSweContainer {
                        manifest_json: Some(manifest_path),
                        task: task_with_rev,
                        container_id,
                        deepswe_tasks_dir,
                        test_cmd,
                        ephemeral_fork_image: None,
                    };
                    let mut session = FlightSession::boot(
                        &run_dir,
                        eff_fid,
                        target,
                        &goal_md,
                        &model,
                        cartridge,
                        skeleton,
                        parsed_effort,
                        wire_profile,
                        wire_profile.default_sampling_params(),
                        Some(seed),
                        resource_profile,
                        keep_warm,
                        parsed_arm,
                        &mut worker,
                        sandbox,
                        bpe_encoder,
                    )
                    .await?;
                    session.state.worker_url = worker_url;
                    session.state.worker_cmd = worker_cmd;
                    session.state.tokenizer_json = tokenizer_json;
                    session.state.save_atomic()?;
                    if steps != Some(0) {
                        session.step_until_pause(&mut worker, steps).await?;
                    }
                    if !keep_warm && session.scheduler.is_root_terminal() {
                        container_guard.disarm();
                        if let FlightTargetSpec::DeepSweContainer {
                            ref task,
                            ref container_id,
                            ..
                        } = session.state.target
                        {
                            let patch_path = session.state.model_patch_path();
                            let sb = session.scheduler.into_sandbox();
                            let _ = GymEpisodeFinalizer::new(
                                &task.task_id,
                                container_id.as_str(),
                                task.base_git_rev.as_deref().unwrap_or(""),
                                &patch_path,
                            )
                            .with_workdir(&task.workdir)
                            .with_sandbox(Arc::new(sb))
                            .finalize_shielded()
                            .await?;
                        }
                        cleanup_episode_kv_slots(
                            &mut worker,
                            Some(&session.state.kv_slot_prefix),
                            &session.state.turn_records,
                        );
                        session.state.status = FlightStatusKind::Stopped;
                        session.state.save_atomic()?;
                    } else {
                        container_guard.disarm();
                        worker.retain_owned_kv_slots_on_drop();
                    }
                    Ok(render_flight_status_card(&session.state))
                })?
            };
            println!("{card}");
        }
        FlightSubcommand::Resume {
            run_dir,
            steps,
            pause_every,
            break_on,
            directive,
            keep_warm,
            worker_url,
            worker_cmd,
        } => {
            let cli_endpoint =
                WorkerEndpointSpec::try_from_cli(worker_url.as_deref(), worker_cmd.as_deref())?;
            let _flight_lock = lock_existing_flight_run_dir(&run_dir)?;
            let mut state = FlightSessionState::load(&run_dir)?;
            if state.status == FlightStatusKind::Stopped {
                bail!("flight {} is already stopped", state.flight_id);
            }
            if let Some(pe) = pause_every {
                state.resource_profile.breakpoints.pause_every_turns = pe;
            }
            if let Some(ref bo) = break_on {
                apply_break_on_spec(&mut state.resource_profile.breakpoints, bo)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            if let Some(dir) = directive {
                state.pending_operator_directive = Some(dir);
            }
            if let Some(kw) = keep_warm {
                state.keep_warm = kw;
            }
            match cli_endpoint {
                WorkerEndpointSpec::ResidentHttp(_) => {
                    if worker_url.is_some() {
                        state.worker_url = worker_url;
                        state.worker_cmd = None;
                    } else {
                        state.worker_cmd = worker_cmd;
                        state.worker_url = None;
                    }
                }
                WorkerEndpointSpec::CustomShellStdio(_) => {
                    state.worker_cmd = worker_cmd;
                    state.worker_url = None;
                }
                WorkerEndpointSpec::ManagedLocalStdio => {}
            }
            resume_flight_slice(state, steps)?;
        }
        FlightSubcommand::InjectTurn {
            run_dir,
            actor,
            mode,
            keep_warm,
            worker_url,
            worker_cmd,
        } => {
            let cli_endpoint =
                WorkerEndpointSpec::try_from_cli(worker_url.as_deref(), worker_cmd.as_deref())?;
            let _flight_lock = lock_existing_flight_run_dir(&run_dir)?;
            let mut state = FlightSessionState::load(&run_dir)?;
            let (bpe_encoder, _, _) =
                resolve_plain_bpe_encoder(&state.model, state.tokenizer_json.as_deref())?;
            let _ = state.preflight_guided_turn(actor.as_ref(), &mode.0, bpe_encoder.as_ref())?;
            state.keep_warm = keep_warm;
            match cli_endpoint {
                WorkerEndpointSpec::ResidentHttp(_) => {
                    if worker_url.is_some() {
                        state.worker_url = worker_url;
                        state.worker_cmd = None;
                    } else {
                        state.worker_cmd = worker_cmd;
                        state.worker_url = None;
                    }
                }
                WorkerEndpointSpec::CustomShellStdio(_) => {
                    state.worker_cmd = worker_cmd;
                    state.worker_url = None;
                }
                WorkerEndpointSpec::ManagedLocalStdio => {}
            }
            inject_flight_turn(state, actor, mode.0, bpe_encoder)?;
        }
        FlightSubcommand::Status { run_dir } => {
            let state = FlightSessionState::load(&run_dir)
                .with_context(|| format!("failed loading flight in {}", run_dir.display()))?;
            println!("{}", render_flight_status_card(&state));
        }
        FlightSubcommand::Turn { run_dir, turn } => {
            let state = FlightSessionState::load(&run_dir)?;
            let selector: FlightTurnSelector = turn.parse()?;
            let card = render_flight_turn_zoom_card(&state, &selector)?;
            println!("{card}");
        }
        FlightSubcommand::Ekg {
            run_dir,
            skeleton,
            out_png,
        } => {
            let state = FlightSessionState::load(&run_dir)?;
            let png = render_flight_ekg(&state, skeleton.as_deref(), out_png.as_deref(), None)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "flight_id": state.flight_id,
                    "ekg_png": png,
                }))?
            );
        }
        FlightSubcommand::Fork {
            run_dir,
            at_turn,
            name,
            branch_dir,
            worker_url,
            worker_cmd,
        } => {
            let _flight_lock = lock_existing_flight_run_dir(&run_dir)?;
            let mut state = FlightSessionState::load(&run_dir)?;
            let selector: FlightTurnSelector = at_turn.parse()?;
            let mut worker_opt = try_connect_optional_flight_worker(
                &state,
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let rec = run_on_lab_runtime(async {
                Ok(fork_flight_branch_at_turn(
                    &mut state,
                    &selector,
                    name.as_deref(),
                    branch_dir.as_deref(),
                    worker_opt.as_mut(),
                )
                .await?)
            })?;
            if let Some(ref mut w) = worker_opt {
                w.retain_owned_kv_slots_on_drop();
            }
            println!("{}", serde_json::to_string_pretty(&rec)?);
        }
        FlightSubcommand::Deflate {
            run_dir,
            at_spec,
            k_siblings,
            test_cmd,
            vault_dir,
            phenomenon_tag,
            worker_url,
            worker_cmd,
        } => {
            let _flight_lock = lock_existing_flight_run_dir(&run_dir)?;
            let mut state = FlightSessionState::load(&run_dir)?;
            let selector: DeflateSelector = at_spec.parse()?;
            let (_, tok_harness, _) =
                resolve_plain_bpe_encoder(&state.model, state.tokenizer_json.as_deref())?;
            let (eff_url, eff_cmd) = resolve_effective_worker_endpoints(
                &state,
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let mut worker =
                connect_flight_worker(&state.model, &state.cartridge, eff_url, eff_cmd)?;

            let receipt = run_on_lab_runtime(async {
                match state.target.clone() {
                    FlightTargetSpec::LocalWorkspace { workspace_root, .. } => {
                        let disposable_ws = DisposableSandboxDir::open_existing(&workspace_root)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        let mut sb = JjSandbox::init_or_attach(
                            InProcessGuestPort::new(disposable_ws),
                            WorkspaceLease::default(),
                        )
                        .await?;
                        Ok(deflate_flight_at_turn_or_bisect(
                            &mut state,
                            &mut sb,
                            &mut worker,
                            &selector,
                            k_siblings,
                            test_cmd.as_deref(),
                            vault_dir.as_deref(),
                            phenomenon_tag.as_deref(),
                            Some(&tok_harness),
                        )
                        .await?)
                    }
                    FlightTargetSpec::DeepSweContainer {
                        task, container_id, ..
                    } => {
                        let guest = ContainerGuestClient::connect_docker_exec(
                            container_id.as_str(),
                            &task.workdir,
                            Path::new("/opt/exo/bin/portia-exo-guest"),
                        )
                        .await?;
                        let mut sb =
                            JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await?;
                        Ok(deflate_flight_at_turn_or_bisect(
                            &mut state,
                            &mut sb,
                            &mut worker,
                            &selector,
                            k_siblings,
                            test_cmd.as_deref(),
                            vault_dir.as_deref(),
                            phenomenon_tag.as_deref(),
                            Some(&tok_harness),
                        )
                        .await?)
                    }
                }
            })?;
            let receipt_path = run_dir.join("deflate_receipt.json");
            super::super::gym_cli::write_json_atomic_persist(&receipt_path, &receipt)?;
            let compact_siblings: Vec<serde_json::Value> = receipt
                .mining
                .siblings
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "sibling_index": s.sibling_index,
                        "channel": s.channel.as_str(),
                        "passed": s.passed,
                        "turn_token_count": s.turn_tokens.len(),
                        "k_div_vs_baseline_fail": s.k_div_vs_baseline_fail,
                        "first_unforced_locus": s.first_unforced_locus,
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "target_turn": receipt.target_turn,
                    "resolution": receipt.resolution,
                    "bisected_hops": receipt.bisected_hops,
                    "prefix_unchanged_tokens": receipt.mining.prefix_unchanged_tokens,
                    "baseline_fail_token_count": receipt.mining.baseline_fail_tokens.len(),
                    "best_k_div": receipt.mining.best_k_div,
                    "best_unforced_locus": receipt.mining.best_unforced_locus,
                    "basis_rank": receipt.mining.basis_rank,
                    "max_pairwise_whitened_abs_cos": receipt.mining.max_pairwise_whitened_abs_cos,
                    "siblings": compact_siblings,
                    "basis_safetensors_path": receipt.mining.basis_safetensors_path,
                    "vault_anchors_parquet": receipt.vault_anchors_parquet,
                    "deflate_receipt_json": receipt_path,
                }))?
            );
        }
        FlightSubcommand::Xray {
            run_dir,
            at_turn,
            skeleton,
            cartridge,
            counterfactual_cartridge,
            include_gate1,
            out_dir,
            worker_url,
            worker_cmd,
        } => {
            let state = FlightSessionState::load(&run_dir)?;
            let selector: FlightTurnSelector = at_turn.parse()?;
            use crate::flight_cmd::FlightXrayWeights;
            let weights = match (cartridge, counterfactual_cartridge) {
                (None, None) => FlightXrayWeights::Recorded,
                (Some(path), None) => FlightXrayWeights::Relocated(path),
                (None, Some(path)) if path == std::path::Path::new("none") => FlightXrayWeights::CounterfactualStock,
                (None, Some(path)) => FlightXrayWeights::CounterfactualFile(path),
                (Some(_), Some(_)) => bail!("choose a relocation or a counterfactual manifest"),
            };
            let mounted = weights.mount(&state)?;
            let (url, cmd) = resolve_effective_worker_endpoints(&state, worker_url.as_deref(), worker_cmd.as_deref())?;
            let mut worker_opt = if url.is_some() || cmd.is_some() || weights.is_counterfactual() {
                Some(connect_flight_worker(&state.model, &mounted, url, cmd)?)
            } else { None };
            let receipt = xray_flight_at_turn(
                &state,
                worker_opt.as_mut(),
                &selector,
                skeleton.as_deref(),
                include_gate1,
                out_dir.as_deref(),
                &weights,
            )?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        FlightSubcommand::Interview {
            session_dir,
            worker_url,
            worker_cmd,
            max_thinking_tokens,
            temperature,
            out_json,
        } => {
            let state = FlightSessionState::load(&session_dir).with_context(|| {
                format!("failed loading flight in {}", session_dir.display())
            })?;
            let bpe_encoder =
                resolve_plain_bpe_encoder(&state.model, state.tokenizer_json.as_deref())
                    .ok()
                    .map(|(enc, _, _)| enc);
            let (eff_url, eff_cmd) = resolve_effective_worker_endpoints(
                &state,
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let mut worker =
                connect_flight_worker(&state.model, &state.cartridge, eff_url, eff_cmd)?;
            let interview_res = interview_flight_session(
                &state,
                &mut worker,
                max_thinking_tokens,
                temperature,
                out_json.as_deref(),
                bpe_encoder.as_deref(),
            );
            worker.retain_owned_kv_slots_on_drop();
            let receipt = interview_res?;
            println!("{}", render_flight_interview_summary(&receipt));
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        FlightSubcommand::Stop {
            run_dir,
            verify,
            deepswe_tasks_dir,
            out_json,
            worker_url,
            worker_cmd,
        } => {
            let _flight_lock = lock_existing_flight_run_dir(&run_dir)?;
            let mut state = FlightSessionState::load(&run_dir)?;
            let mut worker_opt = try_connect_optional_flight_worker(
                &state,
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let eff_out_json = out_json
                .clone()
                .unwrap_or_else(|| run_dir.join("forensic_packet.json"));
            let pkt = run_on_lab_runtime(async {
                let container_sb = match &state.target {
                    FlightTargetSpec::DeepSweContainer {
                        task, container_id, ..
                    } => match ContainerGuestClient::connect_docker_exec(
                        container_id.as_str(),
                        &task.workdir,
                        Path::new("/opt/exo/bin/portia-exo-guest"),
                    )
                    .await
                    {
                        Ok(g) => JjSandbox::init_or_attach(g, WorkspaceLease::default())
                            .await
                            .ok()
                            .map(Arc::new),
                        Err(_) => None,
                    },
                    FlightTargetSpec::LocalWorkspace { .. } => None,
                };
                Ok(stop_flight_session(
                    &mut state,
                    container_sb,
                    worker_opt.as_mut(),
                    verify,
                    deepswe_tasks_dir.as_deref(),
                    Some(eff_out_json.as_path()),
                )
                .await?)
            })?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "task_id": pkt.task_id,
                    "turns_executed": pkt.turns_executed,
                    "epistemic": portia_core::domain::epistemic::EpistemicEvidence::epistemic_reading(&pkt.final_epistemic_state),
                    "final_epistemic_state": pkt.final_epistemic_state,
                    "patch_receipt": pkt.patch_receipt,
                    "verifier_receipt": pkt.verifier_receipt,
                    "visit48_sidecar_path": pkt.visit48_sidecar_path,
                    "replay_tape_events": pkt.root_tape().map_or(0, |t| t.0.len()),
                    "forensic_packet_json": eff_out_json,
                }))?
            );
        }
    }
    Ok(())
}
