use super::*;

pub fn execute_lab_command(command: LabCommands) -> Result<()> {
    match command {
        nursery_cmd @ LabCommands::Nursery { .. } => {
            let mode = NurseryCommandMode::try_from_cli(nursery_cmd)?;
            execute_nursery_command_mode(mode)?;
        }
        gym_cmd @ LabCommands::Gym { .. } => {
            let cfg = build_gym_run_config_from_cli(gym_cmd)?;
            let mode = GymCommandMode::try_from_config(cfg)?;
            execute_gym_command_mode(mode)?;
        }
        LabCommands::Flight { action } => {
            execute_flight_subcommand(action)?;
        }
        LabCommands::Trace { action } => {
            let rendered = render_trace_subcommand(&action)?;
            print!("{rendered}");
        }
        LabCommands::Wsm { action } => {
            execute_wsm_subcommand(action)?;
        }
        LabCommands::SqlFlight { action } => {
            execute_sql_flight_subcommand(action)?;
        }
    }
    Ok(())
}

/// Lower a parsed [`LabCommands::Gym`] variant into [`crate::gym_cmd::GymRunConfig`], validating
/// `--effort`, `--agent-timeout-secs`, `--arm`, and `WorkerEndpointSpec` fail-closed.
pub fn build_gym_run_config_from_cli(command: LabCommands) -> Result<crate::gym_cmd::GymRunConfig> {
    let LabCommands::Gym {
        manifest_json,
        import_from_deepswe,
        deepswe_split_json,
        deepswe_tasks_dir,
        suite,
        model,
        cartridge,
        worker_cmd,
        worker_url,
        tokenizer_json,
        effort,
        wire_profile,
        thinking_budget_policy,
        max_turns,
        agent_timeout_secs,
        jobs,
        out_json,
        failures_jsonl,
        trace_jsonl,
        visit48_sidecar_dir,
        capture_bundle_dir,
        unseal_blind_83,
        turns_stream_jsonl,
        sqlite_trace_db,
        mine_siblings,
        seed,
        resume,
        patch_eval_spec,
        arm,
    } = command
    else {
        bail!("expected `portia-lab gym` command");
    };

    let _ = WorkerEndpointSpec::try_from_cli(worker_url.as_deref(), worker_cmd.as_deref())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let parsed_effort = portia_core::TmlReasoningEffort::parse_preset_or_decimal(&effort)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "invalid --effort {effort:?}: expected none|minimal|low|medium|high|xhigh or float in [0.0, 1.0)"
            )
        })?;
    if let Some(secs) = agent_timeout_secs {
        ensure!(secs > 0, "--agent-timeout-secs must be > 0");
    }

    let cartridge = portia_core::CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref());
    let resolved_arm = match arm.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw_arm) => raw_arm
            .parse::<D1ExperimentArm>()
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        None => match &cartridge {
            portia_core::CartridgeRequestSpec::ExplicitFile(_) => D1ExperimentArm::Patch,
            portia_core::CartridgeRequestSpec::AutoDefaultForModel | portia_core::CartridgeRequestSpec::UnpatchedBase => D1ExperimentArm::Stock,
        },
    };

    Ok(crate::gym_cmd::GymRunConfig {
        manifest_json,
        import_from_deepswe,
        deepswe_split_json,
        deepswe_tasks_dir,
        suite: crate::gym_cmd::GymSuiteFilter::parse_cli(&suite),
        model,
        cartridge,
        worker_cmd,
        worker_url,
        tokenizer_json,
        effort: parsed_effort,
        wire_profile,
        thinking_budget_policy,
        sampling: wire_profile.default_sampling_params(),
        max_turns: max_turns.max(1),
        agent_timeout_secs_override: agent_timeout_secs,
        jobs: jobs.max(1),
        out_json,
        failures_jsonl,
        trace_jsonl,
        visit48_sidecar_dir,
        capture_bundle_dir,
        unseal_blind_83,
        turns_stream_jsonl,
        sqlite_trace_db,
        mine_siblings_k: mine_siblings,
        seed,
        resume,
        sweep_id: None,
        patch_eval_spec,
        arm: resolved_arm,
    })
}
