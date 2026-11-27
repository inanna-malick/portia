//! CLI subcommands for `portia-lab flight` (`start`, `resume`, `status`, `turn`, `ekg`, `fork`,
//! `deflate`, `xray`, `stop`), driving [`crate::flight_cmd::FlightSession`] over warm `DeepSWE`
//! Docker containers or local colocated `git`+`jj` workspaces.

use crate::flight_cmd::{
    apply_break_on_spec, deflate_flight_at_turn_or_bisect, fork_flight_branch_at_turn,
    parse_hardware_profile_preset, render_flight_ekg, render_flight_status_card,
    render_flight_turn_zoom_card, resume_root_episode_slice, stop_flight_session,
    xray_flight_at_turn, ContainerDropGuard, FlightSession, FlightSessionState, FlightStatusKind,
    FlightTargetSpec,
};
use crate::gym_cmd::{
    cleanup_episode_kv_slots, load_gym_manifest_json, preflight_gym_containers,
    reset_container_workspace_to_base_rev, reset_local_git_workspace_to_base_rev,
    resolve_and_verify_exo_static_bins_dir, resolve_plain_bpe_encoder, GymEpisodeFinalizer,
    GymError, GymSuiteFilter, DEFAULT_VAULT_SPLIT_SEED,
};
use crate::worker_pool::run_on_lab_runtime;
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::coords::{ContainerId, GitCommitSha};
use portia_core::exo::{
    CartridgeRequestSpec, D1ExperimentArm, DeflateSelector, FlightTurnSelector, RunResourceProfile,
    WorkerEndpointSpec,
};
use portia_core::{ModelFamily, TmlReasoningEffort};
use portia_exo::sandbox::verify_sandbox_vcs_ownership;
use portia_exo::{
    ContainerGuestClient, DisposableSandboxDir, FlightWorkspaceSource, InProcessGuestPort,
    JjSandbox, WorkspaceLease,
};
use portia_runtime::{
    connect_configured_http_worker, resolve_default_cartridge_label_for_model,
    spawn_configured_worker, ConfiguredWorkerClient,
};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;

static FLIGHT_CONTAINER_SEQ: AtomicU64 = AtomicU64::new(1);

/// Subcommands under `portia-lab flight` (`Interactive Surgical Microscope`).
#[derive(Subcommand, Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FlightSubcommand {
    /// Launch a containerized `DeepSWE` or local-workspace surgical flight, streaming live `D1`
    /// bundle rows + `turns_stream.jsonl` and pausing warm when a breakpoint trips.
    Start {
        /// Flight session directory (`<DIR>/flight_state.json`, `bundle/`, `turns_stream.jsonl`, `flight_ekg.png`).
        #[arg(long)]
        run_dir: PathBuf,
        /// Optional custom flight identifier (defaults to `--run-dir` basename or `<task_id>`).
        #[arg(long)]
        flight_id: Option<String>,
        /// Pre-imported `DeepSweTaskManifest` JSON path (for containerized `DeepSWE` flights).
        #[arg(long)]
        manifest_json: Option<PathBuf>,
        /// Target `DeepSWE` task ID inside `--manifest-json`.
        #[arg(long)]
        task_id: Option<String>,
        /// Optional `DeepSWE` tasks directory for Episode-0 preflight & verifier images.
        #[arg(long)]
        deepswe_tasks_dir: Option<PathBuf>,
        /// Local `git` or `jj` source checkout/worktree cloned into an isolated standalone `<run_dir>/workspace` sandbox.
        #[arg(long)]
        workspace: Option<PathBuf>,
        /// Optional explicit Git base revision (`SHA` or ref) for resetting the isolated sandbox (`HEAD` when omitted).
        #[arg(long)]
        base_rev: Option<String>,
        /// Task prompt markdown when launching over `--workspace`.
        #[arg(long)]
        prompt: Option<String>,
        /// Optional workspace-local test command (`0` held-out `test.patch` peeking!) for `--workspace` / `deflate`.
        #[arg(long)]
        test_cmd: Option<String>,
        /// Optional explicit `D1` experiment arm (`stock`, `sham`, `patch`, `exomonad`).
        #[arg(long)]
        arm: Option<String>,
        /// Hardware resource preset (`h200`, `a100`, `workstation`, `test`).
        #[arg(long, default_value = "h200")]
        profile: String,
        /// Periodic checkpoint cadence (`0` disables periodic pause; default `1000` = anomaly-only).
        #[arg(long, default_value_t = 1000)]
        pause_every: u32,
        /// Comma-separated anomaly breakpoints (`rut`, `clause-drop`, `truncated`, `verified-diff`, `all`, `none`).
        #[arg(long, default_value = "rut,clause-drop,truncated")]
        break_on: String,
        /// Optional turn count cap for this initial slice (`0` boots and pauses immediately before Turn 0).
        #[arg(long)]
        steps: Option<u32>,
        /// Keep warm Docker container, `/tmp/exo_ctl` `jj` workspaces, and GPU `kv_slot`s intact on pause/completion.
        #[arg(long, default_value_t = true)]
        keep_warm: bool,
        /// Explicitly unseal `Blind-83` holdout tasks when launching a single-task `DeepSWE` flight.
        #[arg(long)]
        unseal_blind_83: bool,
        /// Catastrophic hard turn ceiling across actors.
        #[arg(long, default_value_t = 120)]
        max_turns: u32,
        /// Target model checkpoint identifier.
        #[arg(long, default_value = "thinkingmachines/Inkling-2-Mini")]
        model: String,
        /// Optional compiled cartridge path (`none` selects unpatched base).
        #[arg(long)]
        cartridge: Option<PathBuf>,
        /// Optional `inkling_skeleton.safetensors` path for exact `model.norm.weight` + `30 * tanh(z/30)` Coda/DLA lenses.
        #[arg(long)]
        skeleton: Option<PathBuf>,
        /// Resident HTTP GPU worker URL (e.g. `http://127.0.0.1:18880`).
        #[arg(long)]
        worker_url: Option<String>,
        /// Custom stdio worker launch command.
        #[arg(long)]
        worker_cmd: Option<String>,
        /// Explicit HuggingFace `tokenizer.json` path.
        #[arg(long)]
        tokenizer_json: Option<PathBuf>,
        /// `tml_v0` reasoning effort preset (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `[0.0, 1.0)`).
        #[arg(long, default_value = "xhigh")]
        effort: String,
        /// Base deterministic RNG seed.
        #[arg(long, default_value_t = DEFAULT_VAULT_SPLIT_SEED)]
        seed: u64,
    },
    /// Resume a paused warm flight in `--run-dir` until the next breakpoint or `--steps` slice completes.
    Resume {
        #[arg(long)]
        run_dir: PathBuf,
        /// Optional number of turns to advance before pausing warm again.
        #[arg(long)]
        steps: Option<u32>,
        /// Optional override for `--pause-every`.
        #[arg(long)]
        pause_every: Option<u32>,
        /// Optional override for `--break-on` triggers (`rut,clause-drop,truncated,verified-diff`).
        #[arg(long)]
        break_on: Option<String>,
        /// Optional operator supervisor directive injected as a clean `<|message_user|>` node before resuming.
        #[arg(long)]
        directive: Option<String>,
        /// Keep container and `kv_slot`s warm on pause.
        #[arg(long)]
        keep_warm: Option<bool>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Print a `< 180`-token Flight Status card from `<run_dir>/flight_state.json`.
    Status {
        #[arg(long)]
        run_dir: PathBuf,
    },
    /// Print a `< 180`-token single-turn zoom card including top-5 competing `13`-opcode coda logits.
    Turn {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`3`, `t3`, or `<actor>:t<turn>`).
        turn: String,
    },
    /// Render `<run_dir>/flight_ekg.png` (`5`-panel Episode-Horizon Activation EKG) in `< 1s` from the live `D1` bundle.
    Ekg {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long)]
        skeleton: Option<PathBuf>,
        #[arg(long)]
        out_png: Option<PathBuf>,
    },
    /// Clone `pre_tN` KV snapshot + `jj` commit into a non-destructive child flight branch in `< 200 ms`.
    Fork {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`3`, `t3`, or `<actor>:t<turn>`) whose `pre_tN` state is cloned.
        #[arg(long = "at")]
        at_turn: String,
        /// Optional child branch identifier.
        #[arg(long)]
        name: Option<String>,
        /// Create the child branch session at this new directory. Missing parents are created.
        #[arg(long)]
        branch_dir: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Run `O(log_2 M)` `jj` milestone bisect (`--at bisect`) or target `--at <selector>`, mine `k` whitened
    /// `Visit-41` siblings (`stem_tokens = 32`), compute `k_div`, and append `(Pass ⊥ Fail)` rows to Phenomenon Vault.
    Deflate {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`bisect`, `t3`, `3`, or `<actor>:t<turn>`).
        #[arg(long = "at", default_value = "bisect")]
        at_spec: String,
        /// Number of `Visit-41` QR-deflated siblings (`1..=8`).
        #[arg(long = "k", default_value_t = 4)]
        k_siblings: usize,
        /// Workspace test command (`0` held-out `verifier_image` `test.patch` peeking!).
        #[arg(long)]
        test_cmd: Option<String>,
        /// Target `D1` Phenomenon Vault directory (defaults to `<run_dir>/bundle`).
        #[arg(long)]
        vault_dir: Option<PathBuf>,
        /// Optional mechanistic phenomenon tag (e.g. `mech:copy_head_overwrite` or `mech:rut_loop`).
        #[arg(long)]
        phenomenon_tag: Option<String>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Capture a reset-clean single-turn `visit48` sidecar (`0` `[Episode]+[Episode]` `position_ids` duplication!)
    /// and render Cards 1..5 `.png` X-rays + `flight_ekg.png`.
    Xray {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`3`, `t3`, or `<actor>:t<turn>`).
        #[arg(long = "at")]
        at_turn: String,
        #[arg(long)]
        skeleton: Option<PathBuf>,
        /// Also render `card5_gate1_diode_router_wake.png` stop-the-line audit plate.
        #[arg(long, default_value_t = true)]
        include_gate1: bool,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Flush `D1` bundle files, finalize `@` to Git HEAD, export clean atomic `model.patch` +
    /// `vcs_replay.jj.tar.gz`, optionally run the held-out verifier + backfill `h0_pass`, and emit `GymEpisodeForensicPacket`.
    Stop {
        #[arg(long)]
        run_dir: PathBuf,
        /// Run held-out `verifier_image` (or workspace `test_cmd`) and backfill `h0_pass` in `anchors.parquet`.
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        deepswe_tasks_dir: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
}

fn connect_flight_worker(
    model: &str,
    cartridge: Option<&Path>,
    worker_url: Option<&str>,
    worker_cmd: Option<&str>,
) -> Result<ConfiguredWorkerClient> {
    let endpoint = WorkerEndpointSpec::try_from_cli(worker_url, worker_cmd)?;
    let cart_spec = CartridgeRequestSpec::from_optional_cli_path(cartridge);
    let eff_cartridge = cart_spec.as_sentinel_or_path();
    let launch_opts = WorkerLaunchOptions {
        model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
        allow_cartridge_model_mismatch: false,
        trace_jsonl: None,
    };
    let cart_label = resolve_default_cartridge_label_for_model(model, eff_cartridge);
    match endpoint {
        WorkerEndpointSpec::ResidentHttp(url) => {
            let client = connect_configured_http_worker(
                model,
                eff_cartridge,
                &url,
                &cart_label,
                false,
                &launch_opts,
            )?;
            Ok(ConfiguredWorkerClient::Http(client))
        }
        WorkerEndpointSpec::CustomShellStdio(cmd) => {
            let client = spawn_configured_worker(
                model,
                eff_cartridge,
                Some(cmd.as_str()),
                &cart_label,
                false,
                &launch_opts,
            )?;
            Ok(ConfiguredWorkerClient::Stdio(client))
        }
        WorkerEndpointSpec::ManagedLocalStdio => {
            let client =
                spawn_configured_worker(model, eff_cartridge, None, &cart_label, false, &launch_opts)?;
            Ok(ConfiguredWorkerClient::Stdio(client))
        }
    }
}

fn resolve_effective_worker_endpoints<'a>(
    state: &'a FlightSessionState,
    worker_url_override: Option<&'a str>,
    worker_cmd_override: Option<&'a str>,
) -> Result<(Option<&'a str>, Option<&'a str>)> {
    let cli_spec = WorkerEndpointSpec::try_from_cli(worker_url_override, worker_cmd_override)?;
    match cli_spec {
        WorkerEndpointSpec::ResidentHttp(_) | WorkerEndpointSpec::CustomShellStdio(_) => {
            Ok((worker_url_override, worker_cmd_override))
        }
        WorkerEndpointSpec::ManagedLocalStdio => {
            let _ = state.worker_endpoint_spec()?;
            Ok((state.worker_url.as_deref(), state.worker_cmd.as_deref()))
        }
    }
}

fn try_connect_optional_flight_worker(
    state: &FlightSessionState,
    worker_url_override: Option<&str>,
    worker_cmd_override: Option<&str>,
) -> Result<Option<ConfiguredWorkerClient>> {
    let (eff_url, eff_cmd) =
        resolve_effective_worker_endpoints(state, worker_url_override, worker_cmd_override)?;
    if eff_url.is_none() && eff_cmd.is_none() {
        return Ok(None);
    }
    let w = connect_flight_worker(&state.model, state.cartridge.as_deref(), eff_url, eff_cmd)?;
    Ok(Some(w))
}

async fn launch_warm_deepswe_container(
    task: &crate::gym_cmd::AgentVisibleTaskSpec,
    flight_id: &str,
    verified_bins: &Path,
) -> Result<ContainerId, GymError> {
    let seq = FLIGHT_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = flight_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .take(36)
        .collect();
    let container_id = ContainerId::try_new(format!(
        "portia-exo-flight-{slug}-{}-{seq}",
        std::process::id()
    ))
    .map_err(|e| GymError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string())))?;
    let cpus_str = task.cpus.max(1).to_string();
    let mem_str = format!("{}m", task.memory_mb.max(256));

    let mut run_cmd = Command::new("docker");
    run_cmd
        .args([
            "run",
            "-d",
            "--name",
            container_id.as_str(),
            "--label",
            "portia.gym=1",
            "--label",
            "portia.flight=1",
            "--network",
            "none",
            "--cpus",
            &cpus_str,
            "--memory",
            &mem_str,
            "--tmpfs",
            "/tests:ro,size=64k",
            "--tmpfs",
            "/solution:ro,size=64k",
            "--tmpfs",
            "/logs:ro,size=64k",
            "-w",
            &task.workdir,
            "-v",
        ])
        .arg(format!("{}:/opt/exo/bin:ro", verified_bins.display()))
        .arg(&task.agent_image)
        .args(["sleep", "infinity"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let out = run_cmd.output().await?;
    if !out.status.success() {
        return Err(crate::gym_cmd::GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "failed launching warm flight container {container_id}: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        }
        .into());
    }
    Ok(container_id)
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
            seed,
        } => {
            let _ = WorkerEndpointSpec::try_from_cli(worker_url.as_deref(), worker_cmd.as_deref())?;
            let parsed_arm: Option<D1ExperimentArm> = arm
                .as_deref()
                .map(str::parse::<D1ExperimentArm>)
                .transpose()?;
            let start_cart_spec = CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref());
            if parsed_arm == Some(D1ExperimentArm::Stock)
                && matches!(start_cart_spec, CartridgeRequestSpec::ExplicitFile(_))
            {
                bail!(
                    "conflicting flight arm: `--arm stock` cannot mount an explicit file cartridge (B9)"
                );
            }
            let cartridge = match (parsed_arm, &start_cart_spec) {
                (Some(D1ExperimentArm::Stock), CartridgeRequestSpec::AutoDefaultForModel) => {
                    Some(PathBuf::from("none"))
                }
                _ => cartridge,
            };
            let preset = parse_hardware_profile_preset(&profile)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut resource_profile = RunResourceProfile::from_preset(preset);
            resource_profile.breakpoints.pause_every_turns = pause_every;
            resource_profile.breakpoints.catastrophe_max_turns = max_turns.max(1);
            apply_break_on_spec(&mut resource_profile.breakpoints, &break_on)
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            let parsed_effort =
                TmlReasoningEffort::parse_preset_or_decimal(&effort).ok_or_else(|| {
                    anyhow::anyhow!("invalid --effort {effort:?}")
                })?;
            let (bpe_encoder, _tok_harness, _tok_path) =
                resolve_plain_bpe_encoder(&model, tokenizer_json.as_deref())?;

            let card = if let Some(ws_root) = workspace {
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
                let disposable_ws = DisposableSandboxDir::from_flight_workspace_source(
                    &ws_source,
                    &sandbox_dest,
                )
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
                    cartridge.as_deref(),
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
                    let mut session = FlightSession::boot_with_arm(
                        &run_dir,
                        eff_fid,
                        target,
                        &goal_prompt,
                        &model,
                        cartridge,
                        skeleton,
                        parsed_effort,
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
                    cartridge.as_deref(),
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
                    let mut session = FlightSession::boot_with_arm(
                        &run_dir,
                        eff_fid,
                        target,
                        &goal_md,
                        &model,
                        cartridge,
                        skeleton,
                        parsed_effort,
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
            let (bpe_encoder, _, _) =
                resolve_plain_bpe_encoder(&state.model, state.tokenizer_json.as_deref())?;
            let mut worker = connect_flight_worker(
                &state.model,
                state.cartridge.as_deref(),
                state.worker_url.as_deref(),
                state.worker_cmd.as_deref(),
            )?;
            let warm_kv_already_live = matches!(worker, ConfiguredWorkerClient::Http(_));

            run_on_lab_runtime(async {
                match state.target.clone() {
                    FlightTargetSpec::LocalWorkspace { workspace_root, .. } => {
                        let disposable_ws = DisposableSandboxDir::open_existing(&workspace_root)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        let sb = JjSandbox::init_or_attach(
                            InProcessGuestPort::new(disposable_ws),
                            WorkspaceLease::default(),
                        )
                        .await?;
                        let (_sb, root_terminal) = resume_root_episode_slice(
                            &mut state,
                            sb,
                            &mut worker,
                            bpe_encoder,
                            steps,
                            warm_kv_already_live,
                        )
                        .await?;
                        if root_terminal && !state.keep_warm {
                            cleanup_episode_kv_slots(
                                &mut worker,
                                Some(&state.kv_slot_prefix),
                                &state.turn_records,
                            );
                        }
                    }
                    FlightTargetSpec::DeepSweContainer {
                        task,
                        container_id,
                        ephemeral_fork_image,
                        ..
                    } => {
                        let guest = ContainerGuestClient::connect_docker_exec(
                            container_id.as_str(),
                            &task.workdir,
                            Path::new("/opt/exo/bin/portia-exo-guest"),
                        )
                        .await?;
                        let sb =
                            JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await?;
                        let (sb, root_terminal) = resume_root_episode_slice(
                            &mut state,
                            sb,
                            &mut worker,
                            bpe_encoder,
                            steps,
                            warm_kv_already_live,
                        )
                        .await?;
                        if root_terminal && !state.keep_warm {
                            let patch_path = state.model_patch_path();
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
                            if let Some(img) = ephemeral_fork_image {
                                let _ = tokio::time::timeout(
                                    Duration::from_secs(20),
                                    Command::new("docker")
                                        .args(["image", "rm", "-f", img.trim()])
                                        .kill_on_drop(true)
                                        .stdin(Stdio::null())
                                        .stdout(Stdio::null())
                                        .stderr(Stdio::null())
                                        .status(),
                                )
                                .await;
                            }
                            cleanup_episode_kv_slots(
                                &mut worker,
                                Some(&state.kv_slot_prefix),
                                &state.turn_records,
                            );
                        }
                    }
                }
                Ok(())
            })?;
            println!("{}", render_flight_status_card(&state));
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
            let png = render_flight_ekg(&state, skeleton.as_deref(), out_png.as_deref())?;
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
                connect_flight_worker(&state.model, state.cartridge.as_deref(), eff_url, eff_cmd)?;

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
            super::gym_cli::write_json_atomic_persist(&receipt_path, &receipt)?;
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
            include_gate1,
            out_dir,
            worker_url,
            worker_cmd,
        } => {
            let state = FlightSessionState::load(&run_dir)?;
            let selector: FlightTurnSelector = at_turn.parse()?;
            let mut worker_opt = try_connect_optional_flight_worker(
                &state,
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let receipt = xray_flight_at_turn(
                &state,
                worker_opt.as_mut(),
                &selector,
                skeleton.as_deref(),
                include_gate1,
                out_dir.as_deref(),
            )?;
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
