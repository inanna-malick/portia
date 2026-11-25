//! CLI subcommands for `portia-lab flight` (`start`, `resume`, `status`, `turn`, `ekg`, `fork`,
//! `deflate`, `xray`, `stop`), driving [`crate::flight_cmd::FlightSession`] over warm `DeepSWE`
//! Docker containers or local colocated `git`+`jj` workspaces.

use crate::flight_cmd::{
    apply_break_on_spec, deflate_flight_at_turn_or_bisect, fork_flight_branch_at_turn,
    parse_hardware_profile_preset, parse_turn_selector_u32, render_flight_ekg,
    render_flight_status_card, render_flight_turn_zoom_card, step_scheduler_with_flight_policy,
    stop_flight_session, xray_flight_at_turn, FlightSession, FlightSessionState, FlightStatusKind,
    FlightTargetSpec,
};
use crate::gym_cmd::{
    configure_container_jj_repo_limits, configure_local_jj_repo_limits, load_gym_manifest_json,
    preflight_gym_containers, reset_container_workspace_to_base_rev,
    reset_local_git_workspace_to_base_rev, resolve_and_verify_exo_static_bins_dir,
    resolve_plain_bpe_encoder, rewrite_prompt_git_to_jj, GymError, GymSuiteFilter, GymTraceDeck,
    DEFAULT_VAULT_SPLIT_SEED,
};
use crate::worker_pool::run_on_lab_runtime;
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::exo::{ExoAnchorKind, RunResourceProfile};
use portia_core::TmlReasoningEffort;
use portia_exo::scheduler::{ActorScheduler, ActorSchedulerConfig};
use portia_exo::{ContainerGuestClient, InProcessGuestPort, JjSandbox, WorkspaceLease};
use portia_runtime::{
    connect_configured_http_worker, is_http_worker_url, resolve_default_cartridge_label_for_model,
    spawn_configured_worker, ConfiguredWorkerClient,
};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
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
        /// Local colocated `git`+`jj` workspace root (for container-free local surgical flights).
        #[arg(long)]
        workspace: Option<PathBuf>,
        /// Task prompt markdown when launching over `--workspace`.
        #[arg(long)]
        prompt: Option<String>,
        /// Optional workspace-local test command (`0` held-out `test.patch` peeking!) for `--workspace` / `deflate`.
        #[arg(long)]
        test_cmd: Option<String>,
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
        /// Catastrophic hard turn ceiling across actors.
        #[arg(long, default_value_t = 120)]
        max_turns: u32,
        /// Target model checkpoint identifier.
        #[arg(long, default_value = "thinkingmachines/Inkling-2-Mini")]
        model: String,
        /// Optional compiled cartridge path.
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
        /// Optional operator supervisor directive injected before resuming.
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
        /// Turn selector (`3` or `t3`).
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
        /// Turn selector (`3` or `t3`) whose `pre_tN` state is cloned.
        #[arg(long = "at")]
        at_turn: String,
        /// Optional child branch identifier.
        #[arg(long)]
        name: Option<String>,
        /// Optional output directory for the child branch session.
        #[arg(long)]
        branch_dir: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Run `O(log_2 M)` `jj` milestone bisect (`--at bisect`) or target `--at tN`, mine `k` whitened
    /// `Visit-41` siblings (`stem_tokens = 32`), compute `k_div`, and append `(Pass ⊥ Fail)` rows to Phenomenon Vault.
    Deflate {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`t3`, `3`, or `bisect`).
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
        /// Turn selector (`3` or `t3`).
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
    let launch_opts = WorkerLaunchOptions {
        model_family: Some("inkling".to_string()),
        allow_cartridge_model_mismatch: false,
        trace_jsonl: None,
    };
    let cart_label = resolve_default_cartridge_label_for_model(model, cartridge);
    let url_opt = worker_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            worker_cmd
                .map(str::trim)
                .filter(|s| !s.is_empty() && is_http_worker_url(s))
        });
    if let Some(url) = url_opt {
        let client =
            connect_configured_http_worker(model, cartridge, url, &cart_label, false, &launch_opts)?;
        Ok(ConfiguredWorkerClient::Http(client))
    } else {
        let client =
            spawn_configured_worker(model, cartridge, worker_cmd, &cart_label, false, &launch_opts)?;
        Ok(ConfiguredWorkerClient::Stdio(client))
    }
}

fn try_connect_optional_flight_worker(
    state: &FlightSessionState,
    worker_url_override: Option<&str>,
    worker_cmd_override: Option<&str>,
) -> Result<Option<ConfiguredWorkerClient>> {
    let eff_url = worker_url_override.or(state.worker_url.as_deref());
    let eff_cmd = worker_cmd_override.or(state.worker_cmd.as_deref());
    if eff_url.is_none() && eff_cmd.is_none() {
        return Ok(None);
    }
    let w = connect_flight_worker(&state.model, state.cartridge.as_deref(), eff_url, eff_cmd)?;
    Ok(Some(w))
}

fn build_resume_goal_markdown(state: &FlightSessionState) -> String {
    let base_goal = match &state.target {
        FlightTargetSpec::LocalWorkspace { prompt, .. } => prompt.clone(),
        FlightTargetSpec::DeepSweContainer { task, .. } => {
            rewrite_prompt_git_to_jj(&task.instruction_markdown)
        }
    };
    if state.turn_records.is_empty() && state.pending_operator_directive.is_none() {
        return base_goal;
    }
    let mut out = base_goal;
    if !state.turn_records.is_empty() {
        out.push_str("\n\n## Prior Flight Turns (Already Applied in Current `jj` Workspace)\n");
        for rec in state.turn_records.iter().rev().take(12).rev() {
            out.push_str(&format!(
                "- step={} turn=t{} actor={} channel={} ok={} posture={:?} jj_commit={}\n",
                rec.global_step,
                rec.turn_id.0,
                rec.actor_id,
                rec.channel.as_str(),
                rec.outcome_ok,
                rec.posture_after,
                rec.jj_commit_id.chars().take(12).collect::<String>(),
            ));
        }
    }
    if let Some(ref directive) = state.pending_operator_directive {
        out.push_str("\n## Operator Supervisor Directive\n");
        out.push_str(directive);
        out.push('\n');
    }
    out
}

async fn launch_warm_deepswe_container(
    task: &crate::gym_cmd::DeepSweTaskSpec,
    flight_id: &str,
    verified_bins: &Path,
) -> Result<String, GymError> {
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
    let container_id = format!("portia-exo-flight-{slug}-{}-{seq}", std::process::id());
    let cpus_str = task.cpus.max(1).to_string();
    let mem_str = format!("{}m", task.memory_mb.max(256));

    let mut run_cmd = Command::new("docker");
    run_cmd
        .args([
            "run",
            "-d",
            "--name",
            &container_id,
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
            "-w",
            &task.workdir,
            "-v",
        ])
        .arg(format!("{}:/opt/exo/bin:ro", verified_bins.display()))
        .arg(&task.task_image)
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

async fn resume_persisted_flight_with_sandbox<P, W>(
    state: &mut FlightSessionState,
    sandbox: JjSandbox<P>,
    worker: &mut W,
    bpe_encoder: Arc<dyn portia_exo::PlainBpeEncoder>,
    step_limit: Option<u32>,
) -> Result<(), GymError>
where
    P: portia_exo::GuestExecPort,
    W: portia_runtime::WorkerTransport + ?Sized,
{
    let prior_offset = u32::try_from(state.turn_records.len()).unwrap_or(0);
    let remaining_turns = state.max_turns.saturating_sub(prior_offset).max(1);
    let mut sched_policy = state.resource_profile.breakpoints.clone();
    sched_policy.catastrophe_max_turns = remaining_turns;

    let sched_cfg = ActorSchedulerConfig {
        max_tree_depth: state.resource_profile.max_tree_depth,
        max_concurrent_gpu_slots: state.resource_profile.max_concurrent_gpu_slots,
        max_children_per_fork: state.resource_profile.max_children_per_fork,
        max_total_turns: remaining_turns,
        soft_fold_context_tokens: state.resource_profile.soft_fold_context_tokens,
        hard_fold_context_tokens: state.resource_profile.hard_fold_context_tokens,
        kv_slot_prefix: Some(format!("{}_r{prior_offset}", state.kv_slot_prefix)),
        capture_bundle_dir: Some(state.bundle_dir()),
        capture_anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
    };

    let goal_md = build_resume_goal_markdown(state);
    state.pending_operator_directive = None;

    let mut scheduler = ActorScheduler::boot_root(
        worker,
        sandbox,
        &goal_md,
        state.effort,
        sched_cfg,
        state.seed.wrapping_add(u64::from(prior_offset)),
        bpe_encoder,
    )
    .await?
    .with_deflation_vault_dir(&state.run_dir);

    let turns_jl = state.turns_jsonl_path();
    let sqlite_db = state.sqlite_db_path();
    let trace_deck = GymTraceDeck::open(Some(&turns_jl), Some(&sqlite_db)).await?;

    let arm_lbl = state
        .cartridge
        .as_deref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("stock")
        .to_string();
    let task_id = state.target.task_id().to_string();
    let bundle_dir = state.bundle_dir();

    let mut slice = step_scheduler_with_flight_policy(
        &mut scheduler,
        worker,
        &state.flight_id,
        &task_id,
        &arm_lbl,
        &sched_policy,
        step_limit,
        None,
        None,
        None,
    )
    .await?;

    for mut rec in slice.receipt.turn_records {
        rec.global_step = rec.global_step.saturating_add(prior_offset);
        rec.turn_id.0 = rec.turn_id.0.saturating_add(prior_offset);
        trace_deck.record_turn(&state.flight_id, &rec).await?;
        state.turn_records.push(rec);
    }
    for mut ckpt in slice.newly_recorded_checkpoints.drain(..) {
        ckpt.global_step = ckpt.global_step.saturating_add(prior_offset);
        ckpt.turn_id.0 = ckpt.turn_id.0.saturating_add(prior_offset);
        state.turn_checkpoints.push(ckpt);
    }
    let _ = crate::gym_cmd::write_episode_anchors_parquet(
        &bundle_dir,
        &state.flight_id,
        &task_id,
        &arm_lbl,
        &[ExoAnchorKind::CotEndHandoff],
        &state.turn_records,
        None,
    )?;

    state.root_epistemic = slice.receipt.final_root_epistemic;
    state.root_context_tree = slice.receipt.final_root_context_tree;
    state.last_pause_reason = Some(slice.pause_reason);
    state.status = if scheduler.is_root_terminal() && !state.keep_warm {
        FlightStatusKind::Stopped
    } else {
        FlightStatusKind::Paused
    };
    state.save_atomic()?;
    Ok(())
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
            prompt,
            test_cmd,
            profile,
            pause_every,
            break_on,
            steps,
            keep_warm,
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
            let preset = parse_hardware_profile_preset(&profile)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut resource_profile = RunResourceProfile::from_preset(preset);
            resource_profile.breakpoints.pause_every_turns = pause_every;
            resource_profile.breakpoints.catastrophe_max_turns = max_turns.max(1);
            apply_break_on_spec(&mut resource_profile.breakpoints, &break_on)
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            let parsed_effort = TmlReasoningEffort::parse_preset_or_decimal(&effort).ok_or_else(|| {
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
                let mut worker = connect_flight_worker(
                    &model,
                    cartridge.as_deref(),
                    worker_url.as_deref(),
                    worker_cmd.as_deref(),
                )?;
                run_on_lab_runtime(async move {
                    let base_rev = reset_local_git_workspace_to_base_rev(&ws_root, "")?;
                    let sandbox = JjSandbox::init_or_attach(
                        InProcessGuestPort::new(&ws_root),
                        WorkspaceLease::default(),
                    )
                    .await?;
                    configure_local_jj_repo_limits(&ws_root)?;
                    let target = FlightTargetSpec::LocalWorkspace {
                        workspace_root: ws_root,
                        prompt: goal_prompt.clone(),
                        base_git_rev: base_rev,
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
                        Some(seed),
                        resource_profile,
                        keep_warm,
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
                    true,
                )?;
                let task = selected
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("task {tid:?} not found in manifest"))?;
                let verified_bins = resolve_and_verify_exo_static_bins_dir()?;
                let eff_fid = flight_id.unwrap_or_else(|| task.task_id.clone());

                run_on_lab_runtime(async {
                    preflight_gym_containers(std::slice::from_ref(&task), deepswe_tasks_dir.as_deref())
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
                    let container_id =
                        launch_warm_deepswe_container(&task, &eff_fid, &verified_bins).await?;
                    let init_base = task.base_git_rev.as_deref().unwrap_or("");
                    let resolved_base = reset_container_workspace_to_base_rev(
                        &container_id,
                        &task.workdir,
                        init_base,
                    )
                    .await?;
                    let guest_client = ContainerGuestClient::connect_docker_exec(
                        &container_id,
                        &task.workdir,
                        Path::new("/opt/exo/bin/portia-exo-guest"),
                    )
                    .await?;
                    let sandbox =
                        JjSandbox::init_or_attach(guest_client, WorkspaceLease::default()).await?;
                    configure_container_jj_repo_limits(&container_id, &task.workdir).await?;

                    let mut task_with_rev = task.clone();
                    task_with_rev.base_git_rev = Some(resolved_base);
                    let goal_md = rewrite_prompt_git_to_jj(&task_with_rev.instruction_markdown);
                    let target = FlightTargetSpec::DeepSweContainer {
                        manifest_json: Some(manifest_path),
                        task: task_with_rev,
                        container_id,
                        deepswe_tasks_dir,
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
                        Some(seed),
                        resource_profile,
                        keep_warm,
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
            if worker_url.is_some() {
                state.worker_url = worker_url;
            }
            if worker_cmd.is_some() {
                state.worker_cmd = worker_cmd;
            }
            let (bpe_encoder, _, _) =
                resolve_plain_bpe_encoder(&state.model, state.tokenizer_json.as_deref())?;
            let mut worker = connect_flight_worker(
                &state.model,
                state.cartridge.as_deref(),
                state.worker_url.as_deref(),
                state.worker_cmd.as_deref(),
            )?;

            run_on_lab_runtime(async {
                match state.target.clone() {
                    FlightTargetSpec::LocalWorkspace { workspace_root, .. } => {
                        let sb = JjSandbox::init_or_attach(
                            InProcessGuestPort::new(&workspace_root),
                            WorkspaceLease::default(),
                        )
                        .await?;
                        resume_persisted_flight_with_sandbox(
                            &mut state,
                            sb,
                            &mut worker,
                            bpe_encoder,
                            steps,
                        )
                        .await?;
                    }
                    FlightTargetSpec::DeepSweContainer {
                        task, container_id, ..
                    } => {
                        let guest = ContainerGuestClient::connect_docker_exec(
                            &container_id,
                            &task.workdir,
                            Path::new("/opt/exo/bin/portia-exo-guest"),
                        )
                        .await?;
                        let sb =
                            JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await?;
                        resume_persisted_flight_with_sandbox(
                            &mut state,
                            sb,
                            &mut worker,
                            bpe_encoder,
                            steps,
                        )
                        .await?;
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
            let turn_no = parse_turn_selector_u32(&turn)?;
            let card = render_flight_turn_zoom_card(&state, turn_no)?;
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
            let turn_no = parse_turn_selector_u32(&at_turn)?;
            let mut worker_opt = try_connect_optional_flight_worker(
                &state,
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let rec = fork_flight_branch_at_turn(
                &mut state,
                turn_no,
                name.as_deref(),
                branch_dir.as_deref(),
                worker_opt.as_mut(),
            )?;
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
            let (_, tok_harness, _) =
                resolve_plain_bpe_encoder(&state.model, state.tokenizer_json.as_deref())?;
            let eff_url = worker_url.as_deref().or(state.worker_url.as_deref());
            let eff_cmd = worker_cmd.as_deref().or(state.worker_cmd.as_deref());
            let mut worker =
                connect_flight_worker(&state.model, state.cartridge.as_deref(), eff_url, eff_cmd)?;

            let receipt = run_on_lab_runtime(async {
                match state.target.clone() {
                    FlightTargetSpec::LocalWorkspace { workspace_root, .. } => {
                        let mut sb = JjSandbox::init_or_attach(
                            InProcessGuestPort::new(&workspace_root),
                            WorkspaceLease::default(),
                        )
                        .await?;
                        Ok(deflate_flight_at_turn_or_bisect(
                            &mut state,
                            &mut sb,
                            &mut worker,
                            &at_spec,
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
                            &container_id,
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
                            &at_spec,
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
            println!("{}", serde_json::to_string_pretty(&receipt)?);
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
            let turn_no = parse_turn_selector_u32(&at_turn)?;
            let mut worker_opt = try_connect_optional_flight_worker(
                &state,
                worker_url.as_deref(),
                worker_cmd.as_deref(),
            )?;
            let receipt = xray_flight_at_turn(
                &state,
                worker_opt.as_mut(),
                turn_no,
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
            let pkt = run_on_lab_runtime(async {
                let container_sb = match &state.target {
                    FlightTargetSpec::DeepSweContainer {
                        task, container_id, ..
                    } => match ContainerGuestClient::connect_docker_exec(
                        container_id,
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
                    out_json.as_deref(),
                )
                .await?)
            })?;
            println!("{}", serde_json::to_string_pretty(&pkt)?);
        }
    }
    Ok(())
}
