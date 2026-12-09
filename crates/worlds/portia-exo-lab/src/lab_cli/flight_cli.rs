//! CLI subcommands for `portia-lab flight` (`start`, `resume`, `status`, `turn`, `ekg`, `fork`,
//! `deflate`, `xray`, `stop`), driving [`crate::flight_cmd::FlightSession`] over warm `DeepSWE`
//! Docker containers or local colocated `git`+`jj` workspaces.

mod command;
mod dispatch;
pub use command::{FlightGuidedTurnArg, FlightSubcommand};
pub use dispatch::execute_flight_subcommand;

use crate::flight_cmd::{
    apply_break_on_spec, deflate_flight_at_turn_or_bisect, fork_flight_branch_at_turn,
    inject_episode_turn, interview_flight_session, parse_hardware_profile_preset,
    render_flight_ekg, render_flight_interview_summary, render_flight_status_card,
    render_flight_turn_zoom_card, resume_root_episode_slice, stop_flight_session,
    xray_flight_at_turn, ContainerDropGuard, FlightLockGuard, FlightSession, FlightSessionState,
    FlightStatusKind, FlightTargetSpec,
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
    connect_worker_from_specs, resolve_default_cartridge_label_for_model, ConfiguredWorkerClient,
};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;

static FLIGHT_CONTAINER_SEQ: AtomicU64 = AtomicU64::new(1);

fn connect_flight_worker(
    model: &str,
    cartridge: &CartridgeRequestSpec,
    worker_url: Option<&str>,
    worker_cmd: Option<&str>,
) -> Result<ConfiguredWorkerClient> {
    let endpoint = WorkerEndpointSpec::try_from_cli(worker_url, worker_cmd)?;
    let launch_opts = WorkerLaunchOptions {
        model_family: Some(ModelFamily::INKLING_2_MINI_ID.to_string()),
        allow_cartridge_model_mismatch: false,
        trace_jsonl: None,
    };
    let cart_label = resolve_default_cartridge_label_for_model(model, cartridge);
    Ok(connect_worker_from_specs(model, cartridge, &endpoint, &cart_label, false, &launch_opts)?)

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
    let w = connect_flight_worker(&state.model, &state.cartridge, eff_url, eff_cmd)?;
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
    .map_err(|e| {
        GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            e.to_string(),
        ))
    })?;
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

fn resume_flight_slice(mut state: FlightSessionState, steps: Option<u32>) -> Result<()> {
    let (bpe_encoder, _, _) =
        resolve_plain_bpe_encoder(&state.model, state.tokenizer_json.as_deref())?;
    let mut worker = connect_flight_worker(
        &state.model,
        &state.cartridge,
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
                } else {
                    worker.retain_owned_kv_slots_on_drop();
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
                let sb = JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await?;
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
                } else {
                    worker.retain_owned_kv_slots_on_drop();
                }
            }
        }
        Ok(())
    })?;
    println!("{}", render_flight_status_card(&state));
    Ok(())
}

fn inject_flight_turn(
    mut state: FlightSessionState,
    target_actor: Option<portia_exo::ActorId>,
    mode: portia_core::exo::ExoGuidedTurnMode,
    bpe_encoder: Arc<dyn portia_exo::PlainBpeEncoder>,
) -> Result<()> {
    let mut worker = connect_flight_worker(
        &state.model,
        &state.cartridge,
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
                let (_sb, root_terminal) = inject_episode_turn(
                    &mut state,
                    sb,
                    &mut worker,
                    bpe_encoder,
                    target_actor.as_ref(),
                    mode,
                    warm_kv_already_live,
                )
                .await?;
                if root_terminal && !state.keep_warm {
                    cleanup_episode_kv_slots(
                        &mut worker,
                        Some(&state.kv_slot_prefix),
                        &state.turn_records,
                    );
                } else {
                    worker.retain_owned_kv_slots_on_drop();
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
                let sb = JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await?;
                let (sb, root_terminal) = inject_episode_turn(
                    &mut state,
                    sb,
                    &mut worker,
                    bpe_encoder,
                    target_actor.as_ref(),
                    mode,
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
                } else {
                    worker.retain_owned_kv_slots_on_drop();
                }
            }
        }
        Ok(())
    })?;
    println!("{}", render_flight_status_card(&state));
    Ok(())
}
