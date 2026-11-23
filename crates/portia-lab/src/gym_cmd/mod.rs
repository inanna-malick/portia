//! `portia-lab gym` — Pure-Rust `DeepSWE v1.1` Containerized `Exo` Benchmark Runner (`ADR-04`).

pub mod error;
pub mod finalizer;
pub mod forensics;
pub mod manifest;
pub mod verifier;

pub use error::{GymError, GymFinalizerError, GymManifestError, GymVerifierError};
pub use finalizer::{FinalizedPatchReceipt, GymEpisodeFinalizer};
pub use forensics::{build_gym_forensic_packet, GymEpisodeForensicPacket};
pub use manifest::{
    compute_dev_split_sha256, compute_tests_dir_sha16, import_deepswe_manifest,
    load_gym_manifest_json, DeepSweTaskManifest, DeepSweTaskSpec, GymSuiteFilter,
    CANARY_5_TASK_IDS, DEEPSWE_MANIFEST_SCHEMA_VERSION, FROZEN_DEEPSWE_DEV30_SHA256,
};
pub use verifier::{
    ensure_cached_verifier_image, extract_ctrf_failed_tests, parse_verifier_reward_strict,
    run_separate_verifier_container, CtrfFailedTest, GymVerifierReceipt, GymVerifierVerdict,
};

use crate::worker_pool::{
    prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl,
};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, DEFAULT_EXO_KERNEL_CARD,
    EXO_TOOL_DECLARE_XML,
};
use portia_core::hylo::RoseTree;
use portia_core::machine::PrefillDemand;
use portia_core::relay::protocol::{InklingTmlV0Protocol, InklingTurnAction};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner, SessionInterruptReply,
    TmlReasoningEffort,
};
use portia_exo::sandbox::{exec_respond, execute_exo_tool_call};
use portia_exo::{
    advance, evaluate_fold_program, flatten_token_tape, parse_fold_program, parse_tool_invoke_json,
    ContainerGuestClient, ContextNode, ExoEpisodeState, ExoEpistemicState, ExoTool, ExoToolCall,
    ExoToolOutcome, FoldExpr, FoldStmt, GuestExecPort, GuestOp, GuestOpReply, JjSandbox,
    LineSpanSpec, ModelVisibleToolError, NonEmptyVec, ReadRequest, RespondRequest, TurnId,
    WorktreePosture, WorkspaceLease,
};
use portia_runtime::{
    drive_episode_async, resolve_default_cartridge_label_for_model, spawn_configured_worker,
    EpisodeConfig, EpisodeReplayTape, EpisodeStep, RuntimeError, SessionResetPolicy,
    StdioQwenWorkerClient, WorkerTransport,
};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;

/// Schema version tag emitted in [`GymSweepReport`].
pub const GYM_SWEEP_REPORT_SCHEMA_VERSION: &str = "portia-gym-report-v1";

static GYM_CONTAINER_SEQ: AtomicU64 = AtomicU64::new(1);

/// CLI execution configuration for `portia-lab gym`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymRunConfig {
    pub manifest_json: Option<PathBuf>,
    pub import_from_deepswe: Option<PathBuf>,
    pub deepswe_split_json: Option<PathBuf>,
    pub suite: GymSuiteFilter,
    pub model: String,
    pub cartridge: Option<PathBuf>,
    pub worker_cmd: Option<String>,
    pub effort: TmlReasoningEffort,
    pub max_turns: usize,
    pub jobs: usize,
    pub out_json: Option<PathBuf>,
    pub failures_jsonl: Option<PathBuf>,
    pub trace_jsonl: Option<PathBuf>,
    pub visit48_sidecar_dir: Option<PathBuf>,
}

/// Aggregate `portia-lab gym` sweep report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymSweepReport {
    pub schema_version: String,
    pub model: String,
    pub suite: GymSuiteFilter,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub pass_rate: f64,
    pub episodes: Vec<GymEpisodeForensicPacket>,
}

fn resolve_exo_static_bins_dir() -> Option<PathBuf> {
    for env_key in ["PORTIA_EXO_BINS_DIR", "EXO_STATIC_BINS_DIR"] {
        if let Ok(raw) = std::env::var(env_key) {
            let p = PathBuf::from(raw.trim());
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    None
}

fn build_initial_exo_episode_state(
    task: &DeepSweTaskSpec,
    effort: TmlReasoningEffort,
) -> (ExoEpisodeState, PrefillDemand) {
    let empty_plain = PlainBpeTokens::empty();
    let effort_wire = ExoEpisodeState::format_effort_system_wire(effort);
    let sys_wire = format!("{EXO_TOOL_DECLARE_XML}\n{DEFAULT_EXO_KERNEL_CARD}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(&empty_plain, &empty_plain);
    let goal_tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &empty_plain);

    let context_tree = RoseTree {
        label: ContextNode::RootSession,
        children: vec![
            RoseTree {
                label: ContextNode::Byte0System {
                    wire_text: sys_wire,
                    tokens: sys_tokens,
                    bank: CartridgeBank::Base,
                },
                children: Vec::new(),
            },
            RoseTree {
                label: ContextNode::UserGoal {
                    wire_text: task.instruction_markdown.clone(),
                    tokens: goal_tokens,
                    bank: CartridgeBank::Base,
                    post_goal_snapshot: Some(portia_core::exo::SnapshotId::new("post_goal")),
                },
                children: Vec::new(),
            },
        ],
    };

    let env_state = ExoEpisodeState {
        epistemic: ExoEpistemicState::default(),
        context_tree,
        effort,
    };

    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         <|message_user|><|content_text|>{}<|end_message|>",
        task.instruction_markdown
    );
    let prefill = PrefillDemand {
        requested_bank: CartridgeBank::Base,
        resolved_bank: CartridgeBank::Base,
        pen: PenOwner::HarnessPen,
        chunk: LotlNormalizedWireChunk::normalize(&initial_wire, None),
        token_batches: Vec::new(),
        kv_disposition: KvPrefillDisposition::ResetSessionKv,
    };
    (env_state, prefill)
}

fn outcome_to_transition_event(
    call: &ExoToolCall,
    outcome: &ExoToolOutcome,
    sealed_checkpoints: u32,
    collapsible_turns: u32,
) -> ExoTransitionEvent {
    use portia_exo::ExoTransitionEvent;
    match outcome {
        ExoToolOutcome::ModelError { tool, .. } => ExoTransitionEvent::ModelVisibleError {
            tool: *tool,
        },
        ExoToolOutcome::Ok {
            tracked_tree_mutated,
            tracked_diff_nonempty_vs_base,
            verification_passed,
            ..
        } => match call {
            ExoToolCall::Read(_) => ExoTransitionEvent::ReadCompleted,
            ExoToolCall::Rg(_) => ExoTransitionEvent::RgCompleted,
            ExoToolCall::Edit(_) => ExoTransitionEvent::EditApplied {
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
            },
            ExoToolCall::Bash(_) => ExoTransitionEvent::BashCompleted {
                exit_ok: *verification_passed,
                tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
            },
            ExoToolCall::Fold(_) => ExoTransitionEvent::FoldCompleted {
                remaining_collapsible_turns: collapsible_turns,
            },
            ExoToolCall::Commit(_) => ExoTransitionEvent::CommitSealed {
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                sealed_checkpoints_available: sealed_checkpoints,
            },
            ExoToolCall::Rewind(_) => ExoTransitionEvent::RewindRestored {
                restored_posture: if *tracked_diff_nonempty_vs_base {
                    WorktreePosture::VerifiedDiff
                } else {
                    WorktreePosture::Clean
                },
                sealed_checkpoints_available: sealed_checkpoints,
                remaining_collapsible_turns: collapsible_turns,
            },
            ExoToolCall::Respond(_) => ExoTransitionEvent::RespondSubmitted,
        },
    }
}

use portia_exo::ExoTransitionEvent;

async fn run_single_gym_task_async(
    worker: &mut StdioQwenWorkerClient,
    task: DeepSweTaskSpec,
    cfg: &GymRunConfig,
    bins_dir: Option<&Path>,
    artifacts_root: &Path,
) -> Result<GymEpisodeForensicPacket, GymError> {
    let seq = GYM_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = task
        .task_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' })
        .take(36)
        .collect();
    let container_id = format!("portia-exo-task-{slug}-{}-{seq}", std::process::id());
    let patch_path = artifacts_root.join(&task.task_id).join("model.patch");

    let cpus_str = task.cpus.max(1).to_string();
    let mem_str = format!("{}m", task.memory_mb.max(256));
    let sleep_secs = task.agent_timeout_secs.saturating_add(300).to_string();

    let mut run_cmd = Command::new("docker");
    run_cmd.args([
        "run",
        "-d",
        "--name",
        &container_id,
        "--network",
        "none",
        "--cpus",
        &cpus_str,
        "--memory",
        &mem_str,
        "-w",
        &task.workdir,
    ]);
    if let Some(host_bins) = bins_dir {
        run_cmd.arg("-v").arg(format!("{}:/opt/exo/bin:ro", host_bins.display()));
    }
    run_cmd
        .arg(&task.task_image)
        .args(["sleep", &sleep_secs])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let launch_out = run_cmd.output().await?;
    if !launch_out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&launch_out.stderr);
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!("failed launching task container {container_id}: {}", stderr_txt.trim()),
        }
        .into());
    }

    let initial_base_rev = task.base_git_rev.clone().unwrap_or_default();
    let mut finalizer =
        GymEpisodeFinalizer::new(&task.task_id, &container_id, &initial_base_rev, &patch_path)
            .with_workdir(&task.workdir);

    let guest_bin = Path::new("/opt/exo/bin/portia-exo-guest");
    let guest_client =
        ContainerGuestClient::connect_docker_exec(&container_id, &task.workdir, guest_bin).await?;
    let sandbox = JjSandbox::init_or_attach(guest_client, WorkspaceLease::default()).await?;
    if initial_base_rev.is_empty() {
        finalizer = GymEpisodeFinalizer::new(
            &task.task_id,
            &container_id,
            sandbox.base_git_rev(),
            &patch_path,
        )
        .with_workdir(&task.workdir);
    }

    let sandbox_slot = Arc::new(tokio::sync::Mutex::new(Some(sandbox)));
    let (initial_env, initial_prefill) = build_initial_exo_episode_state(&task, cfg.effort);
    let ep_cfg = EpisodeConfig {
        max_turns: cfg.max_turns.max(1),
        reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
        ..EpisodeConfig::default()
    };

    let initial_step =
        EpisodeStep::<InklingTmlV0Protocol, ExoToolOutcome, ExoEpisodeState>::begin(
            initial_env.clone(),
            initial_prefill,
            ep_cfg,
        )?;

    let mut replay_tape: EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState> =
        EpisodeReplayTape(Vec::new());
    let sandbox_for_exec = Arc::clone(&sandbox_slot);

    let drive_fut = drive_episode_async(
        initial_step,
        worker,
        move |mut state, demand| {
            let sb_arc = Arc::clone(&sandbox_for_exec);
            let action = demand.completed_turn.action.clone();
            let turn_idx = u32::try_from(demand.turn_index).unwrap_or(u32::MAX);
            async move {
                let mut sb_guard = sb_arc.lock().await;
                let Some(sb) = sb_guard.as_mut() else {
                    return Err(RuntimeError::invalid_transition(
                        "JjSandbox missing during ExecAction",
                    ));
                };

                let (parsed_call_opt, outcome) = match action {
                    InklingTurnAction::ToolJson { channel, call } => {
                        let raw_json = serde_json::to_string(&call)
                            .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                        match parse_tool_invoke_json(&raw_json) {
                            Err(model_err) => {
                                let fallback_tool =
                                    ExoTool::from_exo_channel(channel).unwrap_or(ExoTool::Bash);
                                (
                                    None,
                                    ExoToolOutcome::ModelError {
                                        tool: fallback_tool,
                                        error: model_err,
                                    },
                                )
                            }
                            Ok(ExoToolCall::Fold(fold_req)) => {
                                match parse_fold_program(&fold_req.script) {
                                    Err(err) => (
                                        Some(ExoToolCall::Fold(fold_req)),
                                        ExoToolOutcome::ModelError {
                                            tool: ExoTool::Fold,
                                            error: err,
                                        },
                                    ),
                                    Ok(prog) => {
                                        let mut pin_cache = Vec::new();
                                        let mut requested_spans = Vec::new();
                                        for stmt in &prog.statements {
                                            match stmt {
                                                FoldStmt::RetentionChain { steps } => {
                                                    for step in steps {
                                                        if let FoldExpr::PinFile { path, lo, hi } =
                                                            step
                                                        {
                                                            requested_spans.push(LineSpanSpec {
                                                                path: path.clone(),
                                                                lo: Some(*lo),
                                                                hi: Some(*hi),
                                                            });
                                                        }
                                                    }
                                                }
                                                FoldStmt::SliceReadExcerpt {
                                                    path, lo, hi, ..
                                                } => {
                                                    requested_spans.push(LineSpanSpec {
                                                        path: path.clone(),
                                                        lo: Some(*lo),
                                                        hi: Some(*hi),
                                                    });
                                                }
                                                FoldStmt::DeleteTurns { .. } => {}
                                            }
                                        }
                                        for spec in requested_spans {
                                            let rd = sb
                                                .port()
                                                .exec_guest_op(GuestOp::Read(ReadRequest {
                                                    spans: NonEmptyVec::singleton(spec.clone()),
                                                }))
                                                .await
                                                .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                                            if let GuestOpReply::ReadDone { excerpts, .. } = rd {
                                                if let Some(first) = excerpts.into_iter().next() {
                                                    pin_cache.push((spec, first));
                                                }
                                            }
                                        }
                                        let eval_res = evaluate_fold_program(
                                            &state.context_tree,
                                            &prog,
                                            |spec| {
                                                pin_cache
                                                    .iter()
                                                    .find(|(s, _)| s == spec)
                                                    .map(|(_, ex)| ex.clone())
                                                    .ok_or_else(|| {
                                                        ModelVisibleToolError::PathNotFound {
                                                            path: spec.path.to_string(),
                                                        }
                                                    })
                                            },
                                            |_txt| Ok(PlainBpeTokens::empty()),
                                        );
                                        match eval_res {
                                            Ok(new_tree) => {
                                                state.context_tree = new_tree;
                                                let digest = sb
                                                    .tracked_tree_digest()
                                                    .await
                                                    .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                                                (
                                                    Some(ExoToolCall::Fold(fold_req)),
                                                    ExoToolOutcome::Ok {
                                                        tool: ExoTool::Fold,
                                                        rendered_wire_body: "context folded"
                                                            .to_string(),
                                                        tracked_tree_mutated: false,
                                                        tracked_diff_nonempty_vs_base: digest
                                                            .non_empty_vs_base,
                                                        verification_passed: false,
                                                        touched_paths: Vec::new(),
                                                    },
                                                )
                                            }
                                            Err(err) => (
                                                Some(ExoToolCall::Fold(fold_req)),
                                                ExoToolOutcome::ModelError {
                                                    tool: ExoTool::Fold,
                                                    error: err,
                                                },
                                            ),
                                        }
                                    }
                                }
                            }
                            Ok(tool_call) => {
                                let tool = tool_call.tool();
                                let exec_res =
                                    execute_exo_tool_call(sb, TurnId(turn_idx), &tool_call)
                                        .await
                                        .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                                let out = match exec_res {
                                    Ok(ok_out) => ok_out,
                                    Err(err) => ExoToolOutcome::ModelError { tool, error: err },
                                };
                                (Some(tool_call), out)
                            }
                        }
                    }
                    InklingTurnAction::ToolText { channel, .. } => {
                        let fallback_tool =
                            ExoTool::from_exo_channel(channel).unwrap_or(ExoTool::Bash);
                        (
                            None,
                            ExoToolOutcome::ModelError {
                                tool: fallback_tool,
                                error: ModelVisibleToolError::IllegalToolCall {
                                    tool: channel.as_str().to_string(),
                                    detail: "Wave-1 Exo requires JSON tool invocations".to_string(),
                                },
                            },
                        )
                    }
                    InklingTurnAction::AssistantText { text } => {
                        let req = RespondRequest {
                            summary: text,
                            changed_paths: Vec::new(),
                        };
                        let exec_res = exec_respond(sb, &req)
                            .await
                            .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                        let out = match exec_res {
                            Ok(ok_out) => ok_out,
                            Err(err) => ExoToolOutcome::ModelError {
                                tool: ExoTool::Respond,
                                error: err,
                            },
                        };
                        (Some(ExoToolCall::Respond(req)), out)
                    }
                };

                let sealed_count = u32::try_from(sb.checkpoints().len()).unwrap_or(u32::MAX);
                let collapsible = u32::try_from(state.context_tree.children.len().saturating_sub(2))
                    .unwrap_or(0);
                let event = match &parsed_call_opt {
                    Some(call) => {
                        outcome_to_transition_event(call, &outcome, sealed_count, collapsible)
                    }
                    None => ExoTransitionEvent::ModelVisibleError {
                        tool: outcome.tool(),
                    },
                };
                state.epistemic = advance(state.epistemic, &event)
                    .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;

                Ok((state, outcome))
            }
        },
        |_widget, _ask| async { Ok(SessionInterruptReply::VetoWrite) },
        Some(&mut replay_tape),
    );

    let timeout_dur = Duration::from_secs(task.agent_timeout_secs.max(1));
    let final_env = match tokio::time::timeout(timeout_dur, drive_fut).await {
        Ok(Ok((state, _receipt, _spans))) => state,
        Ok(Err(_)) | Err(_) => initial_env,
    };

    let mut visit48_sidecar_path: Option<PathBuf> = None;
    if let Some(ref sidecar_dir) = cfg.visit48_sidecar_dir {
        std::fs::create_dir_all(sidecar_dir)?;
        let sidecar_target = sidecar_dir.join(format!("{}.visit48.safetensors", task.task_id));
        let all_visits: Vec<VisitStepIndex> = (0usize..48).map(VisitStepIndex::new).collect();
        let flattened = flatten_token_tape(&final_env.context_tree);
        if worker
            .capture_visit48_sidecar(sidecar_target.clone(), all_visits, flattened.spans, 16)
            .is_ok()
        {
            visit48_sidecar_path = Some(sidecar_target);
        }
    }

    let reclaimed_sb = sandbox_slot.lock().await.take();
    if let Some(sb) = reclaimed_sb {
        finalizer = finalizer.with_sandbox(Arc::new(sb));
    }

    let patch_receipt = finalizer.finalize_shielded().await?;
    let verifier_receipt =
        Some(run_separate_verifier_container(&task, &patch_receipt.patch_path).await?);

    let mut packet = build_gym_forensic_packet(
        &task.task_id,
        final_env.epistemic.turns_elapsed,
        final_env.epistemic,
        patch_receipt,
        verifier_receipt,
        visit48_sidecar_path,
    );
    packet.replay_tape = Some(replay_tape);
    Ok(packet)
}

/// Execute `portia-lab gym` (`--import-from-deepswe` offline manifest export or containerized task sweep).
pub fn run_gym_command(cfg: &GymRunConfig) -> Result<GymSweepReport, GymError> {
    if let Some(ref deepswe_root) = cfg.import_from_deepswe {
        let manifest =
            import_deepswe_manifest(deepswe_root, cfg.deepswe_split_json.as_deref())?;
        if let Some(ref manifest_out) = cfg.manifest_json {
            if let Some(parent) = manifest_out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let pretty = serde_json::to_string_pretty(&manifest)?;
            std::fs::write(manifest_out, pretty)?;
        }
        let selected = manifest.select_tasks(&cfg.suite)?;
        return Ok(GymSweepReport {
            schema_version: GYM_SWEEP_REPORT_SCHEMA_VERSION.to_string(),
            model: cfg.model.clone(),
            suite: cfg.suite.clone(),
            total_tasks: selected.len(),
            passed_tasks: 0,
            pass_rate: 0.0,
            episodes: Vec::new(),
        });
    }

    let manifest_path = cfg.manifest_json.as_deref().ok_or_else(|| GymManifestError::Io {
        path: "<missing --manifest-json>".to_string(),
        source: std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "portia-lab gym requires --manifest-json <PATH> or --import-from-deepswe <DIR>",
        ),
    })?;

    let manifest = load_gym_manifest_json(manifest_path)?;
    let tasks = manifest.select_tasks(&cfg.suite)?;
    let eff_jobs = cfg.jobs.max(1).min(tasks.len().max(1));
    let bins_dir = resolve_exo_static_bins_dir();

    let artifacts_temp = tempfile::tempdir()?;
    let artifacts_root = match &cfg.out_json {
        Some(out_p) => out_p
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| artifacts_temp.path().to_path_buf(), |p| p.join("gym_patches")),
        None => artifacts_temp.path().to_path_buf(),
    };
    std::fs::create_dir_all(&artifacts_root)?;

    let cfg_arc = Arc::new(cfg.clone());
    let bins_arc = Arc::new(bins_dir);
    let artifacts_arc = Arc::new(artifacts_root);

    let episodes: Vec<GymEpisodeForensicPacket> = run_on_lab_runtime(async {
        let cfg_spawn = Arc::clone(&cfg_arc);
        let workers = prewarm_workers(eff_jobs, move |slot, total_jobs| {
            let slot_trace =
                worker_slot_trace_jsonl(cfg_spawn.trace_jsonl.as_deref(), slot, total_jobs);
            let launch_opts = WorkerLaunchOptions {
                model_family: Some("inkling".to_string()),
                allow_cartridge_model_mismatch: false,
                trace_jsonl: slot_trace,
            };
            let cart_label = resolve_default_cartridge_label_for_model(
                &cfg_spawn.model,
                cfg_spawn.cartridge.as_deref(),
            );
            let w = spawn_configured_worker(
                &cfg_spawn.model,
                cfg_spawn.cartridge.as_deref(),
                cfg_spawn.worker_cmd.as_deref(),
                &cart_label,
                false,
                &launch_opts,
            )?;
            Ok(w)
        })
        .await?;

        let cfg_work = Arc::clone(&cfg_arc);
        let bins_work = Arc::clone(&bins_arc);
        let art_work = Arc::clone(&artifacts_arc);

        let (results, _returned_workers) =
            run_with_prewarmed_workers(workers, tasks, move |worker, _slot, task| {
                let cfg_ref = Arc::clone(&cfg_work);
                let bins_ref = Arc::clone(&bins_work);
                let art_ref = Arc::clone(&art_work);
                run_on_lab_runtime(async move {
                    let pkt = run_single_gym_task_async(
                        worker,
                        task,
                        &cfg_ref,
                        bins_ref.as_deref(),
                        &art_ref,
                    )
                    .await?;
                    Ok(pkt)
                })
            })
            .await?;

        Ok(results)
    })
    .map_err(|err| match err.downcast::<GymError>() {
        Ok(gym_err) => gym_err,
        Err(other) => GymError::Io(std::io::Error::other(other.to_string())),
    })?;

    if let Some(ref fail_path) = cfg.failures_jsonl {
        if let Some(parent) = fail_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = std::fs::File::create(fail_path)?;
        for pkt in &episodes {
            let is_pass = pkt
                .verifier_receipt
                .as_ref()
                .is_some_and(|r| r.verdict == GymVerifierVerdict::Passed);
            if !is_pass {
                let line = serde_json::to_string(pkt)?;
                writeln!(f, "{line}")?;
            }
        }
    }

    let total_tasks = episodes.len();
    let passed_tasks = episodes
        .iter()
        .filter(|pkt| {
            pkt.verifier_receipt
                .as_ref()
                .is_some_and(|r| r.verdict == GymVerifierVerdict::Passed)
        })
        .count();
    let pass_rate = if total_tasks == 0 {
        0.0
    } else {
        passed_tasks as f64 / total_tasks as f64
    };

    Ok(GymSweepReport {
        schema_version: GYM_SWEEP_REPORT_SCHEMA_VERSION.to_string(),
        model: cfg.model.clone(),
        suite: cfg.suite.clone(),
        total_tasks,
        passed_tasks,
        pass_rate,
        episodes,
    })
}
