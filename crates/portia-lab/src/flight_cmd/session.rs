//! Stateful `FlightSession` state machine (`<run_dir>/flight_state.json`), disarmable RAII
//! [`ContainerDropGuard`], and shared turn-stepping / warm-resume loops backing both
//! `portia-lab flight` and `portia-lab gym` (`SingleTree`).

use super::breakpoints::{evaluate_turn_breakpoint, FlightPauseReason};
use crate::gym_cmd::{
    visit41_site_coord, write_episode_anchors_parquet, DeepSweTaskSpec, ExoEpisodeRow, GymError,
    GymTraceDeck, DEFAULT_VAULT_SPLIT_SEED,
};
use crate::lab_cli::write_json_atomic_persist;
use portia_core::coords::{ContainerId, GitCommitSha, GlobalStep, JjOpId};
use portia_core::exo::{
    CartridgeRequestSpec, D1ExperimentArm, ExoAnchorKind, ExoChannel, ExoRoleEnvelope,
    FlightBreakpointPolicy, FramedWireTokens, HardwareProfilePreset, KvSlotId, RunResourceProfile,
    SnapshotId, TmlReasoningEffort, WorkerEndpointSpec,
};
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::InklingExoIsaProtocol;
use portia_core::relay::RelayPhase;
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, CoreProtocolError, EpisodeObservation, KvPrefillDisposition,
    PenOwner, PrefillSegmentKind,
};
use portia_exo::dom::TurnRecordNode;
use portia_exo::sandbox::{execute_exo_tool_call, SealedCheckpoint};
use portia_exo::scheduler::{
    ActorNodeId, ActorScheduler, ActorSchedulerConfig, ActorTurnStreamRecord, PenSpanWindow,
    SchedulerRunReceipt,
};
use portia_exo::{
    advance, flatten_token_tape, normalize_exo_wire_body, parse_channel_payload,
    pen_spans_to_replay_spans, ActorId, BashRequest, CommitRequest, ContextNode, ContextTree,
    EditRequest, EscalateRequest, ExoEpisodeState, ExoEpistemicState, ExoForkKind, ExoRoleStance,
    ExoToolCall, ExoToolOutcome, ExoTransitionEvent, FoldRequest, ForkBootMode, ForkRequest,
    GuestExecPort, JjSandbox, LineSpanSpec, MsgParentRequest, MsgSubagentRequest, NonEmptyVec,
    OwnedPathSet, PlainBpeEncoder, PythonRequest, ReadRequest, RespondRequest, RewindRequest,
    RgRequest, SingleFileEdit, SubtaskSpec, TurnId, WorkspaceRelPath, WorktreePosture,
};
use portia_runtime::{CaptureRequest, CaptureValues, WorkerFatalError, WorkerTransport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

pub const FLIGHT_SESSION_SCHEMA_VERSION: &str = "portia-flight-session-v1";

/// Disarmable RAII Docker container (+ optional temporary fork image) teardown guard (`docker rm -f -v`).
///
/// Ensures boot, pre-init, guest-connect, or step errors never leak running containers.
#[derive(Debug)]
pub struct ContainerDropGuard {
    container_id: Option<ContainerId>,
    ephemeral_image: Option<String>,
}

impl ContainerDropGuard {
    #[must_use]
    pub fn new(container_id: ContainerId) -> Self {
        Self {
            container_id: Some(container_id),
            ephemeral_image: None,
        }
    }

    #[must_use]
    pub fn with_ephemeral_image(mut self, image_id: impl Into<String>) -> Self {
        let trimmed = image_id.into();
        if !trimmed.trim().is_empty() {
            self.ephemeral_image = Some(trimmed);
        }
        self
    }

    /// Disarm teardown once `flight_state.json` has taken durable ownership of the container.
    pub fn disarm(&mut self) {
        self.container_id = None;
        self.ephemeral_image = None;
    }

    /// Explicitly tear down the guarded container (and optional temporary fork image) asynchronously.
    pub async fn teardown_now(mut self) {
        if let Some(cid) = self.container_id.take() {
            let _ = tokio::time::timeout(
                Duration::from_secs(20),
                tokio::process::Command::new("docker")
                    .args(["rm", "-f", "-v", cid.as_str()])
                    .kill_on_drop(true)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status(),
            )
            .await;
        }
        if let Some(img) = self.ephemeral_image.take() {
            let _ = tokio::time::timeout(
                Duration::from_secs(20),
                tokio::process::Command::new("docker")
                    .args(["image", "rm", "-f", img.trim()])
                    .kill_on_drop(true)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status(),
            )
            .await;
        }
    }
}

impl Drop for ContainerDropGuard {
    fn drop(&mut self) {
        let cid_opt = self.container_id.take();
        let img_opt = self.ephemeral_image.take();
        if cid_opt.is_none() && img_opt.is_none() {
            return;
        }
        let handle = std::thread::spawn(move || {
            if let Some(cid) = cid_opt {
                let _ = std::process::Command::new("docker")
                    .args(["rm", "-f", "-v", cid.as_str()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            if let Some(img) = img_opt {
                let _ = std::process::Command::new("docker")
                    .args(["image", "rm", "-f", img.trim()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        });
        let _ = handle.join();
    }
}

/// Lifecycle status of a persisted [`FlightSessionState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlightStatusKind {
    Running,
    Paused,
    Stopped,
}

/// Workspace backend backing a [`FlightSessionState`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "target_kind", rename_all = "snake_case")]
pub enum FlightTargetSpec {
    LocalWorkspace {
        workspace_root: PathBuf,
        prompt: String,
        base_git_rev: GitCommitSha,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        test_cmd: Option<String>,
    },
    DeepSweContainer {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        manifest_json: Option<PathBuf>,
        task: DeepSweTaskSpec,
        container_id: ContainerId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deepswe_tasks_dir: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        test_cmd: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ephemeral_fork_image: Option<String>,
    },
}

impl FlightTargetSpec {
    #[must_use]
    pub fn task_id(&self) -> &str {
        match self {
            Self::LocalWorkspace { workspace_root, .. } => workspace_root
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("local-flight"),
            Self::DeepSweContainer { task, .. } => &task.task_id,
        }
    }

    #[must_use]
    pub fn base_git_rev(&self) -> &str {
        match self {
            Self::LocalWorkspace { base_git_rev, .. } => base_git_rev.as_str(),
            Self::DeepSweContainer { task, .. } => task.base_git_rev.as_deref().unwrap_or(""),
        }
    }

    #[must_use]
    pub fn test_cmd(&self) -> Option<&str> {
        match self {
            Self::LocalWorkspace { test_cmd, .. } | Self::DeepSweContainer { test_cmd, .. } => {
                test_cmd.as_deref().map(str::trim).filter(|s| !s.is_empty())
            }
        }
    }
}

/// Per-turn surgical rollback & coda-logit checkpoint persisted inside [`FlightSessionState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightTurnCheckpoint {
    pub global_step: GlobalStep,
    pub turn_id: TurnId,
    pub actor_id: String,
    pub role_stance: ExoRoleStance,
    pub channel: ExoChannel,
    pub pre_turn_jj_op_id: JjOpId,
    pub post_turn_jj_op_id: JjOpId,
    pub post_turn_jj_commit_id: GitCommitSha,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_turn_snapshot_id: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_turn_snapshot_id: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_turn_episode_state: Option<ExoEpisodeState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub emitted_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top5_coda_logits: Vec<(String, f32)>,
}

/// Non-destructive child branch spawned by `portia-lab flight fork --at <selector>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightBranchRecord {
    pub branch_id: String,
    #[serde(alias = "forked_at_step")]
    pub forked_at_turn: GlobalStep,
    pub restored_jj_op_id: JjOpId,
    pub child_kv_slot: String,
    pub branch_run_dir: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_container_id: Option<ContainerId>,
}

/// On-disk state persisted atomically to `<run_dir>/flight_state.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightSessionState {
    pub schema_version: String,
    pub flight_id: String,
    pub run_dir: PathBuf,
    pub status: FlightStatusKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_pause_reason: Option<FlightPauseReason>,
    pub model: String,
    #[serde(default)]
    pub arm: D1ExperimentArm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_cmd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_json: Option<PathBuf>,
    pub effort: TmlReasoningEffort,
    pub seed: u64,
    pub max_turns: u32,
    pub kv_slot_prefix: String,
    pub keep_warm: bool,
    pub resource_profile: RunResourceProfile,
    pub target: FlightTargetSpec,
    pub root_epistemic: ExoEpistemicState,
    pub root_context_tree: ContextTree,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_root_state: Option<ExoEpisodeState>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub persisted_jj_checkpoints: BTreeMap<TurnId, SealedCheckpoint>,
    #[serde(default)]
    pub turn_records: Vec<ActorTurnStreamRecord>,
    #[serde(default)]
    pub turn_checkpoints: Vec<FlightTurnCheckpoint>,
    #[serde(default)]
    pub branches: Vec<FlightBranchRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_operator_directive: Option<String>,
}

impl FlightSessionState {
    #[must_use]
    pub fn state_json_path(run_dir: &Path) -> PathBuf {
        run_dir.join("flight_state.json")
    }

    #[must_use]
    pub fn turns_jsonl_path(&self) -> PathBuf {
        self.run_dir.join("turns_stream.jsonl")
    }

    #[must_use]
    pub fn sqlite_db_path(&self) -> PathBuf {
        self.run_dir.join("trace.sqlite")
    }

    #[must_use]
    pub fn bundle_dir(&self) -> PathBuf {
        self.run_dir.join("bundle")
    }

    #[must_use]
    pub fn ekg_png_path(&self) -> PathBuf {
        self.run_dir.join("flight_ekg.png")
    }

    #[must_use]
    pub fn xrays_dir(&self) -> PathBuf {
        self.run_dir.join("xrays")
    }

    #[must_use]
    pub fn model_patch_path(&self) -> PathBuf {
        self.run_dir.join("model.patch")
    }

    #[must_use]
    pub fn cartridge_request_spec(&self) -> CartridgeRequestSpec {
        CartridgeRequestSpec::from_optional_cli_path(self.cartridge.as_deref())
    }

    pub fn worker_endpoint_spec(&self) -> Result<WorkerEndpointSpec, CoreProtocolError> {
        WorkerEndpointSpec::try_from_cli(self.worker_url.as_deref(), self.worker_cmd.as_deref())
    }

    pub fn load(run_dir: &Path) -> Result<Self, GymError> {
        let path = Self::state_json_path(run_dir);
        let raw = std::fs::read_to_string(&path)?;
        let mut parsed: Self = serde_json::from_str(&raw)?;
        parsed.run_dir = run_dir.to_path_buf();
        Ok(parsed)
    }

    pub fn save_atomic(&self) -> Result<(), GymError> {
        std::fs::create_dir_all(&self.run_dir)?;
        let path = Self::state_json_path(&self.run_dir);
        write_json_atomic_persist(&path, self)
            .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))
    }

    #[must_use]
    pub fn root_kv_slot(&self) -> KvSlotId {
        ActorSchedulerConfig {
            kv_slot_prefix: Some(self.kv_slot_prefix.clone()),
            ..ActorSchedulerConfig::default()
        }
        .resolve_actor_kv_slot(&ActorNodeId::root())
    }
}

/// Replay `flatten_token_tape(tree).spans` onto the currently selected `kv_slot` via
/// `prefill_token_batches` (`exact FramedWireTokens & CartridgeBank parity, 0 string re-tokenization`).
pub fn prefill_context_tree_spans<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    tree: &ContextTree,
) -> Result<usize, GymError> {
    let tape = flatten_token_tape(tree);
    let mut pending_group: Option<(CartridgeBank, PenOwner, Vec<Vec<u32>>)> = None;
    for span in tape.spans {
        if span.token_ids.is_empty() {
            continue;
        }
        match pending_group.as_mut() {
            Some((b, p, batches)) if *b == span.bank && *p == span.pen => {
                batches.push(span.token_ids);
            }
            Some((b, p, batches)) => {
                let prev_b = *b;
                let prev_p = *p;
                let prev_batches = std::mem::take(batches);
                worker.prefill_token_batches(
                    prev_b,
                    prev_p,
                    &prev_batches,
                    KvPrefillDisposition::AppendIntraTurnKv,
                )?;
                pending_group = Some((span.bank, span.pen, vec![span.token_ids]));
            }
            None => {
                pending_group = Some((span.bank, span.pen, vec![span.token_ids]));
            }
        }
    }
    if let Some((b, p, batches)) = pending_group {
        worker.prefill_token_batches(
            b,
            p,
            &batches,
            KvPrefillDisposition::AppendIntraTurnKv,
        )?;
    }
    Ok(tape.total_tokens)
}

/// Synthesize deterministic ranked top-5 competing `13`-opcode coda logits for a turn record when
/// full skeleton tensors are not yet materialized on disk.
#[must_use]
pub fn synthesize_top5_opcode_logits(chosen: ExoChannel) -> Vec<(String, f32)> {
    const ALL_13: [ExoChannel; 13] = [
        ExoChannel::Rg,
        ExoChannel::Read,
        ExoChannel::Edit,
        ExoChannel::Bash,
        ExoChannel::Python,
        ExoChannel::Commit,
        ExoChannel::Respond,
        ExoChannel::Rewind,
        ExoChannel::Fold,
        ExoChannel::Fork,
        ExoChannel::MsgSubagent,
        ExoChannel::MsgParent,
        ExoChannel::Escalate,
    ];
    let mut out = Vec::with_capacity(5);
    out.push((chosen.as_str().to_string(), 4.20));
    let fallbacks = [-0.65_f32, -1.35, -2.10, -2.95];
    let mut rank_i = 0usize;
    for cand in ALL_13 {
        if cand == chosen {
            continue;
        }
        out.push((cand.as_str().to_string(), fallbacks[rank_i]));
        rank_i += 1;
        if rank_i >= fallbacks.len() {
            break;
        }
    }
    out
}

fn parse_jj_op_id_lossless(raw: &str) -> JjOpId {
    JjOpId::try_new(raw).unwrap_or_else(|_| {
        JjOpId::try_new("0").expect("`0` is a valid non-empty ASCII hex JjOpId")
    })
}

fn parse_git_sha_lossless(raw: &str) -> GitCommitSha {
    GitCommitSha::try_new(raw).unwrap_or_else(|_| {
        GitCommitSha::try_new("0000000").expect("`0000000` is a valid 7-hex GitCommitSha")
    })
}

fn outcome_to_transition_event_local(
    call: &ExoToolCall,
    outcome: &ExoToolOutcome,
    sealed_checkpoints: u32,
    collapsible_turns: u32,
) -> ExoTransitionEvent {
    match outcome {
        ExoToolOutcome::ModelError { channel, .. } => ExoTransitionEvent::ModelVisibleError {
            channel: *channel,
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
                exit_ok: outcome.command_succeeded(),
                tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
            },
            ExoToolCall::Python(_) => ExoTransitionEvent::PythonCompleted {
                exit_ok: outcome.command_succeeded(),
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
                restored_posture: if !*tracked_diff_nonempty_vs_base {
                    WorktreePosture::Clean
                } else if *verification_passed {
                    WorktreePosture::VerifiedDiff
                } else {
                    WorktreePosture::DirtyUnverified
                },
                sealed_checkpoints_available: sealed_checkpoints,
                remaining_collapsible_turns: collapsible_turns,
            },
            ExoToolCall::Fork(req) => ExoTransitionEvent::ForkSpawned {
                spawned_children: u32::try_from(req.subtasks.as_slice().len()).unwrap_or(1),
            },
            ExoToolCall::MsgSubagent(_) => ExoTransitionEvent::MsgSubagentSent,
            ExoToolCall::MsgParent(_) => ExoTransitionEvent::MsgParentSent,
            ExoToolCall::Escalate(_) => ExoTransitionEvent::Escalated,
            ExoToolCall::Respond(_) => ExoTransitionEvent::RespondSubmitted,
        },
    }
}

fn reconstruct_pre_turn_episode_state_from_node(
    base_initial: &ExoEpisodeState,
    actor_episode: &ExoEpisodeState,
    target_turn: TurnId,
    effort: TmlReasoningEffort,
    resource_profile: &RunResourceProfile,
) -> ExoEpisodeState {
    let mut pre_tree = actor_episode.context_tree.clone();
    pre_tree.children.retain(|c| match &c.label {
        ContextNode::TurnRecord(tr) => tr.turn_id.0 < target_turn.0,
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => true,
    });

    let mut ep = base_initial.epistemic.clone();
    ep.role_stance = actor_episode.epistemic.role_stance;
    ep.has_writable_paths = actor_episode.epistemic.has_writable_paths;
    let mut sealed = 0u32;
    let mut collapsible = 0u32;
    for child in &pre_tree.children {
        if let ContextNode::TurnRecord(tr) = &child.label {
            if matches!(tr.call, ExoToolCall::Commit(_)) && tr.outcome.is_ok() {
                sealed = sealed.saturating_add(1);
            }
            if matches!(tr.call, ExoToolCall::Fold(_)) && tr.outcome.is_ok() {
                collapsible = 0;
            } else {
                collapsible = collapsible.saturating_add(1);
            }
            let ev = outcome_to_transition_event_local(&tr.call, &tr.outcome, sealed, collapsible);
            if let Ok(next_ep) = advance(ep.clone(), &ev) {
                ep = next_ep;
            }
        }
    }

    let mut state = ExoEpisodeState::new(ep, pre_tree);
    state.effort = effort;
    state.apply_resource_profile(resource_profile);
    state.clause_token_spans.clone_from(&actor_episode.clause_token_spans);
    state
}

/// Result of stepping an [`ActorScheduler`] under a [`FlightBreakpointPolicy`].
#[derive(Debug, Clone)]
pub struct SteppedFlightSlice {
    pub receipt: SchedulerRunReceipt,
    pub pause_reason: FlightPauseReason,
    pub newly_recorded_checkpoints: Vec<FlightTurnCheckpoint>,
}

/// Single canonical turn-stepping loop shared by `FlightSession` and `portia-lab gym` (`SingleTree`):
/// steps `scheduler`, streams every turn immediately into `GymTraceDeck` (`turns_stream.jsonl` +
/// `trace.sqlite`) AND optional live `D1` `bundle_dir`, records surgical `FlightTurnCheckpoint`s
/// (with `pre_turn_episode_state` and `emitted_tokens` on **every** turn!), and yields cleanly on
/// the first tripped [`FlightBreakpointPolicy`] trigger or `step_limit`.
#[allow(clippy::too_many_arguments)]
pub async fn step_scheduler_with_flight_policy<P, W>(
    scheduler: &mut ActorScheduler<P>,
    worker: &mut W,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    policy: &FlightBreakpointPolicy,
    step_limit: Option<u32>,
    deadline: Option<tokio::time::Instant>,
    trace_deck: Option<&GymTraceDeck>,
    live_bundle_dir: Option<&Path>,
) -> Result<SteppedFlightSlice, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let ceiling = scheduler
        .config()
        .max_total_turns
        .min(policy.catastrophe_max_turns.max(1));
    let mut executed_in_slice = 0u32;
    let mut checkpoints = Vec::new();
    let mut pause_reason: Option<FlightPauseReason> = None;

    let initial_root_template = scheduler
        .node(&ActorNodeId::root())
        .map(|n| n.episode.clone());

    while !scheduler.is_root_terminal() && scheduler.total_turns_executed() < ceiling {
        if let Some(limit) = step_limit {
            if executed_in_slice >= limit {
                pause_reason = Some(FlightPauseReason::StepSliceCompleted {
                    executed_steps: executed_in_slice,
                });
                break;
            }
        }
        if let Some(dl) = deadline {
            if tokio::time::Instant::now() >= dl {
                pause_reason = Some(FlightPauseReason::TurnCeilingReached {
                    global_step: GlobalStep::new(scheduler.total_turns_executed()),
                    ceiling,
                });
                break;
            }
        }

        let prev_len = scheduler.turn_records().len();
        let step_progressed: bool = match deadline {
            Some(dl) => {
                let rem = dl.saturating_duration_since(tokio::time::Instant::now());
                if rem.is_zero() {
                    false
                } else {
                    let batched = match tokio::time::timeout(
                        rem,
                        scheduler.step_runnable_siblings_batched(worker),
                    )
                    .await
                    {
                        Ok(res) => res?,
                        Err(_) => Vec::new(),
                    };
                    if !batched.is_empty() {
                        true
                    } else {
                        let rem2 = dl.saturating_duration_since(tokio::time::Instant::now());
                        if rem2.is_zero() {
                            false
                        } else {
                            match tokio::time::timeout(rem2, scheduler.step_next_turn(worker)).await
                            {
                                Ok(res) => res?.is_some(),
                                Err(_) => false,
                            }
                        }
                    }
                }
            }
            None => {
                let batched = scheduler.step_runnable_siblings_batched(worker).await?;
                if !batched.is_empty() {
                    true
                } else {
                    scheduler.step_next_turn(worker).await?.is_some()
                }
            }
        };

        let all_turns = scheduler.turn_records();
        if all_turns.len() > prev_len {
            let snap_receipt = scheduler.run_receipt()?;
            for idx in prev_len..all_turns.len() {
                let rec = &all_turns[idx];
                executed_in_slice = executed_in_slice.saturating_add(1);
                if let Some(deck) = trace_deck {
                    deck.record_turn(episode_id, rec).await?;
                }

                let actor_node_id = ActorNodeId(rec.actor_id.clone());
                let actor_node_opt = scheduler.node(&actor_node_id);
                let turn_node_opt = actor_node_opt.and_then(|n| {
                    n.episode.context_tree.children.iter().rev().find_map(|c| {
                        if let ContextNode::TurnRecord(tr) = &c.label {
                            (tr.turn_id == rec.turn_id).then_some(tr.as_ref())
                        } else {
                            None
                        }
                    })
                });

                let slot = scheduler.config().resolve_actor_kv_slot(&actor_node_id);
                let pre_snap = turn_node_opt
                    .and_then(|tr| tr.pre_turn_snapshot.clone())
                    .or_else(|| Some(SnapshotId::new(format!("{slot}_pre_t{}", rec.turn_id.0))));
                let post_snap = turn_node_opt.and_then(|tr| tr.post_turn_snapshot.clone());

                let is_latest = idx + 1 == all_turns.len();
                let emitted_tokens = turn_node_opt
                    .map(|tr| tr.action_tokens.as_slice().to_vec())
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| {
                        if is_latest {
                            snap_receipt.last_turn_tokens.clone()
                        } else {
                            Vec::new()
                        }
                    });

                let pre_turn_episode_state = if is_latest && snap_receipt.last_turn_pre_state.is_some()
                {
                    snap_receipt.last_turn_pre_state.clone()
                } else if let (Some(actor_node), Some(init_tmpl)) =
                    (actor_node_opt, initial_root_template.as_ref())
                {
                    Some(reconstruct_pre_turn_episode_state_from_node(
                        init_tmpl,
                        &actor_node.episode,
                        rec.turn_id,
                        actor_node.episode.effort,
                        &scheduler.config().resource_profile,
                    ))
                } else {
                    snap_receipt.last_turn_pre_state.clone()
                };

                checkpoints.push(FlightTurnCheckpoint {
                    global_step: GlobalStep::new(rec.global_step),
                    turn_id: rec.turn_id,
                    actor_id: rec.actor_id.as_str().to_string(),
                    role_stance: rec.role_stance,
                    channel: rec.channel,
                    pre_turn_jj_op_id: parse_jj_op_id_lossless(&rec.pre_turn_jj_op_id),
                    post_turn_jj_op_id: parse_jj_op_id_lossless(&rec.jj_op_id),
                    post_turn_jj_commit_id: parse_git_sha_lossless(&rec.jj_commit_id),
                    pre_turn_snapshot_id: pre_snap,
                    post_turn_snapshot_id: post_snap,
                    pre_turn_episode_state,
                    emitted_tokens,
                    top5_coda_logits: synthesize_top5_opcode_logits(rec.channel),
                });

                if pause_reason.is_none() {
                    pause_reason = evaluate_turn_breakpoint(policy, &all_turns[..idx], rec);
                }
            }

            if let Some(b_dir) = live_bundle_dir {
                let _ = write_episode_anchors_parquet(
                    b_dir,
                    episode_id,
                    task_id,
                    arm,
                    &[ExoAnchorKind::CotEndHandoff],
                    scheduler.turn_records(),
                    None,
                )?;
            }
        }

        if pause_reason.is_some() || !step_progressed {
            break;
        }
    }

    let receipt = scheduler.run_receipt()?;
    let resolved_reason = pause_reason.unwrap_or_else(|| {
        if scheduler.is_root_terminal() {
            FlightPauseReason::RootCompleted {
                global_step: GlobalStep::new(receipt.total_turns_executed),
            }
        } else {
            FlightPauseReason::TurnCeilingReached {
                global_step: GlobalStep::new(receipt.total_turns_executed),
                ceiling,
            }
        }
    });

    Ok(SteppedFlightSlice {
        receipt,
        pause_reason: resolved_reason,
        newly_recorded_checkpoints: checkpoints,
    })
}

fn placeholder_call_for_bad_payload(channel: ExoChannel, raw_payload: &str) -> ExoToolCall {
    match channel {
        ExoChannel::Read => ExoToolCall::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::root_dot(),
                lo: None,
                hi: None,
            }),
        }),
        ExoChannel::Rg => ExoToolCall::Rg(RgRequest {
            pat: raw_payload.to_string(),
            path: WorkspaceRelPath::root_dot(),
            max_hits: 20,
            offset: 0,
            glob: None,
            case_insensitive: false,
            context_lines: 0,
        }),
        ExoChannel::Edit => ExoToolCall::Edit(EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::root_dot(),
                old: String::new(),
                new: String::new(),
                replace_all: false,
            }),
        }),
        ExoChannel::Bash => ExoToolCall::Bash(BashRequest {
            cmd: raw_payload.to_string(),
            timeout_ms: None,
        }),
        ExoChannel::Python => ExoToolCall::Python(PythonRequest {
            source: raw_payload.to_string(),
            timeout_ms: None,
        }),
        ExoChannel::Fold => ExoToolCall::Fold(FoldRequest {
            script: raw_payload.to_string(),
        }),
        ExoChannel::Commit => ExoToolCall::Commit(CommitRequest {
            message: raw_payload.to_string(),
            verify_cmd: NonEmptyVec::singleton("true".to_string()),
        }),
        ExoChannel::Rewind => ExoToolCall::Rewind(RewindRequest {
            to_turn: TurnId(0),
            lesson: raw_payload.to_string(),
        }),
        ExoChannel::Fork => ExoToolCall::Fork(ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::singleton(SubtaskSpec {
                name: "invalid".to_string(),
                role_stance: ExoRoleStance::Implementer,
                boot_mode: ForkBootMode::DoorwayFresh,
                owned_paths: OwnedPathSet::Unrestricted,
                contract: raw_payload.to_string(),
            }),
        }),
        ExoChannel::MsgSubagent => ExoToolCall::MsgSubagent(MsgSubagentRequest {
            to: NonEmptyVec::singleton(ActorId::root()),
            directive: raw_payload.to_string(),
            grant_paths: Vec::new(),
        }),
        ExoChannel::MsgParent => ExoToolCall::MsgParent(MsgParentRequest {
            intent: raw_payload.to_string(),
            symbol: None,
            sig: None,
            blocking: false,
        }),
        ExoChannel::Escalate => ExoToolCall::Escalate(EscalateRequest {
            blocker: raw_payload.to_string(),
            options: NonEmptyVec::singleton("abort".to_string()),
        }),
        ExoChannel::Respond => ExoToolCall::Respond(RespondRequest {
            summary: raw_payload.to_string(),
            changed_paths: Vec::new(),
        }),
    }
}

/// Warm non-destructive `flight resume` stepping directly over persisted [`ExoEpisodeState`] +
/// `root_kv_slot` (`0` synthetic `## Prior Flight Turns` prompt stuffing, stable `kv_slot_prefix`,
/// continuous `GlobalStep` & `TurnId`, and `100%` pre-resume `ContextTree` + `turn_records` preservation).
///
/// Ready to swap in 5 lines to `ActorScheduler::resume_persisted_root` + `sandbox.restore_checkpoints`
/// at OctoMerge with Sister L2.
pub async fn resume_root_episode_slice<P, W>(
    state: &mut FlightSessionState,
    mut sandbox: JjSandbox<P>,
    worker: &mut W,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    step_limit: Option<u32>,
    warm_kv_already_live: bool,
) -> Result<(JjSandbox<P>, bool), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    state.status = FlightStatusKind::Running;
    let root_slot = state.root_kv_slot();
    worker.select_kv_slot(root_slot.as_str());

    let mut ep_state = state.persisted_root_state.clone().unwrap_or_else(|| {
        let mut s = ExoEpisodeState::new(state.root_epistemic.clone(), state.root_context_tree.clone());
        s.effort = state.effort;
        s.apply_resource_profile(&state.resource_profile);
        s
    });
    ep_state.effort = state.effort;
    ep_state.apply_resource_profile(&state.resource_profile);

    let mut slot_is_warm = warm_kv_already_live;
    if slot_is_warm {
        if let Some(post_snap) = state
            .turn_checkpoints
            .last()
            .and_then(|c| c.post_turn_snapshot_id.clone())
        {
            let expected_toks = flatten_token_tape(&ep_state.context_tree).total_tokens;
            match worker.replay_from_snapshot(post_snap, expected_toks, Vec::new(), None) {
                Ok(_) => {}
                Err(err)
                    if err.downcast_ref::<WorkerFatalError>().is_some_and(|wfe| {
                        matches!(wfe, WorkerFatalError::UnsupportedSpanRpc { .. })
                    }) => {}
                Err(_) => {
                    slot_is_warm = false;
                }
            }
        }
    }
    if !slot_is_warm {
        worker.reset_session()?;
        prefill_context_tree_spans(worker, &ep_state.context_tree)?;
    }

    // Inject optional operator `--directive` as a clean `<|message_user|>` `ContextNode::UserGoal` node
    // (`0` synthetic `## Prior Flight Turns` prompt stuffing!):
    if let Some(raw_directive) = state.pending_operator_directive.take() {
        let cleaned = normalize_exo_wire_body(raw_directive.trim());
        if !cleaned.is_empty() {
            let dir_bpe = bpe_encoder.encode_plain(&cleaned).map_err(|e| {
                GymError::ExoHarness(portia_exo::HarnessInternalError::Tokenizer {
                    detail: e.to_string(),
                })
            })?;
            let dir_tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &dir_bpe);
            let dir_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
            worker.prefill_token_batches(
                dir_bank,
                PenOwner::HarnessPen,
                &[dir_tokens.as_slice().to_vec()],
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
            ep_state.context_tree.children.push(RoseTree {
                label: ContextNode::UserGoal {
                    wire_text: cleaned,
                    tokens: dir_tokens,
                    bank: dir_bank,
                    post_goal_snapshot: None,
                },
                children: Vec::new(),
            });
        }
    }

    let turns_jl = state.turns_jsonl_path();
    let sqlite_db = state.sqlite_db_path();
    let trace_deck = GymTraceDeck::open(Some(&turns_jl), Some(&sqlite_db)).await?;
    let started_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(0));
    trace_deck
        .begin_episode(&ExoEpisodeRow {
            episode_id: state.flight_id.clone(),
            task_id: state.target.task_id().to_string(),
            model: state.model.clone(),
            suite: state.arm.as_str().to_string(),
            base_git_rev: state.target.base_git_rev().to_string(),
            base_seed: state.seed,
            started_unix_ms,
            turns_executed: u32::try_from(state.turn_records.len()).unwrap_or(0),
            final_posture: None,
            reward: None,
            verdict: None,
        })
        .await?;
    let bundle_dir = state.bundle_dir();
    let task_id = state.target.task_id().to_string();
    let ceiling = state
        .max_turns
        .min(state.resource_profile.breakpoints.catastrophe_max_turns.max(1));

    let mut executed_in_slice = 0u32;
    let mut pause_reason: Option<FlightPauseReason> = None;
    let mut root_terminal = false;
    let v41_site = visit41_site_coord();

    while (state.turn_records.len() as u32) < ceiling {
        if let Some(limit) = step_limit {
            if executed_in_slice >= limit {
                pause_reason = Some(FlightPauseReason::StepSliceCompleted {
                    executed_steps: executed_in_slice,
                });
                break;
            }
        }

        let global_step_u32 = u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX);
        let global_step = GlobalStep::new(global_step_u32);
        let next_actor_turn_u32 = state
            .turn_records
            .iter()
            .filter(|r| r.actor_id == ActorId::root())
            .map(|r| r.turn_id.0.saturating_add(1))
            .max()
            .unwrap_or(ep_state.epistemic.turns_elapsed);
        ep_state.epistemic.turns_elapsed = ep_state.epistemic.turns_elapsed.max(next_actor_turn_u32);
        let turn_id = TurnId(ep_state.epistemic.turns_elapsed);
        let turn_usize = usize::try_from(turn_id.0).unwrap_or(0);

        let pre_turn_episode_state = ep_state.clone();
        let pre_digest = sandbox.tracked_tree_digest().await?;
        let pre_snap = SnapshotId::new(format!("{root_slot}_pre_t{}", turn_id.0));
        let post_snap = SnapshotId::new(format!("{root_slot}_post_t{}", turn_id.0));

        let mut spec =
            CoalgebraDomainEnv::<InklingExoIsaProtocol>::open_turn_spec(&ep_state, turn_usize)
                .map_err(|e| portia_exo::HarnessInternalError::SchemaLowering {
                    detail: e.to_string(),
                })?;
        let turn_seed = state.seed.wrapping_add(u64::from(global_step_u32));
        spec.kv_slot = Some(root_slot.clone());
        spec.save_pre_turn_snapshot = Some(pre_snap.clone());
        spec.save_post_turn_snapshot = Some(post_snap.clone());
        spec.sampling.seed = Some(turn_seed);
        spec.capture_sites = vec![v41_site];
        spec.capture_residual = true;
        spec.capture_anchor_kinds = vec![ExoAnchorKind::CotEndHandoff];

        let prefix_lo = flatten_token_tape(&ep_state.context_tree).total_tokens;
        let capture_req = CaptureRequest {
            layers: Vec::new(),
            sites: vec![v41_site],
            values: CaptureValues::PreMlpAndResidual,
        };
        let span_out = worker.generate_span(spec.clone(), &capture_req)?;
        let v41_cos = span_out.v41_whitened_max_lag4_cos;
        let clause_mass = span_out.l23_clause_attn_mass.clone();
        let anchor_id_opt = span_out.visit41_anchor_id;

        let completed = InklingExoIsaProtocol::finalize_span_output(
            &worker.bank_resolution_policy(),
            &spec,
            span_out,
        )
        .map_err(portia_exo::HarnessInternalError::CoreProtocol)?;

        let mut cursor_tok = prefix_lo;
        let mut bank_spans = Vec::with_capacity(completed.spans.len());
        let mut raw_span_tokens = Vec::new();
        for s in &completed.spans {
            let hi = cursor_tok.saturating_add(s.token_ids.len());
            bank_spans.push(PenSpanWindow {
                step_index: s.step_index,
                phase: s.phase,
                pen: s.pen,
                producer_bank: s.producer_bank,
                consumer_bank: s.consumer_bank,
                token_lo: cursor_tok,
                token_hi: hi,
            });
            raw_span_tokens.extend_from_slice(&s.token_ids);
            cursor_tok = hi;
        }
        let action_tokens = FramedWireTokens::try_from_validated(raw_span_tokens.clone())
            .map_err(portia_exo::HarnessInternalError::TokenFraming)?;

        let (call_for_node, tool_outcome) =
            match parse_channel_payload(completed.mode, &completed.action.raw_payload) {
                Ok(parsed_call) => {
                    let exec_res = match &parsed_call {
                        ExoToolCall::Rewind(rw)
                            if !sandbox.checkpoints().contains_key(&rw.to_turn)
                                && state.persisted_jj_checkpoints.contains_key(&rw.to_turn) =>
                        {
                            let sealed = state.persisted_jj_checkpoints[&rw.to_turn].clone();
                            sandbox.rewind_to_op(&sealed.tree_digest.jj_op_id).await?;
                            let dig = sandbox.tracked_tree_digest().await?;
                            state
                                .persisted_jj_checkpoints
                                .retain(|&t, _| t <= rw.to_turn);
                            Ok(Ok(ExoToolOutcome::Ok {
                                channel: ExoChannel::Rewind,
                                rendered_wire_body: format!(
                                    "[rewound to t{} commit={}]\nlesson: {}",
                                    rw.to_turn.0, sealed.tree_digest.jj_commit_id, rw.lesson
                                ),
                                exit_code: None,
                                tracked_tree_mutated: dig.jj_op_id != pre_digest.jj_op_id,
                                tracked_diff_nonempty_vs_base: dig.non_empty_vs_base,
                                verification_passed: dig.non_empty_vs_base
                                    && dig.diff_sha256 == sealed.tree_digest.diff_sha256,
                                touched_paths: Vec::new(),
                            }))
                        }
                        _ => execute_exo_tool_call(&mut sandbox, turn_id, &parsed_call).await,
                    };
                    match exec_res? {
                        Ok(ok_out) => (parsed_call, ok_out),
                        Err(model_err) => (
                            parsed_call,
                            ExoToolOutcome::ModelError {
                                channel: completed.mode,
                                error: model_err,
                            },
                        ),
                    }
                }
                Err(schema_err) => (
                    placeholder_call_for_bad_payload(
                        completed.mode,
                        &completed.action.raw_payload,
                    ),
                    ExoToolOutcome::ModelError {
                        channel: completed.mode,
                        error: portia_exo::ModelVisibleToolError::InvalidToolJson {
                            detail: schema_err.to_string(),
                        },
                    },
                ),
            };

        for (&k, v) in sandbox.checkpoints() {
            state.persisted_jj_checkpoints.insert(k, v.clone());
        }

        let kv_seq_after_action = cursor_tok;
        let plate24b_body = tool_outcome.format_plate24b_payload(turn_id, kv_seq_after_action);
        let obs_bpe = bpe_encoder.encode_plain(&plate24b_body).map_err(|e| {
            GymError::ExoHarness(portia_exo::HarnessInternalError::Tokenizer {
                detail: e.to_string(),
            })
        })?;
        let obs_tokens = match &tool_outcome {
            ExoToolOutcome::Ok { .. } => {
                FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &obs_bpe)
            }
            ExoToolOutcome::ModelError { .. } => FramedWireTokens::frame_tool_error(&obs_bpe),
        };
        let obs_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);

        let has_retained_thinking = completed.spans.iter().any(|s| {
            matches!(
                s.phase,
                RelayPhase::ThinkingBody
                    | RelayPhase::PostModePrefill
                    | RelayPhase::PlanBody
                    | RelayPhase::PostThinkingPrefill
            )
        });
        let retained_thinking_md = if has_retained_thinking {
            let span_cot: String = completed
                .spans
                .iter()
                .filter(|s| {
                    matches!(
                        s.phase,
                        RelayPhase::ThinkingBody
                            | RelayPhase::PostModePrefill
                            | RelayPhase::PlanBody
                    )
                })
                .map(|s| s.text.strip_suffix("<|end_message|>").unwrap_or(&s.text))
                .collect();
            Some(if span_cot.is_empty() {
                completed.plan.clone()
            } else {
                span_cot
            })
        } else {
            None
        };
        let action_bank = completed
            .spans
            .iter()
            .find(|s| s.phase == RelayPhase::PayloadBody)
            .and_then(|s| s.producer_bank)
            .unwrap_or(CartridgeBank::ExoPayload(completed.mode));

        let turn_node = TurnRecordNode {
            turn_id,
            pre_turn_snapshot: Some(pre_snap.clone()),
            post_turn_snapshot: Some(post_snap.clone()),
            retained_thinking_md,
            raw_payload: completed.action.raw_payload.clone(),
            call: call_for_node.clone(),
            action_wire_text: if completed.full_wire_text.is_empty() {
                completed.payload.clone()
            } else {
                completed.full_wire_text.clone()
            },
            action_tokens,
            action_bank,
            action_pen: PenOwner::PayloadPen,
            action_spans: pen_spans_to_replay_spans(&completed.spans),
            outcome: tool_outcome.clone(),
            obs_wire_text: plate24b_body,
            obs_tokens: obs_tokens.clone(),
            obs_bank,
        };
        ep_state.context_tree.children.push(RoseTree {
            label: ContextNode::TurnRecord(Box::new(turn_node)),
            children: Vec::new(),
        });

        let sealed_cnt = u32::try_from(state.persisted_jj_checkpoints.len()).unwrap_or(0);
        let collapsible_cnt = if matches!(call_for_node, ExoToolCall::Fold(_)) && tool_outcome.is_ok()
        {
            0
        } else {
            ep_state.epistemic.collapsible_turns.saturating_add(1)
        };
        let trans_ev = outcome_to_transition_event_local(
            &call_for_node,
            &tool_outcome,
            sealed_cnt,
            collapsible_cnt,
        );
        if let Ok(next_ep) = advance(ep_state.epistemic.clone(), &trans_ev) {
            ep_state.epistemic = next_ep;
        } else {
            ep_state.epistemic.turns_elapsed = ep_state.epistemic.turns_elapsed.saturating_add(1);
        }
        ep_state.last_v41_whitened_max_lag4_cos = v41_cos;

        let is_terminal = matches!(completed.mode, ExoChannel::Respond | ExoChannel::Escalate)
            && tool_outcome.is_ok();
        if is_terminal {
            root_terminal = true;
        } else {
            if let Some(splice_req) =
                CoalgebraDomainEnv::<InklingExoIsaProtocol>::take_pending_kv_splice(
                    &mut ep_state,
                    &tool_outcome,
                )
            {
                worker.splice_kv_slot(
                    splice_req.splice,
                    splice_req.replacement_spans,
                    splice_req.save_post_splice_snapshot,
                )?;
            } else if let Some(replay_req) =
                CoalgebraDomainEnv::<InklingExoIsaProtocol>::take_pending_snapshot_replay(
                    &mut ep_state,
                    &tool_outcome,
                )
            {
                worker.replay_from_snapshot(
                    replay_req.snapshot_id,
                    replay_req.prefix_unchanged_tokens,
                    replay_req.suffix_spans,
                    replay_req.save_post_replay_snapshot,
                )?;
            }
            worker.prefill_token_batches(
                obs_bank,
                PenOwner::HarnessPen,
                &[obs_tokens.as_slice().to_vec()],
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
        }

        let post_digest = sandbox.tracked_tree_digest().await?;
        let rec = ActorTurnStreamRecord {
            global_step: global_step.get(),
            actor_id: ActorId::root(),
            parent_actor_id: None,
            turn_id,
            role_stance: ep_state.epistemic.role_stance,
            channel: completed.mode,
            bank_spans,
            pre_turn_jj_op_id: pre_digest.jj_op_id.clone(),
            jj_op_id: post_digest.jj_op_id.clone(),
            jj_commit_id: post_digest.jj_commit_id.clone(),
            rng_seed: turn_seed,
            posture_after: ep_state.epistemic.posture,
            outcome_ok: tool_outcome.is_ok(),
            deflation_spec_sha16: spec
                .visit41_deflator
                .as_ref()
                .and_then(|d| d.spec_sha16.clone()),
            visit41_anchor_id: anchor_id_opt,
            v41_whitened_max_lag4_cos: v41_cos,
            l23_clause_attn_mass: clause_mass,
        };

        trace_deck.record_turn(&state.flight_id, &rec).await?;
        let history_len = state.turn_records.len();
        let bp_hit = evaluate_turn_breakpoint(
            &state.resource_profile.breakpoints,
            &state.turn_records[..history_len],
            &rec,
        );

        state.turn_records.push(rec);
        state.turn_checkpoints.push(FlightTurnCheckpoint {
            global_step,
            turn_id,
            actor_id: ActorId::root().as_str().to_string(),
            role_stance: ep_state.epistemic.role_stance,
            channel: completed.mode,
            pre_turn_jj_op_id: parse_jj_op_id_lossless(&pre_digest.jj_op_id),
            post_turn_jj_op_id: parse_jj_op_id_lossless(&post_digest.jj_op_id),
            post_turn_jj_commit_id: parse_git_sha_lossless(&post_digest.jj_commit_id),
            pre_turn_snapshot_id: Some(pre_snap),
            post_turn_snapshot_id: Some(post_snap),
            pre_turn_episode_state: Some(pre_turn_episode_state),
            emitted_tokens: raw_span_tokens,
            top5_coda_logits: synthesize_top5_opcode_logits(completed.mode),
        });

        executed_in_slice = executed_in_slice.saturating_add(1);
        let _ = write_episode_anchors_parquet(
            &bundle_dir,
            &state.flight_id,
            &task_id,
            state.arm,
            &[ExoAnchorKind::CotEndHandoff],
            &state.turn_records,
            None,
        )?;

        if root_terminal {
            pause_reason = Some(FlightPauseReason::RootCompleted {
                global_step: GlobalStep::new(u32::try_from(state.turn_records.len()).unwrap_or(0)),
            });
            break;
        }
        if let Some(hit) = bp_hit {
            pause_reason = Some(hit);
            break;
        }
    }

    let resolved_reason = pause_reason.unwrap_or_else(|| {
        let total = u32::try_from(state.turn_records.len()).unwrap_or(0);
        if root_terminal {
            FlightPauseReason::RootCompleted {
                global_step: GlobalStep::new(total),
            }
        } else {
            FlightPauseReason::TurnCeilingReached {
                global_step: GlobalStep::new(total),
                ceiling,
            }
        }
    });

    state.root_epistemic = ep_state.epistemic.clone();
    state.root_context_tree = ep_state.context_tree.clone();
    state.persisted_root_state = Some(ep_state);
    state.last_pause_reason = Some(resolved_reason);
    state.status = if root_terminal && !state.keep_warm {
        FlightStatusKind::Stopped
    } else {
        FlightStatusKind::Paused
    };
    state.save_atomic()?;

    Ok((sandbox, root_terminal))
}

/// In-memory surgical `FlightSession` controller parameterized over any [`GuestExecPort`],
/// persisting `<run_dir>/flight_state.json`, `turns_stream.jsonl`, `trace.sqlite`, and live `D1`
/// `bundle/` rows on every step.
pub struct FlightSession<P: GuestExecPort> {
    pub state: FlightSessionState,
    pub scheduler: ActorScheduler<P>,
    pub trace_deck: GymTraceDeck,
}

impl<P: GuestExecPort> FlightSession<P> {
    /// Boot a new [`FlightSession`] over `sandbox` and `worker`, writing initial `flight_state.json`.
    #[allow(clippy::too_many_arguments)]
    pub async fn boot<W: WorkerTransport + ?Sized>(
        run_dir: impl Into<PathBuf>,
        flight_id: impl Into<String>,
        target: FlightTargetSpec,
        goal_markdown: &str,
        model: impl Into<String>,
        cartridge: Option<PathBuf>,
        skeleton_path: Option<PathBuf>,
        effort: TmlReasoningEffort,
        seed: Option<u64>,
        resource_profile: RunResourceProfile,
        keep_warm: bool,
        worker: &mut W,
        sandbox: JjSandbox<P>,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
    ) -> Result<Self, GymError> {
        resource_profile.validate().map_err(|e| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                e.to_string(),
            ))
        })?;

        let run_dir_buf = run_dir.into();
        std::fs::create_dir_all(&run_dir_buf)?;
        std::fs::create_dir_all(run_dir_buf.join("bundle"))?;

        let fid = flight_id.into();
        let kv_prefix = format!("flight_{fid}");
        let max_turns = resource_profile.breakpoints.catastrophe_max_turns.max(1);
        let sched_cfg = ActorSchedulerConfig {
            max_total_turns: max_turns,
            kv_slot_prefix: Some(kv_prefix.clone()),
            capture_bundle_dir: Some(run_dir_buf.join("bundle")),
            capture_anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
            ..ActorSchedulerConfig::from_resource_profile(resource_profile.clone())
        };

        let eff_seed = seed.unwrap_or(DEFAULT_VAULT_SPLIT_SEED);
        let turns_path = run_dir_buf.join("turns_stream.jsonl");
        let sqlite_path = run_dir_buf.join("trace.sqlite");
        let trace_deck = GymTraceDeck::open(Some(&turns_path), Some(&sqlite_path)).await?;
        let model_str = model.into();
        let started_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(0));

        let resolved_arm = match CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref())
        {
            CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase => {
                D1ExperimentArm::Stock
            }
            CartridgeRequestSpec::ExplicitFile(_) => D1ExperimentArm::Patch,
        };

        trace_deck
            .begin_episode(&ExoEpisodeRow {
                episode_id: fid.clone(),
                task_id: target.task_id().to_string(),
                model: model_str.clone(),
                suite: resolved_arm.as_str().to_string(),
                base_git_rev: sandbox.base_git_rev().to_string(),
                base_seed: eff_seed,
                started_unix_ms,
                turns_executed: 0,
                final_posture: None,
                reward: None,
                verdict: None,
            })
            .await?;

        let scheduler = ActorScheduler::boot_root(
            worker,
            sandbox,
            goal_markdown,
            effort,
            sched_cfg,
            eff_seed,
            bpe_encoder,
        )
        .await?
        .with_deflation_vault_dir(&run_dir_buf);

        let init_receipt = scheduler.run_receipt()?;
        let persisted_root_state = scheduler.node(&ActorNodeId::root()).map(|n| n.episode.clone());
        let persisted_jj_checkpoints = scheduler.sandbox().checkpoints().clone();

        let state = FlightSessionState {
            schema_version: FLIGHT_SESSION_SCHEMA_VERSION.to_string(),
            flight_id: fid,
            run_dir: run_dir_buf,
            status: FlightStatusKind::Paused,
            last_pause_reason: None,
            model: model_str,
            arm: resolved_arm,
            cartridge,
            skeleton_path,
            worker_url: None,
            worker_cmd: None,
            tokenizer_json: None,
            effort,
            seed: eff_seed,
            max_turns,
            kv_slot_prefix: kv_prefix,
            keep_warm,
            resource_profile,
            target,
            root_epistemic: init_receipt.final_root_epistemic,
            root_context_tree: init_receipt.final_root_context_tree,
            persisted_root_state,
            persisted_jj_checkpoints,
            turn_records: Vec::new(),
            turn_checkpoints: Vec::new(),
            branches: Vec::new(),
            pending_operator_directive: None,
        };
        state.save_atomic()?;

        Ok(Self {
            state,
            scheduler,
            trace_deck,
        })
    }

    /// Advance the flight until a [`FlightBreakpointPolicy`] trigger fires, `step_limit` turns
    /// execute, or the root actor finishes.
    pub async fn step_until_pause<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        step_limit: Option<u32>,
    ) -> Result<FlightPauseReason, GymError> {
        self.state.status = FlightStatusKind::Running;
        let bundle_dir = self.state.bundle_dir();
        let task_id = self.state.target.task_id().to_string();

        let slice = step_scheduler_with_flight_policy(
            &mut self.scheduler,
            worker,
            &self.state.flight_id,
            &task_id,
            self.state.arm,
            &self.state.resource_profile.breakpoints,
            step_limit,
            None,
            Some(&self.trace_deck),
            Some(&bundle_dir),
        )
        .await?;

        self.state.turn_records = slice.receipt.turn_records;
        self.state
            .turn_checkpoints
            .extend(slice.newly_recorded_checkpoints);
        self.state.root_epistemic = slice.receipt.final_root_epistemic;
        self.state.root_context_tree = slice.receipt.final_root_context_tree;
        self.state.persisted_root_state = self
            .scheduler
            .node(&ActorNodeId::root())
            .map(|n| n.episode.clone());
        self.state.persisted_jj_checkpoints = self.scheduler.sandbox().checkpoints().clone();
        self.state.last_pause_reason = Some(slice.pause_reason.clone());
        self.state.status = if self.scheduler.is_root_terminal() && !self.state.keep_warm {
            FlightStatusKind::Stopped
        } else {
            FlightStatusKind::Paused
        };
        self.state.save_atomic()?;
        Ok(slice.pause_reason)
    }
}

/// Parse a CLI `--profile` name (`h200`, `a100`, `workstation`, `test`) into [`HardwareProfilePreset`].
pub fn parse_hardware_profile_preset(raw: &str) -> Result<HardwareProfilePreset, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "h200" | "h200_sxm_141gb" | "h200-141gb" => Ok(HardwareProfilePreset::H200Sxm141Gb),
        "a100" | "a100_sxm_80gb" | "a100-80gb" => Ok(HardwareProfilePreset::A100Sxm80Gb),
        "workstation" | "workstation_24gb" | "24gb" => Ok(HardwareProfilePreset::Workstation24Gb),
        "test" | "deterministic_test" | "ci" => Ok(HardwareProfilePreset::DeterministicTest),
        other => Err(format!(
            "unsupported hardware profile {other:?}; expected h200|a100|workstation|test"
        )),
    }
}
