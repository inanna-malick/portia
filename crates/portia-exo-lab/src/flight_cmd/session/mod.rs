//! Stateful `FlightSession` state machine (`<run_dir>/flight_state.json`), disarmable RAII
//! [`ContainerDropGuard`], and shared turn-stepping / warm-resume loops backing both
//! `portia-lab flight` and `portia-lab gym` (`SingleTree`).

use super::breakpoints::{evaluate_turn_breakpoint, FlightPauseReason};
use crate::gym_cmd::{
    write_episode_anchors_parquet, DeepSweTaskSpec, ExoEpisodeRow, GymError, GymTraceDeck,
    SweepLeaseId, DEFAULT_VAULT_SPLIT_SEED,
};
use crate::lab_cli::write_json_atomic_persist;
use portia_core::coords::{ContainerId, GitCommitSha, GlobalStep, JjOpId};
use portia_core::exo::{
    CartridgeRequestSpec, D1ExperimentArm, ExoAnchorKind, ExoChannel, ExoRoleEnvelope,
    FlightBreakpointPolicy, FramedWireTokens, HardwareProfilePreset, KvSlotId, RunResourceProfile,
    SnapshotId, TmlReasoningEffort, WorkerEndpointSpec,
};
use portia_core::hylo::RoseTree;
use portia_core::machine::PrefillReply;
use portia_core::{
    CartridgeBank, CoreProtocolError, EpisodeObservation, KvPrefillDisposition, PenOwner,
    PrefillSegmentKind,
};
use portia_exo::sandbox::SealedCheckpoint;
use portia_exo::scheduler::{
    ActorNodeId, ActorScheduler, ActorSchedulerConfig, ActorTurnStreamRecord,
    PersistedSchedulerState, SchedulerRunReceipt,
};
use portia_exo::{
    advance, flatten_token_tape, normalize_exo_wire_body, outcome_to_transition_event,
    ContextNode, ContextTree, ExoEpisodeState, ExoEpistemicState,
    ExoRoleStance, ExoToolCall, GuestExecPort, JjSandbox, PlainBpeEncoder, TurnId,
};
use portia_runtime::{RecordedEffectReply, WorkerFatalError, WorkerTransport};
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

    /// A simple host-configured invocation may also be used verbatim as a Commit check.
    /// Compound shell scripts remain available to the separate flight verifier.
    fn verification_argv(&self) -> Option<portia_exo::NonEmptyVec<String>> {
        let command = self.test_cmd()?;
        if command.contains([
            '|', '&', ';', '<', '>', '$', '`', '\n', '*', '?', '[', ']', '(', ')', '#', '~',
        ]) {
            return None;
        }
        portia_exo::NonEmptyVec::try_new(shell_words::split(command).ok()?).ok()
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_scheduler_state: Option<PersistedSchedulerState>,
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
            if matches!(tr.call, Some(ExoToolCall::Commit(_))) && tr.outcome.is_ok() {
                sealed = sealed.saturating_add(1);
            }
            if matches!(tr.call, Some(ExoToolCall::Fold(_))) && tr.outcome.is_ok() {
                collapsible = 0;
            } else {
                collapsible = collapsible.saturating_add(1);
            }
            let ev = outcome_to_transition_event(tr.call.as_ref(), &tr.outcome, sealed, collapsible);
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
    step_scheduler_with_flight_policy_and_history(
        scheduler,
        worker,
        episode_id,
        task_id,
        arm,
        policy,
        step_limit,
        deadline,
        trace_deck,
        live_bundle_dir,
        &[],
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn step_scheduler_with_flight_policy_and_history<P, W>(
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
    prior_turn_history: &[ActorTurnStreamRecord],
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
                });

                if pause_reason.is_none() {
                    if prior_turn_history.is_empty() {
                        pause_reason = evaluate_turn_breakpoint(policy, &all_turns[..idx], rec);
                    } else {
                        let mut full_hist =
                            Vec::with_capacity(prior_turn_history.len() + idx);
                        full_hist.extend_from_slice(prior_turn_history);
                        full_hist.extend_from_slice(&all_turns[..idx]);
                        pause_reason = evaluate_turn_breakpoint(policy, &full_hist, rec);
                    }
                }
            }

            if let Some(b_dir) = live_bundle_dir {
                if prior_turn_history.is_empty() {
                    let _ = write_episode_anchors_parquet(
                        b_dir,
                        episode_id,
                        task_id,
                        arm,
                        &[ExoAnchorKind::CotEndHandoff],
                        scheduler.turn_records(),
                        None,
                    )?;
                } else {
                    let mut combined =
                        Vec::with_capacity(prior_turn_history.len() + all_turns.len());
                    combined.extend_from_slice(prior_turn_history);
                    combined.extend_from_slice(all_turns);
                    let _ = write_episode_anchors_parquet(
                        b_dir,
                        episode_id,
                        task_id,
                        arm,
                        &[ExoAnchorKind::CotEndHandoff],
                        &combined,
                        None,
                    )?;
                }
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

/// Warm non-destructive `flight resume` stepping directly via [`JjSandbox::restore_checkpoints`] +
/// [`ActorScheduler::resume_persisted_root`] + [`step_scheduler_with_flight_policy`] (`SingleTree`:
/// `0` synthetic `## Prior Flight Turns` prompt stuffing, stable `kv_slot_prefix`, continuous
/// `GlobalStep` & `TurnId`, and `100%` pre-resume `ContextTree` + `turn_records` preservation).
pub async fn resume_root_episode_slice<P, W>(
    state: &mut FlightSessionState,
    sandbox: JjSandbox<P>,
    worker: &mut W,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    step_limit: Option<u32>,
    warm_kv_already_live: bool,
) -> Result<(JjSandbox<P>, bool), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let mut session = FlightSession::resume(
        state.clone(),
        sandbox,
        worker,
        bpe_encoder,
        warm_kv_already_live,
    )
    .await?;
    session.step_until_pause(worker, step_limit).await?;
    let root_terminal = session.scheduler.is_root_terminal();
    *state = session.state;
    Ok((session.scheduler.into_sandbox(), root_terminal))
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
        Self::boot_with_arm(
            run_dir,
            flight_id,
            target,
            goal_markdown,
            model,
            cartridge,
            skeleton_path,
            effort,
            seed,
            resource_profile,
            keep_warm,
            None,
            worker,
            sandbox,
            bpe_encoder,
        )
        .await
    }

    /// Boot a new [`FlightSession`] with an optional explicit [`D1ExperimentArm`], enforcing
    /// arm-cartridge consistency from Turn 0 (`B9`) so SQLite `exo_episodes.suite`, `flight_state.json`,
    /// and `D1` `anchors.parquet` carry identical arm labels.
    #[allow(clippy::too_many_arguments)]
    pub async fn boot_with_arm<W: WorkerTransport + ?Sized>(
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
        explicit_arm: Option<D1ExperimentArm>,
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
    ) -> Result<Self, GymError> {
        resource_profile.validate().map_err(|e| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                e.to_string(),
            ))
        })?;

        let cart_spec = CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref());
        if explicit_arm == Some(D1ExperimentArm::Stock)
            && matches!(cart_spec, CartridgeRequestSpec::ExplicitFile(_))
        {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "conflicting flight arm: `--arm stock` cannot mount an explicit file cartridge (B9)",
            )));
        }
        let eff_cartridge = match (explicit_arm, &cart_spec) {
            (Some(D1ExperimentArm::Stock), CartridgeRequestSpec::AutoDefaultForModel) => {
                Some(PathBuf::from("none"))
            }
            _ => cartridge,
        };
        let resolved_arm = explicit_arm.unwrap_or(
            match CartridgeRequestSpec::from_optional_cli_path(eff_cartridge.as_deref()) {
                CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase => {
                    D1ExperimentArm::Stock
                }
                CartridgeRequestSpec::ExplicitFile(_) => D1ExperimentArm::Patch,
            },
        );

        let run_dir_buf = run_dir.into();
        std::fs::create_dir_all(&run_dir_buf)?;
        std::fs::create_dir_all(run_dir_buf.join("bundle"))?;

        sandbox.set_configured_verification_argv(target.verification_argv());
        let fid = flight_id.into();
        let kv_prefix = SweepLeaseId::from_seed_or_random(None).flight_slot_prefix();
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
        let persisted_scheduler_state = Some(scheduler.export_persisted_state());
        let persisted_jj_checkpoints = scheduler.sandbox().checkpoints().clone();

        let state = FlightSessionState {
            schema_version: FLIGHT_SESSION_SCHEMA_VERSION.to_string(),
            flight_id: fid,
            run_dir: run_dir_buf,
            status: FlightStatusKind::Paused,
            last_pause_reason: None,
            model: model_str,
            arm: resolved_arm,
            cartridge: eff_cartridge,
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
            persisted_scheduler_state,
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

    /// Rehydrate a [`FlightSession`] from persisted [`FlightSessionState`] via
    /// [`JjSandbox::restore_checkpoints`] + [`ActorScheduler::resume_persisted_root`].
    pub async fn resume<W: WorkerTransport + ?Sized>(
        mut state: FlightSessionState,
        mut sandbox: JjSandbox<P>,
        worker: &mut W,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
        warm_kv_already_live: bool,
    ) -> Result<Self, GymError> {
        state.resource_profile.validate().map_err(|e| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                e.to_string(),
            ))
        })?;
        std::fs::create_dir_all(&state.run_dir)?;
        std::fs::create_dir_all(state.bundle_dir())?;

        sandbox.set_configured_verification_argv(state.target.verification_argv());
        sandbox.restore_checkpoints(state.persisted_jj_checkpoints.clone());

        let mut ep_state = state.persisted_root_state.clone().unwrap_or_else(|| {
            let mut s =
                ExoEpisodeState::new(state.root_epistemic.clone(), state.root_context_tree.clone());
            s.effort = state.effort;
            s.apply_resource_profile(&state.resource_profile);
            s
        });
        ep_state.effort = state.effort;
        ep_state.apply_resource_profile(&state.resource_profile);

        // B7: Establish & cryptographically verify the live warm prefix BEFORE appending any
        // pending operator `--directive` so a missing or shortened `root_slot` (e.g. after a
        // historical `flight deflate`) never skips prior tokens or double-applies the directive!
        let root_slot = state.root_kv_slot();
        let mut slot_is_warm = warm_kv_already_live;
        if slot_is_warm {
            worker.select_kv_slot(root_slot.as_str());
            let pre_dir_toks = flatten_token_tape(&ep_state.context_tree).total_tokens;
            let raw_pre_dir_sha = portia_exo::compute_token_tape_prefix_sha256(
                &ep_state.context_tree,
                pre_dir_toks,
            );
            if let Some(post_snap) = state
                .turn_checkpoints
                .iter()
                .rev()
                .find(|c| c.actor_id == "root")
                .and_then(|c| c.post_turn_snapshot_id.clone())
            {
                match worker.replay_from_snapshot_with_sha(
                    post_snap,
                    pre_dir_toks,
                    Some(raw_pre_dir_sha),
                    Vec::new(),
                    None,
                ) {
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
            if slot_is_warm {
                let expected_resolved_sha = portia_exo::compute_resolved_token_tape_prefix_sha256(
                    &ep_state.context_tree,
                    &worker.bank_resolution_policy(),
                    pre_dir_toks,
                );
                match worker.clone_kv_slot_with_role(
                    root_slot.as_str(),
                    root_slot.as_str(),
                    None,
                    Vec::new(),
                ) {
                    Ok(probe)
                        if probe.existed
                            && probe.seq_len == pre_dir_toks
                            && probe.prefix_sha256.as_deref()
                                == Some(expected_resolved_sha.as_str()) => {}
                    Ok(_) | Err(_) => {
                        slot_is_warm = false;
                    }
                }
            }
        }

        // Inject optional operator `--directive` ONCE as a clean `<|message_user|>` `ContextNode::UserGoal`
        // (`0` synthetic `## Prior Flight Turns` prompt stuffing! `ActorScheduler::resume_persisted_*`
        // prefills the tail span once when `slot_is_warm`, or cold-replays the full tree once otherwise):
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
                let goal_node = RoseTree {
                    label: ContextNode::UserGoal {
                        wire_text: cleaned,
                        tokens: dir_tokens.clone(),
                        bank: dir_bank,
                        post_goal_snapshot: None,
                    },
                    children: Vec::new(),
                };
                ep_state.context_tree.children.push(goal_node.clone());
                if let Some(ref mut ps) = state.persisted_scheduler_state {
                    let root_id = ps.root_id.clone();
                    if let Some(root_pn) = ps.nodes.get_mut(&root_id) {
                        root_pn.episode.context_tree.children.push(goal_node.clone());
                        let has_turn_exec = root_pn
                            .replay_tape
                            .0
                            .iter()
                            .any(|e| matches!(e, RecordedEffectReply::ExecAction(_)));
                        if !has_turn_exec {
                            ps.initial_root_episode_state
                                .context_tree
                                .children
                                .push(goal_node);
                            if let Some(RecordedEffectReply::Prefill(first_pf)) =
                                root_pn.replay_tape.0.first_mut()
                            {
                                first_pf.token_ids.extend_from_slice(dir_tokens.as_slice());
                            } else {
                                root_pn.replay_tape.0.push(RecordedEffectReply::Prefill(
                                    PrefillReply {
                                        token_ids: dir_tokens.as_slice().to_vec(),
                                        ..PrefillReply::default()
                                    },
                                ));
                            }
                        } else {
                            if let Some(last_exec) = root_pn.replay_tape.0.iter_mut().rev().find_map(
                                |e| match e {
                                    RecordedEffectReply::ExecAction(ex) => Some(ex),
                                    _ => None,
                                },
                            ) {
                                last_exec.env_state.context_tree.children.push(goal_node);
                            }
                            if let Some(RecordedEffectReply::Prefill(tail_pf)) =
                                root_pn.replay_tape.0.last_mut()
                            {
                                tail_pf.token_ids.extend_from_slice(dir_tokens.as_slice());
                            }
                        }
                    }
                }
            }
        }

        let ceiling = state
            .max_turns
            .min(state.resource_profile.breakpoints.catastrophe_max_turns.max(1));
        let sched_cfg = ActorSchedulerConfig {
            max_total_turns: ceiling,
            kv_slot_prefix: Some(state.kv_slot_prefix.clone()),
            capture_bundle_dir: Some(state.bundle_dir()),
            capture_anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
            ..ActorSchedulerConfig::from_resource_profile(state.resource_profile.clone())
        };
        let prior_turns_executed = u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX);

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
                turns_executed: prior_turns_executed,
                final_posture: None,
                reward: None,
                verdict: None,
            })
            .await?;

        let scheduler = if let Some(mut persisted_tree) = state.persisted_scheduler_state.take() {
            persisted_tree.total_turns_executed = persisted_tree
                .total_turns_executed
                .max(prior_turns_executed);
            if let Some(root_pn) = persisted_tree.nodes.get_mut(&persisted_tree.root_id) {
                root_pn.episode.effort = state.effort;
            }
            ActorScheduler::resume_persisted_tree(
                worker,
                sandbox,
                persisted_tree,
                sched_cfg,
                state.seed,
                bpe_encoder,
                slot_is_warm,
            )
            .await?
            .with_deflation_vault_dir(&state.run_dir)
        } else {
            ActorScheduler::resume_persisted_root(
                worker,
                sandbox,
                ep_state,
                prior_turns_executed,
                sched_cfg,
                state.seed,
                bpe_encoder,
                slot_is_warm,
            )
            .await?
            .with_deflation_vault_dir(&state.run_dir)
        };

        if let Some(root_node) = scheduler.node(&ActorNodeId::root()) {
            state.root_epistemic = root_node.episode.epistemic.clone();
            state.root_context_tree = root_node.episode.context_tree.clone();
            state.persisted_root_state = Some(root_node.episode.clone());
        }
        state.persisted_scheduler_state = Some(scheduler.export_persisted_state());
        state.persisted_jj_checkpoints = scheduler.sandbox().checkpoints().clone();
        state.status = FlightStatusKind::Paused;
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
        let prev_sched_turns = self.scheduler.turn_records().len();
        let pre_scheduler_history_len = self
            .state
            .turn_records
            .len()
            .saturating_sub(prev_sched_turns);
        let prior_history: Vec<ActorTurnStreamRecord> =
            self.state.turn_records[..pre_scheduler_history_len].to_vec();

        let slice = step_scheduler_with_flight_policy_and_history(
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
            &prior_history,
        )
        .await?;

        if slice.receipt.turn_records.len() > prev_sched_turns {
            self.state
                .turn_records
                .extend_from_slice(&slice.receipt.turn_records[prev_sched_turns..]);
        }
        self.state
            .turn_checkpoints
            .extend(slice.newly_recorded_checkpoints);
        self.state.root_epistemic = slice.receipt.final_root_epistemic;
        self.state.root_context_tree = slice.receipt.final_root_context_tree;
        self.state.persisted_root_state = self
            .scheduler
            .node(&ActorNodeId::root())
            .map(|n| n.episode.clone());
        self.state.persisted_scheduler_state = Some(self.scheduler.export_persisted_state());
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
