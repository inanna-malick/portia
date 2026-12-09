//! Stateful `FlightSession` state machine (`<run_dir>/flight_state.json`), disarmable RAII
//! [`ContainerDropGuard`], and shared turn-stepping / warm-resume loops backing both
//! `portia-lab flight` and `portia-lab gym` (`SingleTree`).

use super::breakpoints::{evaluate_turn_breakpoint, FlightPauseReason};
use crate::gym_cmd::{
    write_episode_anchors_parquet, DeepSweTaskSpec, ExoEpisodeRow, GymError, GymTraceDeck,
    RecordedVcsCoordinate, SweepLeaseId, DEFAULT_VAULT_SPLIT_SEED,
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
use portia_core::{CartridgeBank, CoreProtocolError, EpisodeObservation, PrefillSegmentKind};
use portia_exo::sandbox::SealedCheckpoint;
use portia_exo::scheduler::{
    ActorNodeId, ActorScheduler, ActorSchedulerConfig, ActorTurnStreamRecord,
    PersistedSchedulerState, SchedulerRunReceipt,
};
use portia_exo::{
    advance, flatten_token_tape, normalize_exo_wire_body, outcome_to_transition_event, ContextNode,
    ContextTree, ExoEpisodeState, ExoEpistemicState, ExoRoleStance, ExoToolCall, GuestExecPort,
    JjSandbox, PlainBpeEncoder, TurnId,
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
    #[serde(default)]
    pub turn_origin: portia_core::exo::ExoTurnOrigin,
    #[serde(default)]
    pub pre_turn_jj_op_id: RecordedVcsCoordinate<JjOpId>,
    #[serde(default)]
    pub post_turn_jj_op_id: RecordedVcsCoordinate<JjOpId>,
    #[serde(default)]
    pub post_turn_jj_commit_id: RecordedVcsCoordinate<GitCommitSha>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_turn_snapshot_id: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_turn_snapshot_id: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_turn_episode_state: Option<ExoEpisodeState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub emitted_tokens: Vec<u32>,
    /// Hash of the compact JSON token-ID array preceding this turn on its actor's slot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_token_ids_sha256: Option<String>,
}

/// Non-destructive child branch spawned by `portia-lab flight fork --at <selector>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightBranchRecord {
    pub branch_id: String,
    #[serde(alias = "forked_at_step")]
    pub forked_at_turn: GlobalStep,
    #[serde(default)]
    pub restored_jj_op_id: RecordedVcsCoordinate<JjOpId>,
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
    #[serde(default, deserialize_with = "CartridgeRequestSpec::deserialize_persisted")]
    pub cartridge: CartridgeRequestSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_cmd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_json: Option<PathBuf>,
    #[serde(flatten, with = "portia_core::exo::lab_bridge::optional_capture_source")]
    pub cartridge_source: Option<portia_core::exo::lab_bridge::CaptureCartridgeSource>,
    pub effort: TmlReasoningEffort,
    #[serde(default)]
    pub wire_profile: portia_core::exo::ExoWireProfile,
    #[serde(default)]
    pub sampling: portia_core::ExoSamplingParams,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aborted_attempts: Vec<portia_exo::scheduler::AbortedActorTurn>,
    #[serde(default)]
    pub turn_checkpoints: Vec<FlightTurnCheckpoint>,
    #[serde(default)]
    pub branches: Vec<FlightBranchRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_operator_directive: Option<String>,
}

impl FlightSessionState {
    pub(crate) fn start_cartridge(arm: Option<D1ExperimentArm>, request: CartridgeRequestSpec) -> Result<CartridgeRequestSpec, GymError> {
        match (arm, request) {
            (Some(D1ExperimentArm::Stock), CartridgeRequestSpec::ExplicitFile(_)) => Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "conflicting flight arm: `--arm stock` cannot mount an explicit file cartridge (B9)",
            ))),
            (Some(D1ExperimentArm::Stock), _) => Ok(CartridgeRequestSpec::UnpatchedBase),
            (_, request) => Ok(request),
        }
    }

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
    pub fn specimen_jar_dir(&self) -> PathBuf {
        self.run_dir.join("specimen_jar")
    }

    pub fn worker_endpoint_spec(&self) -> Result<WorkerEndpointSpec, CoreProtocolError> {
        WorkerEndpointSpec::try_from_cli(self.worker_url.as_deref(), self.worker_cmd.as_deref())
    }

    pub(crate) fn pre_turn_coordinate(
        &self,
        rec: &ActorTurnStreamRecord,
    ) -> RecordedVcsCoordinate<JjOpId> {
        if rec.pre_turn_jj_op_id.is_empty() {
            if let Some(checkpoint) = self.turn_checkpoints.iter().find(|c| {
                c.global_step.get() == rec.global_step
                    && c.turn_id == rec.turn_id
                    && c.actor_id == rec.actor_id.as_str()
            }) {
                return checkpoint.pre_turn_jj_op_id.clone();
            }
        }
        RecordedVcsCoordinate::from_raw(&rec.pre_turn_jj_op_id)
    }

    pub fn load(run_dir: &Path) -> Result<Self, GymError> {
        let path = Self::state_json_path(run_dir);
        let raw = std::fs::read_to_string(&path)?;
        let mut parsed: Self = serde_json::from_str(&raw)?;
        let records: BTreeMap<_, _> = parsed
            .turn_records
            .iter()
            .map(|r| (r.global_step, r))
            .collect();
        for checkpoint in &mut parsed.turn_checkpoints {
            if let Some(r) = records.get(&checkpoint.global_step.get()) {
                if r.actor_id.as_str() == checkpoint.actor_id && r.turn_id == checkpoint.turn_id {
                    checkpoint
                        .pre_turn_jj_op_id
                        .recover_from_trace(&r.pre_turn_jj_op_id);
                    checkpoint
                        .post_turn_jj_op_id
                        .recover_from_trace(&r.jj_op_id);
                    checkpoint
                        .post_turn_jj_commit_id
                        .recover_from_trace(&r.jj_commit_id);
                }
            }
        }
        parsed.run_dir = run_dir.to_path_buf();
        Ok(parsed)
    }

    fn scheduler_config(&self) -> ActorSchedulerConfig {
        ActorSchedulerConfig {
            max_total_turns: self.max_turns.min(self.resource_profile.breakpoints.catastrophe_max_turns.max(1)),
            wire_profile: self.wire_profile,
            sampling: self.sampling.clone(),
            kv_slot_prefix: Some(self.kv_slot_prefix.clone()),
            capture_bundle_dir: Some(self.bundle_dir()),
            capture_anchor_kinds: self.wire_profile.default_capture_anchor_kinds().to_vec(),
            ..ActorSchedulerConfig::from_resource_profile(self.resource_profile.clone())
        }
    }

    pub(crate) fn root_episode_with_tree(&self, tree: ContextTree) -> ExoEpisodeState {
        let mut episode = ExoEpisodeState::new(self.root_epistemic.clone(), tree);
        episode.effort = self.effort;
        self.scheduler_config().configure_actor(&mut episode, &portia_exo::ActorId::root(), self.seed);
        episode
    }

    pub fn save_atomic(&self) -> Result<(), GymError> {
        std::fs::create_dir_all(&self.run_dir)?;
        let path = Self::state_json_path(&self.run_dir);
        write_json_atomic_persist(&path, self)
            .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))
    }

    #[must_use]
    pub fn root_kv_slot(&self) -> KvSlotId {
        self.scheduler_config()
        .resolve_actor_kv_slot(&ActorNodeId::root())
    }

    /// Resolve the next runnable actor (or an explicit `target_actor`) and its configured
    /// [`ExoEpisodeState`] + [`KvSlotId`] without mutating session state.
    pub(crate) fn resolve_runnable_actor_episode(
        &self,
        target_actor: Option<&portia_exo::ActorId>,
    ) -> Result<(ActorNodeId, ExoEpisodeState, KvSlotId), GymError> {
        if self.status == FlightStatusKind::Stopped {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("flight {} is already stopped", self.flight_id),
            )));
        }
        if !self.aborted_attempts.is_empty() {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "budget-aborted flight has no resumable current turn",
            )));
        }
        let sched_cfg = self.scheduler_config();
        if let Some(ref tree) = self.persisted_scheduler_state {
            let mut statuses: BTreeMap<ActorNodeId, portia_exo::ActorRunStatus> = tree
                .nodes
                .iter()
                .map(|(id, pn)| {
                    let st = if pn.status == portia_exo::ActorRunStatus::WaitingForChildren
                        && !pn.inbound_mailbox.is_empty()
                    {
                        portia_exo::ActorRunStatus::Runnable
                    } else {
                        pn.status.clone()
                    };
                    (id.clone(), st)
                })
                .collect();

            let resolved_id = match target_actor {
                Some(explicit) => {
                    let nid = ActorNodeId(explicit.clone());
                    let Some(st) = statuses.remove(&nid) else {
                        return Err(portia_exo::SchedulerError::UnknownActor { actor: nid }.into());
                    };
                    if st != portia_exo::ActorRunStatus::Runnable {
                        return Err(
                            portia_exo::SchedulerError::ActorNotRunnableForInjection {
                                actor: nid,
                                status: Box::new(st),
                            }
                            .into(),
                        );
                    }
                    nid
                }
                None => {
                    let mut chosen: Option<ActorNodeId> = None;
                    for id in &tree.spawn_order {
                        let Some(pn) = tree.nodes.get(id) else {
                            continue;
                        };
                        if statuses.get(id) != Some(&portia_exo::ActorRunStatus::Runnable) {
                            continue;
                        }
                        let has_susp = pn.active_children.iter().any(|cid| {
                            statuses.get(cid)
                                == Some(&portia_exo::ActorRunStatus::SuspendedOnParent)
                        });
                        if !pn.active_children.is_empty()
                            || !pn.inbound_mailbox.is_empty()
                            || has_susp
                        {
                            chosen = Some(id.clone());
                            break;
                        }
                    }
                    if chosen.is_none() {
                        chosen = tree
                            .nodes
                            .values()
                            .filter(|pn| {
                                statuses.get(&pn.id)
                                    == Some(&portia_exo::ActorRunStatus::Runnable)
                            })
                            .max_by(|a, b| a.depth.cmp(&b.depth).then_with(|| b.id.cmp(&a.id)))
                            .map(|pn| pn.id.clone());
                    }
                    chosen.ok_or(portia_exo::SchedulerError::NoRunnableActorForInjection)?
                }
            };
            let pn = tree
                .nodes
                .get(&resolved_id)
                .ok_or_else(|| portia_exo::SchedulerError::UnknownActor {
                    actor: resolved_id.clone(),
                })?;
            let mut ep = pn.episode.clone();
            sched_cfg.configure_actor(&mut ep, resolved_id.actor_id(), self.seed);
            let slot = sched_cfg.resolve_actor_kv_slot(&resolved_id);
            return Ok((resolved_id, ep, slot));
        }

        let root_id = ActorNodeId::root();
        if let Some(explicit) = target_actor {
            if explicit != root_id.actor_id() {
                return Err(portia_exo::SchedulerError::UnknownActor {
                    actor: ActorNodeId(explicit.clone()),
                }
                .into());
            }
        }
        let mut ep = self
            .persisted_root_state
            .clone()
            .unwrap_or_else(|| self.root_episode_with_tree(self.root_context_tree.clone()));
        sched_cfg.configure_actor(&mut ep, root_id.actor_id(), self.seed);
        let slot = sched_cfg.resolve_actor_kv_slot(&root_id);
        Ok((root_id, ep, slot))
    }

    /// Boundary preflight validating `mode` (`SeededThink` vs `GuidedReplay`) against the target
    /// actor's persisted [`ExoEpisodeState`] (`legal_channels`, `ExoWireProfile` codec/grammar,
    /// `MarkdownDoc::GENERATION_LARK`, and active thinking budget) *before* connecting a worker
    /// or opening a workspace sandbox.
    pub fn preflight_guided_turn(
        &self,
        target_actor: Option<&portia_exo::ActorId>,
        mode: &portia_core::exo::ExoGuidedTurnMode,
        bpe_encoder: &dyn PlainBpeEncoder,
    ) -> Result<(ActorNodeId, portia_exo::VerifiedExoTurnActuation), GymError> {
        let (resolved_id, ep, _slot) = self.resolve_runnable_actor_episode(target_actor)?;
        let verified =
            portia_exo::VerifiedExoTurnActuation::verify(mode.clone(), &ep, bpe_encoder)
                .map_err(portia_exo::SchedulerError::from)?;
        Ok((resolved_id, verified))
    }
}

mod specimen_jar;
pub(crate) use specimen_jar::format_utc_rfc3339;
pub use specimen_jar::{
    write_pre_hint_specimen_bookmark, FlightInstructorInterventionMeta, FlightPreHintCursor,
    FlightPreHintDiffSummary, FlightPreHintSpecimen, FLIGHT_PRE_HINT_SPECIMEN_SCHEMA_VERSION,
    MAX_PRE_HINT_SPECIMEN_BYTES,
};
mod stepping;
use stepping::{execute_flight_slice, step_scheduler_with_flight_policy_and_history};
pub use stepping::{
    inject_episode_turn, prefill_context_tree_spans, resume_root_episode_slice,
    step_scheduler_with_flight_policy, SteppedFlightSlice,
};
mod lifecycle;
pub use lifecycle::{
    parse_hardware_profile_preset, FlightLockGuard, FlightSession, FLIGHT_LOCK_FILENAME,
};
