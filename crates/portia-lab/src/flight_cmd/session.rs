//! Stateful `FlightSession` state machine (`<run_dir>/flight_state.json`) & shared turn-stepping
//! loop backing both `portia-lab flight` and `portia-lab gym` (`SingleTree`).

use super::breakpoints::{evaluate_turn_breakpoint, FlightPauseReason};
use crate::gym_cmd::{
    write_episode_anchors_parquet, DeepSweTaskSpec, ExoEpisodeRow, GymError, GymTraceDeck,
    DEFAULT_VAULT_SPLIT_SEED,
};
use crate::lab_cli::write_json_atomic_persist;
use portia_core::exo::{
    ExoAnchorKind, ExoChannel, FlightBreakpointPolicy, HardwareProfilePreset, KvSlotId,
    RunResourceProfile, SnapshotId, TmlReasoningEffort,
};
use portia_exo::scheduler::{
    ActorNodeId, ActorScheduler, ActorSchedulerConfig, ActorTurnStreamRecord, SchedulerRunReceipt,
};
use portia_exo::{
    ContextNode, ContextTree, ExoEpisodeState, ExoEpistemicState, ExoRoleStance, GuestExecPort,
    JjSandbox, PlainBpeEncoder, TurnId,
};
use portia_runtime::WorkerTransport;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const FLIGHT_SESSION_SCHEMA_VERSION: &str = "portia-flight-session-v1";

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
        base_git_rev: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        test_cmd: Option<String>,
    },
    DeepSweContainer {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        manifest_json: Option<PathBuf>,
        task: DeepSweTaskSpec,
        container_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deepswe_tasks_dir: Option<PathBuf>,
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
            Self::LocalWorkspace { base_git_rev, .. } => base_git_rev,
            Self::DeepSweContainer { task, .. } => {
                task.base_git_rev.as_deref().unwrap_or("")
            }
        }
    }
}

/// Per-turn surgical rollback & coda-logit checkpoint persisted inside [`FlightSessionState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightTurnCheckpoint {
    pub global_step: u32,
    pub turn_id: TurnId,
    pub actor_id: String,
    pub role_stance: ExoRoleStance,
    pub channel: ExoChannel,
    pub pre_turn_jj_op_id: String,
    pub post_turn_jj_op_id: String,
    pub post_turn_jj_commit_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_turn_snapshot_id: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_turn_episode_state: Option<ExoEpisodeState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub emitted_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top5_coda_logits: Vec<(String, f32)>,
}

/// Non-destructive child branch spawned by `portia-lab flight fork --at <tN>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightBranchRecord {
    pub branch_id: String,
    pub forked_at_turn: u32,
    pub restored_jj_op_id: String,
    pub child_kv_slot: String,
    pub branch_run_dir: PathBuf,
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

/// Result of stepping an [`ActorScheduler`] under a [`FlightBreakpointPolicy`].
#[derive(Debug, Clone)]
pub struct SteppedFlightSlice {
    pub receipt: SchedulerRunReceipt,
    pub pause_reason: FlightPauseReason,
    pub newly_recorded_checkpoints: Vec<FlightTurnCheckpoint>,
}

/// Single canonical turn-stepping loop shared by `FlightSession` and `portia-lab gym` (`SingleTree`):
/// steps `scheduler`, streams every turn immediately into `GymTraceDeck` (`turns_stream.jsonl` +
/// `trace.sqlite`) AND optional live `D1` `bundle_dir`, records surgical `FlightTurnCheckpoint`s,
/// and yields cleanly on the first tripped [`FlightBreakpointPolicy`] trigger or `step_limit`.
#[allow(clippy::too_many_arguments)]
pub async fn step_scheduler_with_flight_policy<P, W>(
    scheduler: &mut ActorScheduler<P>,
    worker: &mut W,
    episode_id: &str,
    task_id: &str,
    arm_label: &str,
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
                    global_step: scheduler.total_turns_executed(),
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

                // Extract per-turn snapshot & emitted tokens from actor's ContextTree when available:
                let actor_node_id = ActorNodeId(rec.actor_id.clone());
                let pre_snap = scheduler
                    .node(&actor_node_id)
                    .and_then(|n| {
                        n.episode.context_tree.children.iter().rev().find_map(|c| {
                            if let ContextNode::TurnRecord(tr) = &c.label {
                                (tr.turn_id == rec.turn_id).then(|| tr.pre_turn_snapshot.clone())?
                            } else {
                                None
                            }
                        })
                    })
                    .or_else(|| {
                        let slot = scheduler.config().resolve_actor_kv_slot(&actor_node_id);
                        Some(SnapshotId::new(format!("{slot}_pre_t{}", rec.turn_id.0)))
                    });

                let is_latest = idx + 1 == all_turns.len();
                checkpoints.push(FlightTurnCheckpoint {
                    global_step: rec.global_step,
                    turn_id: rec.turn_id,
                    actor_id: rec.actor_id.as_str().to_string(),
                    role_stance: rec.role_stance,
                    channel: rec.channel,
                    pre_turn_jj_op_id: rec.pre_turn_jj_op_id.clone(),
                    post_turn_jj_op_id: rec.jj_op_id.clone(),
                    post_turn_jj_commit_id: rec.jj_commit_id.clone(),
                    pre_turn_snapshot_id: pre_snap,
                    pre_turn_episode_state: is_latest
                        .then(|| snap_receipt.last_turn_pre_state.clone())
                        .flatten(),
                    emitted_tokens: if is_latest {
                        snap_receipt.last_turn_tokens.clone()
                    } else {
                        Vec::new()
                    },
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
                    arm_label,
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
                global_step: receipt.total_turns_executed,
            }
        } else {
            FlightPauseReason::TurnCeilingReached {
                global_step: receipt.total_turns_executed,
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
        resource_profile
            .validate()
            .map_err(|e| GymError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string())))?;

        let run_dir_buf = run_dir.into();
        std::fs::create_dir_all(&run_dir_buf)?;
        std::fs::create_dir_all(run_dir_buf.join("bundle"))?;

        let fid = flight_id.into();
        let kv_prefix = format!("flight_{fid}");
        let max_turns = resource_profile.breakpoints.catastrophe_max_turns.max(1);
        let sched_cfg = ActorSchedulerConfig {
            max_tree_depth: resource_profile.max_tree_depth,
            max_concurrent_gpu_slots: resource_profile.max_concurrent_gpu_slots,
            max_children_per_fork: resource_profile.max_children_per_fork,
            max_total_turns: max_turns,
            soft_fold_context_tokens: resource_profile.soft_fold_context_tokens,
            hard_fold_context_tokens: resource_profile.hard_fold_context_tokens,
            kv_slot_prefix: Some(kv_prefix.clone()),
            capture_bundle_dir: Some(run_dir_buf.join("bundle")),
            capture_anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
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
                suite: cartridge
                    .as_ref()
                    .and_then(|p| p.file_stem())
                    .and_then(|s| s.to_str())
                    .unwrap_or("flight")
                    .to_string(),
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
        let state = FlightSessionState {
            schema_version: FLIGHT_SESSION_SCHEMA_VERSION.to_string(),
            flight_id: fid,
            run_dir: run_dir_buf,
            status: FlightStatusKind::Paused,
            last_pause_reason: None,
            model: model_str,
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
        let arm_lbl = self
            .state
            .cartridge
            .as_deref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("stock")
            .to_string();
        let bundle_dir = self.state.bundle_dir();
        let task_id = self.state.target.task_id().to_string();

        let slice = step_scheduler_with_flight_policy(
            &mut self.scheduler,
            worker,
            &self.state.flight_id,
            &task_id,
            &arm_lbl,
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
