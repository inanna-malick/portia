//! `portia-lab gym` — Pure-Rust `DeepSWE v1.1` Containerized `Exo` Benchmark Runner (`ADR-04`).

pub mod error;
pub mod finalizer;
pub mod forensics;
pub mod manifest;
pub mod partition;
pub mod trace_deck;
pub mod verifier;

pub use error::{GymError, GymFinalizerError, GymManifestError, GymVerifierError};
pub use finalizer::{
    archive_local_jj_replay, restore_jj_replay_archive, FinalizedPatchReceipt, GymEpisodeFinalizer,
    JJ_REPLAY_ARCHIVE_FILENAME,
};
pub use forensics::{build_gym_forensic_packet, GymEpisodeForensicPacket};
pub use manifest::{
    compute_dev_split_sha256, compute_tests_dir_sha16, import_deepswe_manifest,
    load_gym_manifest_json, DeepSweTaskManifest, DeepSweTaskSpec, GymSuiteFilter,
    CANARY_5_TASK_IDS, DEEPSWE_MANIFEST_SCHEMA_VERSION, FROZEN_DEEPSWE_DEV30_SHA256,
};
pub use partition::{
    canonical_deepswe_113_vault, classify_repo_ecosystem, extract_repo_slug,
    partition_tasks_leave_repo_out, rewrite_prompt_git_to_jj, RepoDisjointVaultPartition,
    RepoEcosystem, ALL_DEEPSWE_113_TASK_IDS, DEFAULT_VAULT_SPLIT_SEED, EXO_JJ_WORKSPACE_GUIDANCE,
    LEAVE_REPO_OUT_FOLD_COUNT,
};
pub use trace_deck::{
    append_orthonormal_visit41_direction, append_orthonormal_visit41_direction_whitened,
    bisect_jj_milestones, build_deflation_wire_spec_safetensors, compute_k_div_first_diff,
    detect_turn_first_unforced_locus, extract_jj_milestones_from_turns,
    mine_visit41_siblings_at_turn, mine_visit41_siblings_at_turn_with_options,
    mine_visit41_siblings_at_turn_with_vault, persist_deflation_basis_safetensors,
    read_deflation_basis_safetensors, visit41_site_coord, ExoEpisodeRow, GymTraceDeck,
    JjBisectOutcome, JjMilestoneNode, MinedSiblingRollout, SiblingMiningReceipt,
    Visit41WhiteningSpec,
};
pub use verifier::{
    ensure_cached_verifier_image, extract_ctrf_failed_tests, parse_verifier_reward_strict,
    run_separate_verifier_container, CtrfFailedTest, GymVerifierReceipt, GymVerifierVerdict,
};

use crate::worker_pool::{
    prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl,
};
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_compiler::numerics::hf_cache::find_latest_hf_snapshot;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    ExoChannel, ExoForkKind, ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, SnapshotId,
    DEFAULT_EXO_KERNEL_CARD, DEFAULT_EXO_MAX_TURN_TOKENS, EXO_TOOL_DECLARE_XML,
};
use portia_core::hylo::{CollapsibleExt, RoseFrame, RoseTree};
use portia_core::machine::PrefillDemand;
use portia_core::relay::protocol::{ExoIsaTurnAction, InklingExoIsaProtocol};
use portia_core::relay::{CompletedRelayTurn, RelayPhase};
use portia_core::{
    CartridgeBank, ExoRoleStance, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner,
    PrefillSegmentKind, TmlReasoningEffort,
};
use portia_exo::sandbox::execute_exo_tool_call;
use portia_exo::scheduler::{
    ActorNodeId, ActorScheduler, ActorSchedulerConfig, ActorTurnStreamRecord, SchedulerRunReceipt,
};
use portia_exo::{
    advance, evaluate_fold_program, flatten_token_tape, parse_channel_payload, parse_fold_program,
    resolve_tokenizer_json_for_model, ActorId, BashRequest, CommitRequest, ContainerGuestClient,
    ContextNode, ContextTree, EditRequest, EscalateRequest, ExoEpisodeState, ExoEpistemicState,
    ExoToolCall, ExoToolOutcome, ExoTransitionEvent, FileSpanExcerpt, FoldExpr, FoldRequest,
    FoldStmt, ForkBootMode, ForkRequest, GuestExecPort, GuestOp, GuestOpReply, HfPlainBpeEncoder,
    JjSandbox, LineSpanSpec, ModelVisibleToolError, MsgParentRequest, MsgSubagentRequest,
    NonEmptyVec, OwnedPathSet, PlainBpeEncoder, PythonRequest, ReadRequest, RespondRequest,
    RewindRequest, RgRequest, SingleFileEdit, SubtaskSpec, TurnId, TurnRecordNode, WorkspaceLease,
    WorkspaceRelPath, WorktreePosture, DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
};
use portia_runtime::{
    resolve_default_cartridge_label_for_model, spawn_configured_worker, EpisodeConfig,
    ExecActionDemand, RuntimeError, SessionResetPolicy, StdioQwenWorkerClient, WorkerTransport,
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

const fn default_gym_seed() -> u64 {
    DEFAULT_VAULT_SPLIT_SEED
}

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
    #[serde(default)]
    pub unseal_blind_83: bool,
    #[serde(default)]
    pub turns_stream_jsonl: Option<PathBuf>,
    #[serde(default)]
    pub sqlite_trace_db: Option<PathBuf>,
    #[serde(default)]
    pub mine_siblings_k: usize,
    #[serde(default = "default_gym_seed")]
    pub seed: u64,
}

impl Default for GymRunConfig {
    fn default() -> Self {
        Self {
            manifest_json: None,
            import_from_deepswe: None,
            deepswe_split_json: None,
            suite: GymSuiteFilter::Canary5,
            model: "thinkingmachines/Inkling-2-Mini".to_string(),
            cartridge: None,
            worker_cmd: None,
            effort: TmlReasoningEffort::XHigh099,
            max_turns: 40,
            jobs: 1,
            out_json: None,
            failures_jsonl: None,
            trace_jsonl: None,
            visit48_sidecar_dir: None,
            unseal_blind_83: false,
            turns_stream_jsonl: None,
            sqlite_trace_db: None,
            mine_siblings_k: 0,
            seed: DEFAULT_VAULT_SPLIT_SEED,
        }
    }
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

/// Resolve `tokenizer.json` for `model` from a local file/checkpoint directory or HuggingFace Hub
/// cache and load [`HfPlainBpeEncoder`], failing closed with [`GymError::TokenizerResolution`] if
/// `tokenizer.json` cannot be found or parsed.
pub fn resolve_plain_bpe_encoder_for_model(
    model: &str,
) -> Result<(Arc<dyn PlainBpeEncoder>, PathBuf), GymError> {
    let tok_path = resolve_tokenizer_json_for_model(model)
        .or_else(|| find_latest_hf_snapshot(model).map(|dir| dir.join("tokenizer.json")))
        .filter(|p| p.is_file())
        .ok_or_else(|| GymError::TokenizerResolution {
            model: model.to_string(),
            detail: "no tokenizer.json found in local path or HuggingFace Hub cache".to_string(),
        })?;
    let encoder =
        HfPlainBpeEncoder::from_file(&tok_path).map_err(|err| GymError::TokenizerResolution {
            model: model.to_string(),
            detail: err.to_string(),
        })?;
    Ok((Arc::new(encoder), tok_path))
}

fn encode_plain_gym(
    bpe_encoder: &dyn PlainBpeEncoder,
    text: &str,
) -> Result<PlainBpeTokens, GymError> {
    bpe_encoder.encode_plain(text).map_err(|err| {
        GymError::ExoHarness(portia_exo::HarnessInternalError::Tokenizer {
            detail: err.to_string(),
        })
    })
}

fn encode_plain_runtime(
    bpe_encoder: &dyn PlainBpeEncoder,
    text: &str,
) -> Result<PlainBpeTokens, RuntimeError> {
    bpe_encoder.encode_plain(text).map_err(|err| {
        RuntimeError::DomainEnv(Box::new(portia_exo::HarnessInternalError::Tokenizer {
            detail: err.to_string(),
        }))
    })
}

/// Default per-turn Inkling `Exo` token budget (`16,384` thinking + `4,096` payload + `64` framing margin = `20,544`).
pub const DEFAULT_EXO_MAX_TOKENS_PER_TURN: usize =
    DEFAULT_EXO_MAX_TURN_TOKENS + DEFAULT_MAX_TOOL_PAYLOAD_TOKENS + 64;

/// Construct the canonical [`EpisodeConfig`] for an Inkling `Exo` session (`20,544` tokens/turn).
#[must_use]
pub fn default_exo_episode_config(max_turns: usize) -> EpisodeConfig {
    EpisodeConfig {
        max_turns: max_turns.max(1),
        max_tokens_per_turn: DEFAULT_EXO_MAX_TOKENS_PER_TURN,
        reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
        ..EpisodeConfig::default()
    }
}

/// Neutralize literal `"<|"` sequences inside untrusted task markdown so repo instructions
/// mentioning `tml_v0` control tags never spoof wire delimiters during text prefill (`ADR-12`).
#[must_use]
pub fn sanitize_task_instruction_wire_text(raw: &str) -> String {
    portia_exo::normalize_exo_wire_body(raw)
}

/// Construct the canonical initial [`ExoEpisodeState`] (`Byte0System` + `UserGoal` with
/// `rewrite_prompt_git_to_jj` applied, anchored to `"pre_t0"` saved by Turn 0's `GenerateSpan`)
/// and Byte-0 [`PrefillDemand`] for a `DeepSWE` task using `bpe_encoder`.
pub fn build_initial_exo_episode_state(
    task: &DeepSweTaskSpec,
    effort: TmlReasoningEffort,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<(ExoEpisodeState, PrefillDemand), GymError> {
    let jj_instruction = rewrite_prompt_git_to_jj(&task.instruction_markdown);
    let safe_instruction = sanitize_task_instruction_wire_text(&jj_instruction);
    let effort_wire = ExoEpisodeState::format_effort_system_wire(effort);
    let sys_wire = format!("{EXO_TOOL_DECLARE_XML}\n{DEFAULT_EXO_KERNEL_CARD}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(
        &encode_plain_gym(bpe_encoder, "tool_declare")?,
        &encode_plain_gym(bpe_encoder, EXO_TOOL_DECLARE_XML)?,
    )
    .concat_framed(&FramedWireTokens::frame_exo_role_obs(
        ExoRoleEnvelope::System,
        &encode_plain_gym(bpe_encoder, "exo_kernel")?,
        &encode_plain_gym(bpe_encoder, DEFAULT_EXO_KERNEL_CARD)?,
    ))
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_gym(bpe_encoder, &ExoEpisodeState::effort_system_body(effort))?,
    ));
    let goal_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::User,
        &encode_plain_gym(bpe_encoder, &safe_instruction)?,
    );

    let goal_body_offset = sys_tokens.len() + 2;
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
                    wire_text: safe_instruction.clone(),
                    tokens: goal_tokens,
                    bank: CartridgeBank::Base,
                    // Anchored to `"pre_t0"` (saved on the worker by Turn 0's `GenerateSpan`
                    // before `Fold`/`Rewind` can ever unseal) so pruning Turn 0 still retains
                    // the exact post-goal KV rollback snapshot.
                    post_goal_snapshot: Some(SnapshotId::new("pre_t0")),
                },
                children: Vec::new(),
            },
        ],
    };

    let mut env_state = ExoEpisodeState::new(ExoEpistemicState::default(), context_tree);
    env_state.effort = effort;
    env_state.clause_token_spans =
        portia_exo::extract_clause_token_spans(goal_body_offset, &safe_instruction, bpe_encoder);

    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         <|message_user|><|content_text|>{safe_instruction}<|end_message|>"
    );
    let prefill = PrefillDemand {
        requested_bank: CartridgeBank::Base,
        resolved_bank: CartridgeBank::Base,
        pen: PenOwner::HarnessPen,
        chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(initial_wire),
        token_batches: Vec::new(),
        kv_disposition: KvPrefillDisposition::ResetSessionKv,
    };
    Ok((env_state, prefill))
}

/// Count collapsible live [`ContextNode::TurnRecord`] nodes inside `tree` (excluding
/// `Byte0System`, `UserGoal`, `FoldedSection`, and `PinnedFileExcerpt` nodes so `Fold` seals
/// cleanly when `0` collapsible turns remain).
#[must_use]
pub fn count_collapsible_turn_records(tree: &ContextTree) -> u32 {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let own = u32::from(matches!(label, ContextNode::TurnRecord(_)));
        children.into_iter().fold(own, u32::saturating_add)
    })
}

fn outcome_to_transition_event(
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

fn placeholder_call_for_failed_decode(channel: ExoChannel, raw_payload: &str) -> ExoToolCall {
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

/// Strictly grade a `t - 1` counterfactual sibling turn as `passed` ONLY when it executes a
/// verification-bearing opcode (`Commit`, `Bash`, `Python`, `Rewind`, or `Respond` — NEVER a plain
/// `Read`, `Rg`, `Edit`, or `Fold`) and transitions `pre_epistemic` to
/// [`WorktreePosture::VerifiedDiff`] on a non-empty tracked diff (`Spec 02 §3.2`).
#[must_use]
pub fn is_verified_nonempty_diff_sibling_outcome(
    pre_epistemic: &ExoEpistemicState,
    call: Option<&ExoToolCall>,
    outcome: Option<&ExoToolOutcome>,
) -> bool {
    let (Some(call_val), Some(out_val)) = (call, outcome) else {
        return false;
    };
    if !matches!(
        call_val,
        ExoToolCall::Commit(_)
            | ExoToolCall::Bash(_)
            | ExoToolCall::Python(_)
            | ExoToolCall::Rewind(_)
            | ExoToolCall::Respond(_)
    ) {
        return false;
    }
    let ExoToolOutcome::Ok {
        tracked_diff_nonempty_vs_base: true,
        ..
    } = out_val
    else {
        return false;
    };
    let eff_sealed = if matches!(call_val, ExoToolCall::Commit(_)) {
        pre_epistemic
            .sealed_checkpoints_available
            .saturating_add(1)
            .max(1)
    } else {
        pre_epistemic.sealed_checkpoints_available
    };
    let event = outcome_to_transition_event(
        call_val,
        out_val,
        eff_sealed,
        pre_epistemic.collapsible_turns,
    );
    advance(pre_epistemic.clone(), &event)
        .is_ok_and(|next| next.posture == WorktreePosture::VerifiedDiff)
}

fn fallback_frame_completed_action(
    completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<FramedWireTokens, RuntimeError> {
    let ExoIsaTurnAction {
        channel,
        raw_payload,
        ..
    } = &completed.action;
    Ok(FramedWireTokens::frame_exo_channel_invoke(
        true,
        *channel,
        &encode_plain_runtime(bpe_encoder, raw_payload)?,
    )
    .seal_end_sampling())
}

fn build_turn_record_node(
    turn_id: TurnId,
    pre_turn_snapshot: Option<SnapshotId>,
    demand: &ExecActionDemand<InklingExoIsaProtocol>,
    call: ExoToolCall,
    outcome: ExoToolOutcome,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<TurnRecordNode, RuntimeError> {
    let thinking_stripped = !demand.completed_turn.spans.iter().any(|s| {
        matches!(
            s.phase,
            RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill
        )
    });
    let action_wire_text = if demand.completed_turn.full_wire_text.is_empty() {
        demand.completed_turn.payload.clone()
    } else {
        demand.completed_turn.full_wire_text.clone()
    };
    let raw_span_tokens: Vec<u32> = demand
        .completed_turn
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();
    let action_tokens = match FramedWireTokens::try_from_validated(raw_span_tokens) {
        Ok(valid) => valid,
        Err(_) => fallback_frame_completed_action(&demand.completed_turn, bpe_encoder)?,
    };
    let action_bank = demand
        .completed_turn
        .spans
        .iter()
        .find(|s| s.phase == RelayPhase::PayloadBody)
        .and_then(|s| s.producer_bank)
        .unwrap_or_else(|| CartridgeBank::ExoPayload(call.channel()));

    let (obs_wire_text, obs_tokens) = match &outcome {
        ExoToolOutcome::Ok {
            channel,
            rendered_wire_body,
            ..
        } => {
            let normalized = portia_exo::normalize_exo_wire_body(rendered_wire_body);
            let tool_bpe = encode_plain_runtime(bpe_encoder, channel.as_str())?;
            let body_bpe = encode_plain_runtime(bpe_encoder, &normalized)?;
            (
                normalized,
                FramedWireTokens::frame_named_tool_obs(&tool_bpe, &body_bpe),
            )
        }
        ExoToolOutcome::ModelError { error, .. } => {
            let msg = portia_exo::normalize_exo_wire_body(&error.to_string());
            let err_bpe = encode_plain_runtime(bpe_encoder, &msg)?;
            (msg, FramedWireTokens::frame_tool_error(&err_bpe))
        }
    };

    Ok(TurnRecordNode {
        turn_id,
        pre_turn_snapshot,
        post_turn_snapshot: None,
        thinking_stripped,
        call,
        action_wire_text,
        action_tokens,
        action_bank,
        action_pen: PenOwner::PayloadPen,
        outcome,
        obs_wire_text,
        obs_tokens,
        obs_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
    })
}

async fn rewind_context_tree_to_turn<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    tree: &ContextTree,
    to_turn: TurnId,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ContextTree, RuntimeError> {
    let before_children = &tree.children;
    let mut after_children: Vec<RoseTree<ContextNode>> = Vec::with_capacity(before_children.len());

    for child in before_children {
        match &child.label {
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. } => {
                after_children.push(child.clone());
            }
            ContextNode::TurnRecord(rec) => {
                if rec.turn_id <= to_turn {
                    after_children.push(child.clone());
                }
            }
            ContextNode::PinnedFileExcerpt {
                path,
                lo,
                hi,
                numbered_excerpt,
                post_node_snapshot,
                ..
            } => {
                let rd = sandbox
                    .port()
                    .exec_guest_op(GuestOp::Read(ReadRequest {
                        spans: NonEmptyVec::singleton(LineSpanSpec {
                            path: path.clone(),
                            lo: Some(*lo),
                            hi: Some(*hi),
                        }),
                    }))
                    .await
                    .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                if let GuestOpReply::ReadDone { excerpts, .. } = rd {
                    if let Some(excerpt) = excerpts.into_iter().next() {
                        let wire_text = portia_exo::normalize_exo_wire_body(&format!(
                            "[pinned {}:{}-{} (of {})]\n{}",
                            excerpt.path,
                            excerpt.lo,
                            excerpt.hi,
                            excerpt.total_lines,
                            excerpt.numbered_text
                        ));
                        let unchanged = excerpt.path == *path
                            && excerpt.lo == *lo
                            && excerpt.hi == *hi
                            && excerpt.numbered_text == *numbered_excerpt;
                        let plain = encode_plain_runtime(bpe_encoder, &wire_text)?;
                        let tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &plain);
                        after_children.push(RoseTree {
                            label: ContextNode::PinnedFileExcerpt {
                                path: excerpt.path,
                                lo: excerpt.lo,
                                hi: excerpt.hi,
                                numbered_excerpt: excerpt.numbered_text,
                                wire_text,
                                tokens,
                                post_node_snapshot: if unchanged {
                                    post_node_snapshot.clone()
                                } else {
                                    None
                                },
                            },
                            children: Vec::new(),
                        });
                    }
                }
            }
        }
    }

    let first_diff = before_children
        .iter()
        .zip(after_children.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| before_children.len().min(after_children.len()));

    for child in after_children.iter_mut().skip(first_diff) {
        match &mut child.label {
            ContextNode::TurnRecord(rec) => {
                rec.pre_turn_snapshot = None;
                rec.post_turn_snapshot = None;
            }
            ContextNode::FoldedSection {
                post_node_snapshot, ..
            }
            | ContextNode::PinnedFileExcerpt {
                post_node_snapshot, ..
            } => {
                *post_node_snapshot = None;
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. } => {}
        }
    }

    if first_diff == after_children.len() {
        let next_cropped_pre = before_children.get(first_diff).and_then(|c| match &c.label {
            ContextNode::TurnRecord(rec) => rec.pre_turn_snapshot.clone(),
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => None,
        });
        if let (Some(pre_snap), Some(last_child)) = (next_cropped_pre, after_children.last_mut()) {
            match &mut last_child.label {
                ContextNode::TurnRecord(last_rec) => {
                    if last_rec.post_turn_snapshot.is_none() {
                        last_rec.post_turn_snapshot = Some(pre_snap);
                    }
                }
                ContextNode::FoldedSection {
                    post_node_snapshot, ..
                }
                | ContextNode::PinnedFileExcerpt {
                    post_node_snapshot, ..
                } => {
                    if post_node_snapshot.is_none() {
                        *post_node_snapshot = Some(pre_snap);
                    }
                }
                ContextNode::RootSession
                | ContextNode::Byte0System { .. }
                | ContextNode::UserGoal { .. } => {}
            }
        }
    }

    Ok(RoseTree {
        label: ContextNode::RootSession,
        children: after_children,
    })
}

/// Execute a single `Exo` turn (`ContextTree`/`ExoEpistemicState` × `JjSandbox<P>`)
/// parametrically over any [`GuestExecPort`] (`InProcessGuestPort` in `< 1s` `proptest` suites
/// and `ContainerGuestClient` in live `DeepSWE` Docker runs, `ADR-09`).
pub async fn execute_gym_turn_step<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    mut state: ExoEpisodeState,
    demand: &ExecActionDemand<InklingExoIsaProtocol>,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<(ExoEpisodeState, ExoToolOutcome), RuntimeError> {
    let pre_digest_commit = sandbox
        .tracked_tree_digest()
        .await
        .ok()
        .map(|d| d.jj_commit_id);
    let ExoIsaTurnAction {
        channel,
        raw_payload,
        ..
    } = demand.completed_turn.action.clone();
    let turn_idx = u32::try_from(demand.turn_index).unwrap_or(u32::MAX);
    let turn_id = TurnId(turn_idx);
    let pre_snap = Some(SnapshotId::new(format!("pre_t{}", demand.turn_index)));

    let (parsed_call_opt, outcome) = match parse_channel_payload(channel, &raw_payload) {
        Err(model_err) => {
            let out = ExoToolOutcome::ModelError {
                channel,
                error: model_err,
            };
            let rec = build_turn_record_node(
                turn_id,
                pre_snap,
                demand,
                placeholder_call_for_failed_decode(channel, &raw_payload),
                out.clone(),
                bpe_encoder,
            )?;
            state.context_tree.children.push(RoseTree {
                label: ContextNode::TurnRecord(Box::new(rec)),
                children: Vec::new(),
            });
            (None, out)
        }
        Ok(ExoToolCall::Fold(fold_req)) => match parse_fold_program(&fold_req.script) {
            Err(err) => {
                let call_val = ExoToolCall::Fold(fold_req);
                let out = ExoToolOutcome::ModelError {
                    channel: ExoChannel::Fold,
                    error: err,
                };
                let rec = build_turn_record_node(
                    turn_id,
                    pre_snap,
                    demand,
                    call_val.clone(),
                    out.clone(),
                    bpe_encoder,
                )?;
                state.context_tree.children.push(RoseTree {
                    label: ContextNode::TurnRecord(Box::new(rec)),
                    children: Vec::new(),
                });
                (Some(call_val), out)
            }
            Ok(prog) => {
                let mut pin_cache: Vec<(
                    LineSpanSpec,
                    Result<FileSpanExcerpt, ModelVisibleToolError>,
                )> = Vec::new();
                let mut requested_spans = Vec::new();
                for stmt in &prog.statements {
                    match stmt {
                        FoldStmt::RetentionChain { steps } => {
                            for step in steps {
                                if let FoldExpr::PinFile { path, lo, hi } = step {
                                    requested_spans.push(LineSpanSpec {
                                        path: path.clone(),
                                        lo: Some(*lo),
                                        hi: Some(*hi),
                                    });
                                }
                            }
                        }
                        FoldStmt::SliceReadExcerpt { path, lo, hi, .. } => {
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
                    let rd = sandbox
                        .port()
                        .exec_guest_op(GuestOp::Read(ReadRequest {
                            spans: NonEmptyVec::singleton(spec.clone()),
                        }))
                        .await
                        .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                    match rd {
                        GuestOpReply::ReadDone { excerpts, .. } => {
                            if let Some(first) = excerpts.into_iter().next() {
                                pin_cache.push((spec, Ok(first)));
                            }
                        }
                        GuestOpReply::ModelError(err) => {
                            pin_cache.push((spec, Err(err)));
                        }
                        GuestOpReply::Handshaken { .. }
                        | GuestOpReply::RgDone { .. }
                        | GuestOpReply::EditDone { .. }
                        | GuestOpReply::PythonDone(_)
                        | GuestOpReply::CommandDone(_)
                        | GuestOpReply::DirModesCaptured { .. }
                        | GuestOpReply::DirModesRestored
                        | GuestOpReply::Cancelled { .. }
                        | GuestOpReply::ShuttingDown
                        | GuestOpReply::OsError { .. } => {}
                    }
                }
                let eval_res = evaluate_fold_program(
                    &state.context_tree,
                    &prog,
                    |spec| {
                        pin_cache
                            .iter()
                            .find(|(s, _)| s == spec)
                            .map(|(_, res)| res.clone())
                            .unwrap_or_else(|| {
                                Err(ModelVisibleToolError::PathNotFound {
                                    path: spec.path.to_string(),
                                })
                            })
                    },
                    |txt| bpe_encoder.encode_plain(txt),
                );
                let call_val = ExoToolCall::Fold(fold_req);
                match eval_res {
                    Ok(mut new_tree) => {
                        let has_post_goal_tokens =
                            new_tree.children.iter().any(|child| match &child.label {
                                ContextNode::RootSession
                                | ContextNode::Byte0System { .. }
                                | ContextNode::UserGoal { .. } => false,
                                ContextNode::TurnRecord(_)
                                | ContextNode::FoldedSection { .. }
                                | ContextNode::PinnedFileExcerpt { .. } => true,
                            });
                        if !has_post_goal_tokens {
                            let wire_text = "## Folded\ncontext compacted".to_string();
                            let plain = encode_plain_runtime(bpe_encoder, &wire_text)?;
                            let tokens =
                                FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &plain);
                            new_tree.children.push(RoseTree {
                                label: ContextNode::FoldedSection {
                                    title: "Folded".to_string(),
                                    markdown_body: "context compacted".to_string(),
                                    wire_text,
                                    tokens,
                                    post_node_snapshot: None,
                                },
                                children: Vec::new(),
                            });
                        }
                        state.context_tree = new_tree;
                        let digest = sandbox
                            .tracked_tree_digest()
                            .await
                            .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                        (
                            Some(call_val),
                            ExoToolOutcome::Ok {
                                channel: ExoChannel::Fold,
                                rendered_wire_body: "context folded".to_string(),
                                tracked_tree_mutated: false,
                                tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                                verification_passed: false,
                                touched_paths: Vec::new(),
                            },
                        )
                    }
                    Err(err) => {
                        let out = ExoToolOutcome::ModelError {
                            channel: ExoChannel::Fold,
                            error: err,
                        };
                        let rec = build_turn_record_node(
                            turn_id,
                            pre_snap,
                            demand,
                            call_val.clone(),
                            out.clone(),
                            bpe_encoder,
                        )?;
                        state.context_tree.children.push(RoseTree {
                            label: ContextNode::TurnRecord(Box::new(rec)),
                            children: Vec::new(),
                        });
                        (Some(call_val), out)
                    }
                }
            }
        },
        Ok(ExoToolCall::Rewind(rewind_req)) => {
            let call_val = ExoToolCall::Rewind(rewind_req.clone());
            let exec_res = execute_exo_tool_call(sandbox, turn_id, &call_val)
                .await
                .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
            match exec_res {
                Ok(ok_out) => {
                    state.context_tree = rewind_context_tree_to_turn(
                        sandbox,
                        &state.context_tree,
                        rewind_req.to_turn,
                        bpe_encoder,
                    )
                    .await?;
                    let rec = build_turn_record_node(
                        turn_id,
                        None,
                        demand,
                        call_val.clone(),
                        ok_out.clone(),
                        bpe_encoder,
                    )?;
                    state.context_tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(rec)),
                        children: Vec::new(),
                    });
                    (Some(call_val), ok_out)
                }
                Err(err) => {
                    let out = ExoToolOutcome::ModelError {
                        channel: ExoChannel::Rewind,
                        error: err,
                    };
                    let rec = build_turn_record_node(
                        turn_id,
                        pre_snap,
                        demand,
                        call_val.clone(),
                        out.clone(),
                        bpe_encoder,
                    )?;
                    state.context_tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(rec)),
                        children: Vec::new(),
                    });
                    (Some(call_val), out)
                }
            }
        }
        Ok(
            call_val @ (ExoToolCall::Fork(_)
            | ExoToolCall::MsgSubagent(_)
            | ExoToolCall::MsgParent(_)
            | ExoToolCall::Escalate(_)),
        ) => {
            let ch = call_val.channel();
            let out = ExoToolOutcome::ModelError {
                channel: ch,
                error: ModelVisibleToolError::IllegalToolCall {
                    tool: ch.as_str().to_string(),
                    detail: format!(
                        "`{ch}` requires multi-actor ActorScheduler execution (Station U3)"
                    ),
                },
            };
            let rec = build_turn_record_node(
                turn_id,
                pre_snap,
                demand,
                call_val.clone(),
                out.clone(),
                bpe_encoder,
            )?;
            state.context_tree.children.push(RoseTree {
                label: ContextNode::TurnRecord(Box::new(rec)),
                children: Vec::new(),
            });
            (None, out)
        }
        Ok(tool_call) => {
            let ch = tool_call.channel();
            let exec_res = execute_exo_tool_call(sandbox, turn_id, &tool_call)
                .await
                .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
            let out = match exec_res {
                Ok(ok_out) => ok_out,
                Err(err) => ExoToolOutcome::ModelError {
                    channel: ch,
                    error: err,
                },
            };
            let rec = build_turn_record_node(
                turn_id,
                pre_snap,
                demand,
                tool_call.clone(),
                out.clone(),
                bpe_encoder,
            )?;
            state.context_tree.children.push(RoseTree {
                label: ContextNode::TurnRecord(Box::new(rec)),
                children: Vec::new(),
            });
            (Some(tool_call), out)
        }
    };

    let sealed_count = u32::try_from(sandbox.checkpoints().len()).unwrap_or(u32::MAX);
    let collapsible = count_collapsible_turn_records(&state.context_tree);
    let event = match &parsed_call_opt {
        Some(call) => outcome_to_transition_event(call, &outcome, sealed_count, collapsible),
        None => ExoTransitionEvent::ModelVisibleError {
            channel: outcome.channel(),
        },
    };
    state.epistemic =
        advance(state.epistemic, &event).map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
    let next_posture = state.epistemic.posture;
    state.update_uncommitted_dirty_state(
        parsed_call_opt.as_ref(),
        &outcome,
        next_posture,
        pre_digest_commit.as_deref(),
    );

    Ok((state, outcome))
}

fn current_unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Drive a multi-actor `Exo` coding episode via [`ActorScheduler`] over any [`GuestExecPort`] and
/// [`WorkerTransport`], rewriting trailing Git instructions to `jj` and streaming every turn to
/// `turns_stream.jsonl` + SQLite (`exo_episodes`, `exo_turns`).
pub async fn run_actor_scheduler_gym_episode<P, W>(
    worker: &mut W,
    sandbox: JjSandbox<P>,
    episode_id: &str,
    task: &DeepSweTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    trace_deck: Option<&GymTraceDeck>,
) -> Result<(JjSandbox<P>, SchedulerRunReceipt), GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let rewritten_goal = rewrite_prompt_git_to_jj(&task.instruction_markdown);
    let base_rev = sandbox.base_git_rev().to_string();

    if let Some(deck) = trace_deck {
        deck.begin_episode(&ExoEpisodeRow {
            episode_id: episode_id.to_string(),
            task_id: task.task_id.clone(),
            model: cfg.model.clone(),
            suite: cfg.suite.label(),
            base_git_rev: base_rev,
            base_seed: cfg.seed,
            started_unix_ms: current_unix_ms(),
            turns_executed: 0,
            final_posture: None,
            reward: None,
            verdict: None,
        })
        .await?;
    }

    let max_total_turns = u32::try_from(cfg.max_turns.max(1)).unwrap_or(u32::MAX);
    let sched_cfg = ActorSchedulerConfig {
        max_total_turns,
        ..ActorSchedulerConfig::default()
    };

    let mut scheduler = ActorScheduler::boot_root(
        worker,
        sandbox,
        &rewritten_goal,
        cfg.effort,
        sched_cfg,
        cfg.seed,
        bpe_encoder,
    )
    .await?;
    if let Some(vault_parent) = cfg
        .turns_stream_jsonl
        .as_deref()
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| {
            cfg.out_json
                .as_deref()
                .and_then(Path::parent)
                .filter(|p| !p.as_os_str().is_empty())
        })
    {
        scheduler = scheduler.with_deflation_vault_dir(vault_parent);
    }

    while !scheduler.is_root_terminal() && scheduler.total_turns_executed() < sched_cfg.max_total_turns
    {
        let prev_count = scheduler.turn_records().len();
        let batched = scheduler.step_runnable_siblings_batched(worker).await?;
        let progressed = if !batched.is_empty() {
            true
        } else {
            scheduler.step_next_turn(worker).await?.is_some()
        };
        if let Some(deck) = trace_deck {
            let records: Vec<ActorTurnStreamRecord> =
                scheduler.turn_records()[prev_count..].to_vec();
            for rec in &records {
                deck.record_turn(episode_id, rec).await?;
            }
        }
        if !progressed {
            break;
        }
    }

    let receipt = scheduler.run_until_root_done(worker).await?;
    if let Some(deck) = trace_deck {
        deck.finish_episode(
            episode_id,
            receipt.total_turns_executed,
            receipt.final_root_epistemic.posture,
            None,
            None,
        )
        .await?;
    }

    Ok((scheduler.into_sandbox(), receipt))
}

#[allow(clippy::too_many_arguments)]
async fn run_single_gym_task_async(
    worker: &mut StdioQwenWorkerClient,
    task: DeepSweTaskSpec,
    cfg: &GymRunConfig,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    tokenizer_harness: Option<&TokenizerHarness>,
    bins_dir: Option<&Path>,
    artifacts_root: &Path,
    trace_deck: Option<&GymTraceDeck>,
) -> Result<GymEpisodeForensicPacket, GymError> {
    let seq = GYM_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = task
        .task_id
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
    let container_id = format!("portia-exo-task-{slug}-{}-{seq}", std::process::id());
    let episode_id = format!("{}-{seq}", task.task_id);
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
        run_cmd
            .arg("-v")
            .arg(format!("{}:/opt/exo/bin:ro", host_bins.display()));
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
            detail: format!(
                "failed launching task container {container_id}: {}",
                stderr_txt.trim()
            ),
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

    let (fallback_env, _) =
        build_initial_exo_episode_state(&task, cfg.effort, bpe_encoder.as_ref())?;
    let timeout_dur = Duration::from_secs(task.agent_timeout_secs.max(1));

    let run_res = tokio::time::timeout(
        timeout_dur,
        run_actor_scheduler_gym_episode(
            worker,
            sandbox,
            &episode_id,
            &task,
            cfg,
            Arc::clone(&bpe_encoder),
            trace_deck,
        ),
    )
    .await;

    let (
        mut reclaimed_sb_opt,
        final_epistemic,
        final_tree,
        turn_records,
        turns_executed,
        last_turn_pre_state,
        last_turn_tokens,
    ) = match run_res {
        Ok(Ok((sb, receipt))) => (
            Some(sb),
            receipt.final_root_epistemic,
            receipt.final_root_context_tree,
            receipt.turn_records,
            receipt.total_turns_executed,
            receipt.last_turn_pre_state,
            receipt.last_turn_tokens,
        ),
        Err(_) => (
            None,
            fallback_env.epistemic,
            fallback_env.context_tree,
            Vec::new(),
            0,
            None,
            Vec::new(),
        ),
        Ok(Err(fatal_err)) => {
            let _ = finalizer.finalize_shielded().await;
            return Err(fatal_err);
        }
    };

    let mut sibling_mining: Option<SiblingMiningReceipt> = None;
    if cfg.mine_siblings_k > 0 {
        if let (Some(sb), Some(last_turn), Some(pre_state)) = (
            reclaimed_sb_opt.as_mut(),
            turn_records.last(),
            last_turn_pre_state.as_ref(),
        ) {
            if !last_turn.outcome_ok
                || last_turn.posture_after != WorktreePosture::VerifiedDiff
            {
                let _ = sb.select_actor(&last_turn.actor_id);
                let slot = ActorNodeId(last_turn.actor_id.clone()).default_kv_slot_id();
                worker.select_kv_slot(slot.as_str());
                let pre_snap_id = SnapshotId::new(format!("{slot}_pre_t{}", last_turn.turn_id.0));
                let prefix_unchanged_tokens =
                    flatten_token_tape(&pre_state.context_tree).total_tokens;
                let pre_epistemic = pre_state.epistemic.clone();
                let mined = mine_visit41_siblings_at_turn_with_vault(
                    sb,
                    worker,
                    pre_state,
                    last_turn.turn_id,
                    &last_turn.pre_turn_jj_op_id,
                    &pre_snap_id,
                    prefix_unchanged_tokens,
                    &last_turn_tokens,
                    cfg.mine_siblings_k,
                    cfg.seed,
                    &Visit41WhiteningSpec::default(),
                    tokenizer_harness,
                    Some(artifacts_root),
                    move |_idx, _ch, call_opt, _payload, outcome_opt, _ws_root| {
                        let verified = is_verified_nonempty_diff_sibling_outcome(
                            &pre_epistemic,
                            call_opt.as_ref(),
                            outcome_opt.as_ref(),
                        );
                        async move { Ok(verified) }
                    },
                )
                .await?;
                let _ = sb.select_actor(&ActorId::root());
                sibling_mining = Some(mined);
            }
        }
    }

    let mut visit48_sidecar_path: Option<PathBuf> = None;
    if let Some(ref sidecar_dir) = cfg.visit48_sidecar_dir {
        std::fs::create_dir_all(sidecar_dir)?;
        let sidecar_target = sidecar_dir.join(format!("{}.visit48.safetensors", task.task_id));
        let all_visits: Vec<VisitStepIndex> = (0usize..48).map(VisitStepIndex::new).collect();
        let flattened = flatten_token_tape(&final_tree);
        if worker
            .capture_visit48_sidecar(sidecar_target.clone(), all_visits, flattened.spans, 16)
            .is_ok()
        {
            visit48_sidecar_path = Some(sidecar_target);
        }
    }

    if let Some(sb) = reclaimed_sb_opt {
        finalizer = finalizer.with_sandbox(Arc::new(sb));
    }

    let patch_receipt = finalizer.finalize_shielded().await?;
    let verifier_receipt =
        Some(run_separate_verifier_container(&task, &patch_receipt.patch_path).await?);

    if let Some(deck) = trace_deck {
        let (reward_opt, verdict_str) = match &verifier_receipt {
            Some(vr) => (
                Some(vr.reward),
                Some(match vr.verdict {
                    GymVerifierVerdict::Passed => "passed",
                    GymVerifierVerdict::Failed => "failed",
                }),
            ),
            None => (None, None),
        };
        deck.finish_episode(
            &episode_id,
            turns_executed,
            final_epistemic.posture,
            reward_opt,
            verdict_str,
        )
        .await?;
    }

    let mut packet = build_gym_forensic_packet(
        &task.task_id,
        turns_executed,
        final_epistemic,
        patch_receipt,
        verifier_receipt,
        visit48_sidecar_path,
    );
    packet.actor_turn_records = turn_records;
    packet.sibling_mining = sibling_mining;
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
        let selected = manifest.select_tasks_with_vault_guard(&cfg.suite, cfg.unseal_blind_83)?;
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
    let tasks = manifest.select_tasks_with_vault_guard(&cfg.suite, cfg.unseal_blind_83)?;
    let (bpe_encoder, tok_path) = resolve_plain_bpe_encoder_for_model(&cfg.model)?;
    let tok_harness_arc = Arc::new(TokenizerHarness::from_hf_tokenizer_json(&tok_path).ok());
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
        let trace_deck = Arc::new(
            GymTraceDeck::open(
                cfg_arc.turns_stream_jsonl.as_deref(),
                cfg_arc.sqlite_trace_db.as_deref(),
            )
            .await?,
        );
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
        let bpe_work = Arc::clone(&bpe_encoder);
        let tok_work = Arc::clone(&tok_harness_arc);
        let bins_work = Arc::clone(&bins_arc);
        let art_work = Arc::clone(&artifacts_arc);
        let deck_work = Arc::clone(&trace_deck);

        let (results, _returned_workers) =
            run_with_prewarmed_workers(workers, tasks, move |worker, _slot, task| {
                let cfg_ref = Arc::clone(&cfg_work);
                let bpe_ref = Arc::clone(&bpe_work);
                let tok_ref = Arc::clone(&tok_work);
                let bins_ref = Arc::clone(&bins_work);
                let art_ref = Arc::clone(&art_work);
                let deck_ref = Arc::clone(&deck_work);
                run_on_lab_runtime(async move {
                    let pkt = run_single_gym_task_async(
                        worker,
                        task,
                        &cfg_ref,
                        bpe_ref,
                        tok_ref.as_ref().as_ref(),
                        bins_ref.as_deref(),
                        &art_ref,
                        Some(deck_ref.as_ref()),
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
