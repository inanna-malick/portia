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
    ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, SnapshotId, TmlToolCallWire,
    DEFAULT_EXO_KERNEL_CARD, EXO_TOOL_DECLARE_XML,
};
use portia_core::hylo::{CollapsibleExt, RoseFrame, RoseTree};
use portia_core::machine::PrefillDemand;
use portia_core::relay::protocol::{InklingTmlV0Protocol, InklingTurnAction};
use portia_core::relay::{CompletedRelayTurn, RelayPhase};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner, PrefillSegmentKind,
    SessionInterruptReply, TmlReasoningEffort,
};
use portia_exo::sandbox::{exec_respond, execute_exo_tool_call};
use portia_exo::{
    advance, evaluate_fold_program, flatten_token_tape, mutated_turn_ledger, parse_fold_program,
    parse_tool_invoke_json, BashRequest, CommitRequest, ContainerGuestClient, ContextNode,
    ContextTree, EditRequest, ExoEpisodeState, ExoEpistemicState, ExoTool, ExoToolCall,
    ExoToolOutcome, ExoTransitionEvent, FileSpanExcerpt, FoldExpr, FoldRequest, FoldStmt,
    GuestExecPort, GuestOp, GuestOpReply, JjSandbox, LineSpanSpec, ModelVisibleToolError,
    MutationStamp, NonEmptyVec, ReadRequest, RespondRequest, RewindRequest, RgRequest,
    SingleFileEdit, TombstoneStub, TurnId, TurnRecordNode, WorkspaceLease, WorkspaceRelPath,
    WorktreePosture,
};
use portia_runtime::{
    drive_episode_async, resolve_default_cartridge_label_for_model, spawn_configured_worker,
    EpisodeConfig, EpisodeReplayTape, EpisodeStep, ExecActionDemand, RuntimeError,
    SessionResetPolicy, StdioQwenWorkerClient, WorkerTransport,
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

fn encode_plain_utf8_bytes(text: &str) -> PlainBpeTokens {
    let ids: Vec<u32> = text.bytes().map(|b| u32::from(b) + 1).collect();
    PlainBpeTokens::try_new(ids).unwrap_or_else(|_| PlainBpeTokens::empty())
}

/// Default per-turn Inkling `Exo` token budget (`4,096` thinking + `4,096` tool/text payload + `64` framing margin = `8,256`).
pub const DEFAULT_EXO_MAX_TOKENS_PER_TURN: usize =
    portia_core::exo::MAX_INKLING_THINKING_SPAN_TOKENS
        + portia_exo::automaton::tml_v0_wire::DEFAULT_MAX_TOOL_PAYLOAD_TOKENS
        + 64;

/// Construct the canonical [`EpisodeConfig`] for an Inkling `Exo` session (`8,256` tokens/turn).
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

/// Construct the canonical initial [`ExoEpisodeState`] (`Byte0System` + `UserGoal` anchored to
/// `"pre_t0"` saved by Turn 0's `GenerateSpan`) and Byte-0 [`PrefillDemand`] for a `DeepSWE` task.
#[must_use]
pub fn build_initial_exo_episode_state(
    task: &DeepSweTaskSpec,
    effort: TmlReasoningEffort,
) -> (ExoEpisodeState, PrefillDemand) {
    let safe_instruction = sanitize_task_instruction_wire_text(&task.instruction_markdown);
    let effort_wire = ExoEpisodeState::format_effort_system_wire(effort);
    let sys_wire = format!("{EXO_TOOL_DECLARE_XML}\n{DEFAULT_EXO_KERNEL_CARD}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(
        &encode_plain_utf8_bytes("tool_declare"),
        &encode_plain_utf8_bytes(EXO_TOOL_DECLARE_XML),
    )
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_utf8_bytes(DEFAULT_EXO_KERNEL_CARD),
    ))
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_utf8_bytes(&ExoEpisodeState::effort_system_body(effort)),
    ));
    let goal_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::User,
        &encode_plain_utf8_bytes(&safe_instruction),
    );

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

    let env_state = ExoEpisodeState {
        epistemic: ExoEpistemicState::default(),
        context_tree,
        effort,
    };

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
    (env_state, prefill)
}

/// Count collapsible live [`ContextNode::TurnRecord`] nodes inside `tree` (excluding
/// `Byte0System`, `UserGoal`, `FoldedSection`, `PinnedFileExcerpt`, `MutationReceipt`, and
/// `Tombstone` stubs so `Fold` seals cleanly when `0` collapsible turns remain).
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
                exit_ok: outcome.bash_command_succeeded(),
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
            ExoToolCall::Respond(_) => ExoTransitionEvent::RespondSubmitted,
        },
    }
}

fn placeholder_call_for_failed_decode(tool: ExoTool, raw_payload: &str) -> ExoToolCall {
    match tool {
        ExoTool::Read => ExoToolCall::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::root_dot(),
                lo: None,
                hi: None,
            }),
        }),
        ExoTool::Rg => ExoToolCall::Rg(RgRequest {
            pat: raw_payload.to_string(),
            path: WorkspaceRelPath::root_dot(),
            max_hits: 20,
            offset: 0,
            glob: None,
            case_insensitive: false,
            context_lines: 0,
        }),
        ExoTool::Edit => ExoToolCall::Edit(EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::root_dot(),
                old: String::new(),
                new: String::new(),
                replace_all: false,
            }),
        }),
        ExoTool::Bash => ExoToolCall::Bash(BashRequest {
            cmd: raw_payload.to_string(),
            timeout_ms: None,
        }),
        ExoTool::Fold => ExoToolCall::Fold(FoldRequest {
            script: raw_payload.to_string(),
        }),
        ExoTool::Commit => ExoToolCall::Commit(CommitRequest {
            message: raw_payload.to_string(),
            verify_cmd: NonEmptyVec::singleton("true".to_string()),
        }),
        ExoTool::Rewind => ExoToolCall::Rewind(RewindRequest {
            to_turn: TurnId(0),
            lesson: raw_payload.to_string(),
        }),
        ExoTool::Respond => ExoToolCall::Respond(RespondRequest {
            summary: raw_payload.to_string(),
            changed_paths: Vec::new(),
        }),
    }
}

fn fallback_frame_completed_action(
    completed: &CompletedRelayTurn<InklingTmlV0Protocol>,
) -> FramedWireTokens {
    match &completed.action {
        InklingTurnAction::ToolJson {
            channel,
            call: TmlToolCallWire { .. },
        } => FramedWireTokens::frame_named_tool_invoke_json(
            true,
            &encode_plain_utf8_bytes(channel.as_str()),
            &encode_plain_utf8_bytes(&completed.payload),
        )
        .seal_end_sampling(),
        InklingTurnAction::ToolText { source, .. } => {
            FramedWireTokens::frame_tool_invoke_text(true, &encode_plain_utf8_bytes(source))
                .seal_end_sampling()
        }
        InklingTurnAction::AssistantText { text } => {
            FramedWireTokens::frame_model_text(true, &encode_plain_utf8_bytes(text))
                .seal_end_sampling()
        }
    }
}

fn build_turn_record_node(
    turn_id: TurnId,
    pre_turn_snapshot: Option<SnapshotId>,
    demand: &ExecActionDemand<InklingTmlV0Protocol>,
    call: ExoToolCall,
    outcome: ExoToolOutcome,
    mutation_stamp: Option<MutationStamp>,
) -> TurnRecordNode {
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
        Err(_) => fallback_frame_completed_action(&demand.completed_turn),
    };
    let action_bank = demand
        .completed_turn
        .spans
        .iter()
        .find(|s| s.phase == RelayPhase::PayloadBody)
        .and_then(|s| s.producer_bank)
        .unwrap_or_else(|| match &demand.completed_turn.action {
            InklingTurnAction::AssistantText { .. } => CartridgeBank::Base,
            InklingTurnAction::ToolJson { .. } | InklingTurnAction::ToolText { .. } => {
                CartridgeBank::ExoPayload(call.tool().to_exo_channel())
            }
        });

    let (obs_wire_text, obs_tokens) = match &outcome {
        ExoToolOutcome::Ok {
            tool,
            rendered_wire_body,
            ..
        } => {
            let normalized = portia_exo::normalize_exo_wire_body(rendered_wire_body);
            let tool_bpe = encode_plain_utf8_bytes(tool.as_str());
            let body_bpe = encode_plain_utf8_bytes(&normalized);
            (
                normalized,
                FramedWireTokens::frame_named_tool_obs(&tool_bpe, &body_bpe),
            )
        }
        ExoToolOutcome::ModelError { error, .. } => {
            let msg = portia_exo::normalize_exo_wire_body(&error.to_string());
            let err_bpe = encode_plain_utf8_bytes(&msg);
            (msg, FramedWireTokens::frame_tool_error(&err_bpe))
        }
    };

    TurnRecordNode {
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
        mutation_stamp,
    }
}

fn format_nonempty_paths(paths: &NonEmptyVec<WorkspaceRelPath>) -> String {
    paths
        .as_slice()
        .iter()
        .map(WorkspaceRelPath::as_str)
        .collect::<Vec<_>>()
        .join(", ")
}

async fn build_mutation_stamp_if_needed<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    tree: &ContextTree,
    turn_id: TurnId,
    call: &ExoToolCall,
    outcome: &ExoToolOutcome,
) -> Result<Option<MutationStamp>, RuntimeError> {
    let ExoToolOutcome::Ok {
        tracked_tree_mutated,
        touched_paths,
        ..
    } = outcome
    else {
        return Ok(None);
    };

    match call {
        ExoToolCall::Edit(edit_req) if *tracked_tree_mutated => {
            let digest = sandbox
                .tracked_tree_digest()
                .await
                .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
            let paths = NonEmptyVec::try_new(touched_paths.clone()).unwrap_or_else(|_| {
                let fallback: Vec<WorkspaceRelPath> = edit_req
                    .edits
                    .as_slice()
                    .iter()
                    .map(|e| e.path.clone())
                    .collect();
                NonEmptyVec::try_new(fallback)
                    .unwrap_or_else(|_| NonEmptyVec::singleton(WorkspaceRelPath::root_dot()))
            });
            let summary = format!("edit {}", format_nonempty_paths(&paths));
            Ok(Some(MutationStamp {
                turn_id,
                jj_op_id: digest.jj_op_id,
                touched_paths: paths,
                summary,
            }))
        }
        ExoToolCall::Bash(bash_req) if *tracked_tree_mutated => {
            let digest = sandbox
                .tracked_tree_digest()
                .await
                .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
            let paths = NonEmptyVec::try_new(touched_paths.clone())
                .unwrap_or_else(|_| NonEmptyVec::singleton(WorkspaceRelPath::root_dot()));
            let summary = format!("bash: {}", bash_req.cmd.trim());
            Ok(Some(MutationStamp {
                turn_id,
                jj_op_id: digest.jj_op_id,
                touched_paths: paths,
                summary,
            }))
        }
        ExoToolCall::Commit(commit_req) => {
            let Some(sealed) = sandbox.checkpoints().get(&turn_id) else {
                return Ok(None);
            };
            let mut accumulated: Vec<WorkspaceRelPath> = Vec::new();
            for prior in mutated_turn_ledger(tree) {
                for p in prior.touched_paths.as_slice() {
                    if !accumulated.contains(p) {
                        accumulated.push(p.clone());
                    }
                }
            }
            let paths = NonEmptyVec::try_new(accumulated)
                .unwrap_or_else(|_| NonEmptyVec::singleton(WorkspaceRelPath::root_dot()));
            let summary = format!("commit: {}", commit_req.message.trim());
            Ok(Some(MutationStamp {
                turn_id,
                jj_op_id: sealed.id.jj_op_id.clone(),
                touched_paths: paths,
                summary,
            }))
        }
        ExoToolCall::Read(_)
        | ExoToolCall::Rg(_)
        | ExoToolCall::Edit(_)
        | ExoToolCall::Bash(_)
        | ExoToolCall::Fold(_)
        | ExoToolCall::Rewind(_)
        | ExoToolCall::Respond(_) => Ok(None),
    }
}

fn coalesce_tombstone_children(children: Vec<RoseTree<ContextNode>>) -> Vec<RoseTree<ContextNode>> {
    let mut out: Vec<RoseTree<ContextNode>> = Vec::with_capacity(children.len());
    for child in children {
        if let ContextNode::Tombstone(next_tomb) = &child.label {
            if let Some(prev) = out.last_mut() {
                if let ContextNode::Tombstone(prev_tomb) = &mut prev.label {
                    prev_tomb.from_turn = TurnId(prev_tomb.from_turn.0.min(next_tomb.from_turn.0));
                    prev_tomb.to_turn = TurnId(prev_tomb.to_turn.0.max(next_tomb.to_turn.0));
                    prev_tomb.post_node_snapshot = next_tomb.post_node_snapshot.clone();
                    continue;
                }
            }
        }
        out.push(child);
    }
    out
}

async fn rewind_context_tree_to_turn<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    tree: &ContextTree,
    to_turn: TurnId,
) -> Result<ContextTree, RuntimeError> {
    let before_children = &tree.children;
    let mut kept_children: Vec<RoseTree<ContextNode>> = Vec::with_capacity(before_children.len());

    for child in before_children {
        match &child.label {
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. } => {
                kept_children.push(child.clone());
            }
            ContextNode::TurnRecord(rec) => {
                if rec.turn_id <= to_turn {
                    kept_children.push(child.clone());
                }
            }
            ContextNode::MutationReceipt(stub) => {
                // Turns strictly after `to_turn` were undone on disk by `jj op restore`;
                // mutations `<= to_turn` remain active in the restored checkpoint (`ADR-12`).
                if stub.stamp.turn_id <= to_turn {
                    kept_children.push(child.clone());
                }
            }
            ContextNode::Tombstone(tomb) => {
                if tomb.from_turn <= to_turn {
                    if tomb.to_turn <= to_turn {
                        kept_children.push(child.clone());
                    } else {
                        kept_children.push(RoseTree {
                            label: ContextNode::Tombstone(TombstoneStub {
                                from_turn: tomb.from_turn,
                                to_turn,
                                reason: tomb.reason.clone(),
                                pre_node_snapshot: tomb.pre_node_snapshot.clone(),
                                post_node_snapshot: None,
                            }),
                            children: Vec::new(),
                        });
                    }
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
                        let plain = encode_plain_utf8_bytes(&wire_text);
                        let tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &plain);
                        kept_children.push(RoseTree {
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

    let mut after_children = coalesce_tombstone_children(kept_children);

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
            ContextNode::MutationReceipt(stub) => {
                stub.pre_node_snapshot = None;
                stub.post_node_snapshot = None;
            }
            ContextNode::Tombstone(tomb) => {
                tomb.pre_node_snapshot = None;
                tomb.post_node_snapshot = None;
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. } => {}
        }
    }

    if first_diff == after_children.len() {
        let next_cropped_pre = before_children.get(first_diff).and_then(|c| match &c.label {
            ContextNode::TurnRecord(rec) => rec.pre_turn_snapshot.clone(),
            ContextNode::MutationReceipt(stub) => stub.pre_node_snapshot.clone(),
            ContextNode::Tombstone(tomb) => tomb.pre_node_snapshot.clone(),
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
                ContextNode::MutationReceipt(stub) => {
                    if stub.post_node_snapshot.is_none() {
                        stub.post_node_snapshot = Some(pre_snap);
                    }
                }
                ContextNode::Tombstone(tomb) => {
                    if tomb.post_node_snapshot.is_none() {
                        tomb.post_node_snapshot = Some(pre_snap);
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

/// Execute a single `Exo` turn (`Station 2` `ContextTree`/`ExoEpistemicState` × `Station 3`
/// `JjSandbox<P>`) parametrically over any [`GuestExecPort`] (`InProcessGuestPort` in `< 1s`
/// `proptest` suites and `ContainerGuestClient` in live `DeepSWE` Docker runs, `ADR-09`).
pub async fn execute_gym_turn_step<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    mut state: ExoEpisodeState,
    demand: &ExecActionDemand<InklingTmlV0Protocol>,
) -> Result<(ExoEpisodeState, ExoToolOutcome), RuntimeError> {
    let action = demand.completed_turn.action.clone();
    let turn_idx = u32::try_from(demand.turn_index).unwrap_or(u32::MAX);
    let turn_id = TurnId(turn_idx);
    let pre_snap = Some(SnapshotId::new(format!("pre_t{}", demand.turn_index)));

    let (parsed_call_opt, outcome) = match action {
        InklingTurnAction::ToolJson { channel, call } => {
            let raw_json =
                serde_json::to_string(&call).map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
            match parse_tool_invoke_json(&raw_json) {
                Err(model_err) => {
                    let fallback_tool =
                        ExoTool::from_exo_channel(channel).unwrap_or(ExoTool::Bash);
                    let out = ExoToolOutcome::ModelError {
                        tool: fallback_tool,
                        error: model_err,
                    };
                    let rec = build_turn_record_node(
                        turn_id,
                        pre_snap,
                        demand,
                        placeholder_call_for_failed_decode(fallback_tool, &raw_json),
                        out.clone(),
                        None,
                    );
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
                            tool: ExoTool::Fold,
                            error: err,
                        };
                        let rec = build_turn_record_node(
                            turn_id,
                            pre_snap,
                            demand,
                            call_val.clone(),
                            out.clone(),
                            None,
                        );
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
                            |txt| Ok(encode_plain_utf8_bytes(txt)),
                        );
                        let call_val = ExoToolCall::Fold(fold_req);
                        match eval_res {
                            Ok(mut new_tree) => {
                                let has_post_goal_tokens =
                                    new_tree.children.iter().any(|child| match &child.label {
                                        ContextNode::RootSession
                                        | ContextNode::Byte0System { .. }
                                        | ContextNode::UserGoal { .. }
                                        | ContextNode::Tombstone(_) => false,
                                        ContextNode::TurnRecord(_)
                                        | ContextNode::FoldedSection { .. }
                                        | ContextNode::PinnedFileExcerpt { .. }
                                        | ContextNode::MutationReceipt(_) => true,
                                    });
                                if !has_post_goal_tokens {
                                    let wire_text = "## Folded\ncontext compacted".to_string();
                                    let plain = encode_plain_utf8_bytes(&wire_text);
                                    let tokens = FramedWireTokens::frame_role_text(
                                        ExoRoleEnvelope::Tool,
                                        &plain,
                                    );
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
                                        tool: ExoTool::Fold,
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
                                    tool: ExoTool::Fold,
                                    error: err,
                                };
                                let rec = build_turn_record_node(
                                    turn_id,
                                    pre_snap,
                                    demand,
                                    call_val.clone(),
                                    out.clone(),
                                    None,
                                );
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
                            )
                            .await?;
                            let rec = build_turn_record_node(
                                turn_id,
                                None,
                                demand,
                                call_val.clone(),
                                ok_out.clone(),
                                None,
                            );
                            state.context_tree.children.push(RoseTree {
                                label: ContextNode::TurnRecord(Box::new(rec)),
                                children: Vec::new(),
                            });
                            (Some(call_val), ok_out)
                        }
                        Err(err) => {
                            let out = ExoToolOutcome::ModelError {
                                tool: ExoTool::Rewind,
                                error: err,
                            };
                            let rec = build_turn_record_node(
                                turn_id,
                                pre_snap,
                                demand,
                                call_val.clone(),
                                out.clone(),
                                None,
                            );
                            state.context_tree.children.push(RoseTree {
                                label: ContextNode::TurnRecord(Box::new(rec)),
                                children: Vec::new(),
                            });
                            (Some(call_val), out)
                        }
                    }
                }
                Ok(tool_call) => {
                    let tool = tool_call.tool();
                    let exec_res = execute_exo_tool_call(sandbox, turn_id, &tool_call)
                        .await
                        .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
                    let out = match exec_res {
                        Ok(ok_out) => ok_out,
                        Err(err) => ExoToolOutcome::ModelError { tool, error: err },
                    };
                    let stamp = build_mutation_stamp_if_needed(
                        sandbox,
                        &state.context_tree,
                        turn_id,
                        &tool_call,
                        &out,
                    )
                    .await?;
                    let rec = build_turn_record_node(
                        turn_id,
                        pre_snap,
                        demand,
                        tool_call.clone(),
                        out.clone(),
                        stamp,
                    );
                    state.context_tree.children.push(RoseTree {
                        label: ContextNode::TurnRecord(Box::new(rec)),
                        children: Vec::new(),
                    });
                    (Some(tool_call), out)
                }
            }
        }
        InklingTurnAction::ToolText { channel, ref source } => {
            let fallback_tool = ExoTool::from_exo_channel(channel).unwrap_or(ExoTool::Bash);
            let out = ExoToolOutcome::ModelError {
                tool: fallback_tool,
                error: ModelVisibleToolError::IllegalToolCall {
                    tool: channel.as_str().to_string(),
                    detail: "Wave-1 Exo requires JSON tool invocations".to_string(),
                },
            };
            let rec = build_turn_record_node(
                turn_id,
                pre_snap,
                demand,
                placeholder_call_for_failed_decode(fallback_tool, source),
                out.clone(),
                None,
            );
            state.context_tree.children.push(RoseTree {
                label: ContextNode::TurnRecord(Box::new(rec)),
                children: Vec::new(),
            });
            (None, out)
        }
        InklingTurnAction::AssistantText { text } => {
            let req = RespondRequest {
                summary: text,
                changed_paths: Vec::new(),
            };
            let exec_res = exec_respond(sandbox, &req)
                .await
                .map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;
            let out = match exec_res {
                Ok(ok_out) => ok_out,
                Err(err) => ExoToolOutcome::ModelError {
                    tool: ExoTool::Respond,
                    error: err,
                },
            };
            let call_val = ExoToolCall::Respond(req);
            let rec = build_turn_record_node(
                turn_id,
                pre_snap,
                demand,
                call_val.clone(),
                out.clone(),
                None,
            );
            state.context_tree.children.push(RoseTree {
                label: ContextNode::TurnRecord(Box::new(rec)),
                children: Vec::new(),
            });
            (Some(call_val), out)
        }
    };

    let sealed_count = u32::try_from(sandbox.checkpoints().len()).unwrap_or(u32::MAX);
    let collapsible = count_collapsible_turn_records(&state.context_tree);
    let event = match &parsed_call_opt {
        Some(call) => outcome_to_transition_event(call, &outcome, sealed_count, collapsible),
        None => ExoTransitionEvent::ModelVisibleError {
            tool: outcome.tool(),
        },
    };
    state.epistemic =
        advance(state.epistemic, &event).map_err(|e| RuntimeError::DomainEnv(Box::new(e)))?;

    Ok((state, outcome))
}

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
    let ep_cfg = default_exo_episode_config(cfg.max_turns);

    let initial_step = EpisodeStep::<InklingTmlV0Protocol, ExoToolOutcome, ExoEpisodeState>::begin_with_bank_resolution(
        initial_env.clone(),
        initial_prefill,
        ep_cfg,
        worker.bank_resolution_policy(),
    )?;

    let mut replay_tape: EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState> =
        EpisodeReplayTape(Vec::new());
    let sandbox_for_exec = Arc::clone(&sandbox_slot);
    let latest_env_slot = Arc::new(std::sync::Mutex::new(initial_env.clone()));
    let latest_env_for_exec = Arc::clone(&latest_env_slot);

    let drive_fut = drive_episode_async(
        initial_step,
        worker,
        move |state, demand| {
            let sb_arc = Arc::clone(&sandbox_for_exec);
            let latest_arc = Arc::clone(&latest_env_for_exec);
            let demand_owned = demand.clone();
            async move {
                let mut sb_guard = sb_arc.lock().await;
                let Some(sb) = sb_guard.as_mut() else {
                    return Err(RuntimeError::invalid_transition(
                        "JjSandbox missing during ExecAction",
                    ));
                };
                let (next_state, out) = execute_gym_turn_step(sb, state, &demand_owned).await?;
                if let Ok(mut guard) = latest_arc.lock() {
                    *guard = next_state.clone();
                }
                Ok((next_state, out))
            }
        },
        |_widget, _ask| async { Ok(SessionInterruptReply::VetoWrite) },
        Some(&mut replay_tape),
    );

    let timeout_dur = Duration::from_secs(task.agent_timeout_secs.max(1));
    let final_env = match tokio::time::timeout(timeout_dur, drive_fut).await {
        Ok(Ok((state, _receipt, _spans))) => state,
        // Episode-level turn budget / cycle stops and wall-clock timeouts salvage the latest
        // in-flight `ExoEpisodeState` + `JjSandbox` patch cleanly.
        Ok(Err(RuntimeError::SessionRun(_))) | Err(_) => latest_env_slot
            .lock()
            .map(|g| g.clone())
            .unwrap_or(initial_env),
        // Worker pipe crashes, protocol violations, and internal harness errors fail closed
        // immediately after shielded container cleanup so broken workers never re-enter `worker_pool`.
        Ok(Err(fatal_err)) => {
            if let Some(sb) = sandbox_slot.lock().await.take() {
                finalizer = finalizer.with_sandbox(Arc::new(sb));
            }
            let _ = finalizer.finalize_shielded().await;
            return Err(fatal_err.into());
        }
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
