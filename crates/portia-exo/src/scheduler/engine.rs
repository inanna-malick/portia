//! Coalgebraic recursive `jj` Parent-Hub `ActorScheduler` engine (`Station U3`).
//!
//! Every node in the supervision tree is a full `13`-opcode coding agent over [`WorkerTransport`],
//! [`ExoEpisodeState`], and [`JjSandbox<P>`], acting as an upstream `jj` merge queue (`OctoMerge`
//! and `WorktreePosture::IntegrationUnverified` guard) and `200_042` / `200_044` Parent-Hub router
//! for its children.

use super::boot::{
    boot_cached_clone_child, boot_doorway_fresh_child, boot_root_actor_slot,
    build_subagent_charter_for_fork, count_turn_records_in_tree, encode_plain_internal,
    resolve_fold_pin_cache, validate_disjoint_sibling_leases, DoorwayCharter,
};
use super::bpe_encoder::PlainBpeEncoder;
use super::{
    ActorNodeId, ActorSchedulerConfig, ActorTurnOutcome, SchedulerError, SupervisorMailboxMsg,
};
use crate::automaton::{
    advance, classify_context_pressure, legal_channels, parse_channel_payload, ExoEpisodeState,
    ExoEpistemicState, ExoTransitionEvent, SessionAccessMode, WorktreePosture,
    DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
};
use crate::dom::snapshot_cursor::stamp_tail_post_replay_snapshot;
use crate::dom::{
    compute_collar4_splice_plan, compute_snapshot_replay_plan, evaluate_fold_program,
    flatten_token_tape, parse_fold_program, pen_spans_to_replay_spans, ContextNode, ContextTree,
    TurnRecordNode,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{
    execute_exo_tool_call, GuestExecPort, GuestOp, GuestOpReply, JjSandbox, ObservationBudgeter,
    MAX_OBSERVATION_BYTES, MAX_SINGLE_READ_LINE_BYTES,
};
use crate::types::{
    normalize_exo_wire_body, ActorId, BashRequest, CommitRequest, EditRequest, EscalateRequest,
    ExoToolCall, ExoToolOutcome, FoldRequest, ForkBootMode, ForkRequest, LineSpanSpec,
    MsgParentRequest, MsgSubagentRequest, NonEmptyVec, OwnedPathSet, PythonRequest, ReadRequest,
    RespondRequest, RewindRequest, RgRequest, SingleFileEdit, SubtaskSpec, TurnId, WorkspaceLease,
    WorkspaceRelPath,
};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoAnchorKind, ExoChannel, ExoDeflatedSiblingsRequest, ExoForkKind,
    ExoRoleEnvelope, ExoSpliceRegime, FramedWireTokens, KvSlotId, ParquetSafetensorsBundlePaths,
    SnapshotId, TmlReasoningEffort, Visit41DeflationWireSpec, DEFAULT_DEFLATED_SIBLING_GAMMA,
    DEFAULT_DEFLATED_SIBLING_STEM_TOKENS, DEFAULT_MAX_RUT_LAG, MAX_DEFLATED_SIBLINGS,
};
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol,
};
use portia_core::relay::{CompletedRelayTurn, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, ExoRoleStance, KvPrefillDisposition,
    LotlNormalizedWireChunk, PenOwner, PrefillSegmentKind,
};
use portia_runtime::{
    CaptureRequest, RuntimeError, SplicedKvSlotOutcome, WorkerFatalError, WorkerTransport,
};
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Content-address `basis_rows` (`[k, D]` `f32` matrix) by SHA-256 (`spec_sha16` = first 16 hex
/// chars) and write tensor `"basis"` (`Dtype::F32`, shape `[k, D]`) idempotently to
/// `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` (`D1`).
pub fn persist_deflation_basis_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<(String, PathBuf), HarnessInternalError> {
    let k = basis_rows.len();
    let d = basis_rows.first().map_or(0, Vec::len);
    if k == 0 || d == 0 {
        return Err(HarnessInternalError::SafetensorsSidecar {
            path: vault_dir.display().to_string(),
            detail: format!("cannot persist empty deflation basis of shape [{k}, {d}]"),
        });
    }

    let total_elems = k
        .checked_mul(d)
        .ok_or_else(|| HarnessInternalError::SafetensorsSidecar {
            path: vault_dir.display().to_string(),
            detail: format!("deflation basis shape [{k}, {d}] overflows usize"),
        })?;
    let total_bytes =
        total_elems
            .checked_mul(4)
            .ok_or_else(|| HarnessInternalError::SafetensorsSidecar {
                path: vault_dir.display().to_string(),
                detail: format!("deflation basis byte length overflows for [{k}, {d}]"),
            })?;

    let mut raw_bytes = Vec::with_capacity(total_bytes);
    let mut hasher = Sha256::new();
    hasher.update(b"exo-visit41-basis-f32-v1\0");
    hasher.update((k as u64).to_le_bytes());
    hasher.update((d as u64).to_le_bytes());

    for (r_idx, row) in basis_rows.iter().enumerate() {
        if row.len() != d {
            return Err(HarnessInternalError::SafetensorsSidecar {
                path: vault_dir.display().to_string(),
                detail: format!(
                    "ragged deflation basis row {r_idx}: expected dim {d}, got {}",
                    row.len()
                ),
            });
        }
        for (c_idx, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(HarnessInternalError::SafetensorsSidecar {
                    path: vault_dir.display().to_string(),
                    detail: format!("non-finite deflation basis element at ({r_idx}, {c_idx})"),
                });
            }
            let canon = if val == 0.0 { 0.0_f32 } else { val };
            raw_bytes.extend_from_slice(&canon.to_le_bytes());
        }
    }
    hasher.update(&raw_bytes);
    let digest_hex = hex::encode(hasher.finalize());
    let spec_sha16 = digest_hex[..16].to_string();

    let specs_dir = vault_dir.join("deflation_specs");
    let target_path = specs_dir.join(format!("{spec_sha16}.safetensors"));
    if target_path.is_file()
        && std::fs::metadata(&target_path).is_ok_and(|meta| meta.len() > 0)
    {
        return Ok((spec_sha16, target_path));
    }

    std::fs::create_dir_all(&specs_dir)?;
    let view = TensorView::new(Dtype::F32, vec![k, d], &raw_bytes).map_err(|err| {
        HarnessInternalError::SafetensorsSidecar {
            path: target_path.display().to_string(),
            detail: format!("invalid TensorView [k={k}, d={d}]: {err}"),
        }
    })?;
    let serialized = safetensors::serialize([("basis", view)], None).map_err(|err| {
        HarnessInternalError::SafetensorsSidecar {
            path: target_path.display().to_string(),
            detail: format!("safetensors serialize failed: {err}"),
        }
    })?;

    let tmp_path = specs_dir.join(format!(
        ".{spec_sha16}.{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tmp_path, &serialized)?;
    if let Err(rename_err) = std::fs::rename(&tmp_path, &target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        if !target_path.is_file() {
            return Err(HarnessInternalError::GuestIo(rename_err));
        }
    }
    Ok((spec_sha16, target_path))
}

/// Persist `basis_rows` to `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` and construct a
/// zero-float-ferry [`Visit41DeflationWireSpec`] (`prior_whitened_vectors: Vec::new()`, `D1`).
pub fn build_deflation_wire_spec_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<Visit41DeflationWireSpec, HarnessInternalError> {
    let (spec_sha16, safetensors_path) = persist_deflation_basis_safetensors(vault_dir, basis_rows)?;
    Ok(Visit41DeflationWireSpec {
        gamma: 1.0,
        prior_whitened_vectors: Vec::new(),
        rut_cosine_threshold: Some(0.98),
        spec_sha16: Some(spec_sha16),
        safetensors_path: Some(safetensors_path),
        safetensors_blob_sha256: None,
        max_rut_lag: DEFAULT_MAX_RUT_LAG,
    })
}

/// Token-indexed `[token_lo, token_hi)` phase/bank span emitted inside [`ActorTurnStreamRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PenSpanWindow {
    pub step_index: usize,
    pub phase: RelayPhase,
    pub pen: PenOwner,
    pub producer_bank: Option<CartridgeBank>,
    pub consumer_bank: CartridgeBank,
    pub token_lo: usize,
    pub token_hi: usize,
}

/// Streaming per-turn telemetry record emitted by [`ActorScheduler`] into `turns_stream.jsonl` and
/// SQLite (`exo_turns`) with zero `2,304`-float vectors (`D1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorTurnStreamRecord {
    pub global_step: u32,
    pub actor_id: ActorId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_actor_id: Option<ActorId>,
    pub turn_id: TurnId,
    pub role_stance: ExoRoleStance,
    pub channel: ExoChannel,
    pub bank_spans: Vec<PenSpanWindow>,
    pub pre_turn_jj_op_id: String,
    pub jj_op_id: String,
    pub jj_commit_id: String,
    pub rng_seed: u64,
    pub posture_after: WorktreePosture,
    pub outcome_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deflation_spec_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_anchor_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub l23_clause_attn_mass: Vec<f32>,
}

/// Lifecycle state of an actor node inside [`ActorScheduler`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ActorRunStatus {
    Runnable,
    WaitingForChildren,
    SuspendedOnParent,
    Completed {
        summary: String,
        changed_paths: Vec<WorkspaceRelPath>,
        jj_commit_id: String,
    },
    Escalated {
        escalation: EscalateRequest,
    },
    Cancelled,
}

const SUPERVISOR_AWAKE_TURN_BUDGET: u32 = 6;

/// Inspection snapshot of a single actor node inside [`ActorScheduler`].
#[derive(Debug, Clone)]
pub struct ActorNodeState {
    pub id: ActorNodeId,
    pub parent: Option<ActorNodeId>,
    pub depth: u32,
    pub kv_slot: KvSlotId,
    pub fork_kind: ExoForkKind,
    pub lease: WorkspaceLease,
    pub episode: ExoEpisodeState,
    pub status: ActorRunStatus,
    pub inbound_mailbox: Vec<SupervisorMailboxMsg>,
    pub active_children: Vec<ActorNodeId>,
    pub completed_unmerged_children: Vec<(ActorNodeId, RespondRequest, String)>,
    pub last_rebased_scaffold_commit: String,
    pub supervisor_awake_turn_budget: u32,
    pub charter: Option<DoorwayCharter>,
    pub boot_splice_outcome: Option<SplicedKvSlotOutcome>,
}

/// Terminal or turn-budget summary returned by [`ActorScheduler::run_until_root_done`].
#[derive(Debug, Clone)]
pub struct SchedulerRunReceipt {
    pub root_id: ActorNodeId,
    pub root_status: ActorRunStatus,
    pub final_root_epistemic: ExoEpistemicState,
    pub final_root_context_tree: ContextTree,
    pub total_turns_executed: u32,
    pub turn_records: Vec<ActorTurnStreamRecord>,
    pub exhausted_turn_budget: bool,
    pub last_turn_pre_state: Option<ExoEpisodeState>,
    pub last_turn_tokens: Vec<u32>,
}

/// Deterministic SHA-256 turn seed derived from `(base_seed, actor_id, turn_id)`.
#[must_use]
pub fn derive_turn_rng_seed(base_seed: u64, actor_id: &ActorId, turn_id: TurnId) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(base_seed.to_le_bytes());
    hasher.update(actor_id.as_str().as_bytes());
    hasher.update([0xFF]);
    hasher.update(turn_id.0.to_le_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(bytes)
}

fn build_pen_span_windows(spans: &[PenSpanRecord]) -> Vec<PenSpanWindow> {
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        let lo = cursor;
        let hi = lo.saturating_add(span.token_ids.len());
        cursor = hi;
        out.push(PenSpanWindow {
            step_index: span.step_index,
            phase: span.phase,
            pen: span.pen,
            producer_bank: span.producer_bank,
            consumer_bank: span.consumer_bank,
            token_lo: lo,
            token_hi: hi,
        });
    }
    out
}

fn placeholder_call_for_decode_failure(channel: ExoChannel, raw_payload: &str) -> ExoToolCall {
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

fn build_turn_record_for_completed(
    turn_id: TurnId,
    pre_turn_snapshot: Option<SnapshotId>,
    post_turn_snapshot: Option<SnapshotId>,
    completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
    call: ExoToolCall,
    outcome: ExoToolOutcome,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<TurnRecordNode, HarnessInternalError> {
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
                    RelayPhase::ThinkingBody | RelayPhase::PostModePrefill | RelayPhase::PlanBody
                )
            })
            .map(|s| s.text.strip_suffix("<|end_message|>").unwrap_or(&s.text))
            .collect();
        if span_cot.is_empty() {
            Some(completed.plan.clone())
        } else {
            Some(span_cot)
        }
    } else {
        None
    };
    let raw_payload = completed.action.raw_payload.clone();
    let action_wire_text = if completed.full_wire_text.is_empty() {
        completed.payload.clone()
    } else {
        completed.full_wire_text.clone()
    };
    let raw_span_tokens: Vec<u32> = completed
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();
    let action_tokens = FramedWireTokens::try_from_validated(raw_span_tokens)
        .map_err(HarnessInternalError::TokenFraming)?;
    let action_bank = completed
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
            let normalized = normalize_exo_wire_body(rendered_wire_body);
            let tool_bpe = encode_plain_internal(bpe_encoder, channel.as_str())?;
            let body_bpe = encode_plain_internal(bpe_encoder, &normalized)?;
            (
                normalized,
                FramedWireTokens::frame_named_tool_obs(&tool_bpe, &body_bpe),
            )
        }
        ExoToolOutcome::ModelError { error, .. } => {
            let msg = normalize_exo_wire_body(&error.to_string());
            let err_bpe = encode_plain_internal(bpe_encoder, &msg)?;
            (msg, FramedWireTokens::frame_tool_error(&err_bpe))
        }
    };

    let action_spans = pen_spans_to_replay_spans(&completed.spans);

    Ok(TurnRecordNode {
        turn_id,
        pre_turn_snapshot,
        post_turn_snapshot,
        retained_thinking_md,
        raw_payload,
        call,
        action_wire_text,
        action_tokens,
        action_bank,
        action_pen: PenOwner::PayloadPen,
        action_spans,
        outcome,
        obs_wire_text,
        obs_tokens,
        obs_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
    })
}

async fn rewind_tree_to_turn_in_sandbox<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    tree: &ContextTree,
    to_turn: TurnId,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ContextTree, HarnessInternalError> {
    let before_children = &tree.children;
    let last_charter_idx = before_children
        .iter()
        .rposition(|c| matches!(c.label, ContextNode::UserGoal { .. }))
        .unwrap_or(0);
    let mut after_children = Vec::with_capacity(before_children.len());

    for (idx, child) in before_children.iter().enumerate() {
        if idx <= last_charter_idx {
            after_children.push(child.clone());
            continue;
        }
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
                    .exec_active_guest_op(GuestOp::Read(ReadRequest {
                        spans: NonEmptyVec::singleton(LineSpanSpec {
                            path: path.clone(),
                            lo: Some(*lo),
                            hi: Some(*hi),
                        }),
                    }))
                    .await?;
                if let GuestOpReply::ReadDone { excerpts, .. } = rd {
                    if let Some(excerpt) = excerpts.into_iter().next() {
                        let wire_text = normalize_exo_wire_body(&format!(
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
                        let plain = encode_plain_internal(bpe_encoder, &wire_text)?;
                        let tokens =
                            FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &plain);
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

fn format_mailbox_envelope(msg: &SupervisorMailboxMsg) -> (ExoRoleEnvelope, String, String, String) {
    let (role, title, tag, raw_body) = match msg {
        SupervisorMailboxMsg::FromParent {
            from,
            directive,
            granted_paths,
        } => {
            let mut body = format!("[from supervisor `{from}`]\n{}", directive.trim());
            if !granted_paths.is_empty() {
                let joined = granted_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                body.push_str(&format!("\ngranted_paths: [{joined}]"));
            }
            (
                ExoRoleEnvelope::Parent,
                format!("parent:{from}"),
                "msg_parent_directive".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::FromChild { child, request } => {
            let mut body = format!(
                "[from subagent `{child}` blocking={}]\nintent: {}",
                request.blocking,
                request.intent.trim()
            );
            if let Some(sym) = &request.symbol {
                body.push_str(&format!("\nsymbol: {sym}"));
            }
            if let Some(sig) = &request.sig {
                body.push_str(&format!("\nsig: {sig}"));
            }
            (
                ExoRoleEnvelope::Child,
                format!("child:{child}"),
                "msg_child_request".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildCompleted {
            child,
            summary,
            merged_paths,
            jj_commit_id,
        } => {
            let paths_txt = if merged_paths.is_empty() {
                "[]".to_string()
            } else {
                merged_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let body = format!(
                "[subagent `{child}` integrated commit={jj_commit_id} paths={paths_txt}]\n{}",
                summary.trim()
            );
            (
                ExoRoleEnvelope::Child,
                format!("child_done:{child}"),
                "child_completed".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildEscalated { child, escalation } => {
            let opts = escalation.options.as_slice().join(" | ");
            let body = format!(
                "[subagent `{child}` escalated]\nblocker: {}\noptions: {opts}",
                escalation.blocker.trim()
            );
            (
                ExoRoleEnvelope::Child,
                format!("child_escalated:{child}"),
                "child_escalated".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildMergeConflict {
            children,
            conflicted_paths,
        } => {
            let paths_txt = if conflicted_paths.is_empty() {
                "[]".to_string()
            } else {
                conflicted_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let commits_txt = children
                .iter()
                .map(|(cid, sha, _)| format!("{cid}={sha}"))
                .collect::<Vec<_>>()
                .join(", ");
            let summaries_txt = children
                .iter()
                .map(|(cid, sha, summary)| format!("- `{cid}` (commit `{sha}`): {}", summary.trim()))
                .collect::<Vec<_>>()
                .join("\n");
            let body = format!(
                "[octo-merge conflict — parent workspace rewound cleanly; conflicted_paths=[{paths_txt}]; unmerged_commits=[{commits_txt}]]\nInspect unmerged child commits (e.g. `jj show <commit>`) or apply changes manually before running checks:\n{summaries_txt}"
            );
            (
                ExoRoleEnvelope::Child,
                "child_merge_conflict".to_string(),
                "child_merge_conflict".to_string(),
                body,
            )
        }
    };
    let budgeted = ObservationBudgeter::budget_inline_text(
        &raw_body,
        MAX_OBSERVATION_BYTES.saturating_sub(256),
        MAX_SINGLE_READ_LINE_BYTES,
    );
    (role, title, tag, normalize_exo_wire_body(&budgeted))
}

fn format_recoverable_fork_error(err: &SchedulerError) -> String {
    match err {
        SchedulerError::OverlappingOwnedPaths { left, right, path } => format!(
            "{err}; assign disjoint `owned_paths` prefixes to `{left}` and `{right}` (collided on `{path}`) or use `kind: \"speculative\"`"
        ),
        SchedulerError::DuplicateActor { actor } => format!(
            "{err}; choose a fresh subtask `name` not already spawned under `{actor}`"
        ),
        SchedulerError::MaxForkFanoutExceeded { .. } | SchedulerError::MaxTreeDepthExceeded { .. } => {
            format!("{err}; reduce subtask fanout/depth or execute the remaining steps directly")
        }
        SchedulerError::UnknownActor { .. }
        | SchedulerError::DeadlockedActors { .. }
        | SchedulerError::IntegrationConflict { .. }
        | SchedulerError::Harness(_)
        | SchedulerError::Runtime(_) => err.to_string(),
    }
}

/// Coalgebraic Parent-Hub `ActorScheduler` parameterized over any [`GuestExecPort`].
pub struct ActorScheduler<P: GuestExecPort> {
    config: ActorSchedulerConfig,
    base_seed: u64,
    root_id: ActorNodeId,
    sandbox: JjSandbox<P>,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    nodes: BTreeMap<ActorNodeId, ActorRuntimeNode>,
    spawn_order: Vec<ActorNodeId>,
    lru_gpu_slots: Vec<KvSlotId>,
    turn_records: Vec<ActorTurnStreamRecord>,
    total_turns_executed: u32,
    capture_request: CaptureRequest,
    deflation_vault_dir: Option<PathBuf>,
    last_turn_pre_state: Option<ExoEpisodeState>,
    last_turn_tokens: Vec<u32>,
}

type ActorRuntimeNode = ActorNodeState;

struct PreparedActorTurn {
    actor_id: ActorNodeId,
    parent_actor_id: Option<ActorId>,
    kv_slot: KvSlotId,
    turn_idx_u32: u32,
    role_stance: ExoRoleStance,
    pre_turn_episode_state: ExoEpisodeState,
    pre_digest_op_id: String,
    pre_digest_commit_id: String,
    pre_snap: Option<SnapshotId>,
    post_snap: Option<SnapshotId>,
    turn_spec: ExoIsaTurnRequestSpec,
}

impl<P: GuestExecPort> ActorScheduler<P> {
    /// Boot the root actor on `worker` + `sandbox` and construct an [`ActorScheduler`].
    pub async fn boot_root<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        goal_markdown: &str,
        effort: TmlReasoningEffort,
        config: ActorSchedulerConfig,
        base_seed: u64,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
    ) -> Result<Self, SchedulerError> {
        let root_actor = sandbox.lease().actor_id.clone();
        let root_id = ActorNodeId(root_actor.clone());
        let root_slot = config.resolve_actor_kv_slot(&root_id);
        let root_lease = sandbox.lease().clone();
        let access_mode = if root_lease.read_only {
            SessionAccessMode::ReadOnly
        } else {
            SessionAccessMode::ReadWrite
        };

        sandbox.select_actor(&root_actor)?;
        let initial_scaffold = sandbox.actor_effective_commit(&root_actor).await?;
        let mut root_episode = boot_root_actor_slot(
            worker,
            &root_slot,
            goal_markdown,
            effort,
            ExoRoleStance::Coordinator,
            access_mode,
            bpe_encoder.as_ref(),
        )?;
        root_episode.epistemic.has_writable_paths = root_lease.has_writable_paths();

        let mut lru_gpu_slots = vec![root_slot.clone()];
        let max_gpu = config.max_concurrent_gpu_slots.max(1);
        lru_gpu_slots.truncate(max_gpu);
        if config
            .kv_slot_prefix
            .as_deref()
            .map(str::trim)
            .is_none_or(str::is_empty)
        {
            worker.page_inactive_slots(lru_gpu_slots.clone())?;
        }

        let mut nodes = BTreeMap::new();
        nodes.insert(
            root_id.clone(),
            ActorNodeState {
                id: root_id.clone(),
                parent: None,
                depth: 0,
                kv_slot: root_slot,
                fork_kind: ExoForkKind::Subtasks,
                lease: root_lease,
                episode: root_episode,
                status: ActorRunStatus::Runnable,
                inbound_mailbox: Vec::new(),
                active_children: Vec::new(),
                completed_unmerged_children: Vec::new(),
                last_rebased_scaffold_commit: initial_scaffold,
                supervisor_awake_turn_budget: 0,
                charter: None,
                boot_splice_outcome: None,
            },
        );

        Ok(Self {
            config,
            base_seed,
            root_id: root_id.clone(),
            sandbox,
            bpe_encoder,
            nodes,
            spawn_order: vec![root_id],
            lru_gpu_slots,
            turn_records: Vec::new(),
            total_turns_executed: 0,
            capture_request: CaptureRequest::none(),
            deflation_vault_dir: None,
            last_turn_pre_state: None,
            last_turn_tokens: Vec::new(),
        })
    }

    #[must_use]
    pub fn with_capture_request(mut self, capture: CaptureRequest) -> Self {
        self.capture_request = capture;
        self
    }

    /// Configure an episode vault directory where armed `Visit-41` deflation bases are
    /// content-addressed to `deflation_specs/<spec_sha16>.safetensors` instead of inline JSON (`D1`).
    #[must_use]
    pub fn with_deflation_vault_dir(mut self, vault_dir: impl Into<PathBuf>) -> Self {
        self.deflation_vault_dir = Some(vault_dir.into());
        self
    }

    #[must_use]
    pub const fn config(&self) -> &ActorSchedulerConfig {
        &self.config
    }

    #[must_use]
    pub const fn root_id(&self) -> &ActorNodeId {
        &self.root_id
    }

    #[must_use]
    pub fn sandbox(&self) -> &JjSandbox<P> {
        &self.sandbox
    }

    pub fn sandbox_mut(&mut self) -> &mut JjSandbox<P> {
        &mut self.sandbox
    }

    #[must_use]
    pub fn into_sandbox(self) -> JjSandbox<P> {
        self.sandbox
    }

    #[must_use]
    pub fn node(&self, id: &ActorNodeId) -> Option<&ActorNodeState> {
        self.nodes.get(id)
    }

    #[must_use]
    pub fn nodes(&self) -> &BTreeMap<ActorNodeId, ActorNodeState> {
        &self.nodes
    }

    #[must_use]
    pub fn turn_records(&self) -> &[ActorTurnStreamRecord] {
        &self.turn_records
    }

    #[must_use]
    pub const fn total_turns_executed(&self) -> u32 {
        self.total_turns_executed
    }

    #[must_use]
    pub fn is_root_terminal(&self) -> bool {
        self.nodes.get(&self.root_id).is_some_and(|n| {
            matches!(
                n.status,
                ActorRunStatus::Completed { .. }
                    | ActorRunStatus::Escalated { .. }
                    | ActorRunStatus::Cancelled
            )
        })
    }

    fn touch_gpu_slots<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        pinned: &[KvSlotId],
    ) -> Result<(), SchedulerError> {
        for slot in pinned.iter().rev() {
            self.lru_gpu_slots.retain(|s| s != slot);
            self.lru_gpu_slots.insert(0, slot.clone());
        }
        let live_slots: BTreeSet<KvSlotId> = self
            .nodes
            .values()
            .filter(|n| {
                matches!(
                    n.status,
                    ActorRunStatus::Runnable
                        | ActorRunStatus::WaitingForChildren
                        | ActorRunStatus::SuspendedOnParent
                )
            })
            .map(|n| n.kv_slot.clone())
            .collect();
        self.lru_gpu_slots.retain(|s| live_slots.contains(s));
        let budget = self.config.max_concurrent_gpu_slots.max(1).max(pinned.len());
        let resident: Vec<KvSlotId> = self.lru_gpu_slots.iter().take(budget).cloned().collect();
        if self
            .config
            .kv_slot_prefix
            .as_deref()
            .map(str::trim)
            .is_none_or(str::is_empty)
        {
            worker.page_inactive_slots(resident)?;
        }
        Ok(())
    }

    fn refresh_actor_epistemic_pressure(&mut self, actor_id: &ActorNodeId) {
        let has_suspended = self
            .nodes
            .get(actor_id)
            .map(|n| n.active_children.clone())
            .unwrap_or_default()
            .iter()
            .any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
        let soft_cap = self.config.soft_fold_context_tokens;
        let hard_cap = self.config.hard_fold_context_tokens;
        if let Some(node) = self.nodes.get_mut(actor_id) {
            let total_tokens = flatten_token_tape(&node.episode.context_tree).total_tokens;
            let collapsible = count_turn_records_in_tree(&node.episode.context_tree);
            node.episode.epistemic.collapsible_turns = collapsible;
            node.episode.epistemic.has_suspended_children = has_suspended;
            node.episode.epistemic.context_pressure = classify_context_pressure(
                total_tokens,
                node.episode.epistemic.turns_elapsed,
                collapsible,
                node.episode.epistemic.consecutive_folds,
                soft_cap,
                hard_cap,
            );
        }
    }

    fn drop_actor_kv_slot<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        slot: &KvSlotId,
    ) -> Result<(), SchedulerError> {
        self.lru_gpu_slots.retain(|s| s != slot);
        let _ = worker.drop_kv_slot(slot.as_str())?;
        Ok(())
    }

    fn cancel_descendant_subtree<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        supervisor_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let children = self
            .nodes
            .get_mut(supervisor_id)
            .map(|n| std::mem::take(&mut n.active_children))
            .unwrap_or_default();
        for cid in children {
            self.cancel_descendant_subtree(worker, &cid)?;
            let slot_opt = self.nodes.get_mut(&cid).map(|c| {
                c.status = ActorRunStatus::Cancelled;
                c.kv_slot.clone()
            });
            if let Some(slot) = slot_opt {
                self.drop_actor_kv_slot(worker, &slot)?;
            }
        }
        Ok(())
    }

    fn maybe_inject_soft_high_water_warning(
        &self,
        actor_id: &ActorNodeId,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        outcome: &mut ExoToolOutcome,
    ) {
        let soft_cap = self.config.soft_fold_context_tokens;
        let hard_cap = self.config.hard_fold_context_tokens;
        if soft_cap == 0 {
            return;
        }
        let ExoToolOutcome::Ok {
            channel,
            rendered_wire_body,
            ..
        } = outcome
        else {
            return;
        };
        let Some(node) = self.nodes.get(actor_id) else {
            return;
        };
        let next_collapsible = count_turn_records_in_tree(&node.episode.context_tree) + 1;
        if next_collapsible < 2 {
            return;
        }
        let existing_tokens = flatten_token_tape(&node.episode.context_tree).total_tokens;
        let action_tokens: usize = completed.spans.iter().map(|s| s.token_ids.len()).sum();
        let normalized_obs = normalize_exo_wire_body(rendered_wire_body);
        let obs_tokens_est = match (
            encode_plain_internal(self.bpe_encoder.as_ref(), channel.as_str()),
            encode_plain_internal(self.bpe_encoder.as_ref(), &normalized_obs),
        ) {
            (Ok(t_bpe), Ok(b_bpe)) => {
                FramedWireTokens::frame_named_tool_obs(&t_bpe, &b_bpe).len()
            }
            _ => normalized_obs.len() / 3 + 6,
        };
        let projected = existing_tokens + action_tokens + obs_tokens_est;
        if projected < soft_cap {
            return;
        }
        let footer = if hard_cap > 0 && projected >= hard_cap {
            format!(
                "[context_pressure=hard_fold_required tokens={projected}/{hard_cap} -- next turn requires fold to compact stale turns]"
            )
        } else if hard_cap > 0 {
            format!(
                "[context_pressure=soft_high_water tokens={projected}/{hard_cap} -- run fold soon to compact stale turns]"
            )
        } else {
            format!(
                "[context_pressure=soft_high_water tokens={projected} -- run fold soon to compact stale turns]"
            )
        };
        *rendered_wire_body = ObservationBudgeter::budget_with_preserved_footer(
            rendered_wire_body,
            &footer,
            MAX_OBSERVATION_BYTES,
            MAX_SINGLE_READ_LINE_BYTES,
        );
    }

    fn select_next_actor(&mut self) -> Result<Option<ActorNodeId>, SchedulerError> {
        if self.is_root_terminal() {
            return Ok(None);
        }

        // Wake any `WaitingForChildren` supervisor that received an inbound mailbox message.
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get_mut(id) {
                if node.status == ActorRunStatus::WaitingForChildren
                    && !node.inbound_mailbox.is_empty()
                {
                    node.status = ActorRunStatus::Runnable;
                    if !node.active_children.is_empty() {
                        node.supervisor_awake_turn_budget =
                            node.supervisor_awake_turn_budget.max(SUPERVISOR_AWAKE_TURN_BUDGET);
                    }
                }
            }
        }

        // Priority 1: Runnable supervisor with active children (`!active_children.is_empty()`),
        // pending inbound mailbox, or a child suspended on it (`blocking=true`).
        for id in &self.spawn_order {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable {
                continue;
            }
            let has_suspended_child = node.active_children.iter().any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
            if !node.active_children.is_empty()
                || !node.inbound_mailbox.is_empty()
                || has_suspended_child
            {
                return Ok(Some(id.clone()));
            }
        }

        // Priority 2: Deepest runnable actor (subagents before supervisors).
        let mut best: Option<(u32, ActorNodeId)> = None;
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get(id) {
                if node.status == ActorRunStatus::Runnable {
                    let replace = match &best {
                        None => true,
                        Some((best_depth, _)) => node.depth > *best_depth,
                    };
                    if replace {
                        best = Some((node.depth, id.clone()));
                    }
                }
            }
        }
        if let Some((_, chosen)) = best {
            return Ok(Some(chosen));
        }

        let suspended_actors = self
            .nodes
            .values()
            .filter(|n| {
                matches!(
                    n.status,
                    ActorRunStatus::WaitingForChildren | ActorRunStatus::SuspendedOnParent
                )
            })
            .count();
        Err(SchedulerError::DeadlockedActors { suspended_actors })
    }

    fn drain_actor_mailbox<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let (slot, pending) = {
            let Some(node) = self.nodes.get_mut(actor_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: actor_id.clone(),
                });
            };
            if node.inbound_mailbox.is_empty() {
                return Ok(());
            }
            (
                node.kv_slot.clone(),
                std::mem::take(&mut node.inbound_mailbox),
            )
        };

        self.touch_gpu_slots(worker, std::slice::from_ref(&slot))?;
        worker.select_kv_slot(slot.as_str());

        for msg in pending {
            let (role, title, header_tag, body) = format_mailbox_envelope(&msg);
            let header_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &header_tag)?;
            let body_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &body)?;
            let framed = FramedWireTokens::frame_exo_role_obs(role, &header_bpe, &body_bpe);
            let wire = format!(
                "{}{header_tag}<|content_text|>{body}<|end_message|>",
                role.token_str()
            );
            worker.prefill(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                LotlNormalizedWireChunk::from_user_prompt_envelope(wire.clone()),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            if let Some(node) = self.nodes.get_mut(actor_id) {
                node.episode.context_tree.children.push(RoseTree {
                    label: ContextNode::FoldedSection {
                        title,
                        markdown_body: body,
                        wire_text: wire,
                        tokens: framed,
                        post_node_snapshot: None,
                    },
                    children: Vec::new(),
                });
            }
        }
        Ok(())
    }

    async fn rebase_children_if_parent_advanced(
        &mut self,
        parent_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let (active_children, prev_scaffold) = {
            let Some(parent_node) = self.nodes.get(parent_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: parent_id.clone(),
                });
            };
            if parent_node.active_children.is_empty() {
                return Ok(());
            }
            (
                parent_node.active_children.clone(),
                parent_node.last_rebased_scaffold_commit.clone(),
            )
        };

        let current_parent_commit = self
            .sandbox
            .actor_effective_commit(parent_id.actor_id())
            .await?;
        if current_parent_commit == prev_scaffold {
            return Ok(());
        }

        self.sandbox.select_actor(parent_id.actor_id())?;
        let pre_rebase_op_id = self.sandbox.tracked_tree_digest().await?.jj_op_id;
        let child_stances: Vec<(ActorNodeId, bool)> = active_children
            .iter()
            .map(|cid| {
                let is_reviewer = self
                    .nodes
                    .get(cid)
                    .is_some_and(|n| n.episode.epistemic.role_stance == ExoRoleStance::Reviewer);
                (cid.clone(), !is_reviewer)
            })
            .collect();

        let child_actors: Vec<ActorId> = active_children
            .iter()
            .map(|cid| cid.actor_id().clone())
            .collect();
        let outcomes = self
            .sandbox
            .rebase_children_onto_updated_scaffold(&current_parent_commit, &child_actors)
            .await?;

        if let Some(conflicted) = outcomes.iter().find(|r| r.has_conflicts) {
            let paths = conflicted
                .conflicted_paths
                .iter()
                .map(WorkspaceRelPath::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            let conflict_child = ActorNodeId(conflicted.child_actor.clone());
            self.sandbox.rewind_to_op(&pre_rebase_op_id).await?;
            for (cid, restore_cmp) in child_stances {
                let _ = self.sandbox.restore_actor_scaffold_rev(
                    cid.actor_id(),
                    prev_scaffold.clone(),
                    restore_cmp,
                );
            }
            if let Some(parent_node) = self.nodes.get_mut(parent_id) {
                parent_node.last_rebased_scaffold_commit = current_parent_commit.clone();
                parent_node
                    .inbound_mailbox
                    .push(SupervisorMailboxMsg::FromChild {
                        child: conflict_child,
                        request: MsgParentRequest {
                            intent: format!(
                                "[auto-rebase onto updated @scaffold `{current_parent_commit}` conflicted on [{paths}] and was rewound cleanly; coordinate via msg_subagent or resolve at merge time]"
                            ),
                            symbol: None,
                            sig: None,
                            blocking: false,
                        },
                    });
                parent_node.supervisor_awake_turn_budget = SUPERVISOR_AWAKE_TURN_BUDGET;
                if parent_node.status == ActorRunStatus::WaitingForChildren {
                    parent_node.status = ActorRunStatus::Runnable;
                }
            }
            return Ok(());
        }

        if let Some(parent_node) = self.nodes.get_mut(parent_id) {
            parent_node.last_rebased_scaffold_commit = current_parent_commit;
        }
        Ok(())
    }

    fn resolve_child_actor_id(
        parent_id: &ActorNodeId,
        raw_name: &str,
    ) -> Result<ActorNodeId, SchedulerError> {
        let clean = raw_name.trim().trim_matches('/');
        let candidate = if parent_id.actor_id() == &ActorId::root() {
            clean.to_string()
        } else {
            format!("{}/{clean}", parent_id.actor_id())
        };
        let actor_id = ActorId::new(candidate).map_err(HarnessInternalError::ActorId)?;
        Ok(ActorNodeId(actor_id))
    }

    async fn handle_fork_request<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        parent_id: &ActorNodeId,
        fork_req: &ForkRequest,
        parent_pre_fork_snapshot: Option<&SnapshotId>,
    ) -> Result<String, SchedulerError> {
        let subtasks = fork_req.subtasks.as_slice();
        if subtasks.len() > self.config.max_children_per_fork {
            return Err(SchedulerError::MaxForkFanoutExceeded {
                requested_children: subtasks.len(),
                max_children_per_fork: self.config.max_children_per_fork,
            });
        }

        let (
            parent_depth,
            parent_slot,
            parent_role_stance,
            parent_clause_spans,
            parent_tree,
            existing_active_children,
        ) = {
            let Some(parent) = self.nodes.get(parent_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: parent_id.clone(),
                });
            };
            (
                parent.depth,
                parent.kv_slot.clone(),
                parent.episode.epistemic.role_stance,
                parent.episode.clause_token_spans.clone(),
                parent.episode.context_tree.clone(),
                parent.active_children.clone(),
            )
        };

        let requested_depth = parent_depth.saturating_add(1);
        if requested_depth > self.config.max_tree_depth {
            return Err(SchedulerError::MaxTreeDepthExceeded {
                requested_depth,
                max_tree_depth: self.config.max_tree_depth,
            });
        }

        // Resolve child IDs & leases, checking duplicates and pairwise disjointness across siblings.
        let mut planned_children: Vec<(ActorNodeId, WorkspaceLease, SubtaskSpec)> =
            Vec::with_capacity(subtasks.len());
        let mut lease_check_list: Vec<(ActorNodeId, WorkspaceLease)> = Vec::new();

        for existing_cid in &existing_active_children {
            if let Some(existing_node) = self.nodes.get(existing_cid) {
                lease_check_list.push((existing_cid.clone(), existing_node.lease.clone()));
            }
        }

        for sub in subtasks {
            let child_id = Self::resolve_child_actor_id(parent_id, &sub.name)?;
            if self.nodes.contains_key(&child_id)
                || planned_children.iter().any(|(cid, _, _)| cid == &child_id)
            {
                return Err(SchedulerError::DuplicateActor { actor: child_id });
            }

            let is_reviewer = sub.role_stance == ExoRoleStance::Reviewer;
            let effective_owned = if is_reviewer {
                OwnedPathSet::Prefixes(BTreeSet::new())
            } else {
                sub.owned_paths.clone()
            };
            let lease_for_disjoint_check = WorkspaceLease {
                actor_id: child_id.actor_id().clone(),
                owned_paths: effective_owned.clone(),
                read_only: is_reviewer,
            };
            lease_check_list.push((child_id.clone(), lease_for_disjoint_check));

            let runtime_lease = WorkspaceLease {
                actor_id: child_id.actor_id().clone(),
                owned_paths: effective_owned,
                read_only: false,
            };
            planned_children.push((child_id, runtime_lease, sub.clone()));
        }

        validate_disjoint_sibling_leases(fork_req.kind, &lease_check_list)?;

        let parent_scaffold_commit = self
            .sandbox
            .actor_effective_commit(parent_id.actor_id())
            .await?;
        let base_git_rev = self.sandbox.base_git_rev().to_string();

        let mut spawned_labels = Vec::with_capacity(planned_children.len());
        let mut spawned_ids = Vec::with_capacity(planned_children.len());

        for (idx, (child_id, child_lease, subtask)) in planned_children.into_iter().enumerate() {
            let spawned_ws = self
                .sandbox
                .spawn_child_workspace(
                    parent_id.actor_id(),
                    child_id.actor_id(),
                    child_lease.clone(),
                )
                .await?;

            // Collect sibling owned_paths sets so double-blind children never see sibling files in @scaffold diff!
            let mut excluded_sibling_sets: Vec<OwnedPathSet> = Vec::new();
            for (sib_idx, sib_spec) in subtasks.iter().enumerate() {
                if sib_idx == idx {
                    continue;
                }
                if matches!(sib_spec.owned_paths, OwnedPathSet::Prefixes(_)) {
                    excluded_sibling_sets.push(sib_spec.owned_paths.clone());
                }
            }

            let filtered_diff = self
                .sandbox
                .diff_between_commits_filtered(
                    &base_git_rev,
                    &spawned_ws.scaffold_commit_id,
                    &excluded_sibling_sets,
                )
                .await?;

            let (access_mode, initial_posture) = if subtask.role_stance == ExoRoleStance::Reviewer {
                self.sandbox
                    .set_actor_comparison_base(child_id.actor_id(), base_git_rev.clone())?;
                self.sandbox
                    .set_actor_lease(child_id.actor_id(), child_lease.clone())?;
                self.sandbox.select_actor(child_id.actor_id())?;
                let rev_digest = self.sandbox.tracked_tree_digest().await?;
                let posture = if rev_digest.non_empty_vs_base {
                    WorktreePosture::DirtyUnverified
                } else {
                    WorktreePosture::Clean
                };
                (SessionAccessMode::ReadWrite, posture)
            } else {
                (SessionAccessMode::ReadWrite, WorktreePosture::Clean)
            };

            let mut charter_subtask = subtask.clone();
            if fork_req.kind == ExoForkKind::Speculative {
                if let Some(first_sub) = subtasks.first() {
                    if first_sub.role_stance == subtask.role_stance
                        && first_sub.owned_paths == subtask.owned_paths
                    {
                        charter_subtask.contract = first_sub.contract.clone();
                    }
                }
            }
            let charter = build_subagent_charter_for_fork(
                parent_id,
                &child_id,
                &charter_subtask,
                fork_req.kind,
                child_lease.read_only,
                &filtered_diff,
            );
            let child_slot = self.config.resolve_actor_kv_slot(&child_id);

            let (mut child_episode, boot_splice_outcome) = match &subtask.boot_mode {
                ForkBootMode::DoorwayFresh => {
                    self.touch_gpu_slots(worker, std::slice::from_ref(&child_slot))?;
                    let ep = boot_doorway_fresh_child(
                        worker,
                        &child_slot,
                        &charter,
                        subtask.role_stance,
                        access_mode,
                        initial_posture,
                        self.bpe_encoder.as_ref(),
                    )?;
                    (ep, None)
                }
                ForkBootMode::CachedClone { boot_trim_script } => {
                    self.touch_gpu_slots(worker, &[child_slot.clone(), parent_slot.clone()])?;
                    boot_cached_clone_child(
                        worker,
                        &mut self.sandbox,
                        &parent_slot,
                        parent_role_stance,
                        &parent_clause_spans,
                        parent_pre_fork_snapshot,
                        &child_id,
                        &child_slot,
                        &parent_tree,
                        &charter,
                        boot_trim_script.as_deref(),
                        subtask.role_stance,
                        access_mode,
                        initial_posture,
                        self.bpe_encoder.as_ref(),
                    )
                    .await?
                }
            };
            child_episode.epistemic.has_writable_paths = child_lease.has_writable_paths();

            spawned_labels.push(format!("{} ({:?})", child_id, subtask.role_stance));
            spawned_ids.push(child_id.clone());
            self.spawn_order.push(child_id.clone());
            self.nodes.insert(
                child_id.clone(),
                ActorNodeState {
                    id: child_id,
                    parent: Some(parent_id.clone()),
                    depth: requested_depth,
                    kv_slot: child_slot,
                    fork_kind: fork_req.kind,
                    lease: child_lease,
                    episode: child_episode,
                    status: ActorRunStatus::Runnable,
                    inbound_mailbox: Vec::new(),
                    active_children: Vec::new(),
                    completed_unmerged_children: Vec::new(),
                    last_rebased_scaffold_commit: spawned_ws.scaffold_commit_id,
                    supervisor_awake_turn_budget: 0,
                    charter: Some(charter),
                    boot_splice_outcome,
                },
            );
        }

        if let Some(parent) = self.nodes.get_mut(parent_id) {
            parent.last_rebased_scaffold_commit = parent_scaffold_commit;
            parent.active_children.extend(spawned_ids);
        }
        let budget_slots: Vec<KvSlotId> = self.lru_gpu_slots.clone();
        self.touch_gpu_slots(worker, &budget_slots[..budget_slots.len().min(1)])?;

        Ok(format!(
            "spawned {} subagent(s): {}",
            spawned_labels.len(),
            spawned_labels.join(", ")
        ))
    }

    async fn integrate_completed_child<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        child_id: &ActorNodeId,
        response: &RespondRequest,
    ) -> Result<(), SchedulerError> {
        let (parent_id_opt, child_slot, fork_kind) = {
            let Some(child_node) = self.nodes.get(child_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: child_id.clone(),
                });
            };
            (
                child_node.parent.clone(),
                child_node.kv_slot.clone(),
                child_node.fork_kind,
            )
        };

        let child_commit = self
            .sandbox
            .actor_effective_commit(child_id.actor_id())
            .await?;

        if let Some(child_node) = self.nodes.get_mut(child_id) {
            child_node.status = ActorRunStatus::Completed {
                summary: response.summary.clone(),
                changed_paths: response.changed_paths.clone(),
                jj_commit_id: child_commit.clone(),
            };
        }

        let Some(parent_id) = parent_id_opt else {
            return Ok(());
        };

        self.drop_actor_kv_slot(worker, &child_slot)?;

        // Speculative forks: first verified `Respond` wins and cancels sibling speculative slots.
        if fork_kind == ExoForkKind::Speculative {
            let sibling_losers: Vec<(ActorNodeId, KvSlotId)> = {
                let Some(parent_node) = self.nodes.get(&parent_id) else {
                    return Err(SchedulerError::UnknownActor { actor: parent_id });
                };
                parent_node
                    .active_children
                    .iter()
                    .filter(|cid| *cid != child_id)
                    .filter_map(|cid| self.nodes.get(cid).map(|n| (cid.clone(), n.kv_slot.clone())))
                    .collect()
            };
            for (loser_id, loser_slot) in sibling_losers {
                self.cancel_descendant_subtree(worker, &loser_id)?;
                self.drop_actor_kv_slot(worker, &loser_slot)?;
                if let Some(loser_node) = self.nodes.get_mut(&loser_id) {
                    loser_node.status = ActorRunStatus::Cancelled;
                }
            }
            if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                parent_node.active_children.clear();
                parent_node.completed_unmerged_children.clear();
                parent_node.completed_unmerged_children.push((
                    child_id.clone(),
                    response.clone(),
                    child_commit,
                ));
            }
        } else if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
            parent_node.active_children.retain(|cid| cid != child_id);
            parent_node.completed_unmerged_children.push((
                child_id.clone(),
                response.clone(),
                child_commit,
            ));
        }

        let should_octo_merge = self
            .nodes
            .get(&parent_id)
            .is_some_and(|p| p.active_children.is_empty() && !p.completed_unmerged_children.is_empty());

        if should_octo_merge {
            let batch = self
                .nodes
                .get_mut(&parent_id)
                .map(|p| std::mem::take(&mut p.completed_unmerged_children))
                .unwrap_or_default();

            let commit_pairs: Vec<(ActorId, String)> = batch
                .iter()
                .map(|(cid, _, sha)| (cid.actor_id().clone(), sha.clone()))
                .collect();
            let merge_msg = format!(
                "octo-merge {} subagent(s) into {}",
                commit_pairs.len(),
                parent_id
            );
            let merge_out = self
                .sandbox
                .octo_merge_children(parent_id.actor_id(), &commit_pairs, &merge_msg)
                .await?;

            if merge_out.has_conflicts {
                self.sandbox.rewind_to_op(&merge_out.pre_merge_op_id).await?;
                self.sandbox.select_actor(parent_id.actor_id())?;
                let parent_digest = self.sandbox.tracked_tree_digest().await?;
                let unmerged_children: Vec<(ActorNodeId, String, String)> = batch
                    .into_iter()
                    .map(|(cid, resp, sha)| (cid, sha, resp.summary))
                    .collect();
                if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                    parent_node.episode.epistemic = advance(
                        parent_node.episode.epistemic.clone(),
                        &ExoTransitionEvent::SubagentIntegrated {
                            remaining_active_children: 0,
                            tracked_diff_nonempty_vs_base: true,
                        },
                    )?;
                    parent_node.last_rebased_scaffold_commit = parent_digest.jj_commit_id;
                    parent_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::ChildMergeConflict {
                            children: unmerged_children,
                            conflicted_paths: merge_out.conflicted_paths,
                        });
                    parent_node.supervisor_awake_turn_budget = 0;
                    parent_node.status = ActorRunStatus::Runnable;
                }
                self.refresh_actor_epistemic_pressure(&parent_id);
                return Ok(());
            }

            self.sandbox.select_actor(parent_id.actor_id())?;
            let parent_digest = self.sandbox.tracked_tree_digest().await?;

            if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                parent_node.episode.epistemic = advance(
                    parent_node.episode.epistemic.clone(),
                    &ExoTransitionEvent::SubagentIntegrated {
                        remaining_active_children: 0,
                        tracked_diff_nonempty_vs_base: parent_digest.non_empty_vs_base,
                    },
                )?;
                parent_node.last_rebased_scaffold_commit = parent_digest.jj_commit_id;
                for (cid, resp, sha) in batch {
                    parent_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::ChildCompleted {
                            child: cid,
                            summary: resp.summary,
                            merged_paths: resp.changed_paths,
                            jj_commit_id: sha,
                        });
                }
                parent_node.status = ActorRunStatus::Runnable;
            }
        }

        self.refresh_actor_epistemic_pressure(&parent_id);
        Ok(())
    }

    async fn handle_child_escalation<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        child_id: &ActorNodeId,
        escalation: &EscalateRequest,
    ) -> Result<(), SchedulerError> {
        let (parent_id_opt, child_slot) = {
            let Some(child_node) = self.nodes.get_mut(child_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: child_id.clone(),
                });
            };
            child_node.status = ActorRunStatus::Escalated {
                escalation: escalation.clone(),
            };
            (child_node.parent.clone(), child_node.kv_slot.clone())
        };

        self.cancel_descendant_subtree(worker, child_id)?;

        let Some(parent_id) = parent_id_opt else {
            return Ok(());
        };
        self.drop_actor_kv_slot(worker, &child_slot)?;

        let remaining_active = {
            let Some(parent_node) = self.nodes.get_mut(&parent_id) else {
                return Err(SchedulerError::UnknownActor { actor: parent_id });
            };
            parent_node.active_children.retain(|cid| cid != child_id);
            parent_node
                .inbound_mailbox
                .push(SupervisorMailboxMsg::ChildEscalated {
                    child: child_id.clone(),
                    escalation: escalation.clone(),
                });
            u32::try_from(parent_node.active_children.len()).unwrap_or(0)
        };

        self.sandbox.select_actor(parent_id.actor_id())?;
        let parent_digest = self.sandbox.tracked_tree_digest().await?;
        if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
            parent_node.episode.epistemic = advance(
                parent_node.episode.epistemic.clone(),
                &ExoTransitionEvent::SubagentIntegrated {
                    remaining_active_children: remaining_active,
                    tracked_diff_nonempty_vs_base: parent_digest.non_empty_vs_base
                        && remaining_active == 0
                        && !parent_node.completed_unmerged_children.is_empty(),
                },
            )?;
            parent_node.supervisor_awake_turn_budget = if remaining_active > 0 {
                SUPERVISOR_AWAKE_TURN_BUDGET
            } else {
                0
            };
            parent_node.status = ActorRunStatus::Runnable;
        }
        self.refresh_actor_epistemic_pressure(&parent_id);
        Ok(())
    }

    fn prefill_tool_observation_on_slot<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        kv_slot: &KvSlotId,
        outcome: &ExoToolOutcome,
    ) -> Result<(), SchedulerError> {
        let obs_chunk = outcome
            .format_wire_chunk()
            .map_err(|err| HarnessInternalError::InvalidStateTransition {
                detail: format!("failed formatting observation wire chunk: {err}"),
            })?;
        worker.select_kv_slot(kv_slot.as_str());
        worker.prefill(
            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
            PenOwner::HarnessPen,
            obs_chunk.as_lotl().clone(),
            KvPrefillDisposition::AppendIntraTurnKv,
            &CaptureRequest::none(),
        )?;
        Ok(())
    }

    fn select_runnable_sibling_leaf_batch(&mut self) -> Vec<ActorNodeId> {
        if self.is_root_terminal() {
            return Vec::new();
        }
        let remaining_budget =
            usize::try_from(self.config.max_total_turns.saturating_sub(self.total_turns_executed))
                .unwrap_or(usize::MAX);
        let max_batch = self.config.max_concurrent_gpu_slots.min(remaining_budget);
        if max_batch < 2 {
            return Vec::new();
        }

        // Wake any `WaitingForChildren` supervisor that received an inbound mailbox message.
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get_mut(id) {
                if node.status == ActorRunStatus::WaitingForChildren
                    && !node.inbound_mailbox.is_empty()
                {
                    node.status = ActorRunStatus::Runnable;
                    if !node.active_children.is_empty() {
                        node.supervisor_awake_turn_budget =
                            node.supervisor_awake_turn_budget.max(SUPERVISOR_AWAKE_TURN_BUDGET);
                    }
                }
            }
        }

        // Yield to sequential `step_next_turn` whenever a runnable supervisor has active children
        // (e.g. processing `msg_parent(blocking=false)` across `Read -> Edit -> Commit -> MsgSubagent`),
        // pending mail, or a child blocked on `SuspendedOnParent`.
        for id in &self.spawn_order {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable {
                continue;
            }
            let has_suspended_child = node.active_children.iter().any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
            if !node.active_children.is_empty()
                || !node.inbound_mailbox.is_empty()
                || has_suspended_child
            {
                return Vec::new();
            }
        }

        // Group runnable leaf actors (`active_children.is_empty()`) by their parent supervisor.
        let mut groups_by_parent: BTreeMap<ActorNodeId, (u32, usize, Vec<ActorNodeId>)> =
            BTreeMap::new();
        for (ord_idx, id) in self.spawn_order.iter().enumerate() {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable || !node.active_children.is_empty() {
                continue;
            }
            let Some(ref parent_id) = node.parent else {
                continue;
            };
            let entry = groups_by_parent
                .entry(parent_id.clone())
                .or_insert_with(|| (node.depth, ord_idx, Vec::new()));
            entry.2.push(id.clone());
        }

        let mut best_group: Option<(u32, usize, Vec<ActorNodeId>)> = None;
        for (_, (depth, first_ord, members)) in groups_by_parent {
            if members.len() < 2 {
                continue;
            }
            let replace = match &best_group {
                None => true,
                Some((best_depth, best_ord, _)) => {
                    depth > *best_depth || (depth == *best_depth && first_ord < *best_ord)
                }
            };
            if replace {
                best_group = Some((depth, first_ord, members));
            }
        }

        match best_group {
            Some((_, _, mut siblings)) => {
                siblings.truncate(max_batch);
                siblings
            }
            None => Vec::new(),
        }
    }

    async fn prepare_actor_turn_spec<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
    ) -> Result<PreparedActorTurn, SchedulerError> {
        self.sandbox.select_actor(actor_id.actor_id())?;
        self.drain_actor_mailbox(worker, actor_id)?;
        self.refresh_actor_epistemic_pressure(actor_id);

        let pre_digest = self.sandbox.tracked_tree_digest().await?;
        let (
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            mut turn_spec,
        ) = {
            let Some(node) = self.nodes.get(actor_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: actor_id.clone(),
                });
            };
            let t_u32 = node.episode.epistemic.turns_elapsed;
            let t_usize = usize::try_from(t_u32).unwrap_or(usize::MAX);
            let mut spec = node
                .episode
                .open_turn_spec(t_usize)
                .map_err(|err| HarnessInternalError::SchemaLowering {
                    detail: err.to_string(),
                })?;
            let rng_seed = derive_turn_rng_seed(self.base_seed, actor_id.actor_id(), TurnId(t_u32));
            spec.kv_slot = Some(node.kv_slot.clone());
            spec.sampling.seed = Some(rng_seed);
            spec.save_pre_turn_snapshot =
                Some(SnapshotId::new(format!("{}_pre_t{t_u32}", node.kv_slot)));
            spec.save_post_turn_snapshot = None;
            (
                node.parent.as_ref().map(|p| p.actor_id().clone()),
                node.kv_slot.clone(),
                t_u32,
                node.episode.epistemic.role_stance,
                node.episode.clone(),
                spec,
            )
        };

        if let Some(ref vault_dir) = self.deflation_vault_dir {
            if let Some(ref mut def) = turn_spec.visit41_deflator {
                if !def.prior_whitened_vectors.is_empty() {
                    let (sha16, st_path) =
                        persist_deflation_basis_safetensors(vault_dir, &def.prior_whitened_vectors)?;
                    def.prior_whitened_vectors.clear();
                    def.spec_sha16 = Some(sha16);
                    def.safetensors_path = Some(st_path);
                }
            }
        }

        if let Some(ref bundle_dir) = self.config.capture_bundle_dir {
            let bundle_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
            if let Some(parent) = bundle_paths
                .states_safetensors
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent).map_err(HarnessInternalError::GuestIo)?;
            }
            if !self.config.capture_anchor_kinds.is_empty() {
                turn_spec.capture_anchor_kinds = self.config.capture_anchor_kinds.clone();
            } else if turn_spec.capture_anchor_kinds.is_empty() {
                turn_spec.capture_anchor_kinds = vec![ExoAnchorKind::CotEndHandoff];
            }
            turn_spec.states_safetensors_out = Some(bundle_paths.states_safetensors);
        }

        let pre_snap = turn_spec.save_pre_turn_snapshot.clone();
        let post_snap = turn_spec.save_post_turn_snapshot.clone();

        Ok(PreparedActorTurn {
            actor_id: actor_id.clone(),
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            pre_digest_op_id: pre_digest.jj_op_id,
            pre_digest_commit_id: pre_digest.jj_commit_id,
            pre_snap,
            post_snap,
            turn_spec,
        })
    }

    async fn finish_actor_turn_output<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        prepared: PreparedActorTurn,
        raw_span_out: ExoIsaTurnOutput,
    ) -> Result<ActorTurnOutcome, SchedulerError> {
        let PreparedActorTurn {
            actor_id,
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            pre_digest_op_id,
            pre_digest_commit_id,
            pre_snap,
            post_snap,
            turn_spec,
        } = prepared;

        let turn_id = TurnId(turn_idx_u32);
        let rng_seed = turn_spec.sampling.seed.unwrap_or(self.base_seed);
        let deflation_spec_sha16 = turn_spec
            .visit41_deflator
            .as_ref()
            .and_then(|d| d.spec_sha16.clone());
        let visit41_anchor_id = raw_span_out.visit41_anchor_id;
        let v41_whitened_max_lag4_cos = raw_span_out.v41_whitened_max_lag4_cos;
        let l23_clause_attn_mass = raw_span_out.l23_clause_attn_mass.clone();

        let completed = InklingExoIsaProtocol::finalize_span_output(
            &worker.bank_resolution_policy(),
            &turn_spec,
            raw_span_out,
        )
        .map_err(HarnessInternalError::CoreProtocol)?;

        self.last_turn_pre_state = Some(pre_turn_episode_state);
        self.last_turn_tokens = completed
            .spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();

        let bank_spans = build_pen_span_windows(&completed.spans);
        let channel = completed.mode;
        let raw_payload = completed.action.raw_payload.clone();

        let legal_now = {
            let Some(node) = self.nodes.get(&actor_id) else {
                return Err(SchedulerError::UnknownActor { actor: actor_id });
            };
            legal_channels(&node.episode.epistemic)
        };
        let branch_max_payload = turn_spec
            .branches
            .iter()
            .find(|b| b.channel == channel)
            .map(|b| b.max_payload_tokens)
            .unwrap_or(DEFAULT_MAX_TOOL_PAYLOAD_TOKENS);

        let parsed_res = if !legal_now.contains(channel) {
            Err(ModelVisibleToolError::IllegalToolCall {
                tool: channel.as_str().to_string(),
                detail: "channel is epistemically sealed in current state".to_string(),
            })
        } else if completed.action.payload_truncated {
            Err(ModelVisibleToolError::PayloadTruncated {
                channel: channel.as_str().to_string(),
                max_tokens: branch_max_payload,
            })
        } else {
            parse_channel_payload(channel, &raw_payload)
        };

        let mut scheduler_turn_outcome = ActorTurnOutcome::Continued {
            actor: actor_id.clone(),
        };
        let mut defer_parent_integration: Option<RespondRequest> = None;
        let mut defer_child_escalation: Option<EscalateRequest> = None;
        let mut should_prefill_obs = true;
        let mut append_turn_record = true;

        let bpe_enc = Arc::clone(&self.bpe_encoder);
        let (parsed_call_opt, mut tool_outcome) = match parsed_res {
            Err(model_err) => (
                None,
                ExoToolOutcome::ModelError {
                    channel,
                    error: model_err,
                },
            ),
            Ok(ExoToolCall::Fold(fold_req)) => {
                let call_val = ExoToolCall::Fold(fold_req.clone());
                match parse_fold_program(&fold_req.script) {
                    Err(err) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Fold,
                            error: err,
                        },
                    ),
                    Ok(prog) => {
                        self.sandbox.select_actor(actor_id.actor_id())?;
                        let pin_cache =
                            resolve_fold_pin_cache(&self.sandbox, &prog.statements).await?;
                        let before_tree = self
                            .nodes
                            .get(&actor_id)
                            .map(|n| n.episode.context_tree.clone())
                            .ok_or_else(|| SchedulerError::UnknownActor {
                                actor: actor_id.clone(),
                            })?;
                        let eval_res = evaluate_fold_program(
                            &before_tree,
                            &prog,
                            |spec| {
                                pin_cache
                                    .iter()
                                    .find(|(s, _)| s == spec)
                                    .map(|(_, r)| r.clone())
                                    .unwrap_or_else(|| {
                                        Err(ModelVisibleToolError::PathNotFound {
                                            path: spec.path.to_string(),
                                        })
                                    })
                            },
                            |txt| bpe_enc.encode_plain(txt),
                        );
                        match eval_res {
                            Err(err) => (
                                Some(call_val),
                                ExoToolOutcome::ModelError {
                                    channel: ExoChannel::Fold,
                                    error: err,
                                },
                            ),
                            Ok(mut after_tree) => {
                                let splice_plan =
                                    compute_collar4_splice_plan(&before_tree, &after_tree);
                                let fold_snap =
                                    SnapshotId::new(format!("{kv_slot}_fold_t{turn_idx_u32}"));
                                worker.select_kv_slot(kv_slot.as_str());
                                if let Some(ref ps) = pre_snap {
                                    worker.replay_from_snapshot(
                                        ps.clone(),
                                        splice_plan.old_total_tokens,
                                        Vec::new(),
                                        None,
                                    )?;
                                }
                                worker.splice_kv_slot(
                                    splice_plan.wire_spec,
                                    splice_plan.replacement_spans,
                                    Some(fold_snap.clone()),
                                )?;
                                stamp_tail_post_replay_snapshot(&mut after_tree, fold_snap);
                                should_prefill_obs = false;
                                append_turn_record = false;
                                if let Some(node) = self.nodes.get_mut(&actor_id) {
                                    node.episode.context_tree = after_tree;
                                }
                                let digest = self.sandbox.tracked_tree_digest().await?;
                                (
                                    Some(call_val),
                                    ExoToolOutcome::Ok {
                                        channel: ExoChannel::Fold,
                                        rendered_wire_body: "context folded".to_string(),
                                        exit_code: None,
                                        tracked_tree_mutated: false,
                                        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                                        verification_passed: false,
                                        touched_paths: Vec::new(),
                                    },
                                )
                            }
                        }
                    }
                }
            }
            Ok(ExoToolCall::Rewind(rewind_req)) => {
                let call_val = ExoToolCall::Rewind(rewind_req.clone());
                self.sandbox.select_actor(actor_id.actor_id())?;
                match execute_exo_tool_call(&mut self.sandbox, turn_id, &call_val).await? {
                    Err(err) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Rewind,
                            error: err,
                        },
                    ),
                    Ok(ok_out) => {
                        let mut before_tree = self
                            .nodes
                            .get(&actor_id)
                            .map(|n| n.episode.context_tree.clone())
                            .ok_or_else(|| SchedulerError::UnknownActor {
                                actor: actor_id.clone(),
                            })?;
                        if let Some(ref ps) = pre_snap {
                            stamp_tail_post_replay_snapshot(&mut before_tree, ps.clone());
                        }
                        let mut rewound_tree = rewind_tree_to_turn_in_sandbox(
                            &self.sandbox,
                            &before_tree,
                            rewind_req.to_turn,
                            bpe_enc.as_ref(),
                        )
                        .await?;
                        let rewind_snap =
                            SnapshotId::new(format!("{kv_slot}_rewind_t{turn_idx_u32}"));
                        let rec = build_turn_record_for_completed(
                            turn_id,
                            None,
                            Some(rewind_snap.clone()),
                            &completed,
                            call_val.clone(),
                            ok_out.clone(),
                            bpe_enc.as_ref(),
                        )?;
                        rewound_tree.children.push(RoseTree {
                            label: ContextNode::TurnRecord(Box::new(rec)),
                            children: Vec::new(),
                        });
                        worker.select_kv_slot(kv_slot.as_str());
                        if let Ok(replay_plan) =
                            compute_snapshot_replay_plan(&before_tree, &rewound_tree)
                        {
                            worker.replay_from_snapshot(
                                replay_plan.snapshot_id,
                                replay_plan.prefix_unchanged_tokens,
                                replay_plan.suffix_spans,
                                Some(rewind_snap),
                            )?;
                        } else {
                            let splice_plan =
                                compute_collar4_splice_plan(&before_tree, &rewound_tree);
                            if let Some(ref ps) = pre_snap {
                                worker.replay_from_snapshot(
                                    ps.clone(),
                                    splice_plan.old_total_tokens,
                                    Vec::new(),
                                    None,
                                )?;
                            }
                            worker.splice_kv_slot(
                                splice_plan.wire_spec,
                                splice_plan.replacement_spans,
                                Some(rewind_snap),
                            )?;
                        }
                        should_prefill_obs = false;
                        append_turn_record = false;
                        if let Some(node) = self.nodes.get_mut(&actor_id) {
                            node.episode.context_tree = rewound_tree;
                        }
                        (Some(call_val), ok_out)
                    }
                }
            }
            Ok(ExoToolCall::Fork(fork_req)) => {
                let call_val = ExoToolCall::Fork(fork_req.clone());
                match self
                    .handle_fork_request(worker, &actor_id, &fork_req, pre_snap.as_ref())
                    .await
                {
                    Ok(summary_body) => {
                        self.sandbox.select_actor(actor_id.actor_id())?;
                        let digest = self.sandbox.tracked_tree_digest().await?;
                        let out = ExoToolOutcome::Ok {
                            channel: ExoChannel::Fork,
                            rendered_wire_body: summary_body,
                            exit_code: None,
                            tracked_tree_mutated: false,
                            tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                            verification_passed: false,
                            touched_paths: Vec::new(),
                        };
                        if let Some(node) = self.nodes.get_mut(&actor_id) {
                            node.supervisor_awake_turn_budget = 0;
                            node.status = ActorRunStatus::WaitingForChildren;
                        }
                        scheduler_turn_outcome = ActorTurnOutcome::RequestedFork {
                            parent: actor_id.clone(),
                            request: fork_req,
                        };
                        (Some(call_val), out)
                    }
                    Err(
                        recoverable_err @ (SchedulerError::OverlappingOwnedPaths { .. }
                        | SchedulerError::DuplicateActor { .. }
                        | SchedulerError::MaxForkFanoutExceeded { .. }
                        | SchedulerError::MaxTreeDepthExceeded { .. }),
                    ) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Fork,
                            error: ModelVisibleToolError::SupervisionRejected {
                                tool: ExoChannel::Fork.as_str().to_string(),
                                detail: format_recoverable_fork_error(&recoverable_err),
                            },
                        },
                    ),
                    Err(fatal_err) => return Err(fatal_err),
                }
            }
            Ok(ExoToolCall::MsgSubagent(msg_req)) => {
                // First rebase active children if parent sealed an updated `@scaffold` commit!
                self.rebase_children_if_parent_advanced(&actor_id).await?;

                let active_children = self
                    .nodes
                    .get(&actor_id)
                    .map(|n| n.active_children.clone())
                    .ok_or_else(|| SchedulerError::UnknownActor {
                        actor: actor_id.clone(),
                    })?;

                let call_val = ExoToolCall::MsgSubagent(msg_req.clone());
                let mut resolved_targets: Vec<ActorNodeId> =
                    Vec::with_capacity(msg_req.to.as_slice().len());
                let mut target_err: Option<ModelVisibleToolError> = None;

                for target_raw in msg_req.to.as_slice() {
                    let exact = ActorNodeId(target_raw.clone());
                    if active_children.contains(&exact) {
                        resolved_targets.push(exact);
                        continue;
                    }
                    if let Ok(rel_child) =
                        Self::resolve_child_actor_id(&actor_id, target_raw.as_str())
                    {
                        if active_children.contains(&rel_child) {
                            resolved_targets.push(rel_child);
                            continue;
                        }
                    }
                    let active_list = active_children
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    target_err = Some(ModelVisibleToolError::SupervisionRejected {
                        tool: ExoChannel::MsgSubagent.as_str().to_string(),
                        detail: format!(
                            "unknown or inactive child subagent `{target_raw}`; active_children=[{active_list}]"
                        ),
                    });
                    break;
                }

                // Validate `grant_paths` disjointness before mutating any leases or mailboxes!
                if target_err.is_none() && !msg_req.grant_paths.is_empty() {
                    let mut updated_leases: Vec<(ActorNodeId, WorkspaceLease)> = Vec::new();
                    let mut fork_kind = ExoForkKind::Subtasks;
                    for sib_id in &active_children {
                        let Some(sib_node) = self.nodes.get(sib_id) else {
                            continue;
                        };
                        fork_kind = sib_node.fork_kind;
                        let mut next_lease = sib_node.lease.clone();
                        if resolved_targets.contains(sib_id) {
                            next_lease.read_only = false;
                            match &mut next_lease.owned_paths {
                                OwnedPathSet::Unrestricted => {}
                                OwnedPathSet::Prefixes(set) => {
                                    for p in &msg_req.grant_paths {
                                        set.insert(p.clone());
                                    }
                                }
                            }
                        }
                        updated_leases.push((sib_id.clone(), next_lease));
                    }
                    match validate_disjoint_sibling_leases(fork_kind, &updated_leases) {
                        Ok(()) => {
                            for (sib_id, next_lease) in updated_leases {
                                self.sandbox
                                    .set_actor_lease(sib_id.actor_id(), next_lease.clone())?;
                                if let Some(sib_node) = self.nodes.get_mut(&sib_id) {
                                    sib_node.episode.epistemic.has_writable_paths =
                                        next_lease.has_writable_paths();
                                    sib_node.lease = next_lease;
                                }
                            }
                        }
                        Err(SchedulerError::OverlappingOwnedPaths { left, right, path }) => {
                            target_err = Some(ModelVisibleToolError::SupervisionRejected {
                                tool: ExoChannel::MsgSubagent.as_str().to_string(),
                                detail: format!(
                                    "`grant_paths` creates overlapping `owned_paths` between `{left}` and `{right}` on `{path}`"
                                ),
                            });
                        }
                        Err(other) => return Err(other),
                    }
                }

                if let Some(rej_err) = target_err {
                    (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::MsgSubagent,
                            error: rej_err,
                        },
                    )
                } else {
                    for target_id in &resolved_targets {
                        if let Some(child_node) = self.nodes.get_mut(target_id) {
                            child_node
                                .inbound_mailbox
                                .push(SupervisorMailboxMsg::FromParent {
                                    from: actor_id.clone(),
                                    directive: msg_req.directive.clone(),
                                    granted_paths: msg_req.grant_paths.clone(),
                                });
                            if child_node.status == ActorRunStatus::SuspendedOnParent {
                                child_node.status = ActorRunStatus::Runnable;
                            }
                        }
                    }

                    // If parent still has active children and none remain suspended on parent, yield back to children.
                    let still_has_suspended = active_children.iter().any(|cid| {
                        self.nodes
                            .get(cid)
                            .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
                    });
                    self.sandbox.select_actor(actor_id.actor_id())?;
                    let digest = self.sandbox.tracked_tree_digest().await?;
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::MsgSubagent,
                        rendered_wire_body: format!(
                            "dispatched directive to {} subagent(s)",
                            resolved_targets.len()
                        ),
                        exit_code: None,
                        tracked_tree_mutated: false,
                        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                        verification_passed: false,
                        touched_paths: Vec::new(),
                    };
                    if let Some(parent_node) = self.nodes.get_mut(&actor_id) {
                        parent_node.supervisor_awake_turn_budget = 0;
                        if !parent_node.active_children.is_empty()
                            && !still_has_suspended
                            && parent_node.inbound_mailbox.is_empty()
                        {
                            parent_node.status = ActorRunStatus::WaitingForChildren;
                        }
                    }
                    scheduler_turn_outcome = ActorTurnOutcome::SentSubagentMessages {
                        parent: actor_id.clone(),
                        request: msg_req,
                    };
                    (Some(call_val), out)
                }
            }
            Ok(ExoToolCall::MsgParent(msg_req)) => {
                let parent_id = self
                    .nodes
                    .get(&actor_id)
                    .and_then(|n| n.parent.clone())
                    .ok_or_else(|| {
                        SchedulerError::Harness(HarnessInternalError::InvalidStateTransition {
                            detail: format!("actor `{actor_id}` has no supervisor for MsgParent"),
                        })
                    })?;

                if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                    parent_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::FromChild {
                            child: actor_id.clone(),
                            request: msg_req.clone(),
                        });
                    parent_node.supervisor_awake_turn_budget = SUPERVISOR_AWAKE_TURN_BUDGET;
                    if parent_node.status == ActorRunStatus::WaitingForChildren {
                        parent_node.status = ActorRunStatus::Runnable;
                    }
                }

                self.sandbox.select_actor(actor_id.actor_id())?;
                let digest = self.sandbox.tracked_tree_digest().await?;
                let call_val = ExoToolCall::MsgParent(msg_req.clone());
                let out = ExoToolOutcome::Ok {
                    channel: ExoChannel::MsgParent,
                    rendered_wire_body: format!(
                        "delivered message to supervisor `{parent_id}` (blocking={})",
                        msg_req.blocking
                    ),
                    exit_code: None,
                    tracked_tree_mutated: false,
                    tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                    verification_passed: false,
                    touched_paths: Vec::new(),
                };
                if let Some(child_node) = self.nodes.get_mut(&actor_id) {
                    if msg_req.blocking {
                        child_node.status = ActorRunStatus::SuspendedOnParent;
                    }
                }
                self.refresh_actor_epistemic_pressure(&parent_id);
                scheduler_turn_outcome = ActorTurnOutcome::SentParentMessage {
                    child: actor_id.clone(),
                    request: msg_req,
                };
                (Some(call_val), out)
            }
            Ok(ExoToolCall::Escalate(esc_req)) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let digest = self.sandbox.tracked_tree_digest().await?;
                let call_val = ExoToolCall::Escalate(esc_req.clone());
                let out = ExoToolOutcome::Ok {
                    channel: ExoChannel::Escalate,
                    rendered_wire_body: esc_req.blocker.clone(),
                    exit_code: None,
                    tracked_tree_mutated: false,
                    tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                    verification_passed: false,
                    touched_paths: Vec::new(),
                };
                should_prefill_obs = false;
                defer_child_escalation = Some(esc_req.clone());
                scheduler_turn_outcome = ActorTurnOutcome::Escalated {
                    actor: actor_id.clone(),
                    escalation: esc_req,
                };
                (Some(call_val), out)
            }
            Ok(ExoToolCall::Respond(resp_req)) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let exec_res = execute_exo_tool_call(
                    &mut self.sandbox,
                    turn_id,
                    &ExoToolCall::Respond(resp_req.clone()),
                )
                .await?;
                let call_val = ExoToolCall::Respond(resp_req.clone());
                let out = match exec_res {
                    Ok(ok_out) => ok_out,
                    Err(err) => ExoToolOutcome::ModelError {
                        channel: ExoChannel::Respond,
                        error: err,
                    },
                };
                if matches!(out, ExoToolOutcome::Ok { .. }) {
                    should_prefill_obs = false;
                    defer_parent_integration = Some(resp_req.clone());
                    scheduler_turn_outcome = ActorTurnOutcome::Responded {
                        actor: actor_id.clone(),
                        response: resp_req,
                    };
                }
                (Some(call_val), out)
            }
            Ok(
                local_call @ (ExoToolCall::Read(_)
                | ExoToolCall::Rg(_)
                | ExoToolCall::Edit(_)
                | ExoToolCall::Bash(_)
                | ExoToolCall::Python(_)
                | ExoToolCall::Commit(_)),
            ) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let exec_res =
                    execute_exo_tool_call(&mut self.sandbox, turn_id, &local_call).await?;
                let ch = local_call.channel();
                let out = match exec_res {
                    Ok(ok_out) => ok_out,
                    Err(err) => ExoToolOutcome::ModelError {
                        channel: ch,
                        error: err,
                    },
                };
                // Auto-rebase active children whenever supervisor seals a `Commit`!
                if matches!(local_call, ExoToolCall::Commit(_))
                    && matches!(out, ExoToolOutcome::Ok { .. })
                {
                    self.rebase_children_if_parent_advanced(&actor_id).await?;
                }
                (Some(local_call), out)
            }
        };

        if append_turn_record {
            if should_prefill_obs {
                self.maybe_inject_soft_high_water_warning(&actor_id, &completed, &mut tool_outcome);
            }
            let call_for_record = parsed_call_opt
                .clone()
                .unwrap_or_else(|| placeholder_call_for_decode_failure(channel, &raw_payload));
            if let Some(node) = self.nodes.get_mut(&actor_id) {
                let rec = build_turn_record_for_completed(
                    turn_id,
                    pre_snap,
                    post_snap,
                    &completed,
                    call_for_record,
                    tool_outcome.clone(),
                    bpe_enc.as_ref(),
                )?;
                node.episode.context_tree.children.push(RoseTree {
                    label: ContextNode::TurnRecord(Box::new(rec)),
                    children: Vec::new(),
                });
            }
        }

        if should_prefill_obs {
            Self::prefill_tool_observation_on_slot(worker, &kv_slot, &tool_outcome)?;
        }

        // Advance actor's pure coalgebra state!
        self.sandbox.select_actor(actor_id.actor_id())?;
        let sealed_checkpoints = u32::try_from(self.sandbox.checkpoints().len()).unwrap_or(u32::MAX);
        let posture_after = {
            let Some(node) = self.nodes.get_mut(&actor_id) else {
                return Err(SchedulerError::UnknownActor { actor: actor_id });
            };
            let collapsible = count_turn_records_in_tree(&node.episode.context_tree);
            let event = match (&parsed_call_opt, &tool_outcome) {
                (_, ExoToolOutcome::ModelError { channel: ch, .. }) => {
                    ExoTransitionEvent::ModelVisibleError { channel: *ch }
                }
                (None, ExoToolOutcome::Ok { channel: ch, .. }) => {
                    ExoTransitionEvent::ModelVisibleError { channel: *ch }
                }
                (
                    Some(call),
                    ExoToolOutcome::Ok {
                        tracked_tree_mutated,
                        tracked_diff_nonempty_vs_base,
                        verification_passed,
                        ..
                    },
                ) => match call {
                    ExoToolCall::Read(_) => ExoTransitionEvent::ReadCompleted,
                    ExoToolCall::Rg(_) => ExoTransitionEvent::RgCompleted,
                    ExoToolCall::Edit(_) => ExoTransitionEvent::EditApplied {
                        tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                    },
                    ExoToolCall::Bash(_) => ExoTransitionEvent::BashCompleted {
                        exit_ok: tool_outcome.command_succeeded(),
                        tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                        tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                    },
                    ExoToolCall::Python(_) => ExoTransitionEvent::PythonCompleted {
                        exit_ok: tool_outcome.command_succeeded(),
                        tracked_tree_mutated_during_cmd: *tracked_tree_mutated,
                        tracked_diff_nonempty_vs_base: *tracked_diff_nonempty_vs_base,
                    },
                    ExoToolCall::Fold(_) => ExoTransitionEvent::FoldCompleted {
                        remaining_collapsible_turns: collapsible,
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
                        remaining_collapsible_turns: collapsible,
                    },
                    ExoToolCall::Fork(req) => ExoTransitionEvent::ForkSpawned {
                        spawned_children: u32::try_from(req.subtasks.as_slice().len()).unwrap_or(1),
                    },
                    ExoToolCall::MsgSubagent(_) => ExoTransitionEvent::MsgSubagentSent,
                    ExoToolCall::MsgParent(_) => ExoTransitionEvent::MsgParentSent,
                    ExoToolCall::Escalate(_) => ExoTransitionEvent::Escalated,
                    ExoToolCall::Respond(_) => ExoTransitionEvent::RespondSubmitted,
                },
            };
            node.episode.epistemic = advance(node.episode.epistemic.clone(), &event)?;
            let next_posture = node.episode.epistemic.posture;
            node.episode.update_uncommitted_dirty_state(
                parsed_call_opt.as_ref(),
                &tool_outcome,
                next_posture,
                Some(&pre_digest_commit_id),
            );
            next_posture
        };
        self.refresh_actor_epistemic_pressure(&actor_id);

        // Bound woken supervisor local turns (`SUPERVISOR_AWAKE_TURN_BUDGET`) so a supervisor that
        // forgets `msg_subagent` yields back to its active children (auto-resuming any
        // `SuspendedOnParent` children on budget exhaustion so neither side can deadlock).
        if !matches!(
            scheduler_turn_outcome,
            ActorTurnOutcome::RequestedFork { .. } | ActorTurnOutcome::SentSubagentMessages { .. }
        ) {
            let suspended_children: Vec<ActorNodeId> = self
                .nodes
                .get(&actor_id)
                .map(|n| n.active_children.clone())
                .unwrap_or_default()
                .into_iter()
                .filter(|cid| {
                    self.nodes
                        .get(cid)
                        .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
                })
                .collect();
            let exhausted_awake_budget = if let Some(node) = self.nodes.get_mut(&actor_id) {
                if node.status == ActorRunStatus::Runnable
                    && !node.active_children.is_empty()
                    && node.inbound_mailbox.is_empty()
                {
                    node.supervisor_awake_turn_budget =
                        node.supervisor_awake_turn_budget.saturating_sub(1);
                    node.supervisor_awake_turn_budget == 0
                } else {
                    false
                }
            } else {
                false
            };
            if exhausted_awake_budget {
                if !suspended_children.is_empty() {
                    self.rebase_children_if_parent_advanced(&actor_id).await?;
                    for cid in &suspended_children {
                        if let Some(child_node) = self.nodes.get_mut(cid) {
                            child_node
                                .inbound_mailbox
                                .push(SupervisorMailboxMsg::FromParent {
                                    from: actor_id.clone(),
                                    directive: "[supervisor awake turn budget elapsed without msg_subagent; workspace rebased onto latest supervisor state -- continue]".to_string(),
                                    granted_paths: Vec::new(),
                                });
                            child_node.status = ActorRunStatus::Runnable;
                        }
                    }
                }
                if let Some(node) = self.nodes.get_mut(&actor_id) {
                    node.status = ActorRunStatus::WaitingForChildren;
                }
                self.refresh_actor_epistemic_pressure(&actor_id);
            }
        }

        let post_digest = self.sandbox.tracked_tree_digest().await?;
        let global_step = self.total_turns_executed;
        self.total_turns_executed = self.total_turns_executed.saturating_add(1);

        self.turn_records.push(ActorTurnStreamRecord {
            global_step,
            actor_id: actor_id.actor_id().clone(),
            parent_actor_id,
            turn_id,
            role_stance,
            channel,
            bank_spans,
            pre_turn_jj_op_id: pre_digest_op_id,
            jj_op_id: post_digest.jj_op_id,
            jj_commit_id: post_digest.jj_commit_id,
            rng_seed,
            posture_after,
            outcome_ok: tool_outcome.is_ok(),
            deflation_spec_sha16,
            visit41_anchor_id,
            v41_whitened_max_lag4_cos,
            l23_clause_attn_mass,
        });

        if let Some(resp_req) = defer_parent_integration {
            self.integrate_completed_child(worker, &actor_id, &resp_req)
                .await?;
        }
        if let Some(esc_req) = defer_child_escalation {
            self.handle_child_escalation(worker, &actor_id, &esc_req)
                .await?;
        }

        // Ensure `sandbox` active actor ends on `root` whenever root is runnable or terminal so
        // callers extracting patches from `sandbox` observe root's integrated workspace directly.
        let _ = self.sandbox.select_actor(self.root_id.actor_id());

        Ok(scheduler_turn_outcome)
    }

    /// Step a single scheduled actor turn, returning `Ok(None)` when root is terminal or
    /// `max_total_turns` is reached.
    pub async fn step_next_turn<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<Option<ActorTurnOutcome>, SchedulerError> {
        if self.total_turns_executed >= self.config.max_total_turns {
            return Ok(None);
        }
        let Some(actor_id) = self.select_next_actor()? else {
            return Ok(None);
        };

        let prepared = self.prepare_actor_turn_spec(worker, &actor_id).await?;
        self.touch_gpu_slots(worker, std::slice::from_ref(&prepared.kv_slot))?;
        worker.select_kv_slot(prepared.kv_slot.as_str());
        let raw_span_out =
            worker.generate_span(prepared.turn_spec.clone(), &self.capture_request)?;
        let outcome = self
            .finish_actor_turn_output(worker, prepared, raw_span_out)
            .await?;
        Ok(Some(outcome))
    }

    /// Step `>= 2` runnable sibling leaf actors concurrently in **1 batched GPU pass**
    /// (`worker.generate_deflated_siblings` on homogeneous Turn-0 `Fork(Speculative)` batches, or
    /// `worker.generate_span_batch` otherwise, up to `config.max_concurrent_gpu_slots`), executing
    /// each sibling's workspace tool on its disjoint `jj` workspace (`D4`).
    ///
    /// Returns `Ok(Vec::new())` when fewer than `2` runnable sibling leaf actors are eligible.
    pub async fn step_runnable_siblings_batched<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<Vec<ActorTurnOutcome>, SchedulerError> {
        let batch_ids = self.select_runnable_sibling_leaf_batch();
        if batch_ids.len() < 2 {
            return Ok(Vec::new());
        }

        let mut prepared_batch = Vec::with_capacity(batch_ids.len());
        for actor_id in &batch_ids {
            prepared_batch.push(self.prepare_actor_turn_spec(worker, actor_id).await?);
        }

        let batch_slots: Vec<KvSlotId> =
            prepared_batch.iter().map(|p| p.kv_slot.clone()).collect();
        self.touch_gpu_slots(worker, &batch_slots)?;

        let capture = if self.capture_request.is_empty() {
            CaptureRequest::none()
        } else {
            self.capture_request.clone()
        };

        let eligible_turn0_speculative = prepared_batch.len() <= MAX_DEFLATED_SIBLINGS
            && prepared_batch.iter().all(|p| {
                p.turn_idx_u32 == 0
                    && self
                        .nodes
                        .get(&p.actor_id)
                        .is_some_and(|n| n.fork_kind == ExoForkKind::Speculative)
            })
            && {
                let first = &prepared_batch[0];
                let first_prefix =
                    flatten_token_tape(&first.pre_turn_episode_state.context_tree).spans;
                prepared_batch[1..].iter().all(|p| {
                    p.turn_spec.role_stance_bank == first.turn_spec.role_stance_bank
                        && p.turn_spec.orient_bank == first.turn_spec.orient_bank
                        && p.turn_spec.effort == first.turn_spec.effort
                        && p.turn_spec.strip_completed_thinking_from_kv
                            == first.turn_spec.strip_completed_thinking_from_kv
                        && p.turn_spec.branches == first.turn_spec.branches
                        && flatten_token_tape(&p.pre_turn_episode_state.context_tree).spans
                            == first_prefix
                })
            };

        let mut needs_deflated_kv_sync = false;
        let raw_outputs = if eligible_turn0_speculative {
            let mut base_turn = prepared_batch[0].turn_spec.clone();
            base_turn.save_pre_turn_snapshot = None;
            base_turn.save_post_turn_snapshot = None;
            if !capture.sites.is_empty() && base_turn.capture_sites.is_empty() {
                base_turn.capture_sites = capture.sites.clone();
                base_turn.capture_residual = capture.values.includes_residual();
            }
            let whitener_spec = base_turn.visit41_deflator.take();
            let seed_base = base_turn.sampling.seed;
            let deflated_req = ExoDeflatedSiblingsRequest {
                base_turn,
                k_siblings: prepared_batch.len(),
                stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
                gamma: DEFAULT_DEFLATED_SIBLING_GAMMA,
                whitener_spec,
                basis_safetensors_out: None,
                emit_basis_blob: false,
                seed_base,
            };
            worker.select_kv_slot(prepared_batch[0].kv_slot.as_str());
            match worker.generate_deflated_siblings(deflated_req) {
                Ok(reply) => {
                    needs_deflated_kv_sync = true;
                    if !reply.basis_vectors.is_empty() {
                        let def_spec = if let Some(ref vault_dir) = self.deflation_vault_dir {
                            build_deflation_wire_spec_safetensors(vault_dir, &reply.basis_vectors)?
                        } else {
                            Visit41DeflationWireSpec {
                                gamma: DEFAULT_DEFLATED_SIBLING_GAMMA,
                                prior_whitened_vectors: reply.basis_vectors,
                                rut_cosine_threshold: Some(0.98),
                                spec_sha16: None,
                                safetensors_path: None,
                                safetensors_blob_sha256: reply.basis_blob_sha256,
                                max_rut_lag: DEFAULT_MAX_RUT_LAG,
                            }
                        };
                        for p in &mut prepared_batch {
                            p.turn_spec.visit41_deflator = Some(def_spec.clone());
                            if let Some(node) = self.nodes.get_mut(&p.actor_id) {
                                node.episode.visit41_deflator_template = Some(def_spec.clone());
                                node.episode.force_visit41_deflator = true;
                            }
                        }
                    }
                    reply.siblings
                }
                Err(RuntimeError::WorkerFatal(WorkerFatalError::UnknownOp { .. })) => {
                    let specs: Vec<ExoIsaTurnRequestSpec> =
                        prepared_batch.iter().map(|p| p.turn_spec.clone()).collect();
                    worker.generate_span_batch(specs, &capture)?
                }
                Err(other_err) => return Err(other_err.into()),
            }
        } else {
            let specs: Vec<ExoIsaTurnRequestSpec> =
                prepared_batch.iter().map(|p| p.turn_spec.clone()).collect();
            worker.generate_span_batch(specs, &capture)?
        };

        if raw_outputs.len() != prepared_batch.len() {
            return Err(SchedulerError::Harness(
                HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "batched sibling generation returned {} outputs for {} sibling requests",
                        raw_outputs.len(),
                        prepared_batch.len()
                    ),
                },
            ));
        }

        let mut outcomes = Vec::with_capacity(prepared_batch.len());
        for (prepared, raw_out) in prepared_batch.into_iter().zip(raw_outputs) {
            if self
                .nodes
                .get(&prepared.actor_id)
                .is_some_and(|n| n.status == ActorRunStatus::Cancelled)
            {
                continue;
            }
            if needs_deflated_kv_sync {
                let prefix_len =
                    flatten_token_tape(&prepared.pre_turn_episode_state.context_tree).total_tokens;
                let resolved_orient = worker
                    .bank_resolution_policy()
                    .resolve(prepared.turn_spec.orient_bank);
                let effective_spans = if prepared.turn_spec.strip_completed_thinking_from_kv
                    && !raw_out.thinking_truncated
                {
                    InklingExoIsaProtocol::strip_completed_thinking_spans(
                        &raw_out.spans,
                        resolved_orient,
                    )
                } else {
                    raw_out.spans.clone()
                };
                let action_replay_spans = pen_spans_to_replay_spans(&effective_spans);
                worker.select_kv_slot(prepared.kv_slot.as_str());
                worker.splice_kv_slot(
                    Collar4SpliceWireSpec {
                        regime: ExoSpliceRegime::TipOfPhaseExact,
                        prefix_unchanged_tokens: prefix_len,
                        old_suffix_start_token: prefix_len,
                        new_suffix_start_token: prefix_len,
                        collar_tokens: 0,
                    },
                    Vec::new(),
                    prepared.pre_snap.clone(),
                )?;
                if let Some(ref ps) = prepared.pre_snap {
                    worker.replay_from_snapshot(
                        ps.clone(),
                        prefix_len,
                        action_replay_spans,
                        None,
                    )?;
                }
            }
            let out = self
                .finish_actor_turn_output(worker, prepared, raw_out)
                .await?;
            outcomes.push(out);
        }

        let _ = self.sandbox.select_actor(self.root_id.actor_id());
        Ok(outcomes)
    }

    /// Drop all actor `kv_slot` caches owned by this scheduler instance on `worker`.
    pub fn drop_all_kv_slots<W: WorkerTransport + ?Sized>(&mut self, worker: &mut W) {
        let mut slots: BTreeSet<KvSlotId> = self.nodes.values().map(|n| n.kv_slot.clone()).collect();
        slots.extend(self.lru_gpu_slots.drain(..));
        for slot in slots {
            let _ = worker.drop_kv_slot(slot.as_str());
        }
    }

    /// Snapshot the current [`SchedulerRunReceipt`] without stepping additional turns (`Beta P2-4b`).
    pub fn run_receipt(&self) -> Result<SchedulerRunReceipt, SchedulerError> {
        let Some(root_node) = self.nodes.get(&self.root_id) else {
            return Err(SchedulerError::UnknownActor {
                actor: self.root_id.clone(),
            });
        };
        let exhausted_turn_budget =
            !self.is_root_terminal() && self.total_turns_executed >= self.config.max_total_turns;

        Ok(SchedulerRunReceipt {
            root_id: self.root_id.clone(),
            root_status: root_node.status.clone(),
            final_root_epistemic: root_node.episode.epistemic.clone(),
            final_root_context_tree: root_node.episode.context_tree.clone(),
            total_turns_executed: self.total_turns_executed,
            turn_records: self.turn_records.clone(),
            exhausted_turn_budget,
            last_turn_pre_state: self.last_turn_pre_state.clone(),
            last_turn_tokens: self.last_turn_tokens.clone(),
        })
    }

    /// Drive turns across the actor tree (automatically batching `>= 2` runnable sibling leaf
    /// actors via [`Self::step_runnable_siblings_batched`]) until `root` reaches `Completed` /
    /// `Escalated` or `config.max_total_turns` is exhausted, streaming every turn to `on_turn`.
    pub async fn run_until_root_done_with<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        mut on_turn: impl FnMut(&ActorTurnStreamRecord),
    ) -> Result<SchedulerRunReceipt, SchedulerError> {
        while !self.is_root_terminal() && self.total_turns_executed < self.config.max_total_turns {
            let prev_len = self.turn_records.len();
            let batched = self.step_runnable_siblings_batched(worker).await?;
            let progressed = if !batched.is_empty() {
                true
            } else {
                self.step_next_turn(worker).await?.is_some()
            };
            if self.turn_records.len() > prev_len {
                for rec in &self.turn_records[prev_len..] {
                    on_turn(rec);
                }
            }
            if !progressed {
                break;
            }
        }

        let _ = self.sandbox.select_actor(self.root_id.actor_id());
        self.run_receipt()
    }

    /// Drive turns across the actor tree until `root` finishes or `max_total_turns` is reached.
    pub async fn run_until_root_done<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<SchedulerRunReceipt, SchedulerError> {
        self.run_until_root_done_with(worker, |_| {}).await
    }
}
