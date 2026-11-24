//! Dual `ForkBootMode` (`DoorwayFresh` `< 450`-token Charter ⊥ `CachedClone` + Turn-1 `BOOT_TRIM`
//! `SpliceKvSlot`), Byte-0 root initialization, and disjoint sibling `OwnedPathSet` validation.

use super::bpe_encoder::PlainBpeEncoder;
use super::{ActorNodeId, SchedulerError};
use crate::automaton::{
    ExoActorRole, ExoEpisodeState, ExoEpistemicState, SessionAccessMode, WorktreePosture,
};
use crate::dom::{
    compute_collar4_splice_plan, evaluate_fold_program, parse_fold_program, ContextNode,
    ContextTree, FoldExpr, FoldStmt,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{GuestExecPort, GuestOp, GuestOpReply, JjSandbox};
use crate::types::{
    normalize_exo_wire_body, FileSpanExcerpt, LineSpanSpec, NonEmptyVec, OwnedPathSet, ReadRequest,
    SubtaskSpec, WorkspaceLease, WorkspaceRelPath,
};
use portia_core::exo::{
    ExoForkKind, ExoRoleEnvelope, FramedWireTokens, KvSlotId, PlainBpeTokens, SnapshotId,
    TmlReasoningEffort, DEFAULT_EXO_KERNEL_CARD, EXO_TOOL_DECLARE_XML,
};
use portia_core::hylo::{CollapsibleExt, RoseFrame, RoseTree};
use portia_core::{CartridgeBank, ExoRoleStance, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner};
use portia_runtime::{CaptureRequest, SplicedKvSlotOutcome, WorkerTransport};

/// Hard upper bound (`< 450` tokens) on a `DoorwayFresh` subagent `Charter` (`Spec 01 §3`).
pub const EXO_DOORWAY_CHARTER_MAX_TOKENS: usize = 450;

/// Approximate character cap corresponding to `< 450` BPE tokens (`~3.4` chars/token with margin).
const DOORWAY_CHARTER_MAX_CHARS: usize = 1_480;

pub(crate) fn encode_plain_internal(
    bpe_encoder: &dyn PlainBpeEncoder,
    text: &str,
) -> Result<PlainBpeTokens, HarnessInternalError> {
    bpe_encoder
        .encode_plain(text)
        .map_err(|err| HarnessInternalError::Tokenizer {
            detail: err.to_string(),
        })
}

/// Count live collapsible [`ContextNode::TurnRecord`] nodes inside `tree`.
#[must_use]
pub fn count_turn_records_in_tree(tree: &ContextTree) -> u32 {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let own = u32::from(matches!(label, ContextNode::TurnRecord(_)));
        children.into_iter().fold(own, u32::saturating_add)
    })
}

/// Estimate BPE token count conservatively (`max(whitespace_words * 4 / 3, utf8_bytes / 4)`).
#[must_use]
pub fn estimate_charter_tokens(text: &str) -> usize {
    let word_est = text.split_whitespace().count().saturating_mul(4).div_ceil(3);
    let byte_est = text.len().div_ceil(4);
    word_est.max(byte_est)
}

fn truncate_to_token_budget(raw: &str, max_tokens: usize, max_chars: usize) -> String {
    let mut out = String::new();
    for line in raw.lines() {
        let candidate = if out.is_empty() {
            line.to_string()
        } else {
            format!("{out}\n{line}")
        };
        if candidate.chars().count() > max_chars
            || estimate_charter_tokens(&candidate) >= max_tokens
        {
            break;
        }
        out = candidate;
    }
    if out.is_empty() {
        let clipped: String = raw.chars().take(max_chars.min(max_tokens * 3)).collect();
        return clipped;
    }
    out
}

fn prefixes_overlap(left: &WorkspaceRelPath, right: &WorkspaceRelPath) -> Option<WorkspaceRelPath> {
    let l = left.as_str();
    let r = right.as_str();
    if l == "." {
        return Some(right.clone());
    }
    if r == "." {
        return Some(left.clone());
    }
    if l == r {
        return Some(left.clone());
    }
    if l.strip_prefix(r).is_some_and(|rest| rest.starts_with('/')) {
        return Some(left.clone());
    }
    if r.strip_prefix(l).is_some_and(|rest| rest.starts_with('/')) {
        return Some(right.clone());
    }
    None
}

/// Return `Some(witness_path)` if `left` and `right` permit concurrent writes to any shared path.
#[must_use]
pub fn find_overlapping_owned_path(
    left: &OwnedPathSet,
    right: &OwnedPathSet,
) -> Option<WorkspaceRelPath> {
    match (left, right) {
        (OwnedPathSet::Unrestricted, OwnedPathSet::Unrestricted) => {
            Some(WorkspaceRelPath::root_dot())
        }
        (OwnedPathSet::Unrestricted, OwnedPathSet::Prefixes(set))
        | (OwnedPathSet::Prefixes(set), OwnedPathSet::Unrestricted) => set.iter().next().cloned(),
        (OwnedPathSet::Prefixes(l_set), OwnedPathSet::Prefixes(r_set)) => {
            for lp in l_set {
                for rp in r_set {
                    if let Some(witness) = prefixes_overlap(lp, rp) {
                        return Some(witness);
                    }
                }
            }
            None
        }
    }
}

/// Validate that all non-read-only `(ActorNodeId, WorkspaceLease)` entries have pairwise disjoint
/// [`OwnedPathSet`] write leases (`Speculative` forks bypass this check because losers are dropped).
pub fn validate_disjoint_sibling_leases(
    fork_kind: ExoForkKind,
    leases: &[(ActorNodeId, WorkspaceLease)],
) -> Result<(), SchedulerError> {
    if fork_kind == ExoForkKind::Speculative {
        return Ok(());
    }
    for (idx, (left_id, left_lease)) in leases.iter().enumerate() {
        if left_lease.read_only {
            continue;
        }
        for (right_id, right_lease) in leases.iter().skip(idx + 1) {
            if right_lease.read_only {
                continue;
            }
            if let Some(path) =
                find_overlapping_owned_path(&left_lease.owned_paths, &right_lease.owned_paths)
            {
                return Err(SchedulerError::OverlappingOwnedPaths {
                    left: left_id.clone(),
                    right: right_id.clone(),
                    path,
                });
            }
        }
    }
    Ok(())
}

fn format_owned_paths_summary(owned: &OwnedPathSet, read_only: bool) -> String {
    if read_only {
        return "READ_ONLY".to_string();
    }
    match owned {
        OwnedPathSet::Unrestricted => "UNRESTRICTED (.)".to_string(),
        OwnedPathSet::Prefixes(set) => {
            if set.is_empty() {
                "NONE (verification-only, 0 file writes)".to_string()
            } else {
                set.iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        }
    }
}

/// Compact `< 450`-token subagent `Charter` injected via `<|message_parent|>` (`200_044`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoorwayCharter {
    pub wire_body: String,
    pub estimated_tokens: usize,
}

/// Build a `< 450`-token `Charter` under `subtask.role_stance` and filtered `@scaffold` diff.
#[must_use]
pub fn build_subagent_charter(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    read_only: bool,
    filtered_scaffold_diff: &str,
) -> DoorwayCharter {
    let stance_directive = match subtask.role_stance {
        ExoRoleStance::SpecTester => {
            "Stance: SpecTester (blind to sibling implementation; author executable tests against @scaffold)."
        }
        ExoRoleStance::Implementer => {
            "Stance: Implementer (blind to sibling tests; implement @scaffold contract within owned_paths)."
        }
        ExoRoleStance::Reviewer => {
            "Stance: Reviewer (clean-eyes adversarial audit; run reproducers/checks against candidate diff)."
        }
        ExoRoleStance::Coordinator => {
            "Stance: Coordinator (decompose interfaces, supervise children, and verify integration)."
        }
    };

    let header = format!(
        "Charter from supervisor `{parent_id}` -> subagent `{child_id}` ({}):\n\
         {stance_directive}\n\
         Owned paths: {}\n\
         Contract: {}",
        subtask.name,
        format_owned_paths_summary(&subtask.owned_paths, read_only),
        subtask.contract.trim()
    );

    let raw_full = if filtered_scaffold_diff.trim().is_empty() {
        header
    } else {
        format!("{header}\n@scaffold diff:\n{}", filtered_scaffold_diff.trim())
    };

    let safe = normalize_exo_wire_body(&truncate_to_token_budget(
        &raw_full,
        EXO_DOORWAY_CHARTER_MAX_TOKENS - 8,
        DOORWAY_CHARTER_MAX_CHARS,
    ));
    let estimated_tokens = estimate_charter_tokens(&safe);
    DoorwayCharter {
        wire_body: safe,
        estimated_tokens,
    }
}

/// Construct initial root [`ExoEpisodeState`] and prefill Byte-0 `EXO_TOOL_DECLARE_XML` +
/// `DEFAULT_EXO_KERNEL_CARD` + `effort` + `<|message_user|>` goal onto `root_slot`.
pub fn boot_root_actor_slot<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    root_slot: &KvSlotId,
    goal_markdown: &str,
    effort: TmlReasoningEffort,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ExoEpisodeState, SchedulerError> {
    let safe_goal = normalize_exo_wire_body(goal_markdown);
    let effort_wire = ExoEpisodeState::format_effort_system_wire(effort);
    let sys_wire = format!("{EXO_TOOL_DECLARE_XML}\n{DEFAULT_EXO_KERNEL_CARD}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(
        &encode_plain_internal(bpe_encoder, "tool_declare")?,
        &encode_plain_internal(bpe_encoder, EXO_TOOL_DECLARE_XML)?,
    )
    .concat_framed(&FramedWireTokens::frame_exo_role_obs(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, "exo_kernel")?,
        &encode_plain_internal(bpe_encoder, DEFAULT_EXO_KERNEL_CARD)?,
    ))
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, &ExoEpisodeState::effort_system_body(effort))?,
    ));
    let goal_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::User,
        &encode_plain_internal(bpe_encoder, &safe_goal)?,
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
                    wire_text: safe_goal.clone(),
                    tokens: goal_tokens,
                    bank: CartridgeBank::Base,
                    post_goal_snapshot: Some(SnapshotId::new(format!("{root_slot}_pre_t0"))),
                },
                children: Vec::new(),
            },
        ],
    };

    let epistemic = ExoEpistemicState {
        access_mode,
        actor_role: ExoActorRole::RootSupervisor,
        role_stance,
        ..ExoEpistemicState::default()
    };
    let mut state = ExoEpisodeState::new(epistemic, context_tree);
    state.effort = effort;

    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         <|message_user|><|content_text|>{safe_goal}<|end_message|>"
    );
    worker.select_kv_slot(root_slot.as_str());
    worker.prefill(
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        LotlNormalizedWireChunk::from_user_prompt_envelope(initial_wire),
        KvPrefillDisposition::ResetSessionKv,
        &CaptureRequest::none(),
    )?;

    Ok(state)
}

/// Boot a `DoorwayFresh` child actor from clean Byte-0 `EXO_TOOL_DECLARE_XML` + `effort = 0.99` +
/// `<|message_parent|>` (`200_044`) `< 450`-token `Charter`.
pub fn boot_doorway_fresh_child<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    child_slot: &KvSlotId,
    charter: &DoorwayCharter,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    initial_posture: WorktreePosture,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ExoEpisodeState, SchedulerError> {
    let effort = TmlReasoningEffort::XHigh099;
    let effort_wire = ExoEpisodeState::format_effort_system_wire(effort);
    let sys_wire = format!("{EXO_TOOL_DECLARE_XML}\n{DEFAULT_EXO_KERNEL_CARD}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(
        &encode_plain_internal(bpe_encoder, "tool_declare")?,
        &encode_plain_internal(bpe_encoder, EXO_TOOL_DECLARE_XML)?,
    )
    .concat_framed(&FramedWireTokens::frame_exo_role_obs(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, "exo_kernel")?,
        &encode_plain_internal(bpe_encoder, DEFAULT_EXO_KERNEL_CARD)?,
    ))
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, &ExoEpisodeState::effort_system_body(effort))?,
    ));

    let charter_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::Parent,
        &encode_plain_internal(bpe_encoder, &charter.wire_body)?,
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
                    wire_text: charter.wire_body.clone(),
                    tokens: charter_tokens,
                    bank: CartridgeBank::Base,
                    post_goal_snapshot: Some(SnapshotId::new(format!("{child_slot}_pre_t0"))),
                },
                children: Vec::new(),
            },
        ],
    };

    let epistemic = ExoEpistemicState {
        access_mode,
        actor_role: ExoActorRole::Subagent,
        role_stance,
        posture: initial_posture,
        ..ExoEpistemicState::default()
    };
    let mut state = ExoEpisodeState::new(epistemic, context_tree);
    state.effort = effort;

    let parent_tok = ExoRoleEnvelope::Parent.token_str();
    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         {parent_tok}<|content_text|>{}<|end_message|>",
        charter.wire_body
    );

    worker.select_kv_slot(child_slot.as_str());
    worker.prefill(
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        LotlNormalizedWireChunk::from_user_prompt_envelope(initial_wire),
        KvPrefillDisposition::ResetSessionKv,
        &CaptureRequest::none(),
    )?;

    Ok(state)
}

/// Resolve file-pin spans inside the active actor's workspace for `evaluate_fold_program`.
pub async fn resolve_fold_pin_cache<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    statements: &[FoldStmt],
) -> Result<Vec<(LineSpanSpec, Result<FileSpanExcerpt, ModelVisibleToolError>)>, HarnessInternalError>
{
    let mut requested = Vec::new();
    for stmt in statements {
        match stmt {
            FoldStmt::RetentionChain { steps } => {
                for step in steps {
                    if let FoldExpr::PinFile { path, lo, hi } = step {
                        requested.push(LineSpanSpec {
                            path: path.clone(),
                            lo: Some(*lo),
                            hi: Some(*hi),
                        });
                    }
                }
            }
            FoldStmt::SliceReadExcerpt { path, lo, hi, .. } => {
                requested.push(LineSpanSpec {
                    path: path.clone(),
                    lo: Some(*lo),
                    hi: Some(*hi),
                });
            }
            FoldStmt::DeleteTurns { .. } => {}
        }
    }

    let mut pin_cache = Vec::with_capacity(requested.len());
    for spec in requested {
        let reply = sandbox
            .exec_active_guest_op(GuestOp::Read(ReadRequest {
                spans: NonEmptyVec::singleton(spec.clone()),
            }))
            .await?;
        match reply {
            GuestOpReply::ReadDone { excerpts, .. } => {
                if let Some(first) = excerpts.into_iter().next() {
                    pin_cache.push((spec, Ok(first)));
                }
            }
            GuestOpReply::ModelError(err) => {
                pin_cache.push((spec, Err(err)));
            }
            GuestOpReply::OsError {
                op,
                errno,
                path,
                message,
            } => {
                return Err(HarnessInternalError::GuestOs {
                    op,
                    errno,
                    path,
                    message,
                });
            }
            GuestOpReply::Handshaken { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::CommandDone(_)
            | GuestOpReply::DirModesCaptured { .. }
            | GuestOpReply::DirModesRestored
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown => {}
        }
    }
    Ok(pin_cache)
}

/// Boot a `CachedClone` child actor via `worker.clone_kv_slot(parent_slot, child_slot)` +
/// `<|message_parent|>` charter injection + optional Turn-1 `BOOT_TRIM` `fold` + `SpliceKvSlot`.
#[allow(clippy::too_many_arguments)]
pub async fn boot_cached_clone_child<W, P>(
    worker: &mut W,
    sandbox: &mut JjSandbox<P>,
    parent_slot: &KvSlotId,
    child_id: &ActorNodeId,
    child_slot: &KvSlotId,
    parent_tree: &ContextTree,
    charter: &DoorwayCharter,
    boot_trim_script: Option<&str>,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    initial_posture: WorktreePosture,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<(ExoEpisodeState, Option<SplicedKvSlotOutcome>), SchedulerError>
where
    W: WorkerTransport + ?Sized,
    P: GuestExecPort,
{
    worker.clone_kv_slot(parent_slot.as_str(), child_slot.as_str())?;
    worker.select_kv_slot(child_slot.as_str());

    let charter_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::Parent,
        &encode_plain_internal(bpe_encoder, &charter.wire_body)?,
    );
    let mut cloned_tree = parent_tree.clone();
    cloned_tree.children.push(RoseTree {
        label: ContextNode::UserGoal {
            wire_text: charter.wire_body.clone(),
            tokens: charter_tokens,
            bank: CartridgeBank::Base,
            post_goal_snapshot: Some(SnapshotId::new(format!("{child_slot}_post_charter"))),
        },
        children: Vec::new(),
    });

    let parent_tok = ExoRoleEnvelope::Parent.token_str();
    let charter_wire = format!("{parent_tok}<|content_text|>{}<|end_message|>", charter.wire_body);
    worker.prefill(
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        LotlNormalizedWireChunk::from_user_prompt_envelope(charter_wire),
        KvPrefillDisposition::AppendIntraTurnKv,
        &CaptureRequest::none(),
    )?;

    let mut boot_splice_outcome = None;
    if let Some(script) = boot_trim_script {
        let prog = parse_fold_program(script).map_err(|err| {
            HarnessInternalError::InvalidStateTransition {
                detail: format!("invalid CachedClone boot_trim_script for `{child_id}`: {err}"),
            }
        })?;
        sandbox.select_actor(child_id.actor_id())?;
        let pin_cache = resolve_fold_pin_cache(sandbox, &prog.statements).await?;
        let trimmed_tree = evaluate_fold_program(
            &cloned_tree,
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
        )
        .map_err(|err| HarnessInternalError::InvalidStateTransition {
            detail: format!("failed evaluating boot_trim_script for `{child_id}`: {err}"),
        })?;

        let splice_plan = compute_collar4_splice_plan(&cloned_tree, &trimmed_tree);
        worker.select_kv_slot(child_slot.as_str());
        let spliced = worker.splice_kv_slot(
            splice_plan.wire_spec,
            splice_plan.replacement_spans,
            Some(SnapshotId::new(format!("{child_slot}_boot_trim"))),
        )?;
        cloned_tree = trimmed_tree;
        boot_splice_outcome = Some(spliced);
    }

    let collapsible_turns = count_turn_records_in_tree(&cloned_tree);
    let epistemic = ExoEpistemicState {
        access_mode,
        actor_role: ExoActorRole::Subagent,
        role_stance,
        posture: initial_posture,
        collapsible_turns,
        ..ExoEpistemicState::default()
    };
    let mut state = ExoEpisodeState::new(epistemic, cloned_tree);
    state.effort = TmlReasoningEffort::XHigh099;

    Ok((state, boot_splice_outcome))
}
