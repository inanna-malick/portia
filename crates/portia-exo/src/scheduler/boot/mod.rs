//! Dual `ForkBootMode` (`DoorwayFresh` `< 450`-token Charter ⊥ `CachedClone` + Turn-1 `BOOT_TRIM`
//! `SpliceKvSlot`), Byte-0 root initialization, and disjoint sibling `OwnedPathSet` validation.

use super::bpe_encoder::PlainBpeEncoder;
use super::{ActorNodeId, SchedulerError};
use crate::automaton::{
    ExoActorRole, ExoEpisodeState, ExoEpistemicState, SessionAccessMode, WorktreePosture,
};
use crate::dom::{
    compute_collar4_splice_plan, evaluate_fold_program, flatten_token_tape, parse_fold_program,
    ContextNode, ContextTree, FoldExpr, FoldStmt,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{GuestExecPort, GuestOp, GuestOpReply, JjSandbox};
use crate::types::{
    normalize_exo_wire_body, FileSpanExcerpt, LineSpanSpec, NonEmptyVec, OwnedPathSet, ReadRequest,
    SubtaskSpec, WorkspaceLease, WorkspaceRelPath,
};
use portia_core::exo::{
    ExoForkKind, ExoRoleEnvelope, FramedWireTokens, KvSlotId, PlainBpeTokens, ReplaySuffixSpan,
    SnapshotId, TmlReasoningEffort, DEFAULT_EXO_KERNEL_CARD, EXO_TOOL_DECLARE_XML,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL,
};
use portia_core::hylo::{CollapsibleExt, RoseFrame, RoseTree};
use portia_core::{
    CartridgeBank, ExoRoleStance, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner,
};
use portia_runtime::{
    CaptureRequest, RuntimeError, SplicedKvSlotOutcome, WorkerFatalError, WorkerTransport,
};

/// Default upper bound (`4,096` exact BPE tokens on H200) on a `DoorwayFresh` subagent `Charter`
/// (`RunResourceProfile::doorway_charter_max_tokens`).
pub const EXO_DOORWAY_CHARTER_MAX_TOKENS: usize = 4_096;

///Prefill validated [`FramedWireTokens`] directly via `worker.prefill_token_batches` (`ADR-12`:
/// `0` Python string re-tokenization drift), falling back to `worker.prefill` strictly when a
/// unit-test mock worker returns `WorkerFatalError::UnsupportedTokenBatchReplay`.
pub(crate) fn prefill_framed_tokens_or_fallback<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    bank: CartridgeBank,
    pen: PenOwner,
    tokens: &FramedWireTokens,
    fallback_wire: String,
    disposition: KvPrefillDisposition,
) -> Result<(), SchedulerError> {
    let batch = tokens.as_slice().to_vec();
    match worker.prefill_token_batches(bank, pen, std::slice::from_ref(&batch), disposition) {
        Ok(()) => Ok(()),
        Err(RuntimeError::WorkerFatal(WorkerFatalError::UnsupportedTokenBatchReplay)) => {
            worker.prefill(
                bank,
                pen,
                LotlNormalizedWireChunk::from_user_prompt_envelope(fallback_wire),
                disposition,
                &CaptureRequest::none(),
            )?;
            Ok(())
        }
        Err(other) => Err(other.into()),
    }
}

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

/// Compute the maximum `turn_id.0 + 1` across all nodes of `tree` (including nested subtrees).
#[must_use]
pub fn max_next_turn_id_in_tree(tree: &ContextTree) -> u32 {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let own = match label {
            ContextNode::TurnRecord(rec) => rec.turn_id.0.saturating_add(1),
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => 0,
        };
        children.into_iter().fold(own, u32::max)
    })
}

/// Estimate BPE token count conservatively (`max(whitespace_words * 4 / 3, utf8_bytes / 4)`).
#[must_use]
pub fn estimate_charter_tokens(text: &str) -> usize {
    let word_est = text.split_whitespace().count().saturating_mul(4).div_ceil(3);
    let byte_est = text.len().div_ceil(4);
    word_est.max(byte_est)
}

fn is_horizontal_rule_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    bytes.len() >= 3
        && (bytes.iter().all(|&b| b == b'-')
            || bytes.iter().all(|&b| b == b'*')
            || bytes.iter().all(|&b| b == b'='))
}

fn starts_numbered_or_lettered_clause(trimmed: &str) -> bool {
    if let Some(rest) = trimmed.strip_prefix('(') {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if (1..=4).contains(&digits) {
            let after = &rest[digits..];
            if after.starts_with(") ") || after.starts_with(")\t") {
                return true;
            }
        }
        if rest.len() >= 3
            && rest.as_bytes()[0].is_ascii_alphabetic()
            && (rest[1..].starts_with(") ") || rest[1..].starts_with(")\t"))
        {
            return true;
        }
        return false;
    }

    let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if (1..=4).contains(&digits) {
        let after = &trimmed[digits..];
        if after.starts_with(". ")
            || after.starts_with(".\t")
            || after.starts_with(") ")
            || after.starts_with(")\t")
        {
            return true;
        }
    }

    trimmed.len() >= 3
        && trimmed.as_bytes()[0].is_ascii_lowercase()
        && (trimmed[1..].starts_with(") ") || trimmed[1..].starts_with(")\t"))
}

fn starts_new_clause_line(trimmed: &str) -> bool {
    trimmed.starts_with('#')
        || trimmed.starts_with("- ")
        || trimmed.starts_with("* ")
        || trimmed.starts_with("+ ")
        || trimmed.starts_with("• ")
        || starts_numbered_or_lettered_clause(trimmed)
        || trimmed.starts_with("Charter from ")
        || trimmed.starts_with("Stance: ")
        || trimmed.starts_with("Owned paths: ")
        || trimmed.starts_with("Contract: ")
        || trimmed.starts_with("@scaffold diff:")
}

/// Segment `goal_or_charter_text` into specification clauses (headings, numbered/bulleted items,
/// structured `DoorwayCharter` fields, and blank-line-separated paragraphs while keeping fenced
/// code blocks intact) and return half-open `(start_tok, end_tok)` BPE token spans offset by
/// `prefix_offset` (`D5`).
#[must_use]
pub fn extract_clause_token_spans(
    prefix_offset: usize,
    goal_or_charter_text: &str,
    encoder: &dyn PlainBpeEncoder,
) -> Vec<(usize, usize)> {
    if goal_or_charter_text.trim().is_empty() {
        return Vec::new();
    }
    let Ok(full_tokens) = encoder.encode_plain(goal_or_charter_text) else {
        return Vec::new();
    };
    let full_tok_len = full_tokens.len();
    if full_tok_len == 0 {
        return Vec::new();
    }

    let mut raw_byte_spans: Vec<(usize, usize)> = Vec::new();
    let mut open_span: Option<(usize, usize)> = None;
    let mut active_fence: Option<&'static str> = None;
    let mut byte_cursor = 0usize;

    for raw_line in goal_or_charter_text.split_inclusive('\n') {
        let line_start = byte_cursor;
        let line_end = byte_cursor + raw_line.len();
        byte_cursor = line_end;
        let trimmed = raw_line.trim();

        if let Some(fence_marker) = active_fence {
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
            if trimmed.starts_with(fence_marker) {
                active_fence = None;
            }
            continue;
        }

        if trimmed.starts_with("```") {
            active_fence = Some("```");
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
            continue;
        }
        if trimmed.starts_with("~~~") {
            active_fence = Some("~~~");
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
            continue;
        }

        if trimmed.is_empty() || is_horizontal_rule_line(trimmed) {
            if let Some(span) = open_span.take() {
                raw_byte_spans.push(span);
            }
            continue;
        }

        if starts_new_clause_line(trimmed) {
            if let Some(span) = open_span.take() {
                raw_byte_spans.push(span);
            }
            open_span = Some((line_start, line_end));
        } else {
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
        }
    }
    if let Some(span) = open_span.take() {
        raw_byte_spans.push(span);
    }

    let mut token_spans: Vec<(usize, usize)> = Vec::with_capacity(raw_byte_spans.len());
    let mut prev_hi = 0usize;

    for (raw_s, raw_e) in raw_byte_spans {
        let slice = &goal_or_charter_text[raw_s..raw_e];
        let trimmed_start_slice = slice.trim_start();
        if trimmed_start_slice.is_empty() {
            continue;
        }
        let lead_ws = slice.len() - trimmed_start_slice.len();
        let trimmed_both = trimmed_start_slice.trim_end();
        let trail_ws = trimmed_start_slice.len() - trimmed_both.len();
        let byte_lo = raw_s + lead_ws;
        let byte_hi = raw_e.saturating_sub(trail_ws);
        if byte_lo >= byte_hi {
            continue;
        }

        let rel_lo = if byte_lo == 0 {
            0
        } else {
            encoder
                .encode_plain(&goal_or_charter_text[..byte_lo])
                .map_or(0, |t| t.len())
                .min(full_tok_len)
        };
        let rel_hi = if byte_hi >= goal_or_charter_text.len() {
            full_tok_len
        } else {
            encoder
                .encode_plain(&goal_or_charter_text[..byte_hi])
                .map_or(full_tok_len, |t| t.len())
                .min(full_tok_len)
        };

        let lo = rel_lo.max(prev_hi);
        let hi = rel_hi.max(lo);
        if hi > lo {
            token_spans.push((prefix_offset + lo, prefix_offset + hi));
            prev_hi = hi;
        }
    }

    if token_spans.is_empty() {
        token_spans.push((prefix_offset, prefix_offset + full_tok_len));
    }
    token_spans
}

/// Extract coalesced [`ReplaySuffixSpan`]s from `parent_context_tree`, substituting
/// `CartridgeBank::ExoRole(child_role_stance)` onto `ExoRole(_)` spans (and retained
/// `<|content_thinking|>` prefixes inside `TurnRecord`s) for cross-role `CachedClone` (`D3`).
#[must_use]
pub fn build_cross_role_reprefill_spans(
    parent_context_tree: &ContextTree,
    child_role_stance: ExoRoleStance,
) -> Vec<ReplaySuffixSpan> {
    let target_role_bank = CartridgeBank::ExoRole(child_role_stance);
    let remap_bank = |bank: CartridgeBank| match bank {
        CartridgeBank::ExoRole(_) => target_role_bank,
        other @ (CartridgeBank::Base
        | CartridgeBank::OrientTrunk
        | CartridgeBank::ModePlan(_)
        | CartridgeBank::ModePayload(_)
        | CartridgeBank::ExoPlan(_)
        | CartridgeBank::ExoPayload(_)
        | CartridgeBank::PrefillSegment(_)) => other,
    };

    let raw_spans: Vec<ReplaySuffixSpan> =
        parent_context_tree.collapse_frames(|RoseFrame { label, children }| {
            let mut segs: Vec<ReplaySuffixSpan> = Vec::new();
            let mut push_seg = |bank: CartridgeBank, pen: PenOwner, toks: &[u32]| {
                if !toks.is_empty() {
                    segs.push(ReplaySuffixSpan {
                        bank,
                        pen,
                        token_ids: toks.to_vec(),
                    });
                }
            };
            match label {
                ContextNode::RootSession => {}
                ContextNode::Byte0System { tokens, bank, .. }
                | ContextNode::UserGoal { tokens, bank, .. } => {
                    let b = remap_bank(bank);
                    push_seg(b, b.default_pen_owner(), tokens.as_slice());
                }
                ContextNode::FoldedSection { tokens, .. }
                | ContextNode::PinnedFileExcerpt { tokens, .. } => {
                    push_seg(
                        CartridgeBank::Base,
                        PenOwner::HarnessPen,
                        tokens.as_slice(),
                    );
                }
                ContextNode::TurnRecord(rec) => {
                    if !rec.action_spans.is_empty() {
                        for sp in &rec.action_spans {
                            push_seg(remap_bank(sp.bank), sp.pen, &sp.token_ids);
                        }
                    } else {
                        let toks = rec.action_tokens.as_slice();
                        if !rec.is_thinking_stripped()
                            && toks.len() >= 3
                            && toks[0] == TOK_MESSAGE_MODEL
                            && toks[1] == TOK_CONTENT_THINKING
                        {
                            if let Some(end_rel) =
                                toks[2..].iter().position(|&t| t == TOK_END_MESSAGE)
                            {
                                let think_split = 2 + end_rel;
                                push_seg(
                                    target_role_bank,
                                    PenOwner::PayloadPen,
                                    &toks[..think_split],
                                );
                                push_seg(
                                    remap_bank(rec.action_bank),
                                    rec.action_pen,
                                    &toks[think_split..],
                                );
                            } else {
                                push_seg(remap_bank(rec.action_bank), rec.action_pen, toks);
                            }
                        } else {
                            push_seg(remap_bank(rec.action_bank), rec.action_pen, toks);
                        }
                    }
                    let ob = remap_bank(rec.obs_bank);
                    push_seg(ob, ob.default_pen_owner(), rec.obs_tokens.as_slice());
                }
            }
            for child_segs in children {
                segs.extend(child_segs);
            }
            segs
        });

    let mut coalesced: Vec<ReplaySuffixSpan> = Vec::with_capacity(raw_spans.len());
    for span in raw_spans {
        if let Some(last) = coalesced.last_mut() {
            if last.bank == span.bank && last.pen == span.pen {
                last.token_ids.extend_from_slice(&span.token_ids);
                continue;
            }
        }
        coalesced.push(span);
    }
    coalesced
}

fn exact_bpe_len(text: &str, encoder: Option<&dyn PlainBpeEncoder>) -> usize {
    match encoder {
        Some(enc) => enc
            .encode_plain(&normalize_exo_wire_body(text))
            .map_or_else(|_| estimate_charter_tokens(text), |t| t.len()),
        None => estimate_charter_tokens(text),
    }
}

fn truncate_to_exact_bpe_budget(
    raw: &str,
    max_tokens: usize,
    encoder: Option<&dyn PlainBpeEncoder>,
) -> (String, usize) {
    let target = max_tokens.max(16);
    let safe_full = normalize_exo_wire_body(raw);
    let full_len = exact_bpe_len(&safe_full, encoder);
    if full_len < target {
        return (safe_full, full_len);
    }

    let mut out = String::new();
    let mut out_toks = 0usize;
    for line in safe_full.lines() {
        let candidate = if out.is_empty() {
            line.to_string()
        } else {
            format!("{out}\n{line}")
        };
        let cand_toks = exact_bpe_len(&candidate, encoder);
        if cand_toks >= target {
            break;
        }
        out = candidate;
        out_toks = cand_toks;
    }

    if out.is_empty() {
        let chars: Vec<char> = safe_full.chars().collect();
        let mut lo = 1usize;
        let mut hi = chars.len();
        let mut best = String::new();
        let mut best_toks = 0usize;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let cand: String = chars[..mid].iter().collect();
            let toks = exact_bpe_len(&cand, encoder);
            if toks < target {
                best = cand;
                best_toks = toks;
                lo = mid + 1;
            } else if mid == 1 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        return (best, best_toks);
    }

    (out, out_toks)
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

/// Witness-carrying attenuated child [`WorkspaceLease`] enforcing monotonic write capability
/// inclusion (`child_owned ⊆ parent.owned_paths`, `!parent.read_only`) across `Fork` (`Subtasks`,
/// `Helper`, AND `Speculative`) and `MsgSubagent.grant_paths` (`R-5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttenuatedChildLease(WorkspaceLease);

impl AttenuatedChildLease {
    fn verify_monotonic_subset(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        child_id: &ActorNodeId,
        candidate_owned: &OwnedPathSet,
    ) -> Result<(), SchedulerError> {
        if !candidate_owned.has_any_writable_path() {
            return Ok(());
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "read-only parent `{parent_id}` cannot delegate writable paths to `{child_id}`"
                ),
            });
        }
        if let Err(witness) = candidate_owned.check_subset_of(&parent_lease.owned_paths) {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "requested path `{witness}` for `{child_id}` lies outside parent `{parent_id}` workspace lease"
                ),
            });
        }
        Ok(())
    }

    /// Construct a monotonically attenuated child lease for `ExoChannel::Fork` (`Subtasks`, `Helper`,
    /// or `Speculative`), coercing `ExoRoleStance::Reviewer` to `0` owned paths.
    pub fn for_fork_subtask(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        parent_posture: crate::automaton::WorktreePosture,
        child_id: &ActorNodeId,
        child_role: ExoRoleStance,
        requested_owned: &OwnedPathSet,
    ) -> Result<Self, SchedulerError> {
        if parent_posture.is_dirty() && child_role != ExoRoleStance::Reviewer {
            return Err(SchedulerError::DirtyParentWritableFork {
                posture: parent_posture,
            });
        }
        if child_role == ExoRoleStance::Reviewer {
            return Ok(Self(WorkspaceLease {
                actor_id: child_id.actor_id().clone(),
                owned_paths: OwnedPathSet::Prefixes(std::collections::BTreeSet::new()),
                read_only: parent_lease.read_only,
            }));
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "read-only parent `{parent_id}` cannot fork non-Reviewer child `{child_id}`"
                ),
            });
        }
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, requested_owned)?;
        Ok(Self(WorkspaceLease {
            actor_id: child_id.actor_id().clone(),
            owned_paths: requested_owned.clone(),
            read_only: false,
        }))
    }

    /// Construct a monotonically attenuated child lease when applying `MsgSubagent.grant_paths`,
    /// forbidding path grants on `ExoRoleStance::Reviewer`, when `parent_posture.is_dirty()`,
    /// when `parent_lease.read_only`, or outside `parent_lease.owned_paths`.
    pub fn for_subagent_grant(
        parent_id: &ActorNodeId,
        parent_lease: &WorkspaceLease,
        parent_posture: crate::automaton::WorktreePosture,
        child_id: &ActorNodeId,
        child_role: ExoRoleStance,
        current_child_lease: &WorkspaceLease,
        grant_paths: &[WorkspaceRelPath],
    ) -> Result<Self, SchedulerError> {
        if grant_paths.is_empty() {
            return Ok(Self(current_child_lease.clone()));
        }
        if parent_posture.is_dirty() {
            return Err(SchedulerError::DirtyParentWritableFork {
                posture: parent_posture,
            });
        }
        if child_role == ExoRoleStance::Reviewer {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "`grant_paths` is forbidden on `Reviewer` subagent `{child_id}` (`0`-owned-path stance)"
                ),
            });
        }
        if parent_lease.read_only {
            return Err(SchedulerError::LeaseAttenuationViolation {
                parent: parent_id.clone(),
                child: child_id.clone(),
                detail: format!(
                    "read-only parent `{parent_id}` cannot grant writable paths to `{child_id}`"
                ),
            });
        }
        let granted_set = if grant_paths.iter().any(|p| p.as_str() == ".") {
            OwnedPathSet::Unrestricted
        } else {
            OwnedPathSet::Prefixes(grant_paths.iter().cloned().collect())
        };
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, &granted_set)?;

        let next_owned = match (&current_child_lease.owned_paths, granted_set) {
            (OwnedPathSet::Unrestricted, _) | (_, OwnedPathSet::Unrestricted) => {
                OwnedPathSet::Unrestricted
            }
            (OwnedPathSet::Prefixes(cur), OwnedPathSet::Prefixes(extra)) => {
                let mut merged = cur.clone();
                merged.extend(extra);
                OwnedPathSet::Prefixes(merged)
            }
        };
        Self::verify_monotonic_subset(parent_id, parent_lease, child_id, &next_owned)?;
        Ok(Self(WorkspaceLease {
            actor_id: child_id.actor_id().clone(),
            owned_paths: next_owned,
            read_only: false,
        }))
    }

    #[must_use]
    pub const fn as_lease(&self) -> &WorkspaceLease {
        &self.0
    }

    #[must_use]
    pub fn into_lease(self) -> WorkspaceLease {
        self.0
    }
}

/// Validate that all non-read-only `(ActorNodeId, WorkspaceLease)` entries have pairwise disjoint
/// [`OwnedPathSet`] write leases (`Speculative` forks bypass intra-batch sibling checks because losers are dropped).
pub fn validate_disjoint_sibling_leases(
    fork_kind: ExoForkKind,
    leases: &[(ActorNodeId, WorkspaceLease)],
) -> Result<(), SchedulerError> {
    if fork_kind == ExoForkKind::Speculative {
        return Ok(());
    }
    for (idx, (left_id, left_lease)) in leases.iter().enumerate() {
        if !left_lease.has_writable_paths() {
            continue;
        }
        for (right_id, right_lease) in leases.iter().skip(idx + 1) {
            if !right_lease.has_writable_paths() {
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

/// Validate disjoint sibling leases across both already-active children (`existing_leases`, checked
/// unconditionally even for `Speculative` forks!) and newly requested children (`new_leases`).
pub fn validate_disjoint_fork_leases(
    fork_kind: ExoForkKind,
    existing_leases: &[(ActorNodeId, WorkspaceLease)],
    new_leases: &[(ActorNodeId, WorkspaceLease)],
) -> Result<(), SchedulerError> {
    for (ex_id, ex_lease) in existing_leases {
        if !ex_lease.has_writable_paths() {
            continue;
        }
        for (new_id, new_lease) in new_leases {
            if !new_lease.has_writable_paths() {
                continue;
            }
            if let Some(path) =
                find_overlapping_owned_path(&ex_lease.owned_paths, &new_lease.owned_paths)
            {
                return Err(SchedulerError::OverlappingOwnedPaths {
                    left: ex_id.clone(),
                    right: new_id.clone(),
                    path,
                });
            }
        }
    }
    validate_disjoint_sibling_leases(fork_kind, new_leases)
}

/// Validate pairwise disjointness across active sibling `(ActorNodeId, ExoForkKind, fork_batch_id, WorkspaceLease)`
/// tuples (`B8`), exempting ONLY co-spawned `Speculative` siblings that share the same non-zero `fork_batch_id`.
pub fn validate_disjoint_grouped_sibling_leases(
    leases: &[(ActorNodeId, ExoForkKind, u64, WorkspaceLease)],
) -> Result<(), SchedulerError> {
    for (idx, (left_id, left_kind, left_batch, left_lease)) in leases.iter().enumerate() {
        if !left_lease.has_writable_paths() {
            continue;
        }
        for (right_id, right_kind, right_batch, right_lease) in leases.iter().skip(idx + 1) {
            if !right_lease.has_writable_paths() {
                continue;
            }
            let same_speculative_group = *left_kind == ExoForkKind::Speculative
                && *right_kind == ExoForkKind::Speculative
                && *left_batch != 0
                && *left_batch == *right_batch;
            if same_speculative_group {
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

/// Subagent `Charter` injected via `<|message_parent|>` (`200_044`), bounded strictly under
/// `doorway_charter_max_tokens` (`4,096` exact BPE tokens on H200).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DoorwayCharter {
    pub wire_body: String,
    pub estimated_tokens: usize,
}

/// Exact-BPE subagent charter paired with optional oversized `@scaffold` diff body spilled to
/// `.exo_spill/scaffold.diff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltSubagentCharter {
    pub charter: DoorwayCharter,
    pub spilled_scaffold_diff: Option<String>,
}

/// Build a subagent `Charter` under `subtask.role_stance` and filtered `@scaffold` diff.
#[must_use]
pub fn build_subagent_charter(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    read_only: bool,
    filtered_scaffold_diff: &str,
) -> DoorwayCharter {
    build_subagent_charter_for_fork(
        parent_id,
        child_id,
        subtask,
        ExoForkKind::Subtasks,
        read_only,
        filtered_scaffold_diff,
    )
}

/// Build a subagent `Charter`, keeping `ExoForkKind::Speculative` candidate headers uniform
/// across siblings so `GenerateDeflatedSiblings` shares a bit-identical `<|message_parent|>` KV prefix.
#[must_use]
pub fn build_subagent_charter_for_fork(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    fork_kind: ExoForkKind,
    read_only: bool,
    filtered_scaffold_diff: &str,
) -> DoorwayCharter {
    build_subagent_charter_inner(
        parent_id,
        child_id,
        subtask,
        fork_kind,
        read_only,
        filtered_scaffold_diff,
        EXO_DOORWAY_CHARTER_MAX_TOKENS,
        None,
    )
    .charter
}

/// Build an exact-BPE-bounded subagent `Charter` (`< max_tokens` via `bpe_encoder`), spilling
/// oversized `@scaffold` diffs to `.exo_spill/scaffold.diff` (`RunResourceProfile`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_subagent_charter_with_bpe(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    fork_kind: ExoForkKind,
    read_only: bool,
    filtered_scaffold_diff: &str,
    max_tokens: usize,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> BuiltSubagentCharter {
    build_subagent_charter_inner(
        parent_id,
        child_id,
        subtask,
        fork_kind,
        read_only,
        filtered_scaffold_diff,
        max_tokens,
        Some(bpe_encoder),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_subagent_charter_inner(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    fork_kind: ExoForkKind,
    read_only: bool,
    filtered_scaffold_diff: &str,
    max_tokens: usize,
    bpe_encoder: Option<&dyn PlainBpeEncoder>,
) -> BuiltSubagentCharter {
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

    let target_desc = if fork_kind == ExoForkKind::Speculative {
        "speculative candidate".to_string()
    } else {
        format!("subagent `{child_id}` ({})", subtask.name)
    };
    let header = format!(
        "Charter from supervisor `{parent_id}` -> {target_desc}:\n\
         {stance_directive}\n\
         Owned paths: {}\n\
         Contract: {}",
        format_owned_paths_summary(&subtask.owned_paths, read_only),
        subtask.contract.trim()
    );

    let budget = max_tokens.max(32).saturating_sub(8);
    let trimmed_diff = filtered_scaffold_diff.trim();
    if trimmed_diff.is_empty() {
        let (wire_body, estimated_tokens) =
            truncate_to_exact_bpe_budget(&header, budget, bpe_encoder);
        return BuiltSubagentCharter {
            charter: DoorwayCharter {
                wire_body,
                estimated_tokens,
            },
            spilled_scaffold_diff: None,
        };
    }

    let raw_full = format!("{header}\n@scaffold diff:\n{trimmed_diff}");
    let full_safe = normalize_exo_wire_body(&raw_full);
    let full_toks = exact_bpe_len(&full_safe, bpe_encoder);
    if full_toks < budget {
        return BuiltSubagentCharter {
            charter: DoorwayCharter {
                wire_body: full_safe,
                estimated_tokens: full_toks,
            },
            spilled_scaffold_diff: None,
        };
    }

    let diff_lines = trimmed_diff.lines().count();
    let spill_pointer = format!(
        "\n[full @scaffold diff ({diff_lines} lines) spilled to .exo_spill/scaffold.diff -- inspect via `read`]"
    );
    let pointer_toks = exact_bpe_len(&spill_pointer, bpe_encoder).saturating_add(4);
    let prefix_budget = budget.saturating_sub(pointer_toks).max(16);
    let (truncated_prefix, _) = truncate_to_exact_bpe_budget(&raw_full, prefix_budget, bpe_encoder);
    let combined = normalize_exo_wire_body(&format!("{truncated_prefix}{spill_pointer}"));
    let (wire_body, estimated_tokens) = truncate_to_exact_bpe_budget(&combined, budget, bpe_encoder);

    BuiltSubagentCharter {
        charter: DoorwayCharter {
            wire_body,
            estimated_tokens,
        },
        spilled_scaffold_diff: Some(filtered_scaffold_diff.to_string()),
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
        &encode_plain_internal(bpe_encoder, goal_markdown)?,
    );
    let boot_tokens = sys_tokens.clone().concat_framed(&goal_tokens);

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
                    wire_text: goal_markdown.to_owned(),
                    tokens: goal_tokens,
                    bank: CartridgeBank::Base,
                    post_goal_snapshot: None,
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
    state.clause_token_spans =
        extract_clause_token_spans(goal_body_offset, goal_markdown, bpe_encoder);

    // Only the text-only mock fallback needs escaped delimiters. The production
    // worker receives the verbatim goal as sealed natural-vocabulary tokens.
    let fallback_goal = goal_markdown.replace("<|", "<\u{200b}|");
    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         <|message_user|><|content_text|>{fallback_goal}<|end_message|>"
    );
    worker.select_kv_slot(root_slot.as_str());
    prefill_framed_tokens_or_fallback(
        worker,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &boot_tokens,
        initial_wire,
        KvPrefillDisposition::ResetSessionKv,
    )?;

    Ok(state)
}

/// Boot a `DoorwayFresh` child actor from clean Byte-0 `EXO_TOOL_DECLARE_XML` + `effort = 0.99` +
/// `<|message_parent|>` (`200_044`) `Charter`.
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
    let boot_tokens = sys_tokens.clone().concat_framed(&charter_tokens);
    let charter_body_offset = sys_tokens.len() + 2;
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
                    post_goal_snapshot: None,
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
    state.clause_token_spans =
        extract_clause_token_spans(charter_body_offset, &charter.wire_body, bpe_encoder);

    let parent_tok = ExoRoleEnvelope::Parent.token_str();
    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         {parent_tok}<|content_text|>{}<|end_message|>",
        charter.wire_body
    );

    worker.select_kv_slot(child_slot.as_str());
    prefill_framed_tokens_or_fallback(
        worker,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &boot_tokens,
        initial_wire,
        KvPrefillDisposition::ResetSessionKv,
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
                pin_cache.push((spec, Err(err.into())));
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
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::CommandDone(_)
            | GuestOpReply::Vcs(_)
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown => {}
        }
    }
    Ok(pin_cache)
}

/// Explicit KV-cache lineage produced when booting a `CachedClone` child actor (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClonedKvLineage {
    DirectSameRole {
        replayed_snapshot: Option<SnapshotId>,
    },
    CrossRoleReprefilled(ExoRoleStance),
    BootTrimSpliced(SplicedKvSlotOutcome),
}

impl ClonedKvLineage {
    #[inline]
    #[must_use]
    pub const fn boot_splice_outcome(&self) -> Option<&SplicedKvSlotOutcome> {
        match self {
            Self::BootTrimSpliced(outcome) => Some(outcome),
            Self::DirectSameRole { .. } | Self::CrossRoleReprefilled(_) => None,
        }
    }
}

/// Typed outcome returned by [`boot_cached_clone_child`] (replacing `(ExoEpisodeState, Option<SplicedKvSlotOutcome>)`).
#[derive(Debug, Clone)]
pub struct ChildCloneBootOutcome {
    pub state: ExoEpisodeState,
    pub lineage: ClonedKvLineage,
}

/// Boot a `CachedClone` child actor via `worker.clone_kv_slot` / cross-role
/// `worker.clone_kv_slot_with_role` (`D3`) + `<|message_parent|>` charter injection +
/// `parent.episode.clause_token_spans` propagation (`D5`) + optional Turn-1 `BOOT_TRIM` `fold` +
/// `SpliceKvSlot`.
#[allow(clippy::too_many_arguments)]
pub async fn boot_cached_clone_child<W, P>(
    worker: &mut W,
    sandbox: &mut JjSandbox<P>,
    parent_slot: &KvSlotId,
    parent_role_stance: ExoRoleStance,
    parent_clause_token_spans: &[(usize, usize)],
    parent_pre_fork_snapshot: Option<&SnapshotId>,
    child_id: &ActorNodeId,
    child_slot: &KvSlotId,
    parent_tree: &ContextTree,
    charter: &DoorwayCharter,
    boot_trim_script: Option<&str>,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    initial_posture: WorktreePosture,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ChildCloneBootOutcome, SchedulerError>
where
    W: WorkerTransport + ?Sized,
    P: GuestExecPort,
{
    let mut lineage = if role_stance != parent_role_stance {
        let reprefill_spans = build_cross_role_reprefill_spans(parent_tree, role_stance);
        worker.clone_kv_slot_with_role(
            parent_slot.as_str(),
            child_slot.as_str(),
            Some(CartridgeBank::ExoRole(role_stance)),
            reprefill_spans,
        )?;
        worker.select_kv_slot(child_slot.as_str());
        ClonedKvLineage::CrossRoleReprefilled(role_stance)
    } else {
        worker.clone_kv_slot(parent_slot.as_str(), child_slot.as_str())?;
        worker.select_kv_slot(child_slot.as_str());
        if let Some(snap) = parent_pre_fork_snapshot {
            let prefix_len = flatten_token_tape(parent_tree).total_tokens;
            let expected_sha =
                crate::dom::snapshot_cursor::compute_token_tape_prefix_sha256(parent_tree, prefix_len);
            worker.replay_from_snapshot_with_sha(
                snap.clone(),
                prefix_len,
                Some(expected_sha),
                Vec::new(),
                None,
            )?;
        }
        ClonedKvLineage::DirectSameRole {
            replayed_snapshot: parent_pre_fork_snapshot.cloned(),
        }
    };

    let charter_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::Parent,
        &encode_plain_internal(bpe_encoder, &charter.wire_body)?,
    );
    let mut cloned_tree = parent_tree.clone();
    crate::dom::snapshot_cursor::clear_all_tree_snapshots(&mut cloned_tree);
    cloned_tree.children.push(RoseTree {
        label: ContextNode::UserGoal {
            wire_text: charter.wire_body.clone(),
            tokens: charter_tokens.clone(),
            bank: CartridgeBank::Base,
            post_goal_snapshot: None,
        },
        children: Vec::new(),
    });

    let parent_tok = ExoRoleEnvelope::Parent.token_str();
    let charter_wire = format!("{parent_tok}<|content_text|>{}<|end_message|>", charter.wire_body);
    prefill_framed_tokens_or_fallback(
        worker,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &charter_tokens,
        charter_wire,
        KvPrefillDisposition::AppendIntraTurnKv,
    )?;

    if let Some(script) = boot_trim_script {
        let prog = parse_fold_program(script).map_err(|err| {
            HarnessInternalError::InvalidStateTransition {
                detail: format!("invalid CachedClone boot_trim_script for `{child_id}`: {err}"),
            }
        })?;
        sandbox.select_actor(child_id.actor_id())?;
        let pin_cache = resolve_fold_pin_cache(sandbox, &prog.statements).await?;
        let mut trimmed_tree = evaluate_fold_program(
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
        let boot_snap = SnapshotId::new(format!("{child_slot}_boot_trim"));
        let spliced = worker.splice_kv_slot(
            splice_plan.wire_spec,
            splice_plan.replacement_spans,
            Some(boot_snap.clone()),
        )?;
        crate::dom::snapshot_cursor::stamp_tail_post_replay_snapshot(&mut trimmed_tree, boot_snap);
        cloned_tree = trimmed_tree;
        lineage = ClonedKvLineage::BootTrimSpliced(spliced);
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
    state.clause_token_spans = parent_clause_token_spans.to_vec();

    Ok(ChildCloneBootOutcome { state, lineage })
}
