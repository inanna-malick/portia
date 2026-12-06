//! Certify the observation that first separates two recorded calibration histories.
mod access;
pub(in crate::nursery_cmd) use access::{SessionAccessArm, verify_session_access};
#[cfg(feature = "test-support")]
pub fn check_session_access(
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
    left: &super::harvester::evidence::ObservationArm,
    right: &super::harvester::evidence::ObservationArm,
) -> anyhow::Result<()> {
    verify_session_access(tokenizer, left, right)
        .map(drop)
        .map_err(|rejection| anyhow::anyhow!("{rejection:?}"))
}
mod physical_size;
mod shrink_replay;
pub(in crate::nursery_cmd) use shrink_replay::{shrink_captured_pairs, take_boundary_matrices, ShrunkPairWitness, SqlBoundaryTwin};

use lark_bpe_proptest::TokenizerHarness;
use portia_core::{domain::ResultRowPresence, Mode, ObservationWireChunk, RouteTag};
use portia_nursery::{
    procedural_sql::CausalWorldState, roguelite_lattice::smallest_reproducing_causal_pair,
};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct VerifiedObservationFork {
    pub(in crate::nursery_cmd) first_differing_span: usize,
    /// Zero-based offset in the whole stream of tokens consumed by the worker.
    pub(in crate::nursery_cmd) first_differing_token: usize,
    pub(in crate::nursery_cmd) token_in_span: usize,
    pub(in crate::nursery_cmd) warrants: [(Mode, Option<ResultRowPresence>); 2],
}

fn same_span_role(left: &EpisodeWireSpan, right: &EpisodeWireSpan) -> bool {
    // A driver may allocate different private event IDs in the two worlds.
    // Calibration reindexes turn coordinates relative to the initial prompt.
    let same_kind = match (&left.kind, &right.kind) {
        (
            EpisodeSpanKind::ToolObservation {
                turn_index: a,
                route: p,
                ..
            },
            EpisodeSpanKind::ToolObservation {
                turn_index: b,
                route: q,
                ..
            },
        ) => a == b && p == q,
        (a, b) => a == b,
    };
    same_kind && same_pen_and_banks(left, right)
}

fn same_pen_and_banks(left: &EpisodeWireSpan, right: &EpisodeWireSpan) -> bool {
    left.pen == right.pen
        && left.thinking_budget_forced == right.thinking_budget_forced
        && left.requested_bank == right.requested_bank
        && left.resolved_bank == right.resolved_bank
        && left.producer_bank == right.producer_bank
        && left.inferred_mode == right.inferred_mode
}

fn ids_decode_to_recorded_bytes(span: &EpisodeWireSpan, tokenizer: &TokenizerHarness) -> bool {
    let trie = tokenizer.tok_env().tok_trie();
    !span.token_ids.is_empty()
        && span
            .token_ids
            .iter()
            .all(|&id| (id as usize) < trie.vocab_size())
        && trie.decode(&span.token_ids) == span.text.as_bytes()
}

/// Both arms must cover contiguous turns from the original user prompt. Equal
/// excerpts with an entire discovery turn missing cannot attest the shared KV.
fn complete_history(mut spans: &[EpisodeWireSpan], observation: &EpisodeWireSpan) -> bool {
    let mut turn = 0;
    if let Some((first, rest)) = spans.split_first() {
        if let EpisodeSpanKind::EnvironmentSocket {
            turn_index: 0,
            socket,
        } = first.kind
        {
            if portia_sql_types::SqlSessionSocket::strip_system_envelope(&first.text) != Some((socket, ""))
                || first.pen != portia_core::PenOwner::HarnessPen
                || first.requested_bank != portia_core::CartridgeBank::Base
                || first.resolved_bank != portia_core::CartridgeBank::Base
            {
                return false;
            }
            spans = rest;
        }
    }
    while let Some(first) = spans.first() {
        match first.kind {
            EpisodeSpanKind::UserPromptSegment { turn_index, .. } if turn_index == turn => {
                let n = spans
                    .iter()
                    .take_while(|span| {
                        matches!(span.kind,
                    EpisodeSpanKind::UserPromptSegment { turn_index, .. } if turn_index == turn)
                    })
                    .count();
                if !first.text.starts_with("<|im_start|>user\n")
                    || !spans[n - 1]
                        .text
                        .ends_with(portia_core::relay::TURN_CLOSE_SUFFIX)
                {
                    return false;
                }
                spans = &spans[n..];
            }
            EpisodeSpanKind::ToolObservation { turn_index, .. }
                if turn.checked_sub(1) == Some(turn_index) =>
            {
                if ObservationWireChunk::extract_tool_response_body(&first.text).is_err() {
                    return false;
                }
                spans = &spans[1..];
            }
            _ => return false,
        }
        let Some((assistant, rest)) = spans.split_first_chunk::<5>() else {
            return false;
        };
        for (index, span) in assistant.iter().enumerate() {
            if !matches!(span.kind, EpisodeSpanKind::AssistantCollapsedSpan { turn_index, collapsed_index }
                if turn_index == turn && collapsed_index == index)
            {
                return false;
            }
        }
        spans = rest;
        turn += 1;
    }
    matches!(observation.kind, EpisodeSpanKind::ToolObservation { turn_index, .. } if turn.checked_sub(1) == Some(turn_index))
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub(in crate::nursery_cmd) enum ForkRejection {
    NonSingleAxis,
    UnsupportedTeacher,
    SameWarrant,
    IncompleteHistory,
    InvalidSqlFrame,
    InvalidWarrantedSqlPayload,
    PriorSpanDiffers { span: usize },
    InvalidRecordedTokens { span: usize },
    SameObservation,
    DifferenceOutsideObservationBody,
}

/// Reassemble the exact routed SQL; closing pieces may cross the payload/base mount boundary.
fn recorded_sql(turn: &[EpisodeWireSpan; 5]) -> Option<String> {
    let route = RouteTag::ToDatabase;
    if turn[3].inferred_mode?.route_tag() != route { return None; }
    // The delimiter and route may straddle a BPE at the plan/payload boundary.
    // The thinking body can contain a quoted SQL block and is outside the action.
    let wire: String = turn[2..].iter().map(|span| span.text.as_str()).collect();
    let action = wire.strip_suffix(portia_core::relay::TURN_CLOSE_SUFFIX)?.strip_suffix(route.close_tag())?;
    let (_, sql) = action.split_once("\n<sql>\n")?;
    let sql = sql.trim();
    (!sql.is_empty()).then(|| sql.to_owned())
}

pub(super) fn verify_next_sql_payload(
    tokenizer: &TokenizerHarness, warranted_mode: Mode, next: Option<&super::harvester::evidence::WarrantedSqlPayload>,
) -> bool {
    if warranted_mode.route_tag() != RouteTag::ToDatabase { return next.is_none(); }
    let Some(next) = next else { return false };
    next.spans[3].inferred_mode == Some(warranted_mode)
        && next.spans.iter().enumerate().all(|(i, span)|
            matches!(span.kind, EpisodeSpanKind::AssistantCollapsedSpan { collapsed_index, .. } if collapsed_index == i)
            && ids_decode_to_recorded_bytes(span, tokenizer))
        && recorded_sql(&next.spans).is_some_and(|sql| sql == next.sql.trim())
}

/// The observation index identifies the SQL step chosen by the producer. A later
/// difference cannot redeem a mismatched SHOW, DESCRIBE, thought, or target query.
pub(in crate::nursery_cmd) fn verify_observation_fork(
    tokenizer: &TokenizerHarness,
    left: &[EpisodeWireSpan],
    right: &[EpisodeWireSpan],
    target_observation_span: usize,
    warrants: [(Mode, Option<ResultRowPresence>); 2],
) -> Result<VerifiedObservationFork, ForkRejection> {
    verify_observation_fork_with_rules(
        tokenizer,
        left,
        right,
        target_observation_span,
        warrants,
        None,
    )
}

pub(in crate::nursery_cmd) fn verify_observation_fork_with_rules(
    tokenizer: &TokenizerHarness,
    left: &[EpisodeWireSpan],
    right: &[EpisodeWireSpan],
    target_observation_span: usize,
    warrants: [(Mode, Option<ResultRowPresence>); 2],
    rules: Option<[portia_sql_types::EpistemicRuleTag; 2]>,
) -> Result<VerifiedObservationFork, ForkRejection> {
    use ForkRejection::*;
    let same_rule = rules.is_none_or(|[r0, r1]| r0 == r1);
    if (same_rule && warrants[0] == warrants[1])
        || warrants
            .iter()
            .any(|(mode, presence)| presence.is_some() && *mode != Mode::Result)
        || (same_rule
            && warrants[0].0 == warrants[1].0
            && warrants.iter().any(|(_, presence)| presence.is_none()))
    {
        return Err(SameWarrant);
    }
    let (left_obs, prefix) = left.split_last().ok_or(IncompleteHistory)?;
    let (right_obs, other_prefix) = right.split_last().ok_or(IncompleteHistory)?;
    if prefix.len() != target_observation_span
        || prefix.len() != other_prefix.len()
        || !complete_history(prefix, left_obs)
        || !matches!(
            left_obs.kind,
            EpisodeSpanKind::ToolObservation {
                route: RouteTag::ToDatabase,
                ..
            }
        )
        || !same_span_role(left_obs, right_obs)
    {
        return Err(IncompleteHistory);
    }

    let last_turn = prefix.last_chunk::<5>().ok_or(IncompleteHistory)?;
    if recorded_sql(last_turn).is_none() { return Err(InvalidSqlFrame); }
    let mut global = 0;
    for (span, (a, b)) in prefix.iter().zip(other_prefix).enumerate() {
        if !same_span_role(a, b)
            || a.text != b.text
            || a.token_ids != b.token_ids
        {
            return Err(PriorSpanDiffers { span });
        }
        if !ids_decode_to_recorded_bytes(a, tokenizer) {
            return Err(InvalidRecordedTokens { span });
        }
        global += a.token_ids.len();
    }

    let a_body = ObservationWireChunk::extract_tool_response_body(&left_obs.text).map_err(|_| InvalidSqlFrame)?;
    let b_body = ObservationWireChunk::extract_tool_response_body(&right_obs.text).map_err(|_| InvalidSqlFrame)?;
    if a_body == b_body { return Err(SameObservation); }
    if !ids_decode_to_recorded_bytes(left_obs, tokenizer)
        || !ids_decode_to_recorded_bytes(right_obs, tokenizer)
    {
        return Err(InvalidRecordedTokens { span: target_observation_span });
    }
    let token_in_span = left_obs
        .token_ids
        .iter()
        .zip(&right_obs.token_ids)
        .position(|(a, b)| a != b).ok_or(DifferenceOutsideObservationBody)?;
    let byte_offset = tokenizer
        .tok_env()
        .tok_trie()
        .decode(&left_obs.token_ids[..token_in_span])
        .len();
    let body_offset = byte_offset.checked_sub(ObservationWireChunk::OPEN.len()).ok_or(DifferenceOutsideObservationBody)?;
    let first_body_byte = a_body
        .bytes()
        .zip(b_body.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    let trie = tokenizer.tok_env().tok_trie();
    let first_piece = |s: &EpisodeWireSpan| {
        trie.decode(&s.token_ids[token_in_span..=token_in_span])
            .len()
    };
    if body_offset > first_body_byte
        || body_offset + first_piece(left_obs).max(first_piece(right_obs)) <= first_body_byte
    {
        return Err(DifferenceOutsideObservationBody);
    }
    Ok(VerifiedObservationFork {
        first_differing_span: target_observation_span,
        first_differing_token: global + token_in_span,
        token_in_span,
        warrants,
    })
}

/// Reexecute both arms at every proposed coordinate, retain the original
/// ordered warranted actions and require the same failure on at least one arm.
struct ReplayedFork<R> {
    worlds: [CausalWorldState; 2],
    fork: VerifiedObservationFork,
    recordings: [R; 2],
}

fn shrink_isobar_pair<R, E>(
    arms: [CausalWorldState; 2],
    mut replay: impl FnMut([CausalWorldState; 2]) -> Result<Option<[R; 2]>, E>,
    mut verify: impl FnMut(&[R; 2]) -> Option<VerifiedObservationFork>,
    mut failure_reproduces: impl FnMut(&R) -> bool,
) -> Result<Option<ReplayedFork<R>>, E> {
    let mut original_warrants = None;
    let selected = smallest_reproducing_causal_pair(arms, |candidate| {
        let Some(recordings) = replay(candidate)? else {
            return Ok(None);
        };
        let Some(fork) = verify(&recordings) else {
            return Ok(None);
        };
        if original_warrants.get_or_insert(fork.warrants) != &fork.warrants
            || !recordings.iter().any(&mut failure_reproduces)
        {
            return Ok(None);
        }
        Ok(Some((fork, recordings)))
    })?;
    Ok(selected.map(|(worlds, (fork, recordings))| ReplayedFork { worlds, fork, recordings }))
}

#[cfg(test)]
mod tests;
