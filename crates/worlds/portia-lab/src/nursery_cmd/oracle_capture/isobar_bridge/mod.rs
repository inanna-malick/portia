//! Certify the observation that first separates two recorded calibration histories.
mod shrink_replay;
pub(in crate::nursery_cmd) use shrink_replay::{shrink_captured_pairs, ShrunkPairWitness};

use lark_bpe_proptest::TokenizerHarness;
use portia_core::{domain::ResultRowPresence, Mode, ObservationWireChunk, RouteTag};
use portia_nursery::{
    procedural_sql::CausalWorldState, roguelite_lattice::smallest_reproducing_causal_pair,
};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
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
    same_kind
        && left.pen == right.pen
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
        let Some((assistant, rest)) = spans.split_first_chunk::<4>() else {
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

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub(in crate::nursery_cmd) enum ForkRejection {
    NonSingleAxis,
    UnsupportedTeacher,
    SameWarrant,
    IncompleteHistory,
    InvalidSqlFrame,
    PriorSpanDiffers { span: usize },
    InvalidRecordedTokens { span: usize },
    SameObservation,
    DifferenceOutsideObservationBody,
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
    use ForkRejection::*;
    if warrants[0] == warrants[1]
        || warrants
            .iter()
            .any(|(mode, presence)| presence.is_some() && *mode != Mode::Result)
        || (warrants[0].0 == warrants[1].0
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

    let last_turn = prefix.last_chunk::<4>().ok_or(IncompleteHistory)?;
    let sql_route = RouteTag::ToDatabase;
    if last_turn[2].inferred_mode.ok_or(InvalidSqlFrame)?.route_tag() != sql_route {
        return Err(InvalidSqlFrame);
    }
    // Close-tag tokens (and their leading newline) can cross the payload/base
    // bank boundary. Check the concatenated wire without retokenizing it.
    let target_turn: String = last_turn.iter().map(|s| s.text.as_str()).collect();
    let framed_body = target_turn
        .strip_prefix("<|im_start|>assistant\n").ok_or(InvalidSqlFrame)?
        .strip_suffix(portia_core::relay::TURN_CLOSE_SUFFIX).ok_or(InvalidSqlFrame)?
        .strip_suffix(sql_route.close_tag()).ok_or(InvalidSqlFrame)?;
    let (_, sql) = framed_body.rsplit_once(sql_route.open_tag()).ok_or(InvalidSqlFrame)?;
    if sql.trim().is_empty() {
        return Err(InvalidSqlFrame);
    }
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
    fork: VerifiedObservationFork,
    recordings: [R; 2],
}

fn shrink_isobar_pair<R, E>(
    arms: [CausalWorldState; 2],
    mut replay: impl FnMut([CausalWorldState; 2]) -> Result<Option<[R; 2]>, E>,
    mut verify: impl FnMut(&[R; 2]) -> Option<VerifiedObservationFork>,
    mut failure_reproduces: impl FnMut(&R) -> bool,
) -> Result<Option<([CausalWorldState; 2], ReplayedFork<R>)>, E> {
    let mut original_warrants = None;
    smallest_reproducing_causal_pair(arms, |candidate| {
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
        Ok(Some(ReplayedFork { fork, recordings }))
    })
}

#[cfg(test)]
mod tests;
