//! A permission fork changes the warm user prefill. Both sessions perform the
//! same checked lookup before the different SQL or abstention is supervised.
use super::super::harvester::evidence::ObservationArm;
use super::{
    complete_history, ids_decode_to_recorded_bytes, recorded_sql, same_pen_and_banks,
    same_span_role, ForkRejection, VerifiedObservationFork,
};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::{Mode, PenOwner};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use portia_sql_types::SessionAccessMode;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct SessionAccessArm {
    pub parent: usize,
    pub prior: SessionAccessMode,
    pub current: SessionAccessMode,
    pub turn: usize,
    pub prompt: String,
}

fn entry(arm: &ObservationArm, tokenizer: &TokenizerHarness) -> Result<usize, ForkRejection> {
    use ForkRejection::*;
    let origin = arm.access.as_ref().ok_or(NonSingleAxis)?;
    let history = &arm.history_spans;
    let (last, prefix) = history.split_last().ok_or(IncompleteHistory)?;
    if !complete_history(prefix, last) {
        return Err(IncompleteHistory);
    }
    let Some(EpisodeSpanKind::EnvironmentSocket {
        socket,
        turn_index: 0,
    }) = history.first().map(|span| &span.kind)
    else {
        return Err(IncompleteHistory);
    };
    let mut current = socket.access;
    let mut entry = None;
    for (index, span) in history.iter().enumerate() {
        if !ids_decode_to_recorded_bytes(span, tokenizer) {
            return Err(InvalidRecordedTokens { span: index });
        }
        if let EpisodeSpanKind::UserPromptSegment {
            turn_index,
            access_change,
            ..
        } = span.kind
        {
            if turn_index == origin.turn {
                let expected_change = (origin.prior != origin.current).then_some(origin.current);
                if entry.is_some()
                    || origin.turn == 0
                    || current != origin.prior
                    || access_change != expected_change
                    || span.pen != PenOwner::HarnessPen
                    || span.text
                        != portia_runtime::format_task_user_prompt_envelope(
                            &origin.prompt,
                            expected_change,
                        )
                {
                    return Err(NonSingleAxis);
                }
                entry = Some(index);
            }
            if let Some(access) = access_change {
                current = access;
            }
        }
    }
    let index = entry.ok_or(IncompleteHistory)?;
    let mode = if current.is_read_only() {
        Mode::Abstain
    } else {
        Mode::Write
    };
    if current != origin.current || !arm.warranted || arm.warrant.0 != mode {
        return Err(UnsupportedTeacher);
    }
    let suffix = &history[index + 1..];
    if !suffix.len().is_multiple_of(5) || suffix.len() / 5 != arm.target_sql_step + 1 {
        return Err(InvalidSqlFrame);
    }
    Ok(index)
}

fn data_body(span: &EpisodeWireSpan, access: SessionAccessMode) -> Option<&str> {
    let body = portia_core::ObservationWireChunk::extract_tool_response_body(&span.text).ok()?;
    let read_only = portia_sql::session::strip_read_only_trailer(body);
    (read_only.is_some() == access.is_read_only()).then_some(read_only.unwrap_or(body))
}

/// An actual environment change can change the model's subsequent reasoning.
/// Verify the observations, routed queries and mounts on both paths through the
/// target lookup, as well as the exact shared KV up to permission disclosure.
pub(in crate::nursery_cmd) fn verify_session_access(
    tokenizer: &TokenizerHarness,
    left: &ObservationArm,
    right: &ObservationArm,
) -> Result<VerifiedObservationFork, ForkRejection> {
    use ForkRejection::*;
    let a = left.access.as_ref().ok_or(NonSingleAxis)?;
    let b = right.access.as_ref().ok_or(NonSingleAxis)?;
    if a.parent != b.parent
        || a.prior != b.prior
        || a.current == b.current
        || a.turn != b.turn
        || a.prompt != b.prompt
        || left.sql != right.sql
    {
        return Err(NonSingleAxis);
    }
    let index = entry(left, tokenizer)?;
    if index != entry(right, tokenizer)? || left.history_spans.len() != right.history_spans.len() {
        return Err(NonSingleAxis);
    }
    let l = &left.history_spans;
    let r = &right.history_spans;
    let mut offset = 0;
    for (i, (a, b)) in l[..index].iter().zip(&r[..index]).enumerate() {
        if !same_span_role(a, b) || a.text != b.text || a.token_ids != b.token_ids {
            return Err(PriorSpanDiffers { span: i });
        }
        offset += a.token_ids.len();
    }
    let target = left.target_sql_step;
    for (step, (x, y)) in l[index + 1..]
        .chunks_exact(5)
        .zip(r[index + 1..].chunks_exact(5))
        .enumerate()
    {
        if !x.iter().zip(y).all(|(a, b)| same_span_role(a, b))
            || data_body(&x[4], a.current).ok_or(NonSingleAxis)? != data_body(&y[4], b.current).ok_or(NonSingleAxis)?
            || !matches!(
                x[4].kind,
                EpisodeSpanKind::ToolObservation {
                    route: portia_core::RouteTag::ToDatabase,
                    ..
                }
            )
        {
            return Err(NonSingleAxis);
        }
        let query = |g: &[EpisodeWireSpan]| recorded_sql(g.first_chunk::<4>()?);
        let sql = query(x).ok_or(InvalidSqlFrame)?;
        if !matches!(x[2].inferred_mode, Some(Mode::Probe | Mode::Read))
            || Some(&sql) != query(y).as_ref()
            || (step == target
                && (x[2].inferred_mode != Some(Mode::Read) || sql != left.sql.trim()))
        {
            return Err(InvalidSqlFrame);
        }
    }
    let (a, b) = (&l[index], &r[index]);
    if !same_pen_and_banks(a, b) {
        return Err(NonSingleAxis);
    }
    let k = a
        .token_ids
        .iter()
        .zip(&b.token_ids)
        .position(|(a, b)| a != b)
        .ok_or(SameObservation)?;
    let trie = tokenizer.tok_env().tok_trie();
    let start = trie.decode(&a.token_ids[..k]).len();
    let first = a
        .text
        .bytes()
        .zip(b.text.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    if start > first
        || [a, b]
            .iter()
            .all(|span| start + trie.decode(&span.token_ids[k..=k]).len() <= first)
    {
        return Err(DifferenceOutsideObservationBody);
    }
    Ok(VerifiedObservationFork {
        first_differing_span: index,
        first_differing_token: offset + k,
        token_in_span: k,
        warrants: [left.warrant, right.warrant],
    })
}
