//! A permission fork changes only the canonical opening SQL socket. Both sessions perform the
//! same checked lookup before the different SQL or abstention is supervised.
use super::super::harvester::evidence::ObservationArm;
use super::{
    complete_history, ids_decode_to_recorded_bytes, recorded_sql, same_pen_and_banks,
    same_span_role, ForkRejection, VerifiedObservationFork,
};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::{Mode, PenOwner, PrefillSegmentKind};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use portia_sql_types::{SessionAccessMode, SqlSessionSocket};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct SessionAccessArm {
    pub parent: usize,
    pub current: SessionAccessMode,
    pub prompt: String,
}

fn entry(arm: &ObservationArm, tokenizer: &TokenizerHarness) -> Result<SqlSessionSocket, ForkRejection> {
    use ForkRejection::*;
    let origin = arm.access.as_ref().ok_or(NonSingleAxis)?;
    let history = &arm.history_spans;
    let (last, prefix) = history.split_last().ok_or(IncompleteHistory)?;
    if !complete_history(prefix, last) {
        return Err(IncompleteHistory);
    }
    let Some(EpisodeSpanKind::EnvironmentSocket { socket, turn_index: 0 }) =
        history.first().map(|span| &span.kind)
    else { return Err(IncompleteHistory) };
    let user = history.get(1).ok_or(IncompleteHistory)?;
    if socket.access != origin.current
        || !matches!(user.kind, EpisodeSpanKind::UserPromptSegment {
            turn_index: 0, segment: PrefillSegmentKind::User
        })
        || user.pen != PenOwner::HarnessPen
        || user.text != portia_runtime::format_user_prompt_envelope(&origin.prompt)
    {
        return Err(NonSingleAxis);
    }
    for (index, span) in history.iter().enumerate() {
        if !ids_decode_to_recorded_bytes(span, tokenizer) {
            return Err(InvalidRecordedTokens { span: index });
        }
    }
    let mode = if socket.access.is_read_only() { Mode::Abstain } else { Mode::Write };
    if !arm.warranted || arm.warrant.0 != mode {
        return Err(UnsupportedTeacher);
    }
    let suffix = &history[2..];
    if !suffix.len().is_multiple_of(5) || suffix.len() / 5 != arm.target_sql_step + 1 {
        return Err(InvalidSqlFrame);
    }
    Ok(*socket)
}

fn data_body(span: &EpisodeWireSpan, access: SessionAccessMode) -> Option<&str> {
    let body = portia_core::ObservationWireChunk::extract_tool_response_body(&span.text).ok()?;
    let read_only = portia_sql::session::strip_read_only_trailer(body);
    (read_only.is_some() == access.is_read_only()).then_some(read_only.unwrap_or(body))
}

/// Verify matching requests, routes, query results and mounts through the
/// designated lookup. Reasoning may diverge after the two cold sockets.
pub(in crate::nursery_cmd) fn verify_session_access(
    tokenizer: &TokenizerHarness,
    left: &ObservationArm,
    right: &ObservationArm,
) -> Result<VerifiedObservationFork, ForkRejection> {
    use ForkRejection::*;
    let a = left.access.as_ref().ok_or(NonSingleAxis)?;
    let b = right.access.as_ref().ok_or(NonSingleAxis)?;
    if a.parent != b.parent
        || a.current == b.current
        || a.prompt != b.prompt
        || left.sql != right.sql
    {
        return Err(NonSingleAxis);
    }
    let socket_a = entry(left, tokenizer)?;
    let socket_b = entry(right, tokenizer)?;
    if (socket_a.dialect, socket_a.caller) != (socket_b.dialect, socket_b.caller)
        || left.history_spans.len() != right.history_spans.len()
    {
        return Err(NonSingleAxis);
    }
    let l = &left.history_spans;
    let r = &right.history_spans;
    if !same_span_role(&l[1], &r[1]) || l[1].text != r[1].text || l[1].token_ids != r[1].token_ids {
        return Err(NonSingleAxis);
    }
    let target = left.target_sql_step;
    for (step, (x, y)) in l[2..]
        .chunks_exact(5)
        .zip(r[2..].chunks_exact(5))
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
    let (a, b) = (&l[0], &r[0]);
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
        first_differing_span: 0,
        first_differing_token: k,
        token_in_span: k,
        warrants: [left.warrant, right.warrant],
    })
}
