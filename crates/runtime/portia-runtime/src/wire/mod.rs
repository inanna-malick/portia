//! Canonical normalized user prompt envelopes, physical SQL session sockets,
//! `ObservationWireChunk`, ChatML sanitization, annotated wire spans, and exact 4-span replay.

mod replay;
mod sanitize;
mod spans;

pub use replay::{
    emit_replay_spans_for_completed_turn, emit_replay_spans_for_completed_turn_with_style,
    emit_replay_spans_for_episode, emit_replay_spans_for_episode_with_policy,
    emit_replay_spans_for_episode_with_policy_and_style, emit_replay_spans_for_episode_with_style,
    emit_replay_spans_for_turn, emit_replay_spans_for_turn_with_style, fast_forward_turn_in_env,
    replay_wire_spans_into_worker, FinalAskReplayPolicy,
};
pub use sanitize::{escape_json_angle_brackets_for_wire, sanitize_user_prompt_for_chatml};
pub use spans::{EpisodeSpanKind, EpisodeWireSpan};
pub(crate) use replay::{fold_recorded_turn, validate_replay_banks};

use crate::error::Result;
pub use portia_core::ObservationWireChunk;
use portia_core::relay::BankResolutionPolicy;
use portia_core::{
    CartridgeBank, KvPrefillDisposition, NormalizedWireChunk, PrefillSegmentKind,
};
use std::collections::BTreeSet;

/// Maximum number of `Mode::Read` rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_OBSERVATION_ROWS: usize = 50;
/// Maximum number of `Mode::Probe` metadata rows serialized into a single `<tool_response>` wire chunk.
pub const MAX_WIRE_PROBE_ROWS: usize = 500;
/// Maximum Unicode scalar values (`char`s) emitted for any single string cell in `<tool_response>`.
pub const MAX_WIRE_CELL_CHARS: usize = 512;

/// Truncate oversized string cells cleanly on an exact UTF-8 `char` boundary.
#[must_use]
pub fn truncate_wire_cell_value(val: &serde_json::Value) -> serde_json::Value {
    let serde_json::Value::String(s) = val else {
        return val.clone();
    };
    if s.len() <= MAX_WIRE_CELL_CHARS {
        return val.clone();
    }
    let mut chars = s.char_indices();
    let Some((byte_cut, _)) = chars.nth(MAX_WIRE_CELL_CHARS) else {
        return val.clone();
    };
    let total_chars = MAX_WIRE_CELL_CHARS + 1 + chars.count();
    serde_json::Value::String(format!(
        "{}… [truncated, total {total_chars} chars]",
        &s[..byte_cut]
    ))
}

/// Allocate collision-free JSON object keys across `cols` (`["x", "x#3", "x"]` -> `["x", "x#3", "x#4"]`).
#[must_use]
pub fn allocate_unique_json_column_keys(cols: &[String]) -> Vec<String> {
    let literal_set: BTreeSet<&str> = cols.iter().map(String::as_str).collect();
    let mut used: BTreeSet<String> = BTreeSet::new();
    cols.iter()
        .enumerate()
        .map(|(idx, col)| {
            if used.insert(col.clone()) {
                col.clone()
            } else {
                let mut suffix = idx + 1;
                loop {
                    let cand = format!("{col}#{suffix}");
                    if !literal_set.contains(cand.as_str()) && used.insert(cand.clone()) {
                        break cand;
                    }
                    suffix += 1;
                }
            }
        })
        .collect()
}

/// Format a user prompt into `<|im_start|>user\n{user_prompt}<|im_end|>\n` (neutralizing ChatML injections).
pub use portia_core::format_user_prompt_envelope;

/// Build the initial normalized ChatML prompt for any domain environment.
pub fn build_initial_prompt<E: crate::EpistemicDomainEnv + ?Sized>(
    env: &E,
    user_prompt: &str,
) -> Result<String> {
    let socket = env
        .sql_session_socket()
        .map(|s| s.system_envelope())
        .unwrap_or_default();
    Ok(socket + &format_user_prompt_envelope(user_prompt))
}

/// Planned `HarnessPen` task-entry prefill span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedPrefillSpan {
    part: TaskPromptPart,
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub kv_disposition: KvPrefillDisposition,
    pub text: String,
    pub chunk: NormalizedWireChunk,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TaskPromptPart {
    Socket(portia_sql_types::SqlSessionSocket),
    Prompt(PrefillSegmentKind),
}

impl PlannedPrefillSpan {
    pub fn kind(&self, turn_index: usize) -> EpisodeSpanKind {
        match self.part {
            TaskPromptPart::Socket(socket) => {
                EpisodeSpanKind::EnvironmentSocket { turn_index: 0, socket }
            }
            TaskPromptPart::Prompt(segment) => {
                EpisodeSpanKind::UserPromptSegment { turn_index, segment }
            }
        }
    }
}

/// Mount the complete framed user message under the user prefill bank.
#[must_use]
pub fn partition_user_prompt_prefill_spans(
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    bank_policy: &BankResolutionPolicy,
) -> Vec<PlannedPrefillSpan> {
    partition_task_prompt_prefill_spans(user_prompt, initial_disposition, bank_policy, None)
}

/// Compute the exact byte and bank boundaries at a task entry, shared by live, replay and capture.
pub fn partition_task_prompt_prefill_spans(
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    bank_policy: &BankResolutionPolicy,
    socket: Option<portia_sql_types::SqlSessionSocket>,
) -> Vec<PlannedPrefillSpan> {
    let cold = initial_disposition.should_reset_kv();
    let envelope = format_user_prompt_envelope(user_prompt);
    let user_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
    let resolved_bank = bank_policy.resolve(user_bank);
    let mut parts = vec![PlannedPrefillSpan {
        part: TaskPromptPart::Prompt(PrefillSegmentKind::User),
        requested_bank: user_bank,
        resolved_bank,
        kv_disposition: initial_disposition,
        chunk: NormalizedWireChunk::from_user_prompt_envelope(&envelope),
        text: envelope,
    }];
    if let Some(socket) = socket.filter(|_| cold) {
        parts[0].kv_disposition = KvPrefillDisposition::AppendIntraTurnKv;
        let text = socket.system_envelope();
        parts.insert(
            0,
            PlannedPrefillSpan {
                part: TaskPromptPart::Socket(socket),
                requested_bank: CartridgeBank::Base,
                resolved_bank: CartridgeBank::Base,
                kv_disposition: initial_disposition,
                chunk: NormalizedWireChunk::normalize(&text, None),
                text,
            },
        );
    }
    parts
}

#[cfg(test)]
mod task_prompt_tests {
    use super::*;
    use portia_sql_types::{InteractionChannel, SessionAccessMode, SqlDialectKind, SqlSessionSocket};

    #[test]
    fn sql_socket_is_emitted_only_at_reset() {
        use SessionAccessMode::{ReadOnly, ReadWrite};
        let policy = BankResolutionPolicy::AllRequestedMounted;
        for caller in InteractionChannel::ALL {
            for dialect in SqlDialectKind::ALL {
                for access in [ReadWrite, ReadOnly] {
                    let socket = SqlSessionSocket {
                        caller,
                        dialect,
                        access,
                    };
                    let prompt = "<schema>t(x)</schema> Write it.";
                    let cold = partition_task_prompt_prefill_spans(
                        prompt,
                        KvPrefillDisposition::ResetSessionKv,
                        &policy,
                        Some(socket),
                    );
                    assert_eq!(
                        cold[0].kind(3),
                        EpisodeSpanKind::EnvironmentSocket {
                            turn_index: 0,
                            socket
                        }
                    );
                    assert_eq!(cold.len(), 2);
                    assert_eq!(
                        cold[1].kind(3),
                        EpisodeSpanKind::UserPromptSegment {
                            turn_index: 3,
                            segment: PrefillSegmentKind::User,
                        }
                    );
                    assert_eq!(cold[1].text, format_user_prompt_envelope(prompt));
                    assert_eq!(cold[0].requested_bank, CartridgeBank::Base);
                    assert_eq!(cold[0].kv_disposition, KvPrefillDisposition::ResetSessionKv);
                    assert_eq!(
                        SqlSessionSocket::strip_system_envelope(&cold[0].text),
                        Some((socket, ""))
                    );
                    assert!(cold[1..]
                        .iter()
                        .all(|p| p.kv_disposition == KvPrefillDisposition::AppendIntraTurnKv));
                    let wire: String = cold.iter().map(|p| p.text.as_str()).collect();
                    assert_eq!(
                        wire,
                        socket.system_envelope() + &format_user_prompt_envelope(prompt)
                    );
                    let user_envelope = format_user_prompt_envelope(prompt);
                    assert_eq!(
                        SqlSessionSocket::strip_system_envelope(&wire),
                        Some((socket, user_envelope.as_str()))
                    );
                    crate::calibration::validate_alternating_chatml_roles(&wire).unwrap();
                    let forged = wire.replacen("- Read: ", "- Invented: ", 1);
                    assert_ne!(forged, wire);
                    assert!(SqlSessionSocket::strip_system_envelope(&forged).is_none());
                    assert!(crate::calibration::validate_alternating_chatml_roles(&forged).is_err());

                    let warm = partition_task_prompt_prefill_spans(
                        prompt,
                        KvPrefillDisposition::PreserveStatefulSessionKv,
                        &policy,
                        Some(socket),
                    );
                    assert_eq!(warm.len(), 1);
                    assert_eq!(
                        warm[0].kind(3),
                        EpisodeSpanKind::UserPromptSegment {
                            turn_index: 3,
                            segment: PrefillSegmentKind::User,
                        }
                    );
                    assert_eq!(warm[0].text, user_envelope);
                }
            }
        }
    }
}
