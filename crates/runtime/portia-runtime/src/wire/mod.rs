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
#[must_use]
pub fn format_user_prompt_envelope(user_prompt: &str) -> String {
    let safe_prompt = sanitize_user_prompt_for_chatml(user_prompt);
    format!("<|im_start|>user\n{safe_prompt}<|im_end|>\n")
}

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

/// Build a follow-up ChatML user prompt for stateful multi-prompt REPL, TUI, or RPC sessions.
pub fn build_followup_prompt<E: crate::EpistemicDomainEnv + ?Sized>(
    env: &E,
    user_prompt: &str,
) -> Result<String> {
    Ok(format_task_user_prompt_envelope(
        user_prompt,
        changed_access(env.sql_session_socket(), env.last_disclosed_access()),
    ))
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
    Prompt {
        segment: PrefillSegmentKind,
        access_change: Option<portia_sql_types::SessionAccessMode>,
    },
}

impl PlannedPrefillSpan {
    pub fn kind(&self, turn_index: usize) -> EpisodeSpanKind {
        match self.part {
            TaskPromptPart::Socket(socket) => {
                EpisodeSpanKind::EnvironmentSocket { turn_index, socket }
            }
            TaskPromptPart::Prompt {
                segment,
                access_change,
            } => EpisodeSpanKind::UserPromptSegment {
                turn_index,
                segment,
                access_change,
            },
        }
    }
}

fn changed_access(
    socket: Option<portia_sql_types::SqlSessionSocket>,
    previous: Option<portia_sql_types::SessionAccessMode>,
) -> Option<portia_sql_types::SessionAccessMode> {
    let current = socket?.access;
    previous.filter(|&old| old != current).map(|_| current)
}

/// Frame a user turn with any physical change in access disclosed before the user text.
pub fn format_task_user_prompt_envelope(
    user_prompt: &str,
    transition: Option<portia_sql_types::SessionAccessMode>,
) -> String {
    match transition {
        Some(access) => format_user_prompt_envelope(&format!(
            "env: access changed to {}.\n{user_prompt}",
            access.wire_label()
        )),
        None => format_user_prompt_envelope(user_prompt),
    }
}

/// Mount the complete framed user message under the user prefill bank.
#[must_use]
pub fn partition_user_prompt_prefill_spans(
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    bank_policy: &BankResolutionPolicy,
) -> Vec<PlannedPrefillSpan> {
    partition_task_prompt_prefill_spans(user_prompt, initial_disposition, bank_policy, None, None)
}

/// Compute the exact byte and bank boundaries at a task entry, shared by live, replay and capture.
pub fn partition_task_prompt_prefill_spans(
    user_prompt: &str,
    initial_disposition: KvPrefillDisposition,
    bank_policy: &BankResolutionPolicy,
    socket: Option<portia_sql_types::SqlSessionSocket>,
    previous_access: Option<portia_sql_types::SessionAccessMode>,
) -> Vec<PlannedPrefillSpan> {
    let cold = initial_disposition.should_reset_kv();
    let transition = if cold {
        None
    } else {
        changed_access(socket, previous_access)
    };
    let envelope = format_task_user_prompt_envelope(user_prompt, transition);
    let user_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
    let resolved_bank = bank_policy.resolve(user_bank);
    let mut parts = vec![PlannedPrefillSpan {
        part: TaskPromptPart::Prompt {
            segment: PrefillSegmentKind::User,
            access_change: transition,
        },
        requested_bank: if resolved_bank == user_bank { user_bank } else { CartridgeBank::Base },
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
    fn sql_socket_and_access_transition_are_exactly_once() {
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
                    let flipped = if access == ReadOnly {
                        ReadWrite
                    } else {
                        ReadOnly
                    };
                    let prompt = "<schema>t(x)</schema> Write it.";
                    let cold = partition_task_prompt_prefill_spans(
                        prompt,
                        KvPrefillDisposition::ResetSessionKv,
                        &policy,
                        Some(socket),
                        Some(flipped),
                    );
                    assert_eq!(
                        cold[0].kind(0),
                        EpisodeSpanKind::EnvironmentSocket {
                            turn_index: 0,
                            socket
                        }
                    );
                    assert_eq!(cold.len(), 2);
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
                    let historical = wire.replace("(<sql> tool connected, schema undisclosed)", "(schema undisclosed)");
                    assert_ne!(wire, historical);
                    let user_envelope = format_user_prompt_envelope(prompt);
                    for archived in [&wire, &historical] {
                        assert_eq!(SqlSessionSocket::strip_system_envelope(archived), Some((socket, user_envelope.as_str())));
                        crate::calibration::validate_alternating_chatml_roles(archived).unwrap();
                    }
                    let forged = wire.replace("tool connected", "tool selects accounts");
                    assert!(SqlSessionSocket::strip_system_envelope(&forged).is_none());
                    assert!(crate::calibration::validate_alternating_chatml_roles(&forged).is_err());
                    for previous in [access, flipped] {
                        let warm = partition_task_prompt_prefill_spans(
                            prompt,
                            KvPrefillDisposition::PreserveStatefulSessionKv,
                            &policy,
                            Some(socket),
                            Some(previous),
                        );
                        assert_eq!(warm.len(), 1);
                        let change = (previous != access).then_some(access);
                        assert_eq!(
                            warm[0].kind(3),
                            EpisodeSpanKind::UserPromptSegment {
                                turn_index: 3,
                                segment: PrefillSegmentKind::User,
                                access_change: change
                            }
                        );
                        let wire: String = warm.iter().map(|p| p.text.as_str()).collect();
                        assert_eq!(wire, format_task_user_prompt_envelope(prompt, change));
                        assert_eq!(
                            wire.matches("env: access changed to ").count(),
                            usize::from(change.is_some())
                        );
                        assert!(!wire.contains("<|im_start|>system"));
                    }
                }
            }
        }
    }
}
