//! Out-of-context `[MODE: WRITE]` operator confirmation state and reply parser (`|Type| == |ValidStates|`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Typed parse failure when decoding an operator confirmation reply.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WriteConfirmParseError {
    #[error("Empty write confirmation reply")]
    EmptyReply,
    #[error("Empty revise note in write confirmation JSON")]
    EmptyReviseNote,
    #[error("Empty feedback note after '{prefix}:'")]
    EmptyFeedbackAfterPrefix { prefix: String },
    #[error("Invalid write confirmation decision label '{raw}' (expected ALLOW/APPROVE/YES/1, DENY/VETO/REJECT/NO/2, or 'REVISE: <note>')")]
    InvalidDecisionLabel { raw: String },
}

/// Per-episode operator confirmation state for `[MODE: WRITE]`.
///
/// Starts at [`Self::Ready`] and latches monotonically to [`Self::OperatorVetoed`] when the
/// operator issues an explicit [`WriteConfirmReply::Veto`], sealing `Mode::Write`, `Mode::Ask`,
/// and `Mode::Result` while leaving `Mode::Abstain`, `Mode::Read`, and `Mode::Probe` legal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteConfirmState {
    #[default]
    Ready,
    OperatorVetoed,
}

impl WriteConfirmState {
    #[inline]
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::OperatorVetoed => "operator_vetoed",
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_vetoed(self) -> bool {
        matches!(self, Self::OperatorVetoed)
    }
}

/// A typed response from the operator or the conversational session scheduler.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionInterruptReply {
    ApproveWrite,
    VetoWrite,
    ReviseWrite { operator_note: String },
    ClarifyAnswer(String),
    /// Answer the question asked while leaving an unresolved choice open for a follow-up Ask.
    PartialClarification(String),
    PrematureAskNudge(String),
    YieldTerminalAsk,
}

impl From<WriteConfirmReply> for SessionInterruptReply {
    fn from(reply: WriteConfirmReply) -> Self {
        match reply {
            WriteConfirmReply::Approve => Self::ApproveWrite,
            WriteConfirmReply::Veto => Self::VetoWrite,
            WriteConfirmReply::Revise(operator_note) => Self::ReviseWrite { operator_note },
        }
    }
}

/// Parsed operator decision on an out-of-context `[MODE: WRITE]` confirmation prompt.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WriteConfirmReply {
    Approve,
    Veto,
    Revise(String),
}

impl WriteConfirmReply {
    /// Parse a raw operator reply string into [`WriteConfirmReply`]:
    /// - `Approve`: `"ALLOW"`, `"APPROVE"`, `"Y"`, `"YES"`, `"1"` (case-insensitive) or JSON `{"decision":"ALLOW"}`.
    /// - `Veto`: `"DENY"`, `"VETO"`, `"REJECT"`, `"N"`, `"NO"`, `"2"` (case-insensitive) or JSON `{"decision":"DENY"}`.
    /// - `Revise(note)`: `"REVISE: <note>"`, `"DENY: <note>"`, JSON `{"revise":"<note>"}`, or any other non-empty trimmed string.
    /// - Empty / whitespace-only strings (or empty `REVISE:` / `{"revise":""}` notes) fail closed with `Err`.
    pub fn parse(raw: &str) -> Result<Self, WriteConfirmParseError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(WriteConfirmParseError::EmptyReply);
        }

        if trimmed.starts_with('{') {
            if let Ok(obj) =
                serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(trimmed)
            {
                if let Some(rev) = obj.get("revise").and_then(serde_json::Value::as_str) {
                    let note = rev.trim();
                    if note.is_empty() {
                        return Err(WriteConfirmParseError::EmptyReviseNote);
                    }
                    return Ok(Self::Revise(note.to_string()));
                }
                if let Some(dec) = obj.get("decision").and_then(serde_json::Value::as_str) {
                    let upper = dec.trim().to_ascii_uppercase();
                    return match upper.as_str() {
                        "ALLOW" | "APPROVE" | "Y" | "YES" | "1" => Ok(Self::Approve),
                        "DENY" | "VETO" | "REJECT" | "N" | "NO" | "2" => Ok(Self::Veto),
                        other => {
                            if let Some(note_val) =
                                obj.get("note").and_then(serde_json::Value::as_str)
                            {
                                let note = note_val.trim();
                                if !note.is_empty() {
                                    return Ok(Self::Revise(note.to_string()));
                                }
                            }
                            if other.is_empty() || other == "REVISE" {
                                return Err(WriteConfirmParseError::EmptyReviseNote);
                            }
                            Ok(Self::Revise(dec.trim().to_string()))
                        }
                    };
                }
            }
        }

        let upper = trimmed.to_ascii_uppercase();
        match upper.as_str() {
            "ALLOW" | "APPROVE" | "Y" | "YES" | "1" => return Ok(Self::Approve),
            "DENY" | "VETO" | "REJECT" | "N" | "NO" | "2" => return Ok(Self::Veto),
            _ => {}
        }
        for sep in [" —", " -", " --"] {
            if let Some((head, _)) = upper.split_once(sep) {
                match head.trim() {
                    "ALLOW" | "APPROVE" | "YES" => return Ok(Self::Approve),
                    "DENY" | "VETO" | "REJECT" | "NO" => return Ok(Self::Veto),
                    _ => {}
                }
            }
        }

        if let Some((prefix, rest)) = trimmed.split_once(':') {
            let p_upper = prefix.trim().to_ascii_uppercase();
            if p_upper == "REVISE" || p_upper == "DENY" {
                let note = rest.trim();
                if note.is_empty() {
                    return Err(WriteConfirmParseError::EmptyFeedbackAfterPrefix {
                        prefix: prefix.to_string(),
                    });
                }
                return Ok(Self::Revise(note.to_string()));
            }
        }

        Ok(Self::Revise(trimmed.to_string()))
    }

    /// Strict structured-wire parser for JSON-RPC / DTO `decision` fields where free-text revision
    /// notes belong in a dedicated `revise` field (`"BOGUS"` fails closed instead of silently
    /// coercing to `Revise("BOGUS")`).
    pub fn parse_strict_decision(raw: &str) -> Result<Self, WriteConfirmParseError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(WriteConfirmParseError::EmptyReply);
        }

        let upper = trimmed.to_ascii_uppercase();
        match upper.as_str() {
            "ALLOW" | "APPROVE" | "Y" | "YES" | "1" => return Ok(Self::Approve),
            "DENY" | "VETO" | "REJECT" | "N" | "NO" | "2" => return Ok(Self::Veto),
            "REVISE" => return Err(WriteConfirmParseError::EmptyReviseNote),
            _ => {}
        }
        for sep in [" —", " -", " --"] {
            if let Some((head, _)) = upper.split_once(sep) {
                match head.trim() {
                    "ALLOW" | "APPROVE" | "YES" => return Ok(Self::Approve),
                    "DENY" | "VETO" | "REJECT" | "NO" => return Ok(Self::Veto),
                    _ => {}
                }
            }
        }
        if let Some((prefix, rest)) = trimmed.split_once(':') {
            let p_upper = prefix.trim().to_ascii_uppercase();
            if p_upper == "REVISE" || p_upper == "DENY" {
                let note = rest.trim();
                if note.is_empty() {
                    return Err(WriteConfirmParseError::EmptyFeedbackAfterPrefix {
                        prefix: prefix.to_string(),
                    });
                }
                return Ok(Self::Revise(note.to_string()));
            }
        }

        Err(WriteConfirmParseError::InvalidDecisionLabel {
            raw: trimmed.to_string(),
        })
    }
}
