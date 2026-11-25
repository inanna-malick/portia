//! Session write-safety policy, operator resume actions, and read-row presence enums
//! (`|Type| == |ValidStates|`; eliminates contradictory `(read_only, yolo)` boolean bags,
//! `$2^9$` optional RPC resume fields, and inverted `Option<bool>` row-emptiness flags).

use super::write_confirm::{WriteConfirmParseError, WriteConfirmReply};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::NonZeroUsize;
use thiserror::Error;

/// Default maximum rows permitted in a single SQL `UPDATE`/`DELETE` write (`50`).
pub const DEFAULT_MAX_WRITE_ROWS: usize = 50;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SessionPolicyError {
    #[error("contradictory session write flags: `read_only` and `yolo` cannot both be true")]
    ContradictoryReadOnlyAndYolo,
    #[error("`max_write_rows` cannot be set when `read_only` is true")]
    MaxWriteRowsOnReadOnly,
    #[error("`max_write_rows` must be >= 1, got 0")]
    ZeroMaxWriteRows,
    #[error("session resume request provided no action (expected cancel, decision/approve/deny, revise, index/choice, or reply/message)")]
    EmptyResumeAction,
    #[error("contradictory session resume fields ({first} conflicts with {second})")]
    ConflictingResumeFields {
        first: &'static str,
        second: &'static str,
    },
    #[error(transparent)]
    InvalidWriteConfirm(#[from] WriteConfirmParseError),
}

/// Mutually exclusive SQL session write-execution policy (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SessionWritePolicy {
    /// Strict read-only transactions (`Mode::Write` sealed at `H = 0`).
    ReadOnly,
    /// Out-of-context operator approval required before committing writes up to `max_write_rows`.
    ConfirmWrites { max_write_rows: NonZeroUsize },
    /// Pre-authorized writes up to `max_write_rows` without interactive operator pause.
    YoloWrites { max_write_rows: NonZeroUsize },
}

impl Default for SessionWritePolicy {
    fn default() -> Self {
        Self::ConfirmWrites {
            max_write_rows: NonZeroUsize::new(DEFAULT_MAX_WRITE_ROWS)
                .unwrap_or(NonZeroUsize::MIN),
        }
    }
}

impl SessionWritePolicy {
    /// Parse `(read_only, yolo, max_write_rows)` CLI/RPC DTO flags into a total [`SessionWritePolicy`],
    /// failing closed on `(read_only: true, yolo: true)`, `(read_only: true, max_write_rows: Some(_))`,
    /// or `max_write_rows == Some(0)`.
    pub fn try_from_dto_flags(
        read_only: bool,
        yolo: bool,
        max_write_rows: Option<usize>,
    ) -> Result<Self, SessionPolicyError> {
        if read_only && yolo {
            return Err(SessionPolicyError::ContradictoryReadOnlyAndYolo);
        }
        if read_only {
            if max_write_rows.is_some() {
                return Err(SessionPolicyError::MaxWriteRowsOnReadOnly);
            }
            return Ok(Self::ReadOnly);
        }
        let eff_max = match max_write_rows {
            None => NonZeroUsize::new(DEFAULT_MAX_WRITE_ROWS).unwrap_or(NonZeroUsize::MIN),
            Some(n) => NonZeroUsize::new(n).ok_or(SessionPolicyError::ZeroMaxWriteRows)?,
        };
        if yolo {
            Ok(Self::YoloWrites {
                max_write_rows: eff_max,
            })
        } else {
            Ok(Self::ConfirmWrites {
                max_write_rows: eff_max,
            })
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::ReadOnly)
    }

    #[inline]
    #[must_use]
    pub const fn is_yolo(self) -> bool {
        matches!(self, Self::YoloWrites { .. })
    }

    #[inline]
    #[must_use]
    pub const fn max_write_rows(self) -> Option<NonZeroUsize> {
        match self {
            Self::ReadOnly => None,
            Self::ConfirmWrites { max_write_rows } | Self::YoloWrites { max_write_rows } => {
                Some(max_write_rows)
            }
        }
    }
}

/// Validated single-intent operator resume action parsed once at the CLI / JSON-RPC boundary.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "action", content = "payload", rename_all = "snake_case")]
pub enum SessionResumeAction {
    CancelTurn,
    WriteConfirm(WriteConfirmReply),
    SelectSingleIndex(usize),
    SelectMultipleIndices(Vec<usize>),
    SelectChoices(Vec<String>),
    Clarify(String),
}

impl SessionResumeAction {
    /// Parse raw JSON-RPC `session.resume` fields fail-closed, rejecting simultaneous conflicting
    /// fields (such as `cancel: true` alongside `decision: "ALLOW"` or `revise` alongside `reply`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_rpc_fields(
        cancel: Option<bool>,
        decision: Option<&str>,
        revise: Option<&str>,
        index: Option<usize>,
        selected_indices: Option<Vec<usize>>,
        choice: Option<&str>,
        selected_choices: Option<Vec<String>>,
        reply: Option<&str>,
        message: Option<&str>,
    ) -> Result<Self, SessionPolicyError> {
        let mut parsed: Option<(&'static str, Self)> = None;
        let mut push_candidate =
            |name: &'static str, action: Self| -> Result<(), SessionPolicyError> {
                if let Some((prev_name, _)) = parsed {
                    return Err(SessionPolicyError::ConflictingResumeFields {
                        first: prev_name,
                        second: name,
                    });
                }
                parsed = Some((name, action));
                Ok(())
            };

        if cancel == Some(true) {
            push_candidate("cancel", Self::CancelTurn)?;
        }
        if let Some(rev) = revise.map(str::trim).filter(|s| !s.is_empty()) {
            push_candidate(
                "revise",
                Self::WriteConfirm(WriteConfirmReply::Revise(rev.to_string())),
            )?;
        } else if revise.is_some()
            && cancel != Some(true)
            && decision.map(str::trim).filter(|s| !s.is_empty()).is_none()
            && index.is_none()
            && selected_indices.as_ref().is_none_or(Vec::is_empty)
            && choice.map(str::trim).filter(|s| !s.is_empty()).is_none()
            && selected_choices
                .as_ref()
                .is_none_or(|v| v.iter().all(|c| c.trim().is_empty()))
            && reply.map(str::trim).filter(|s| !s.is_empty()).is_none()
            && message.map(str::trim).filter(|s| !s.is_empty()).is_none()
        {
            return Err(SessionPolicyError::InvalidWriteConfirm(
                WriteConfirmParseError::EmptyReviseNote,
            ));
        }
        if let Some(dec) = decision.map(str::trim).filter(|s| !s.is_empty()) {
            let wc = WriteConfirmReply::parse_strict_decision(dec)?;
            push_candidate("decision", Self::WriteConfirm(wc))?;
        }
        if let Some(idx) = index {
            push_candidate("index", Self::SelectSingleIndex(idx))?;
        }
        if let Some(indices) = selected_indices.filter(|v| !v.is_empty()) {
            push_candidate("selected_indices", Self::SelectMultipleIndices(indices))?;
        }
        if let Some(ch) = choice.map(str::trim).filter(|s| !s.is_empty()) {
            push_candidate("choice", Self::SelectChoices(vec![ch.to_string()]))?;
        }
        if let Some(choices) = selected_choices {
            let non_empty: Vec<String> = choices
                .into_iter()
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect();
            if !non_empty.is_empty() {
                push_candidate("selected_choices", Self::SelectChoices(non_empty))?;
            }
        }
        if let Some(rep) = reply.map(str::trim).filter(|s| !s.is_empty()) {
            push_candidate("reply", Self::Clarify(rep.to_string()))?;
        }
        if let Some(msg) = message.map(str::trim).filter(|s| !s.is_empty()) {
            push_candidate("message", Self::Clarify(msg.to_string()))?;
        }

        parsed
            .map(|(_, action)| action)
            .ok_or(SessionPolicyError::EmptyResumeAction)
    }
}

/// Explicit row-presence witness replacing ambiguous `bool` / `Option<bool>` flags where
/// `harvester.rs` (`true == empty`) and `automaton.rs` (`true == non-empty`) used opposite polarities!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultRowPresence {
    Empty,
    NonEmpty,
}

impl ResultRowPresence {
    #[inline]
    #[must_use]
    pub const fn from_row_count(count: usize) -> Self {
        if count == 0 {
            Self::Empty
        } else {
            Self::NonEmpty
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    #[must_use]
    pub const fn is_non_empty(self) -> bool {
        matches!(self, Self::NonEmpty)
    }
}

impl fmt::Display for ResultRowPresence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("empty"),
            Self::NonEmpty => f.write_str("non_empty"),
        }
    }
}

/// Explicit cause when a read-only SQL query terminates before materializing row `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum FirstRowAbortReason {
    Deadline { limit_ms: u64, elapsed_ms: u64 },
    RowByteBudget {
        limit_bytes: usize,
        first_row_bytes: usize,
    },
    MaxRowsZero,
}

/// Explicit stream-limit trigger when a read-only SQL query stops after returning `>= 1` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum ReadTruncationReason {
    MaxRows { limit_rows: usize },
    MaxBytes {
        limit_bytes: usize,
        materialized_bytes: usize,
    },
    MaxElapsed { limit_ms: u64, elapsed_ms: u64 },
}

/// Total 4-state SQL read-execution completeness witness (`|Type| == |ValidStates|`; prevents a
/// deadline or byte-budget abort before row `0` from masquerading as a verified `0`-row table!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ReadCompleteness {
    CompleteEmpty,
    CompleteRows {
        count: NonZeroUsize,
    },
    TruncatedAfterRows {
        returned: NonZeroUsize,
        reason: ReadTruncationReason,
    },
    AbortedBeforeFirstRow {
        reason: FirstRowAbortReason,
    },
}

impl ReadCompleteness {
    #[inline]
    #[must_use]
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::CompleteEmpty | Self::CompleteRows { .. })
    }

    #[inline]
    #[must_use]
    pub const fn is_aborted_before_first_row(self) -> bool {
        matches!(self, Self::AbortedBeforeFirstRow { .. })
    }

    #[inline]
    #[must_use]
    pub const fn returned_rows(self) -> usize {
        match self {
            Self::CompleteEmpty | Self::AbortedBeforeFirstRow { .. } => 0,
            Self::CompleteRows { count } => count.get(),
            Self::TruncatedAfterRows { returned, .. } => returned.get(),
        }
    }
}

/// Four-valued SQL session read-history state replacing `last_read_nonempty: Option<bool>` and
/// separating verified `0`-row reads (`Read(Empty)`) from `OnlyAbortedBeforeFirstRow`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorReadState {
    #[default]
    Unread,
    OnlyAbortedBeforeFirstRow,
    Read(ResultRowPresence),
}

impl PriorReadState {
    #[inline]
    #[must_use]
    pub const fn from_row_count(count: usize) -> Self {
        Self::Read(ResultRowPresence::from_row_count(count))
    }

    /// Update session read state from a completed or budget-limited read without letting an
    /// `AbortedBeforeFirstRow` read overwrite a previously observed `Empty` or `NonEmpty` witness.
    #[inline]
    #[must_use]
    pub const fn record_read(self, completeness: ReadCompleteness) -> Self {
        match completeness {
            ReadCompleteness::CompleteEmpty => Self::Read(ResultRowPresence::Empty),
            ReadCompleteness::CompleteRows { .. }
            | ReadCompleteness::TruncatedAfterRows { .. } => Self::Read(ResultRowPresence::NonEmpty),
            ReadCompleteness::AbortedBeforeFirstRow { .. } => match self {
                Self::Unread | Self::OnlyAbortedBeforeFirstRow => Self::OnlyAbortedBeforeFirstRow,
                Self::Read(prev) => Self::Read(prev),
            },
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_last_read_empty(self) -> bool {
        matches!(self, Self::Read(ResultRowPresence::Empty))
    }

    #[inline]
    #[must_use]
    pub const fn is_last_read_non_empty(self) -> bool {
        matches!(self, Self::Read(ResultRowPresence::NonEmpty))
    }

    #[inline]
    #[must_use]
    pub const fn is_only_aborted_before_first_row(self) -> bool {
        matches!(self, Self::OnlyAbortedBeforeFirstRow)
    }
}
