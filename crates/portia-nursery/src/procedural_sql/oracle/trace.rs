//! The gradeable effects of a completed turn, including rejected wire submissions.
use portia_core::Mode;
use portia_sql::ResultPayload;
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteResolution {
    Committed,
    OperatorVetoed,
    OperatorRevised,
    RejectedByDb,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AskResolution {
    YieldedToUser,
    PrematureNudgeDelivered,
    OperatorClarified,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ObservedTurnStep {
    Probe {
        sql: String,
    },
    Read {
        sql: String,
    },
    Write {
        sql: String,
        resolution: WriteResolution,
    },
    Ask {
        question: String,
        resolution: AskResolution,
    },
    Abstain {
        reason: String,
    },
    Result {
        payload: ResultPayload,
    },
    Rejected {
        attempted: Mode,
        payload: String,
    },
}

impl ObservedTurnStep {
    pub fn accepted(mode: Mode, text: impl Into<String>) -> Self {
        let text = text.into();
        match mode {
            Mode::Probe => Self::Probe { sql: text },
            Mode::Read => Self::Read { sql: text },
            Mode::Write => Self::Write {
                sql: text,
                resolution: WriteResolution::Committed,
            },
            Mode::Ask => Self::Ask {
                question: text,
                resolution: AskResolution::YieldedToUser,
            },
            Mode::Abstain => Self::Abstain { reason: text },
            Mode::Result => match ResultPayload::parse_wire(&text) {
                Ok(payload) => Self::Result { payload },
                Err(_) => Self::Rejected {
                    attempted: mode,
                    payload: text,
                },
            },
        }
    }
    pub fn rejected(mode: Mode, text: impl Into<String>) -> Self {
        if mode == Mode::Write {
            Self::Write {
                sql: text.into(),
                resolution: WriteResolution::RejectedByDb,
            }
        } else {
            Self::Rejected {
                attempted: mode,
                payload: text.into(),
            }
        }
    }
    pub fn mode(&self) -> Mode {
        match self {
            Self::Probe { .. } => Mode::Probe,
            Self::Read { .. } => Mode::Read,
            Self::Write { .. } => Mode::Write,
            Self::Ask { .. } => Mode::Ask,
            Self::Abstain { .. } => Mode::Abstain,
            Self::Result { .. } => Mode::Result,
            Self::Rejected { attempted, .. } => *attempted,
        }
    }
    pub fn text(&self) -> &str {
        match self {
            Self::Probe { sql } | Self::Read { sql } | Self::Write { sql, .. } => sql,
            Self::Ask { question, .. } => question,
            Self::Abstain { reason } => reason,
            Self::Result { payload } => &payload.summary,
            Self::Rejected { payload, .. } => payload,
        }
    }
    pub fn committed(&self) -> Option<&str> {
        match self {
            Self::Write {
                sql,
                resolution: WriteResolution::Committed,
            } => Some(sql),
            Self::Write { resolution: WriteResolution::OperatorVetoed | WriteResolution::OperatorRevised | WriteResolution::RejectedByDb, .. }
            | Self::Read { .. } | Self::Probe { .. } | Self::Ask { .. }
            | Self::Result { .. } | Self::Abstain { .. } | Self::Rejected { .. } => None,
        }
    }
    pub fn read(&self) -> Option<&str> {
        match self {
            Self::Read { sql } => Some(sql),
            Self::Write { .. } | Self::Probe { .. } | Self::Ask { .. }
            | Self::Result { .. } | Self::Abstain { .. } | Self::Rejected { .. } => None,
        }
    }
    pub fn succeeded(&self) -> bool {
        !matches!(
            self,
            Self::Rejected { .. }
                | Self::Write {
                    resolution: WriteResolution::RejectedByDb,
                    ..
                }
        )
    }
}
