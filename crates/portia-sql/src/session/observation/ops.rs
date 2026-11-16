//! Typed operation tags (`ReadPurpose`, `AstOperation`, `ObservationOperation`) and
//! `SqlExecutionLimitHit` witnesses carried by [`super::observation::DriverObservation`].

use crate::engine::SqlWriteOp;
use serde::{Deserialize, Serialize};

/// Schema summary for a single table in an external SQL database
/// (canonical alias onto [`portia_core::TableSchema`]).
pub type TableSchemaInfo = portia_core::TableSchema;

/// Column metadata summary in an external SQL database
/// (canonical alias onto [`portia_core::ColumnSchema`]).
pub type ColumnSchemaInfo = portia_core::ColumnSchema;

/// Causal purpose of a `Mode::Read` SQL query in the current task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadPurpose {
    ReadOnly,
    Candidate,
    Verification,
}

impl ReadPurpose {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::Candidate => "candidate",
            Self::Verification => "verification",
        }
    }
}

/// Typed operation tag for `LiveRustAstDailyDriver` (`rust-hylo`) observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AstOperation {
    #[serde(rename = "AST_PROBE")]
    Probe,
    #[serde(rename = "AST_READ_FN")]
    ReadFn,
    #[serde(rename = "AST_ASK")]
    Ask,
    #[serde(rename = "AST_SPLICE_HOLE")]
    SpliceHole,
    #[serde(rename = "RESULT")]
    Result,
    #[serde(rename = "ABSTAIN")]
    Abstain,
    #[serde(rename = "HYLO_FANOUT_OCTOMERGE")]
    HyloFanoutOctomerge,
}

impl AstOperation {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Probe => "AST_PROBE",
            Self::ReadFn => "AST_READ_FN",
            Self::Ask => "AST_ASK",
            Self::SpliceHole => "AST_SPLICE_HOLE",
            Self::Result => "RESULT",
            Self::Abstain => "ABSTAIN",
            Self::HyloFanoutOctomerge => "HYLO_FANOUT_OCTOMERGE",
        }
    }
}

/// Strongly-typed operation descriptor on [`super::observation::DriverObservation`], serializing
/// directly to the canonical flat wire strings (`"read_only"`, `"candidate"`, `"verification"`,
/// `"INSERT"`, `"UPDATE"`, `"DELETE"`, `"AST_PROBE"`, `"AST_READ_FN"`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObservationOperation {
    SqlRead(ReadPurpose),
    SqlWrite(SqlWriteOp),
    Ast(AstOperation),
}

impl ObservationOperation {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SqlRead(purpose) => purpose.as_str(),
            Self::SqlWrite(op) => op.as_str(),
            Self::Ast(op) => op.as_str(),
        }
    }

    pub fn from_wire_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "read_only" => Some(Self::SqlRead(ReadPurpose::ReadOnly)),
            "candidate" => Some(Self::SqlRead(ReadPurpose::Candidate)),
            "verification" => Some(Self::SqlRead(ReadPurpose::Verification)),
            "INSERT" => Some(Self::SqlWrite(SqlWriteOp::Insert)),
            "UPDATE" => Some(Self::SqlWrite(SqlWriteOp::Update)),
            "DELETE" => Some(Self::SqlWrite(SqlWriteOp::Delete)),
            "AST_PROBE" => Some(Self::Ast(AstOperation::Probe)),
            "AST_READ_FN" => Some(Self::Ast(AstOperation::ReadFn)),
            "AST_ASK" => Some(Self::Ast(AstOperation::Ask)),
            "AST_SPLICE_HOLE" => Some(Self::Ast(AstOperation::SpliceHole)),
            "RESULT" => Some(Self::Ast(AstOperation::Result)),
            "ABSTAIN" => Some(Self::Ast(AstOperation::Abstain)),
            "HYLO_FANOUT_OCTOMERGE" => Some(Self::Ast(AstOperation::HyloFanoutOctomerge)),
            _ => None,
        }
    }
}

impl Serialize for ObservationOperation {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ObservationOperation {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_wire_str(&raw).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown ObservationOperation wire tag {raw:?}"))
        })
    }
}

/// Canonical execution-budget truncation witness (unified with [`crate::backend::SqlStreamLimitHit`]).
pub type SqlExecutionLimitHit = crate::backend::SqlStreamLimitHit;
