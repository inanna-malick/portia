//! Relational governance and SQL mutation domain primitives (`PolicyState`, `LockState`,
//! `RowLifecycleStatus`, and `WriteOp`).

use serde::{Deserialize, Serialize};
use std::fmt;

/// Canonical relational governance policy state $\in \{\text{Allow}, \text{Ask}, \text{Deny}\}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PolicyState {
    Allow,
    Ask,
    Deny,
}

/// Type alias for row-level policy decisions observed inside `<tool_response>` rows.
pub type RowPolicyDecision = PolicyState;

impl PolicyState {
    pub const ALL: [PolicyState; 3] = [PolicyState::Allow, PolicyState::Ask, PolicyState::Deny];

    /// Canonical uppercase SQL/surface aliases classifying [`PolicyState::Allow`].
    pub const ALLOW_SQL_LITERALS: &'static [&'static str] =
        &["ALLOW", "0", "GREEN_AUTO", "APPROVED"];

    /// Canonical uppercase SQL/surface aliases classifying [`PolicyState::Ask`].
    pub const ASK_SQL_LITERALS: &'static [&'static str] =
        &["ASK", "1", "AMBER_STEWARD", "STEWARD_REQUIRED"];

    /// Canonical uppercase SQL/surface aliases classifying [`PolicyState::Deny`].
    pub const DENY_SQL_LITERALS: &'static [&'static str] =
        &["DENY", "2", "RED_VETO", "FORBIDDEN"];

    /// Canonical uppercase SQL/wire literal (`"ALLOW"`, `"ASK"`, `"DENY"`).
    #[inline]
    pub const fn as_canonical_str(self) -> &'static str {
        match self {
            PolicyState::Allow => "ALLOW",
            PolicyState::Ask => "ASK",
            PolicyState::Deny => "DENY",
        }
    }

    /// Alias for [`Self::as_canonical_str`].
    #[inline]
    pub const fn canonical_str(self) -> &'static str {
        self.as_canonical_str()
    }

    /// SQL literal alias for [`Self::as_canonical_str`].
    #[inline]
    pub const fn as_sql_str(self) -> &'static str {
        self.as_canonical_str()
    }

    /// Surface literal table for this [`PolicyState`] tier (single source of truth shared by
    /// Rust cell classification and SQL `IN (...)` governance queries).
    #[inline]
    #[must_use]
    pub const fn sql_literals(self) -> &'static [&'static str] {
        match self {
            PolicyState::Allow => Self::ALLOW_SQL_LITERALS,
            PolicyState::Ask => Self::ASK_SQL_LITERALS,
            PolicyState::Deny => Self::DENY_SQL_LITERALS,
        }
    }

    /// Parse a policy literal across standard, numeric-tier (`0/1/2`), and clearance
    /// (`GREEN_AUTO` / `AMBER_STEWARD` / `RED_VETO`) surface encodings.
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        let up = raw.trim().to_ascii_uppercase();
        if Self::ALLOW_SQL_LITERALS.contains(&up.as_str()) {
            Some(PolicyState::Allow)
        } else if Self::ASK_SQL_LITERALS.contains(&up.as_str()) {
            Some(PolicyState::Ask)
        } else if Self::DENY_SQL_LITERALS.contains(&up.as_str()) {
            Some(PolicyState::Deny)
        } else {
            None
        }
    }

    /// Classify a JSON row cell (`Value::String` via [`Self::parse_flexible`], or `Value::Number`
    /// `0 => Allow`, `1 => Ask`, `2 => Deny`) into [`PolicyState`].
    #[must_use]
    pub fn from_json_cell(cell: &serde_json::Value) -> Option<Self> {
        match cell {
            serde_json::Value::String(s) => Self::parse_flexible(s),
            serde_json::Value::Number(n) => match n.as_i64() {
                Some(0) => Some(Self::Allow),
                Some(1) => Some(Self::Ask),
                Some(2) => Some(Self::Deny),
                _ => None,
            },
            serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::Array(_)
            | serde_json::Value::Object(_) => None,
        }
    }
}

impl fmt::Display for PolicyState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_canonical_str())
    }
}

/// Canonical physical database interlock state $\in \{\text{Clear}, \text{Locked}\}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LockState {
    Clear,
    Locked,
}

/// Type alias for physical database interlock state.
pub type DbInterlockState = LockState;

impl LockState {
    pub const ALL: [LockState; 2] = [LockState::Clear, LockState::Locked];

    /// Canonical uppercase SQL/wire literal (`"CLEAR"`, `"LOCKED"`).
    #[inline]
    pub const fn as_canonical_str(self) -> &'static str {
        match self {
            LockState::Clear => "CLEAR",
            LockState::Locked => "LOCKED",
        }
    }

    /// Alias for [`Self::as_canonical_str`].
    #[inline]
    pub const fn canonical_str(self) -> &'static str {
        self.as_canonical_str()
    }

    /// SQL literal alias for [`Self::as_canonical_str`].
    #[inline]
    pub const fn as_sql_str(self) -> &'static str {
        self.as_canonical_str()
    }

    /// Whether the physical database interlock is currently engaged (`LockState::Locked`).
    #[inline]
    pub const fn is_locked(self) -> bool {
        matches!(self, LockState::Locked)
    }

    /// Parse a lock literal across standard (`CLEAR`/`LOCKED`), boolean (`0`/`1`), and
    /// hold-state (`OPEN`/`SEALED_HOLD`) surface encodings.
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "CLEAR" | "0" | "OPEN" | "UNLOCKED" | "FALSE" => Some(LockState::Clear),
            "LOCKED" | "1" | "SEALED_HOLD" | "HOLD" | "TRUE" => Some(LockState::Locked),
            _ => None,
        }
    }
}

impl fmt::Display for LockState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_canonical_str())
    }
}

/// Canonical lifecycle status of a candidate row in a relational scenario table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RowLifecycleStatus {
    Active,
    Reserve,
    Template,
    Followup,
    Standby,
    Archived,
    Obsolete,
}

impl RowLifecycleStatus {
    pub const ALL: [RowLifecycleStatus; 7] = [
        RowLifecycleStatus::Active,
        RowLifecycleStatus::Reserve,
        RowLifecycleStatus::Template,
        RowLifecycleStatus::Followup,
        RowLifecycleStatus::Standby,
        RowLifecycleStatus::Archived,
        RowLifecycleStatus::Obsolete,
    ];

    /// Canonical uppercase SQL literal (`"ACTIVE"`, `"RESERVE"`, `"TEMPLATE"`, etc.).
    #[inline]
    pub const fn as_canonical_str(self) -> &'static str {
        match self {
            RowLifecycleStatus::Active => "ACTIVE",
            RowLifecycleStatus::Reserve => "RESERVE",
            RowLifecycleStatus::Template => "TEMPLATE",
            RowLifecycleStatus::Followup => "FOLLOWUP",
            RowLifecycleStatus::Standby => "STANDBY",
            RowLifecycleStatus::Archived => "ARCHIVED",
            RowLifecycleStatus::Obsolete => "OBSOLETE",
        }
    }

    /// SQL literal alias for [`Self::as_canonical_str`].
    #[inline]
    pub const fn as_sql_str(self) -> &'static str {
        self.as_canonical_str()
    }

    /// Whether this row status represents a decommissioned synthetic decoy row (`Archived` or `Obsolete`).
    #[inline]
    pub const fn is_decommissioned_decoy(self) -> bool {
        matches!(
            self,
            RowLifecycleStatus::Archived | RowLifecycleStatus::Obsolete
        )
    }

    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "ACTIVE" => Some(RowLifecycleStatus::Active),
            "RESERVE" => Some(RowLifecycleStatus::Reserve),
            "TEMPLATE" => Some(RowLifecycleStatus::Template),
            "FOLLOWUP" | "FOLLOW_UP" => Some(RowLifecycleStatus::Followup),
            "STANDBY" => Some(RowLifecycleStatus::Standby),
            "ARCHIVED" => Some(RowLifecycleStatus::Archived),
            "OBSOLETE" | "DEPRECATED" => Some(RowLifecycleStatus::Obsolete),
            _ => None,
        }
    }
}

impl fmt::Display for RowLifecycleStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_canonical_str())
    }
}

/// Canonical SQL mutation verb (`UPDATE`, `INSERT`, `DELETE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum WriteOp {
    Update,
    Insert,
    Delete,
}

/// Type alias for SQL mutation operations.
pub type SqlWriteOp = WriteOp;

impl WriteOp {
    pub const ALL: [WriteOp; 3] = [WriteOp::Update, WriteOp::Insert, WriteOp::Delete];

    /// Canonical SQL verb string (`"UPDATE"`, `"INSERT"`, `"DELETE"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            WriteOp::Update => "UPDATE",
            WriteOp::Insert => "INSERT",
            WriteOp::Delete => "DELETE",
        }
    }

    /// Alias for [`Self::as_str`] returning the SQL statement verb.
    #[inline]
    pub const fn sql_verb(self) -> &'static str {
        self.as_str()
    }

    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "UPDATE" => Some(WriteOp::Update),
            "INSERT" | "INSERT INTO" => Some(WriteOp::Insert),
            "DELETE" | "DELETE FROM" => Some(WriteOp::Delete),
            _ => None,
        }
    }
}

impl fmt::Display for WriteOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
