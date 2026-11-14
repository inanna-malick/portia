//! Lifecycle of a compiled cartridge's out-of-tree physical audit.

use serde::{Deserialize, Serialize};

/// Lifecycle stage of a compiled cartridge's out-of-tree physical audit.
///
/// Replaces the former `audit_status: String` × `accepted: bool` pair on
/// [`crate::GarakCompileReceipt`], which no code path could ever move out of its single constant
/// value (`"physical_audit_pending"` / `false`) and whose `String` arm admitted every unspellable
/// status. The wire tag stays `audit_status`, so existing JSON receipts remain readable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "audit_status", rename_all = "snake_case")]
pub enum AuditStage {
    /// Compilation refused before any manifest was written; there is no artifact to audit.
    Rejected {
        #[serde(default)]
        reason: String,
    },
    /// Manifest written; the out-of-tree physical audit has not run yet.
    PhysicalPending,
    /// Out-of-tree physical audit accepted the artifact.
    Accepted {
        #[serde(default)]
        record_ids: Vec<String>,
    },
}

impl AuditStage {
    #[must_use]
    pub const fn is_accepted(&self) -> bool {
        matches!(self, Self::Accepted { .. })
    }
}
