//! Execution budgets, cooperative cancellation handles, bounded read previews, and
//! lifetime-partitioned [`TaskEpistemicState`] types for [`super::LiveSqlSessionDriver`].

pub use super::super::observation::SqlExecutionLimitHit;
use super::super::observation::TableName;
pub use crate::engine::DatabaseSnapshot;
use crate::{SqlQueryBudget, SqlStreamLimitHit};
use portia_core::StewardAuthState;
use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Default maximum rows materialized in Rust memory during a single `Mode::Read`.
pub const DEFAULT_MAX_MATERIALIZED_ROWS: usize = 10_000;
/// Default maximum in-memory cell byte budget (`16 MiB`) during a single `Mode::Read`.
pub const DEFAULT_MAX_MATERIALIZED_BYTES: usize = 16 * 1024 * 1024;
/// Default wall-clock execution budget (`10s`) for a single streaming `Mode::Read`.
pub const DEFAULT_MAX_QUERY_ELAPSED: Duration = Duration::from_secs(10);

/// Streaming SQL execution resource budget enforced inside [`super::LiveSqlSessionDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqlExecutionBudget {
    pub max_materialized_rows: usize,
    pub max_materialized_bytes: usize,
    pub max_elapsed: Duration,
}

impl Default for SqlExecutionBudget {
    fn default() -> Self {
        Self {
            max_materialized_rows: DEFAULT_MAX_MATERIALIZED_ROWS,
            max_materialized_bytes: DEFAULT_MAX_MATERIALIZED_BYTES,
            max_elapsed: DEFAULT_MAX_QUERY_ELAPSED,
        }
    }
}

impl From<SqlExecutionBudget> for SqlQueryBudget {
    fn from(b: SqlExecutionBudget) -> Self {
        Self {
            max_materialized_rows: b.max_materialized_rows,
            max_materialized_bytes: b.max_materialized_bytes,
            max_elapsed: b.max_elapsed,
        }
    }
}

impl From<SqlStreamLimitHit> for SqlExecutionLimitHit {
    fn from(hit: SqlStreamLimitHit) -> Self {
        match hit {
            SqlStreamLimitHit::MaxRows { limit } => Self::MaxRows { limit },
            SqlStreamLimitHit::MaxBytes {
                limit_bytes,
                materialized_bytes,
            } => Self::MaxBytes {
                limit_bytes,
                materialized_bytes,
            },
            SqlStreamLimitHit::MaxElapsed {
                limit_ms,
                elapsed_ms,
            } => Self::MaxElapsed {
                limit_ms,
                elapsed_ms,
            },
        }
    }
}

/// Thread-safe handle (`Send + Sync`) to interrupt an active query or write on [`super::LiveSqlSessionDriver`].
#[derive(Debug, Clone)]
pub struct DriverInterruptHandle {
    pub(super) armed: Arc<AtomicBool>,
}

impl DriverInterruptHandle {
    pub fn interrupt(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }
}

pub(super) const MAX_PREVIEW_READ_ROWS: usize = 64;

/// Bounded snapshot of a `Mode::Read` observation (`<= MAX_PREVIEW_READ_ROWS` rows) and candidate choices.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadPreviewSnapshot {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub candidate_choices: Vec<String>,
    pub referenced_tables: BTreeSet<String>,
}

/// Per-task SQL write outcome history (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TaskWriteHistory {
    #[default]
    Clean,
    RolledBackAttempt,
    Committed(NonZeroU64),
}

impl TaskWriteHistory {
    #[must_use]
    pub const fn committed_count(self) -> u64 {
        match self {
            Self::Clean | Self::RolledBackAttempt => 0,
            Self::Committed(n) => n.get(),
        }
    }

    #[must_use]
    pub const fn has_committed_write(self) -> bool {
        matches!(self, Self::Committed(_))
    }

    #[must_use]
    pub const fn record_committed(self) -> Self {
        match self {
            Self::Clean | Self::RolledBackAttempt => Self::Committed(NonZeroU64::MIN),
            Self::Committed(n) => Self::Committed(n.saturating_add(1)),
        }
    }

    #[must_use]
    pub const fn record_uncommitted_attempt(self) -> Self {
        match self {
            Self::Clean | Self::RolledBackAttempt => Self::RolledBackAttempt,
            Self::Committed(n) => Self::Committed(n),
        }
    }
}

/// Causal provenance of a task-local Steward denial (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DenialSource {
    #[default]
    None,
    /// Latest `SELECT` (or `SAVEPOINT` rollback) hit a hard `'DENY'`/`'LOCKED'` row:
    /// seals `Mode::Write` and `Mode::Ask`, while keeping `Mode::Result` and `Mode::Probe` legal!
    ObservedRowLock,
    /// Human operator explicitly replied `DENY` to `[MODE: ASK]`:
    /// terminal veto sealing `Mode::Write`, `Mode::Ask`, `Mode::Result`, and `Mode::Probe`.
    OperatorVeto,
}

/// Lifetime-partitioned per-task epistemic state reset atomically by [`super::LiveSqlSessionDriver::begin_new_task`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskEpistemicState {
    pub writes: TaskWriteHistory,
    pub db_reads_executed: u64,
    pub steward_auth: StewardAuthState,
    pub denial_source: DenialSource,
    /// Underlying non-denied authorization posture (`NotRequired | PendingAsk | Granted`)
    /// preserved across a transient `DenialSource::ObservedRowLock`.
    pub auth_before_row_lock: StewardAuthState,
    pub last_read: Option<ReadPreviewSnapshot>,
    pub last_execution_limit_hit: Option<SqlExecutionLimitHit>,
    pub pending_verification_tables: BTreeSet<TableName>,
}

impl TaskEpistemicState {
    /// Monotonically latch a discovered `ASK` requirement on both the live posture and (when
    /// currently masked by `ObservedRowLock`) the preserved `auth_before_row_lock`.
    pub fn latch_ask_requirement(&mut self) {
        self.steward_auth = self.steward_auth.latch_ask_requirement();
        if self.denial_source == DenialSource::ObservedRowLock {
            self.auth_before_row_lock = self.auth_before_row_lock.latch_ask_requirement();
        }
    }

    /// Transition into `ObservedRowLock` (when no `OperatorVeto` is active), preserving any prior
    /// `PendingAsk` or `Granted` posture in `auth_before_row_lock`.
    pub fn latch_observed_row_lock(&mut self) {
        if self.denial_source == DenialSource::OperatorVeto {
            return;
        }
        if !self.steward_auth.is_denied() {
            self.auth_before_row_lock = self.steward_auth;
        }
        self.steward_auth = StewardAuthState::Denied;
        self.denial_source = DenialSource::ObservedRowLock;
    }

    /// Clear a transient `ObservedRowLock` on a subsequent non-all-`DENY` read, restoring the
    /// preserved pre-lock posture (`NotRequired`, `PendingAsk`, or `Granted`).
    pub fn clear_observed_row_lock(&mut self) {
        if self.denial_source == DenialSource::ObservedRowLock {
            self.steward_auth = self.auth_before_row_lock;
            self.auth_before_row_lock = StewardAuthState::NotRequired;
            self.denial_source = DenialSource::None;
        }
    }

    /// Latch a terminal human `DENY` (`OperatorVeto`), clearing any saved row-lock state.
    pub fn record_operator_veto(&mut self) {
        self.steward_auth = StewardAuthState::Denied;
        self.denial_source = DenialSource::OperatorVeto;
        self.auth_before_row_lock = StewardAuthState::NotRequired;
    }

    /// Whether an operator `ALLOW` grant has been recorded in this task (including while masked by
    /// a transient `ObservedRowLock`).
    #[must_use]
    pub const fn has_recorded_grant(&self) -> bool {
        self.steward_auth.is_granted()
            || (matches!(self.denial_source, DenialSource::ObservedRowLock)
                && self.auth_before_row_lock.is_granted())
    }
}
