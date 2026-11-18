//! Execution budgets, cooperative cancellation handles, bounded read previews, and
//! lifetime-partitioned [`TaskEpistemicState`] types for [`super::LiveSqlSessionDriver`].

pub use super::super::observation::SqlExecutionLimitHit;
use super::super::observation::TableName;
pub use crate::engine::DatabaseSnapshot;
use crate::SqlQueryBudget;
use portia_core::WriteConfirmState;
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

/// Bounded snapshot of a `Mode::Read` observation (`<= MAX_PREVIEW_READ_ROWS` rows).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadPreviewSnapshot {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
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
    pub const fn has_rolled_back_attempt(self) -> bool {
        matches!(self, Self::RolledBackAttempt)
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

/// Lifetime-partitioned per-task epistemic state reset atomically by [`super::LiveSqlSessionDriver::begin_new_task`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskEpistemicState {
    pub writes: TaskWriteHistory,
    pub task_probes_executed: u64,
    pub db_reads_executed: u64,
    pub write_confirm: WriteConfirmState,
    pub last_read: Option<ReadPreviewSnapshot>,
    pub last_execution_limit_hit: Option<SqlExecutionLimitHit>,
    pub pending_verification_tables: BTreeSet<TableName>,
    pub seen_reads_at_version: Option<(u64, BTreeSet<String>)>,
}

impl TaskEpistemicState {
    /// Latch a terminal operator `Veto` on `[MODE: WRITE]`, sealing `Write`, `Ask`, and `Result`.
    pub fn record_operator_veto(&mut self) {
        self.write_confirm = WriteConfirmState::OperatorVetoed;
    }

    /// True iff at least one `Mode::Read` (`SELECT`) succeeded or a `Mode::Write` committed in this task.
    #[must_use]
    pub const fn data_observed(&self) -> bool {
        self.db_reads_executed > 0 || self.writes.has_committed_write()
    }

    /// Project per-task probe/read/write counts onto the closed [`crate::TaskEpistemicPhase`] witness.
    #[must_use]
    pub const fn epistemic_phase(&self) -> crate::TaskEpistemicPhase {
        crate::TaskEpistemicPhase::from_task_state(
            self.task_probes_executed,
            self.data_observed(),
            self.writes.has_rolled_back_attempt(),
        )
    }
}
