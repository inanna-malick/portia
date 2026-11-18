//! Execution budgets, cooperative cancellation handles, bounded read previews, and
//! lifetime-partitioned [`TaskEpistemicState`] types for [`super::LiveSqlSessionDriver`].

pub use super::super::observation::SqlExecutionLimitHit;
use super::super::observation::TableName;
pub use crate::engine::DatabaseSnapshot;
use crate::SqlQueryBudget;
use crate::{DiscoveryPhase, EpistemicPhaseState, PendingWriteObligation};
use portia_core::WriteConfirmState;
use std::collections::{BTreeMap, BTreeSet};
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

/// Lifetime-partitioned per-task epistemic state reset atomically by [`super::LiveSqlSessionDriver::begin_new_task`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskEpistemicState {
    pub writes_committed: u64,
    pub pending_write: PendingWriteObligation,
    pub task_probes_executed: u64,
    pub db_reads_executed: u64,
    pub write_confirm: WriteConfirmState,
    pub last_read: Option<ReadPreviewSnapshot>,
    pub last_execution_limit_hit: Option<SqlExecutionLimitHit>,
    pub pending_verification_tables: BTreeSet<TableName>,
    pub seen_reads_at_version: Option<(u64, BTreeMap<String, [u8; 32]>)>,
    pub read_tables: BTreeSet<TableName>,
}

impl TaskEpistemicState {
    /// Latch a terminal operator `Veto` on `[MODE: WRITE]`, sealing `Write`, `Ask`, and `Result`.
    pub fn record_operator_veto(&mut self) {
        self.write_confirm = WriteConfirmState::OperatorVetoed;
    }

    /// True iff at least one `Mode::Read` (`SELECT`) succeeded or a `Mode::Write` committed in this task.
    #[must_use]
    pub const fn data_observed(&self) -> bool {
        self.db_reads_executed > 0 || self.writes_committed > 0
    }

    #[must_use]
    pub fn epistemic_phase(&self) -> EpistemicPhaseState {
        let discovery = match (self.data_observed(), self.task_probes_executed) {
            (true, _) => DiscoveryPhase::DataObserved,
            (false, 0) => DiscoveryPhase::TaskStart,
            (false, _) => DiscoveryPhase::Probing,
        };
        EpistemicPhaseState {
            discovery,
            pending_write: self.pending_write,
            write_confirm: self.write_confirm,
            unverified_committed_write: self.writes_committed > 0
                && !self.pending_verification_tables.is_empty(),
        }
    }
}
