//! Execution budgets, cooperative cancellation handles, bounded read previews, and
//! lifetime-partitioned [`TaskEpistemicState`] types for [`super::LiveSqlSessionDriver`].

pub use super::super::observation::SqlExecutionLimitHit;
use super::super::observation::TableName;
pub use crate::engine::DatabaseSnapshot;
use crate::SqlQueryBudget;
use crate::{DiscoveryPhase, EpistemicPhaseState, PendingWriteObligation};
use portia_core::{PriorReadState, ReadCompleteness, WriteConfirmState};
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

/// Bounded wire-visible snapshot of a `Mode::Read` observation (`<= MAX_WIRE_OBSERVATION_ROWS` rows)
/// paired with its 4-state [`ReadCompleteness`] witness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadPreviewSnapshot {
    pub sql: Option<String>,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub referenced_tables: BTreeSet<String>,
    pub completeness: ReadCompleteness,
}

impl Default for ReadPreviewSnapshot {
    fn default() -> Self {
        Self {
            sql: None,
            columns: Vec::new(),
            rows: Vec::new(),
            referenced_tables: BTreeSet::new(),
            completeness: ReadCompleteness::CompleteEmpty,
        }
    }
}

/// Session-scoped database write obligation ledger owned directly by [`super::LiveSqlSessionDriver`]
/// (`SessionDbWriteLedger ⊥ TaskEpistemicState`).
///
/// Preserved across `begin_new_task()`, mid-episode cancellations/errors, and `/reset`
/// (`session.reset`), and cleared **only** on full `reset_epistemic_session()`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionDbWriteLedger {
    pub session_writes_committed: u64,
    pub pending_write_verifications: Vec<BTreeSet<TableName>>,
    pub unverified_mutated_tables: BTreeSet<TableName>,
}

impl SessionDbWriteLedger {
    #[must_use]
    pub const fn has_unverified_committed_write(&self) -> bool {
        !self.pending_write_verifications.is_empty()
    }

    pub fn record_committed_write(&mut self, verification_clause: BTreeSet<TableName>) {
        self.session_writes_committed += 1;
        if !verification_clause.is_empty() {
            self.unverified_mutated_tables
                .extend(verification_clause.iter().cloned());
            self.pending_write_verifications.push(verification_clause);
        }
    }

    pub fn discharge_verified_tables(&mut self, phys_keys: &BTreeSet<TableName>) {
        self.pending_write_verifications
            .retain(|clause| clause.is_disjoint(phys_keys));
        for key in phys_keys {
            self.unverified_mutated_tables.remove(key);
        }
    }
}

/// Lifetime-partitioned per-task epistemic state reset atomically by [`super::LiveSqlSessionDriver::begin_new_task`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskEpistemicState {
    pub committed_writes: Vec<super::super::observation::WriteCommitReceipt>,
    pub writes_committed: u64,
    pub pending_write: PendingWriteObligation,
    pub task_probes_executed: u64,
    pub db_reads_executed: u64,
    pub write_confirm: WriteConfirmState,
    pub prior_read: PriorReadState,
    pub last_read: Option<ReadPreviewSnapshot>,
    pub last_execution_limit_hit: Option<SqlExecutionLimitHit>,
    pub seen_reads_at_version: Option<(u64, BTreeMap<String, [u8; 32]>)>,
    pub rejected_writes_at_version: Option<(u64, BTreeSet<String>)>,
    pub ask_clarified_in_task: bool,
    pub ask_nudged_since_last_db_step: bool,
    pub unchanged_repeat_read_at_version: Option<u64>,
    pub nonverify_reads_at_version: Option<(u64, BTreeSet<String>)>,
    pub read_tables: BTreeSet<TableName>,
}

impl TaskEpistemicState {
    /// Latch a terminal operator `Veto` on `[MODE: WRITE]`, sealing `Write`, `Ask`, and `Result`.
    pub fn record_operator_veto(&mut self) {
        self.write_confirm = WriteConfirmState::OperatorVetoed;
    }

    pub fn record_rejected_write(&mut self, version: u64, sql: &str) {
        let trimmed = sql.trim();
        if trimmed.is_empty() {
            return;
        }
        let (epoch, set) = self
            .rejected_writes_at_version
            .get_or_insert_with(|| (version, BTreeSet::new()));
        if *epoch != version {
            set.clear();
            *epoch = version;
        }
        set.insert(trimmed.to_owned());
    }

    #[must_use]
    pub fn executed_reads_for_version(&self, version: u64) -> Vec<String> {
        match &self.seen_reads_at_version {
            Some((epoch, seen)) if *epoch == version => seen.keys().cloned().collect(),
            Some(_) | None => Vec::new(),
        }
    }

    #[must_use]
    pub fn rejected_writes_for_version(&self, version: u64) -> Vec<String> {
        match &self.rejected_writes_at_version {
            Some((epoch, set)) if *epoch == version => set.iter().cloned().collect(),
            Some(_) | None => Vec::new(),
        }
    }

    /// True iff at least one `Mode::Read` (`SELECT`) succeeded or a `Mode::Write` committed in this task.
    #[must_use]
    pub const fn data_observed(&self) -> bool {
        self.db_reads_executed > 0 || self.writes_committed > 0
    }

    #[must_use]
    pub fn epistemic_phase(&self, probed_table_count: usize) -> EpistemicPhaseState {
        let active_v = self.seen_reads_at_version.as_ref().map(|(v, _)| *v);
        self.epistemic_phase_with_ledger(active_v, &SessionDbWriteLedger::default(), probed_table_count)
    }

    #[must_use]
    pub fn epistemic_phase_at_version(&self, version: u64, probed_table_count: usize) -> EpistemicPhaseState {
        self.epistemic_phase_with_ledger(Some(version), &SessionDbWriteLedger::default(), probed_table_count)
    }

    #[must_use]
    pub fn epistemic_phase_with_ledger(
        &self,
        version: Option<u64>,
        write_ledger: &SessionDbWriteLedger,
        probed_table_count: usize,
    ) -> EpistemicPhaseState {
        let discovery = match (self.data_observed(), self.task_probes_executed) {
            (true, _) => DiscoveryPhase::DataObserved,
            (false, 0) => DiscoveryPhase::TaskStart,
            (false, _) => DiscoveryPhase::Probing,
        };
        let unchanged_repeat_read_exhausted = match (self.unchanged_repeat_read_at_version, version) {
            (Some(rep_v), Some(cur_v)) => rep_v == cur_v,
            (Some(_), None) => true,
            (None, _) => false,
        };
        let threshold = 5.max(probed_table_count.saturating_add(2));
        let epoch_relations_saturated = self.nonverify_reads_at_version.as_ref().is_some_and(|(epoch, statements)|
            version.is_none_or(|current| current == *epoch) && statements.len() >= threshold);
        EpistemicPhaseState {
            discovery,
            pending_write: self.pending_write,
            write_confirm: self.write_confirm,
            unverified_committed_write: write_ledger.has_unverified_committed_write(),
            has_committed_write: self.writes_committed > 0,
            ask_answered_in_task: self.ask_clarified_in_task || self.ask_nudged_since_last_db_step,
            unchanged_repeat_read_exhausted,
            epoch_relations_saturated,
            prior_read: match (self.prior_read, &self.last_read) {
                (PriorReadState::Unread, Some(snap)) => {
                    PriorReadState::Unread.record_read(snap.completeness)
                }
                (prior, _) => prior,
            },
        }
    }
}
