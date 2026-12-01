//! Execution budgets, cooperative cancellation handles, bounded read previews, and
//! lifetime-partitioned [`TaskEpistemicState`] types for [`super::LiveSqlSessionDriver`].

pub use super::super::observation::SqlExecutionLimitHit;
use super::super::observation::{ReadPurpose, TableName};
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
    pub db_version: u64,
    pub sql: Option<String>,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub referenced_tables: BTreeSet<String>,
    pub completeness: ReadCompleteness,
}

impl Default for ReadPreviewSnapshot {
    fn default() -> Self {
        Self {
            db_version: 0,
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
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SessionDbWriteLedger {
    pub session_writes_committed: u64,
    /// Observed direct and secondary mutation targets still awaiting a completed physical read.
    pub pending_write_verifications: Vec<TableName>,
}

impl SessionDbWriteLedger {
    #[must_use]
    pub const fn has_unverified_committed_write(&self) -> bool {
        !self.pending_write_verifications.is_empty()
    }

    pub fn record_committed_write(&mut self, targets: impl IntoIterator<Item = TableName>) {
        self.session_writes_committed += 1;
        for target in targets {
            if !self.pending_write_verifications.contains(&target) {
                self.pending_write_verifications.push(target);
            }
        }
    }

    pub fn discharge_verified_tables(&mut self, phys_keys: &BTreeSet<TableName>) {
        self.pending_write_verifications
            .retain(|target| !phys_keys.contains(target));
    }
}

/// A nudge lasts one database step; an answered clarification lasts the entire task.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TaskAskLatch {
    #[default]
    Open,
    NudgedUntilNextDbStep,
    ClarifiedFinal,
}

impl TaskAskLatch {
    #[must_use]
    pub const fn is_sealed_now(self) -> bool {
        !matches!(self, Self::Open)
    }

    pub fn on_db_step(&mut self) {
        if *self == Self::NudgedUntilNextDbStep {
            *self = Self::Open;
        }
    }

    pub fn record_nudge(&mut self) {
        if *self != Self::ClarifiedFinal {
            *self = Self::NudgedUntilNextDbStep;
        }
    }

    pub fn record_clarification(&mut self) {
        *self = Self::ClarifiedFinal;
    }
}

/// Read and rollback evidence for one database version within one task.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EpochObservationWindow {
    db_version: u64,
    seen_reads: BTreeMap<String, [u8; 32]>,
    rejected_writes: BTreeMap<String, crate::WriteRejection>,
    unchanged_repeat_read: bool,
    nonverify_reads: BTreeSet<String>,
}

impl EpochObservationWindow {
    pub(super) fn roll_to(&mut self, db_version: u64) {
        if self.db_version != db_version {
            *self = Self {
                db_version,
                ..Self::default()
            };
        }
    }

    fn at_version(&self, version: u64) -> Option<&Self> {
        (self.db_version == version).then_some(self)
    }

    pub(super) fn on_new_table_probed(&mut self) {
        self.rejected_writes.clear();
        self.nonverify_reads.clear();
    }

    pub(super) fn reset_read_saturation(&mut self) {
        self.unchanged_repeat_read = false;
        self.nonverify_reads.clear();
    }

    /// Invalidate even a value-idempotent commit; rejections survive only in the same epoch.
    pub(super) fn invalidate_after_committed_write(&mut self, new_db_version: u64) {
        self.roll_to(new_db_version);
        self.seen_reads.clear();
        self.reset_read_saturation();
    }

    /// Only complete reads enter history. Verification records the signature but is never a repeat.
    pub(super) fn record_read(
        &mut self,
        version: u64,
        sql: &str,
        purpose: ReadPurpose,
        signature: Option<[u8; 32]>,
    ) -> bool {
        self.roll_to(version);
        let trimmed = sql.trim().to_owned();
        self.unchanged_repeat_read = signature.is_some_and(|digest| {
            let previous = self.seen_reads.insert(trimmed.clone(), digest);
            if purpose == ReadPurpose::Verification {
                return false;
            }
            self.nonverify_reads.insert(trimmed);
            previous == Some(digest)
        });
        self.unchanged_repeat_read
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
    pub invalidated_read_version: Option<u64>,
    pub last_execution_limit_hit: Option<SqlExecutionLimitHit>,
    pub observations: EpochObservationWindow,
    pub ask_latch: TaskAskLatch,
    pub read_tables: BTreeSet<TableName>,
}

impl TaskEpistemicState {
    /// Latch a terminal operator `Veto` on `[MODE: WRITE]`, sealing `Write`, `Ask`, and `Result`.
    pub fn record_operator_veto(&mut self) {
        self.write_confirm = WriteConfirmState::OperatorVetoed;
    }

    pub fn record_rejected_write(&mut self, version: u64, sql: &str, reason: crate::WriteRejection) {
        let trimmed = sql.trim();
        if trimmed.is_empty() {
            return;
        }
        self.observations.roll_to(version);
        self.observations.rejected_writes.insert(trimmed.to_owned(), reason);
    }

    #[must_use]
    pub fn executed_reads_for_version(&self, version: u64) -> Vec<String> {
        self.observations
            .at_version(version)
            .map_or_else(Vec::new, |window| {
                window.seen_reads.keys().cloned().collect()
            })
    }

    #[must_use]
    pub fn rejected_writes_for_version(&self, version: u64) -> &BTreeMap<String, crate::WriteRejection> {
        static EMPTY: BTreeMap<String, crate::WriteRejection> = BTreeMap::new();
        self.observations.at_version(version).map_or(&EMPTY, |window| &window.rejected_writes)
    }

    pub(super) fn has_unverified_write(&self, ledger: &SessionDbWriteLedger) -> bool {
        self.committed_writes.iter().any(|receipt| receipt.mutated_tables.iter()
            .any(|target| ledger.pending_write_verifications.contains(target)))
    }

    /// True iff at least one `Mode::Read` (`SELECT`) succeeded or a `Mode::Write` committed in this task.
    #[must_use]
    pub const fn data_observed(&self) -> bool {
        self.db_reads_executed > 0 || self.writes_committed > 0
    }

    #[must_use]
    pub fn epistemic_phase(&self, probed_table_count: usize) -> EpistemicPhaseState {
        self.epistemic_phase_at_version(self.observations.db_version, probed_table_count)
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
        let window = self
            .observations
            .at_version(version.unwrap_or(self.observations.db_version));
        let threshold = 5.max(probed_table_count.saturating_add(2));
        EpistemicPhaseState {
            discovery,
            pending_write: self.pending_write,
            write_confirm: self.write_confirm,
            unverified_committed_write: self.has_unverified_write(write_ledger),
            has_committed_write: self.writes_committed > 0,
            ask_answered_in_task: self.ask_latch.is_sealed_now(),
            unchanged_repeat_read_exhausted: window.is_some_and(|obs| obs.unchanged_repeat_read),
            epoch_relations_saturated: window.is_some_and(|obs| obs.nonverify_reads.len() >= threshold),
            prior_read: match (self.prior_read, &self.last_read) {
                (_, Some(snap)) if version.is_some_and(|epoch| epoch != snap.db_version) => {
                    PriorReadState::Unread
                }
                (PriorReadState::Unread, Some(snap)) => {
                    PriorReadState::Unread.record_read(snap.completeness)
                }
                (prior, _) => prior,
            },
        }
    }
}
