//! Multi-database session driver (`LiveSqlSessionDriver`) powered by [`portia_sql::SqlxMultiDbBackend`],
//! disjoint `Mode::Probe` (`SHOW TABLES;` / `DESCRIBE <table>;`) vs `Mode::Read` (`SELECT ...`) execution,
//! lifetime-partitioned [`TaskEpistemicState`], streaming query budgets, cooperative cancellation,
//! and SQL-level Steward `ASK` / physical `DENY` write governance.

mod epoch_state;
mod probe_read;
mod write_exec;

use super::ask_protocol::CoroutineStepEffect;
pub use super::observation::SqlExecutionLimitHit;
use super::observation::{DriverObservation, EpistemicDomainEnv, TableName};
use anyhow::{bail, Result};
use portia_core::relay::TypedTurnAction;
use portia_core::{LegalModeSet, Mode, StewardAuthState};
pub use portia_sql::engine::DatabaseSnapshot;
use portia_sql::{
    DbTarget, SqlDialectKind, SqlQueryBudget, SqlStreamLimitHit, SqlxMultiDbBackend,
};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Default maximum rows materialized in Rust memory during a single `Mode::Read`.
pub const DEFAULT_MAX_MATERIALIZED_ROWS: usize = 10_000;
/// Default maximum in-memory cell byte budget (`16 MiB`) during a single `Mode::Read`.
pub const DEFAULT_MAX_MATERIALIZED_BYTES: usize = 16 * 1024 * 1024;
/// Default wall-clock execution budget (`10s`) for a single streaming `Mode::Read`.
pub const DEFAULT_MAX_QUERY_ELAPSED: Duration = Duration::from_secs(10);

/// Streaming SQL execution resource budget enforced inside [`LiveSqlSessionDriver`].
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
            SqlStreamLimitHit::MaxBytes { limit_bytes, materialized_bytes } => {
                Self::MaxBytes { limit_bytes, materialized_bytes }
            }
            SqlStreamLimitHit::MaxElapsed { limit_ms, elapsed_ms } => {
                Self::MaxElapsed { limit_ms, elapsed_ms }
            }
        }
    }
}

/// Thread-safe handle (`Send + Sync`) to interrupt an active query or write on [`LiveSqlSessionDriver`].
#[derive(Debug, Clone)]
pub struct DriverInterruptHandle {
    armed: Arc<AtomicBool>,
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

/// Lifetime-partitioned per-task epistemic state reset atomically by [`LiveSqlSessionDriver::begin_new_task`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskEpistemicState {
    pub writes: TaskWriteHistory,
    pub db_reads_executed: u64,
    pub steward_auth: StewardAuthState,
    pub last_read: Option<ReadPreviewSnapshot>,
    pub last_execution_limit_hit: Option<SqlExecutionLimitHit>,
    pub pending_verification_tables: BTreeSet<TableName>,
}

/// Schema-agnostic multi-database session driver (`SQLite` + `PostgreSQL` + `MySQL`).
pub struct LiveSqlSessionDriver {
    pub(super) backend: SqlxMultiDbBackend,
    pub(super) oneshot_interrupt: Arc<AtomicBool>,
    pub(super) db_version: u64,
    pub(super) last_sqlite_data_version: i64,
    pub(super) event_counter: u64,
    pub(super) table_versions: BTreeMap<TableName, u64>,
    pub(super) task: TaskEpistemicState,
    pub(super) catalog_discovered: bool,
    pub(super) probed_table_names: BTreeSet<TableName>,
    pub(super) session_last_read: Option<ReadPreviewSnapshot>,
    pub(super) steward_policy_columns: Vec<String>,
    pub(super) candidate_disambiguation_enabled: bool,
    pub(super) execution_budget: SqlExecutionBudget,
    pub(super) cancel_flag: Option<Arc<AtomicBool>>,
}

impl LiveSqlSessionDriver {
    pub fn open(path: impl AsRef<Path>, max_write_rows: usize) -> Result<Self> {
        Self::open_with_mode(path, max_write_rows, false)
    }

    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_mode(path, 0, true)
    }

    pub fn open_with_mode(
        path: impl AsRef<Path>,
        max_write_rows: usize,
        read_only: bool,
    ) -> Result<Self> {
        let target = DbTarget::parse(&path.as_ref().to_string_lossy())?;
        Self::open_target(target, max_write_rows, read_only)
    }

    pub fn open_target(target: DbTarget, max_write_rows: usize, read_only: bool) -> Result<Self> {
        if let DbTarget::SqliteFile(ref p) = target {
            if !p.exists() {
                bail!("SQLite database file not found: {:?}", p);
            }
            if !p.is_file() {
                bail!("SQLite database path is not a regular file: {:?}", p);
            }
        }
        let access = if read_only {
            portia_sql::DbAccessMode::ReadOnly
        } else {
            portia_sql::DbAccessMode::ReadWrite { max_write_rows }
        };
        Self::from_backend(
            SqlxMultiDbBackend::open_target_with_access(target, access)?,
            max_write_rows,
        )
    }

    pub fn open_session(
        raw_db: &str,
        isolate_sqlite_copy: bool,
        access: portia_sql::DbAccessMode,
    ) -> Result<Self> {
        let max_write_rows = access.max_write_rows();
        let backend = SqlxMultiDbBackend::open_session(raw_db, isolate_sqlite_copy, access)?;
        Self::from_backend(backend, max_write_rows)
    }

    pub fn open_in_memory(max_write_rows: usize) -> Result<Self> {
        Self::open_target(DbTarget::SqliteMemory, max_write_rows, false)
    }

    pub fn from_setup_sql(setup_sql: &str, max_write_rows: usize) -> Result<Self> {
        let backend = SqlxMultiDbBackend::open_target_with_access(
            DbTarget::SqliteMemory,
            portia_sql::DbAccessMode::ReadWrite { max_write_rows },
        )?;
        if !setup_sql.trim().is_empty() {
            backend.execute_raw_setup(setup_sql)?;
        }
        Self::from_backend(backend, max_write_rows)
    }

    pub fn from_backend(mut backend: SqlxMultiDbBackend, max_write_rows: usize) -> Result<Self> {
        if !backend.opened_read_only() {
            backend.set_max_write_rows(max_write_rows)?;
        }
        let dialect = backend.dialect();
        let schemas = backend.discover_schemas_metadata()?;
        let table_versions = schemas
            .into_iter()
            .map(|sc| (TableName::for_dialect(sc.table_name, dialect), 0))
            .collect();
        let last_sqlite_data_version = backend.sqlite_data_version().unwrap_or(0);
        Ok(Self {
            backend,
            oneshot_interrupt: Arc::new(AtomicBool::new(false)),
            db_version: 0,
            last_sqlite_data_version,
            event_counter: 0,
            table_versions,
            task: TaskEpistemicState::default(),
            catalog_discovered: false,
            probed_table_names: BTreeSet::new(),
            session_last_read: None,
            steward_policy_columns: Vec::new(),
            candidate_disambiguation_enabled: false,
            execution_budget: SqlExecutionBudget::default(),
            cancel_flag: None,
        })
    }

    #[must_use]
    pub const fn max_write_rows(&self) -> usize {
        self.backend.access_mode().max_write_rows()
    }

    pub fn set_max_write_rows(&mut self, max_write_rows: usize) -> Result<()> {
        self.backend.set_max_write_rows(max_write_rows)
    }

    #[must_use]
    pub const fn backend(&self) -> &SqlxMultiDbBackend { &self.backend }
    #[must_use]
    pub const fn dialect(&self) -> SqlDialectKind { self.backend.dialect() }
    #[must_use]
    pub const fn target(&self) -> &DbTarget { self.backend.target() }
    #[must_use]
    pub const fn task(&self) -> &TaskEpistemicState { &self.task }
    #[must_use]
    pub const fn session_last_read(&self) -> Option<&ReadPreviewSnapshot> {
        self.session_last_read.as_ref()
    }

    pub fn with_execution_budget(mut self, budget: SqlExecutionBudget) -> Self {
        self.execution_budget = budget;
        self
    }

    pub fn set_execution_budget(&mut self, budget: SqlExecutionBudget) {
        self.execution_budget = budget;
    }

    pub fn execution_budget(&self) -> SqlExecutionBudget {
        self.execution_budget
    }

    pub fn last_execution_limit_hit(&self) -> Option<&SqlExecutionLimitHit> {
        self.task.last_execution_limit_hit.as_ref()
    }

    pub fn set_cancel_flag(&mut self, cancel_flag: Option<Arc<AtomicBool>>) {
        self.cancel_flag = cancel_flag;
    }

    pub fn with_cancel_flag(mut self, cancel_flag: Option<Arc<AtomicBool>>) -> Self {
        self.cancel_flag = cancel_flag;
        self
    }

    pub fn interrupt_handle(&self) -> DriverInterruptHandle {
        self.oneshot_interrupt.store(false, Ordering::SeqCst);
        DriverInterruptHandle { armed: Arc::clone(&self.oneshot_interrupt) }
    }

    pub fn with_steward_policy_columns<I, S>(mut self, columns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.set_steward_policy_columns(columns);
        self
    }

    pub fn set_steward_policy_columns<I, S>(&mut self, columns: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.steward_policy_columns = columns
            .into_iter()
            .map(|s| s.into().trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }

    pub fn steward_policy_columns(&self) -> &[String] {
        &self.steward_policy_columns
    }

    pub fn with_candidate_disambiguation(mut self, enabled: bool) -> Self {
        self.candidate_disambiguation_enabled = enabled;
        self
    }

    pub fn set_candidate_disambiguation(&mut self, enabled: bool) {
        self.candidate_disambiguation_enabled = enabled;
        if !enabled {
            if let Some(ref mut snap) = self.task.last_read {
                snap.candidate_choices.clear();
            }
            if let Some(ref mut snap) = self.session_last_read {
                snap.candidate_choices.clear();
            }
        }
    }

    pub fn candidate_disambiguation_enabled(&self) -> bool {
        self.candidate_disambiguation_enabled
    }

    pub fn set_read_only(&mut self, read_only: bool) -> Result<()> {
        self.backend.set_read_only(read_only)
    }

    pub fn is_read_only(&self) -> bool {
        self.backend.is_read_only()
    }
}

impl EpistemicDomainEnv for LiveSqlSessionDriver {
    fn begin_new_task(&mut self) {
        LiveSqlSessionDriver::begin_new_task(self);
    }
    fn reset_epistemic_session(&mut self) {
        self.clear_session_candidate_rows();
    }
    fn state_version(&self) -> u64 {
        self.db_version()
    }
    fn steward_auth(&self) -> StewardAuthState {
        LiveSqlSessionDriver::steward_auth(self)
    }
    fn legal_modes(&self) -> Result<LegalModeSet> {
        LiveSqlSessionDriver::legal_modes(self)
    }
    fn payload_grammar_spec(&self, mode: Mode) -> Result<portia_core::GrammarCartridgeSpec> {
        LiveSqlSessionDriver::payload_grammar_spec(self, mode)
    }
    fn classify_step_effect(&self, mode: Mode, payload: &str) -> CoroutineStepEffect {
        self.classify_coroutine_step_effect(mode, payload)
    }
    fn execute_turn_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        self.execute_typed_action(action, ask_callback)
    }
    fn on_tui_session_open(&self, tui: &mut crate::tui::TwoPaneTuiState) {
        tui.steward_policy_columns = self.steward_policy_columns.clone();
        tui.candidate_disambiguation_enabled = self.candidate_disambiguation_enabled;
        if tui.session_preview_rows.is_empty() && !self.session_last_read_rows().is_empty() {
            tui.session_preview_rows = self.session_last_read_rows().to_vec();
        }
    }
    fn on_tui_turn_completed(
        &self,
        mode: Mode,
        obs: &DriverObservation,
        tui: &mut crate::tui::TwoPaneTuiState,
    ) {
        if mode == Mode::Read && obs.ok && !obs.rows.is_empty() {
            tui.session_preview_rows = self.session_last_read_rows().to_vec();
        }
        if mode == Mode::Write && obs.ok && obs.rows_affected > 0 {
            if let Ok(fresh_tables) = self.inspect_schema() {
                tui.tables = fresh_tables;
            }
        }
    }
}
