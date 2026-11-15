//! Multi-database session driver (`LiveSqlSessionDriver`) powered by [`crate::SqlxMultiDbBackend`],
//! disjoint `Mode::Probe` (`SHOW TABLES;` / `DESCRIBE <table>;`) vs `Mode::Read` (`SELECT ...`) execution,
//! lifetime-partitioned [`TaskEpistemicState`], streaming query budgets, cooperative cancellation,
//! and SQL-level Steward `ASK` / physical `DENY` write governance.

mod ask_exec;
mod epoch_state;
mod probe_exec;
mod read_exec;
mod types;
mod write_exec;

use super::ask_protocol::CoroutineStepEffect;
use super::observation::{DriverObservation, TableName};
use crate::{DbAccessMode, DbTarget, SqlColumnRef, SqlDialectKind, SqlxMultiDbBackend};
use anyhow::{bail, Result};
use portia_core::relay::TypedTurnAction;
use portia_core::{GrammarCartridgeSpec, LegalModeSet, Mode, StewardAuthState};
use portia_runtime::{EpistemicDomainEnv, TurnStepDisposition};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub use types::{
    DatabaseSnapshot, DenialSource, DriverInterruptHandle, ReadPreviewSnapshot,
    SqlExecutionBudget, SqlExecutionLimitHit, TaskEpistemicState, TaskWriteHistory,
    DEFAULT_MAX_MATERIALIZED_BYTES, DEFAULT_MAX_MATERIALIZED_ROWS, DEFAULT_MAX_QUERY_ELAPSED,
};
use types::MAX_PREVIEW_READ_ROWS;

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
    pub(super) steward_policy_column_refs: Vec<SqlColumnRef>,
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
        Self::open_target(DbTarget::parse(&path.as_ref().to_string_lossy())?, max_write_rows, read_only)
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
            DbAccessMode::ReadOnly
        } else {
            DbAccessMode::ReadWrite { max_write_rows }
        };
        Self::from_backend(
            SqlxMultiDbBackend::open_target_with_access(target, access)?,
            max_write_rows,
        )
    }

    pub fn open_session(raw_db: &str, isolate_sqlite_copy: bool, access: DbAccessMode) -> Result<Self> {
        let max_write_rows = access.max_write_rows();
        Self::from_backend(SqlxMultiDbBackend::open_session(raw_db, isolate_sqlite_copy, access)?, max_write_rows)
    }

    pub fn open_in_memory(max_write_rows: usize) -> Result<Self> {
        Self::open_target(DbTarget::SqliteMemory, max_write_rows, false)
    }

    pub fn from_setup_sql(setup_sql: &str, max_write_rows: usize) -> Result<Self> {
        let backend = SqlxMultiDbBackend::open_target_with_access(
            DbTarget::SqliteMemory,
            DbAccessMode::ReadWrite { max_write_rows },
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
        let table_versions = backend
            .discover_schemas_metadata()?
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
            steward_policy_column_refs: Vec::new(),
            candidate_disambiguation_enabled: false,
            execution_budget: SqlExecutionBudget::default(),
            cancel_flag: None,
        })
    }

    #[must_use]
    pub const fn max_write_rows(&self) -> usize { self.backend.access_mode().max_write_rows() }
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
    pub const fn session_last_read(&self) -> Option<&ReadPreviewSnapshot> { self.session_last_read.as_ref() }
    #[must_use]
    pub fn with_execution_budget(mut self, budget: SqlExecutionBudget) -> Self {
        self.execution_budget = budget;
        self
    }
    pub fn set_execution_budget(&mut self, budget: SqlExecutionBudget) { self.execution_budget = budget; }
    #[must_use]
    pub const fn execution_budget(&self) -> SqlExecutionBudget { self.execution_budget }
    #[must_use]
    pub fn last_execution_limit_hit(&self) -> Option<&SqlExecutionLimitHit> {
        self.task.last_execution_limit_hit.as_ref()
    }
    pub fn set_cancel_flag(&mut self, cancel_flag: Option<Arc<AtomicBool>>) { self.cancel_flag = cancel_flag; }
    #[must_use]
    pub fn with_cancel_flag(mut self, cancel_flag: Option<Arc<AtomicBool>>) -> Self {
        self.cancel_flag = cancel_flag;
        self
    }
    pub fn interrupt_handle(&self) -> DriverInterruptHandle {
        self.oneshot_interrupt.store(false, Ordering::SeqCst);
        DriverInterruptHandle { armed: Arc::clone(&self.oneshot_interrupt) }
    }

    #[must_use]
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
        self.steward_policy_column_refs = self
            .steward_policy_columns
            .iter()
            .filter_map(|s| SqlColumnRef::parse_policy_column_spec(s))
            .collect();
    }

    #[must_use]
    pub fn steward_policy_columns(&self) -> &[String] { &self.steward_policy_columns }
    #[must_use]
    pub fn steward_policy_column_refs(&self) -> &[SqlColumnRef] { &self.steward_policy_column_refs }

    #[must_use]
    pub fn with_candidate_disambiguation(mut self, enabled: bool) -> Self {
        self.candidate_disambiguation_enabled = enabled;
        self
    }

    pub fn set_candidate_disambiguation(&mut self, enabled: bool) {
        self.candidate_disambiguation_enabled = enabled;
        if !enabled {
            if let Some(ref mut snap) = self.task.last_read { snap.candidate_choices.clear(); }
            if let Some(ref mut snap) = self.session_last_read { snap.candidate_choices.clear(); }
        }
    }

    #[must_use]
    pub const fn candidate_disambiguation_enabled(&self) -> bool { self.candidate_disambiguation_enabled }
    pub fn set_read_only(&mut self, read_only: bool) -> Result<()> { self.backend.set_read_only(read_only) }
    #[must_use]
    pub fn is_read_only(&self) -> bool { self.backend.is_read_only() }
    pub fn reset_epistemic_session(&mut self) { self.clear_session_candidate_rows(); }
    #[must_use]
    pub fn state_version(&self) -> u64 { self.db_version() }
    #[must_use]
    pub fn classify_step_effect(&self, mode: Mode, payload: &str) -> CoroutineStepEffect {
        self.classify_coroutine_step_effect(mode, payload)
    }
    #[must_use]
    pub fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition {
        self.classify_coroutine_step_effect(mode, payload).into()
    }
    pub fn execute_turn_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        self.execute_typed_action(action, ask_callback)
    }
    pub fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        self.execute_typed_action(action, ask_callback)
    }
    #[must_use]
    pub fn chitchat_ask_observation(&self, ui_turn_index: usize) -> DriverObservation {
        DriverObservation::ok_ask(
            format!("chitchat-{ui_turn_index:04}"),
            self.db_version(),
            BTreeMap::new(),
            Vec::new(),
            Vec::new(),
            0,
            None,
            None,
            self.steward_auth(),
        )
        .with_chat_continuation(true)
    }
}

impl EpistemicDomainEnv for LiveSqlSessionDriver {
    type Observation = DriverObservation;

    fn begin_new_task(&mut self) { Self::begin_new_task(self); }
    fn reset_epistemic_session(&mut self) { Self::reset_epistemic_session(self); }
    fn state_version(&self) -> u64 { Self::state_version(self) }
    fn steward_auth(&self) -> StewardAuthState { Self::steward_auth(self) }
    fn legal_modes(&self) -> Result<LegalModeSet> { Self::legal_modes(self) }
    fn payload_grammar_spec(&self, mode: Mode) -> Result<GrammarCartridgeSpec> { Self::payload_grammar_spec(self, mode) }
    fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition {
        Self::classify_step_disposition(self, mode, payload)
    }
    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        Self::execute_action(self, action, ask_callback)
    }
    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> DriverObservation {
        Self::chitchat_ask_observation(self, ui_turn_index)
    }
}
