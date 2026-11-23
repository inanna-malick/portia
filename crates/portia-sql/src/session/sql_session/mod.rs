//! Multi-database session driver (`LiveSqlSessionDriver`) powered by [`crate::SqlxMultiDbBackend`],
//! disjoint `Mode::Probe` (`SHOW TABLES;` / `DESCRIBE <table>;`) vs `Mode::Read` (`SELECT ...`) execution,
//! lifetime-partitioned [`TaskEpistemicState`], streaming query budgets, cooperative cancellation,
//! and out-of-context `[MODE: WRITE]` operator confirmation (`Approve | Veto | Revise(note)` + `yolo`).

mod ask_exec;
mod epoch_state;
mod probe_exec;
mod read_exec;
mod types;
mod write_exec;

use super::ask_protocol::{AskUserReply, CoroutineStepEffect};
use super::observation::{DriverObservation, TableName};
use crate::{DbAccessMode, DbTarget, SqlDialectKind, SqlxMultiDbBackend};
use anyhow::{bail, Result};
use portia_core::relay::TypedTurnAction;
use portia_core::{GrammarCartridgeSpec, LegalModeSet, Mode, WriteConfirmState};
use portia_runtime::{EpistemicDomainEnv, TurnStepDisposition};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub use types::{
    DatabaseSnapshot, DriverInterruptHandle, ReadPreviewSnapshot, SqlExecutionBudget,
    SqlExecutionLimitHit, TaskEpistemicState,  DEFAULT_MAX_MATERIALIZED_BYTES,
    DEFAULT_MAX_MATERIALIZED_ROWS, DEFAULT_MAX_QUERY_ELAPSED,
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
    pub(super) yolo: bool,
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
        Self::open_target(
            DbTarget::parse(&path.as_ref().to_string_lossy())?,
            max_write_rows,
            read_only,
        )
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

    pub fn open_session(
        raw_db: &str,
        isolate_sqlite_copy: bool,
        access: DbAccessMode,
    ) -> Result<Self> {
        let max_write_rows = access.max_write_rows();
        Self::from_backend(
            SqlxMultiDbBackend::open_session(raw_db, isolate_sqlite_copy, access)?,
            max_write_rows,
        )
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
            yolo: false,
            execution_budget: SqlExecutionBudget::default(),
            cancel_flag: None,
        })
    }

    /// Enable or disable non-interactive `--yolo` auto-execution on `[MODE: WRITE]`.
    #[must_use]
    pub const fn with_yolo(mut self, yolo: bool) -> Self {
        self.yolo = yolo;
        self
    }

    pub fn set_yolo(&mut self, yolo: bool) {
        self.yolo = yolo;
    }

    #[must_use]
    pub const fn is_yolo(&self) -> bool {
        self.yolo
    }

    #[must_use]
    pub const fn max_write_rows(&self) -> usize {
        self.backend.access_mode().max_write_rows()
    }

    pub fn set_max_write_rows(&mut self, max_write_rows: usize) -> Result<()> {
        self.backend.set_max_write_rows(max_write_rows)
    }

    #[must_use]
    pub const fn backend(&self) -> &SqlxMultiDbBackend {
        &self.backend
    }

    #[must_use]
    pub const fn dialect(&self) -> SqlDialectKind {
        self.backend.dialect()
    }

    #[must_use]
    pub const fn target(&self) -> &DbTarget {
        self.backend.target()
    }

    #[must_use]
    pub const fn task(&self) -> &TaskEpistemicState {
        &self.task
    }

    #[must_use]
    pub const fn session_last_read(&self) -> Option<&ReadPreviewSnapshot> {
        self.session_last_read.as_ref()
    }

    #[must_use]
    pub const fn with_execution_budget(mut self, budget: SqlExecutionBudget) -> Self {
        self.execution_budget = budget;
        self
    }

    pub fn set_execution_budget(&mut self, budget: SqlExecutionBudget) {
        self.execution_budget = budget;
    }

    #[must_use]
    pub const fn execution_budget(&self) -> SqlExecutionBudget {
        self.execution_budget
    }

    #[must_use]
    pub fn last_execution_limit_hit(&self) -> Option<&SqlExecutionLimitHit> {
        self.task.last_execution_limit_hit.as_ref()
    }

    pub fn set_cancel_flag(&mut self, cancel_flag: Option<Arc<AtomicBool>>) {
        self.cancel_flag = cancel_flag;
    }

    #[must_use]
    pub fn with_cancel_flag(mut self, cancel_flag: Option<Arc<AtomicBool>>) -> Self {
        self.cancel_flag = cancel_flag;
        self
    }

    pub fn interrupt_handle(&self) -> DriverInterruptHandle {
        self.oneshot_interrupt.store(false, Ordering::SeqCst);
        DriverInterruptHandle {
            armed: Arc::clone(&self.oneshot_interrupt),
        }
    }

    pub fn set_read_only(&mut self, read_only: bool) -> Result<()> {
        self.backend.set_read_only(read_only)
    }

    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.backend.is_read_only()
    }

    pub fn reset_epistemic_session(&mut self) {
        self.clear_session_candidate_rows();
    }

    #[must_use]
    pub fn state_version(&self) -> u64 {
        self.db_version()
    }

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
        ask_callback: &mut dyn FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> DriverObservation {
        self.execute_typed_action(action, ask_callback)
    }

    pub fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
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
            Some(AskUserReply::YieldedToUser),
            self.write_confirm_state(),
        )
        .with_chat_continuation(true)
    }
}

impl EpistemicDomainEnv for LiveSqlSessionDriver {
    type Observation = DriverObservation;
    type Error = anyhow::Error;

    fn begin_new_task(&mut self) {
        Self::begin_new_task(self);
    }

    fn reset_epistemic_session(&mut self) {
        Self::reset_epistemic_session(self);
    }

    fn state_version(&self) -> u64 {
        Self::state_version(self)
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        Self::write_confirm_state(self)
    }

    fn legal_modes(&self) -> Result<LegalModeSet> {
        Self::legal_modes(self)
    }

    fn payload_grammar_spec(&self, mode: Mode) -> Result<GrammarCartridgeSpec> {
        Self::payload_grammar_spec(self, mode)
    }

    fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition {
        Self::classify_step_disposition(self, mode, payload)
    }

    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(
            &str,
        ) -> std::result::Result<
            portia_core::SessionInterruptReply,
            portia_runtime::BoxedEnvError,
        >,
    ) -> DriverObservation {
        Self::execute_action(self, action, &mut |q| {
            ask_callback(q).map_err(anyhow::Error::from_boxed)
        })
    }

    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> DriverObservation {
        Self::chitchat_ask_observation(self, ui_turn_index)
    }
}
