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
use portia_core::{
    GrammarCartridgeSpec, LegalModeSet, Mode, SessionWritePolicy,
    WriteConfirmState,
};
use portia_runtime::{EpistemicDomainEnv, TurnStepDisposition};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub use types::{
    DatabaseSnapshot, DriverInterruptHandle, EpochObservationWindow, ReadPreviewSnapshot, SessionDbWriteLedger,
    SqlExecutionBudget, SqlExecutionLimitHit, TaskAskLatch, TaskEpistemicState, DEFAULT_MAX_MATERIALIZED_BYTES,
    DEFAULT_MAX_MATERIALIZED_ROWS, DEFAULT_MAX_QUERY_ELAPSED,
};
use epoch_state::CachedCatalogMetadata;
use crate::backend::SqlCancellation;

pub(super) struct OperationCancellation {
    oneshot: Arc<AtomicBool>,
    external: Option<Arc<AtomicBool>>,
}

impl SqlCancellation for OperationCancellation {
    fn is_cancelled(&self) -> bool {
        self.oneshot.is_cancelled() || self.external.as_deref().is_some_and(SqlCancellation::is_cancelled)
    }
}

impl Drop for OperationCancellation {
    fn drop(&mut self) {
        self.oneshot.store(false, Ordering::Release);
    }
}

#[test]
fn interrupt_during_final_stream_poll_cancels_eof_and_truncated_read() {
    use crate::backend::{collect_bounded_stream, ReadonlyQueryError, SqlQueryBudget};
    use std::task::Poll;

    let mut driver = LiveSqlSessionDriver::from_setup_sql("SELECT 1;").unwrap();
    let external = Arc::new(AtomicBool::new(false));
    driver.set_cancel_flag(Some(Arc::clone(&external)));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    for eof in [true, false] {
        let interrupt = driver.interrupt_handle();
        let mut polls = 0;
        let stream = futures::stream::poll_fn(|cx| {
            polls += 1;
            match polls {
                1 => Poll::Ready(Some(Ok(()))),
                2 => {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
                3 => {
                    interrupt.interrupt();
                    Poll::Ready((!eof).then_some(Ok(())))
                }
                _ => panic!("unexpected extra stream poll"),
            }
        });
        let budget = SqlQueryBudget {
            max_materialized_rows: 1,
            ..Default::default()
        };
        let result = runtime.block_on(collect_bounded_stream(
            vec!["id".into()],
            stream,
            budget,
            Some(&driver.operation_cancellation()),
            None,
            |_| false,
            |()| Ok((vec![serde_json::json!(1)], 1)),
        ));
        assert!(matches!(result, Err(ReadonlyQueryError::QueryCancelled)));
        assert_eq!(polls, 3);
        assert!(!external.load(Ordering::Acquire));
    }
}

/// Schema-agnostic multi-database session driver (`SQLite` + `PostgreSQL` + `MySQL`).
pub struct LiveSqlSessionDriver {
    caller: portia_core::InteractionChannel,
    last_disclosed_access: Option<portia_core::SessionAccessMode>,
    pub(super) backend: SqlxMultiDbBackend,
    pub(super) oneshot_interrupt: Arc<AtomicBool>,
    pub(super) db_version: u64,
    pub(super) last_sqlite_data_version: crate::backend::SqliteEpochProbe,
    pub(super) file_epochs_since_data_probe: u64,
    pub(super) last_sqlite_file_change_counter: Option<u32>,
    pub(super) event_counter: u64,
    pub(super) table_versions: BTreeMap<TableName, u64>,
    pub(super) task: TaskEpistemicState,
    pub(super) write_ledger: SessionDbWriteLedger,
    pub(super) catalog_discovered: bool,
    pub(super) catalog_page_blocked_by_budget: bool,
    pub(super) surfaced_table_names: BTreeSet<TableName>,
    /// The last complete DESCRIBE (or explicit schema preload) for each disclosed relation.
    pub(super) disclosed_schemas: BTreeMap<TableName, crate::schema::TableSchema>,
    pub(super) session_last_read: Option<ReadPreviewSnapshot>,
    catalog_metadata_cache: Mutex<Option<CachedCatalogMetadata>>,
    pub(super) write_policy: SessionWritePolicy,
    pub(super) configured_writable_policy: Option<SessionWritePolicy>,
    pub(super) read_grammar_tier: crate::ReadGrammarTier,
    pub(super) execution_budget: SqlExecutionBudget,
    pub(super) cancel_flag: Option<Arc<AtomicBool>>,
}

fn db_access_for_policy(policy: SessionWritePolicy) -> DbAccessMode {
    match policy {
        SessionWritePolicy::ReadOnly => DbAccessMode::ReadOnly,
        SessionWritePolicy::ConfirmWrites | SessionWritePolicy::YoloWrites => DbAccessMode::ReadWrite,
    }
}

impl LiveSqlSessionDriver {
    pub fn set_interaction_channel(&mut self, caller: portia_core::InteractionChannel) {
        self.caller = caller;
    }

    pub fn set_previous_task_access(&mut self, access: Option<portia_core::SessionAccessMode>) {
        self.last_disclosed_access = access;
    }

    #[must_use]
    pub fn session_socket(&self) -> portia_core::SqlSessionSocket {
        use portia_core::SessionAccessMode::{ReadOnly, ReadWrite};
        portia_core::SqlSessionSocket {
            dialect: self.dialect(),
            access: if self.backend.is_read_only() {
                ReadOnly
            } else {
                ReadWrite
            },
            caller: self.caller,
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_policy(path, SessionWritePolicy::ConfirmWrites)
    }

    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_policy(path, SessionWritePolicy::ReadOnly)
    }

    pub fn open_with_policy(path: impl AsRef<Path>, policy: SessionWritePolicy) -> Result<Self> {
        Self::open_target_with_policy(DbTarget::parse(&path.as_ref().to_string_lossy())?, policy)
    }

    pub fn open_with_mode(
        path: impl AsRef<Path>,
        read_only: bool,
    ) -> Result<Self> {
        let policy = if read_only {
            SessionWritePolicy::ReadOnly
        } else {
            SessionWritePolicy::ConfirmWrites
        };
        Self::open_with_policy(path, policy)
    }

    pub fn open_target(target: DbTarget, read_only: bool) -> Result<Self> {
        let policy = if read_only {
            SessionWritePolicy::ReadOnly
        } else {
            SessionWritePolicy::ConfirmWrites
        };
        Self::open_target_with_policy(target, policy)
    }

    pub fn open_target_with_policy(target: DbTarget, policy: SessionWritePolicy) -> Result<Self> {
        if let DbTarget::SqliteFile(ref p) = target {
            if !p.exists() {
                bail!("SQLite database file not found: {:?}", p);
            }
            if !p.is_file() {
                bail!("SQLite database path is not a regular file: {:?}", p);
            }
        }
        let access = db_access_for_policy(policy);
        Self::from_backend_with_policy(
            SqlxMultiDbBackend::open_target_with_access(target, access)?,
            policy,
        )
    }

    pub fn open_session_with_policy(
        raw_db: &str,
        isolate_sqlite_copy: bool,
        policy: SessionWritePolicy,
    ) -> Result<Self> {
        let access = db_access_for_policy(policy);
        Self::from_backend_with_policy(
            SqlxMultiDbBackend::open_session(raw_db, isolate_sqlite_copy, access)?,
            policy,
        )
    }

    pub fn open_session(
        raw_db: &str,
        isolate_sqlite_copy: bool,
        access: DbAccessMode,
    ) -> Result<Self> {
        let policy = match access {
            DbAccessMode::ReadOnly => SessionWritePolicy::ReadOnly,
            DbAccessMode::ReadWrite => SessionWritePolicy::ConfirmWrites,
        };
        Self::open_session_with_policy(raw_db, isolate_sqlite_copy, policy)
    }

    pub fn open_in_memory() -> Result<Self> {
        Self::open_target_with_policy(DbTarget::SqliteMemory, SessionWritePolicy::ConfirmWrites)
    }

    pub fn from_setup_sql(setup_sql: &str) -> Result<Self> {
        Self::from_setup_sql_with_policy(setup_sql, SessionWritePolicy::ConfirmWrites)
    }

    pub fn from_setup_sql_with_policy(
        setup_sql: &str,
        policy: SessionWritePolicy,
    ) -> Result<Self> {
        let backend = SqlxMultiDbBackend::open_target_with_access(
            DbTarget::SqliteMemory,
            DbAccessMode::ReadWrite,
        )?;
        if !setup_sql.trim().is_empty() {
            backend.execute_raw_setup(setup_sql)?;
        }
        Self::from_backend_with_policy(backend, policy)
    }

    pub fn from_backend(backend: SqlxMultiDbBackend) -> Result<Self> {
        let policy = if backend.opened_read_only() {
            SessionWritePolicy::ReadOnly
        } else {
            SessionWritePolicy::ConfirmWrites
        };
        Self::from_backend_with_policy(backend, policy)
    }

    pub fn from_backend_with_policy(
        mut backend: SqlxMultiDbBackend,
        policy: SessionWritePolicy,
    ) -> Result<Self> {
        let configured_writable_policy = match policy {
            SessionWritePolicy::ReadOnly => {
                if !backend.is_read_only() {
                    backend.set_read_only(true)?;
                }
                None
            }
            SessionWritePolicy::ConfirmWrites | SessionWritePolicy::YoloWrites => {
                if backend.opened_read_only() {
                    bail!("ReadOnlyBackend: cannot apply writable SessionWritePolicy to a handle opened read-only");
                }
                if backend.is_read_only() {
                    backend.set_read_only(false)?;
                }
                Some(policy)
            }
        };
        let dialect = backend.dialect();
        let initial_schemas = backend.discover_schemas_metadata()?;
        let table_versions = initial_schemas
            .iter()
            .map(|sc| (TableName::for_dialect(sc.table_name.clone(), dialect), 0))
            .collect();
        let last_sqlite_data_version = backend.sqlite_data_version();
        let last_sqlite_file_change_counter = backend.sqlite_file_change_counter();
        let initial_cache = CachedCatalogMetadata {
            db_version: 0,
            schema_version: backend.sqlite_schema_version(),
            schemas: initial_schemas,
        };
        Ok(Self {
            backend,
            caller: Default::default(),
            last_disclosed_access: None,
            oneshot_interrupt: Arc::new(AtomicBool::new(false)),
            db_version: 0,
            last_sqlite_data_version,
            file_epochs_since_data_probe: 0,
            last_sqlite_file_change_counter,
            event_counter: 0,
            table_versions,
            task: TaskEpistemicState::default(),
            write_ledger: SessionDbWriteLedger::default(),
            catalog_discovered: false,
            catalog_page_blocked_by_budget: false,
            surfaced_table_names: BTreeSet::new(),
            disclosed_schemas: BTreeMap::new(),
            session_last_read: None,
            catalog_metadata_cache: Mutex::new(Some(initial_cache)),
            write_policy: policy,
            configured_writable_policy,
            read_grammar_tier: crate::ReadGrammarTier::StrictContextFree,
            execution_budget: SqlExecutionBudget::default(),
            cancel_flag: None,
        })
    }

    #[must_use]
    pub const fn read_grammar_tier(&self) -> crate::ReadGrammarTier {
        self.read_grammar_tier
    }

    pub fn set_read_grammar_tier(&mut self, tier: crate::ReadGrammarTier) {
        self.read_grammar_tier = tier;
    }

    #[must_use]
    pub fn with_read_grammar_tier(mut self, tier: crate::ReadGrammarTier) -> Self {
        self.read_grammar_tier = tier;
        self
    }

    /// Select the scale-appropriate [`crate::ReadGrammarTier`] (`AnalyticalWithCteAndAliases` on
    /// `4B`+ trunks across SQLite, PostgreSQL, and MySQL; `StrictContextFree` on `0.6B–2B`).
    pub fn configure_for_model(&mut self, model_id: &str) {
        self.read_grammar_tier = crate::ReadGrammarTier::for_model_label(model_id);
    }

    /// Apply a validated [`SessionWritePolicy`] (`ReadOnly | ConfirmWrites | YoloWrites`),
    /// rejecting writable policies on handles originally opened read-only.
    pub fn with_write_policy(mut self, policy: SessionWritePolicy) -> Result<Self> {
        self.set_write_policy(policy)?;
        Ok(self)
    }

    pub fn set_write_policy(&mut self, policy: SessionWritePolicy) -> Result<()> {
        match policy {
            SessionWritePolicy::ReadOnly => {
                self.backend.set_read_only(true)?;
                self.write_policy = SessionWritePolicy::ReadOnly;
                Ok(())
            }
            SessionWritePolicy::ConfirmWrites | SessionWritePolicy::YoloWrites => {
                if self.configured_writable_policy.is_none() {
                    bail!("ReadOnlySession: cannot escalate a session opened with SessionWritePolicy::ReadOnly to a writable policy");
                }
                self.backend.set_read_only(false)?;
                self.write_policy = policy;
                self.configured_writable_policy = Some(policy);
                Ok(())
            }
        }
    }

    #[must_use]
    pub const fn write_policy(&self) -> SessionWritePolicy {
        self.write_policy
    }

    #[must_use]
    pub const fn is_yolo(&self) -> bool {
        self.write_policy.is_yolo()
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
    pub const fn write_ledger(&self) -> &SessionDbWriteLedger {
        &self.write_ledger
    }

    /// Restore the session obligations paired with this newly opened database snapshot.
    pub fn restore_write_ledger(&mut self, ledger: SessionDbWriteLedger) -> Result<()> {
        anyhow::ensure!(self.write_ledger == SessionDbWriteLedger::default(),
            "cannot overwrite a live write ledger");
        self.write_ledger = ledger;
        Ok(())
    }

    #[must_use]
    pub const fn session_writes_committed(&self) -> u64 {
        self.write_ledger.session_writes_committed
    }

    #[must_use]
    pub fn has_unverified_writes(&self) -> bool {
        self.write_ledger.has_unverified_committed_write()
    }

    #[must_use]
    pub fn session_last_read(&self) -> Option<&ReadPreviewSnapshot> {
        self.session_last_read
            .as_ref()
            .filter(|snapshot| Some(snapshot.db_version) == self.read_cursor_epoch())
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
        DriverInterruptHandle {
            armed: Arc::clone(&self.oneshot_interrupt),
        }
    }

    pub(super) fn operation_cancellation(&self) -> OperationCancellation {
        OperationCancellation { oneshot: Arc::clone(&self.oneshot_interrupt), external: self.cancel_flag.clone() }
    }

    pub fn set_read_only(&mut self, read_only: bool) -> Result<()> {
        if read_only {
            self.set_write_policy(SessionWritePolicy::ReadOnly)
        } else {
            let Some(writable) = self.configured_writable_policy else {
                bail!("ReadOnlySession: cannot clear read_only on a session opened with SessionWritePolicy::ReadOnly");
            };
            self.set_write_policy(writable)
        }
    }

    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.write_policy.is_read_only()
    }

    pub fn reset_epistemic_session(&mut self) {
        self.clear_session_candidate_rows();
        self.write_ledger = SessionDbWriteLedger::default();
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
            AskUserReply::YieldedToUser,
            self.write_confirm_state(),
        )
    }
}

impl EpistemicDomainEnv for LiveSqlSessionDriver {
    fn sql_session_socket(&self) -> Option<portia_core::SqlSessionSocket> {
        Some(self.session_socket())
    }
    fn last_disclosed_access(&self) -> Option<portia_core::SessionAccessMode> {
        self.last_disclosed_access
    }
    fn record_disclosed_access(&mut self, access: portia_core::SessionAccessMode) {
        self.set_previous_task_access(Some(access));
    }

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

    fn prepare_turn_legal_grammars(
        &self,
    ) -> std::result::Result<
        (LegalModeSet, BTreeMap<Mode, GrammarCartridgeSpec>),
        portia_runtime::BoxedEnvError,
    > {
        self.prepare_all_legal_mode_grammars().map_err(Into::into)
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
