//! Multi-database session driver (`LiveSqlSessionDriver`) powered by [`portia_sql::SqlxMultiDbBackend`],
//! disjoint `Mode::Probe` (`SHOW TABLES;` / `DESCRIBE <table>;`) vs `Mode::Read` (`SELECT ...`) execution,
//! lifetime-partitioned [`TaskEpistemicState`], streaming query budgets, cooperative cancellation,
//! and SQL-level Steward `ASK` / physical `DENY` write governance.

use super::ask_protocol::{
    classify_ask_prompt_kind, parse_ask_user_reply_for_kind, resolve_ask_interaction_mode,
    resolve_clarification_steward_ask_from_rows_with_columns, row_has_steward_ask_policy_in_columns,
    row_has_steward_deny_policy_in_columns, steward_column_matches, summarize_candidate_row_choice,
    AskDecision, AskInteractionMode, AskObservationState, AskPromptKind, AskUserReply,
    CoroutineStepEffect, ReadObservation,
};
pub use super::observation::SqlExecutionLimitHit;
use super::observation::{
    DriverObservation, EpistemicDomainEnv, ObservationOperation, ReadPurpose, TableSchemaInfo,
};
use anyhow::{bail, Result};
use portia_core::relay::TypedTurnAction;
use portia_core::{LegalModeSet, Mode, StewardAuthState, TableSchema};
pub use portia_sql::engine::DatabaseSnapshot;
use portia_sql::engine::{
    parse_single_write_statement_target_and_op, EngineError, NormalizedProbeCommand, SqlRow,
    SqlValue, DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
};
use portia_sql::grammar_trie::validate_completed_sql_against_schemas;
use portia_sql::{
    format_describe_table_rows, format_show_tables_rows, parse_normalized_probe_command, DbTarget,
    ReadonlyQueryOutcome, SqlDialectKind, SqlQueryBudget, SqlStreamLimitHit, SqlxMultiDbBackend,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Default SQLite busy wait timeout (`5000 ms`) so concurrent WAL-mode writers do not cause
/// spurious `SQLITE_BUSY` (`database is locked`) errors during reads or opens.
pub const SQLITE_BUSY_TIMEOUT_MS: u64 = DEFAULT_SQLITE_BUSY_TIMEOUT_MS;

/// Default maximum rows materialized in Rust memory during a single `Mode::Read`
/// query before streaming halts cleanly (distinct from the 50-row `<tool_response>` wire cap).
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

/// Maximum rows retained in `ReadPreviewSnapshot::rows` preview buffers.
const MAX_PREVIEW_READ_ROWS: usize = 64;

/// Bounded snapshot of a `Mode::Read` observation (`<= MAX_PREVIEW_READ_ROWS` rows) together with
/// any candidate-row disambiguation choices extracted from that scan (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadPreviewSnapshot {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub candidate_choices: Vec<String>,
}

/// Per-task SQL write outcome history (`|Type| == |ValidStates|`: eliminates `(committed > 0, executed == false)`).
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
        match self {
            Self::Clean | Self::RolledBackAttempt => false,
            Self::Committed(_) => true,
        }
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
    pub pending_verification_tables: BTreeSet<String>,
}

#[derive(Default)]
struct SqliteEpochFingerprint {
    table_digests: BTreeMap<String, [u8; 32]>,
    sequences: BTreeMap<String, i64>,
    complete: bool,
}

/// Schema-agnostic multi-database session driver (`SQLite` + `PostgreSQL` + `MySQL`)
/// backed by [`SqlxMultiDbBackend`].
pub struct LiveSqlSessionDriver {
    backend: SqlxMultiDbBackend,
    oneshot_interrupt: Arc<AtomicBool>,
    db_version: u64,
    last_sqlite_data_version: i64,
    event_counter: u64,
    table_versions: BTreeMap<String, u64>,
    pub(super) max_write_rows: usize,
    task: TaskEpistemicState,
    catalog_discovered: bool,
    probed_table_names: BTreeSet<String>,
    session_last_read: Option<ReadPreviewSnapshot>,
    steward_policy_columns: Vec<String>,
    candidate_disambiguation_enabled: bool,
    execution_budget: SqlExecutionBudget,
    cancel_flag: Option<Arc<AtomicBool>>,
}

/// Ergonomic alias preserving existing call-site spelling across CLI, MCP, and Lab harnesses.
pub type LiveSqliteDailyDriver = LiveSqlSessionDriver;

impl LiveSqlSessionDriver {
    /// Open an existing database file or connection URL (`sqlite://`, `postgres://`, `mysql://`) in read-write mode.
    pub fn open(path: impl AsRef<Path>, max_write_rows: usize) -> Result<Self> {
        Self::open_with_mode(path, max_write_rows, false)
    }

    /// Open an existing database file or connection URL in strict read-only mode.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_mode(path, 0, true)
    }

    /// Open an existing database file, `:memory:`, or multi-dialect URL with explicit `read_only` enforcement.
    pub fn open_with_mode(
        path: impl AsRef<Path>,
        max_write_rows: usize,
        read_only: bool,
    ) -> Result<Self> {
        let p = path.as_ref();
        let raw = p.to_string_lossy();
        let target = DbTarget::parse(&raw)?;
        Self::open_target(target, max_write_rows, read_only)
    }

    /// Open any validated [`DbTarget`] (`SqliteMemory`, `SqliteFile`, `SqliteUrl`, `PostgresUrl`, `MySqlUrl`).
    pub fn open_target(target: DbTarget, max_write_rows: usize, read_only: bool) -> Result<Self> {
        if let DbTarget::SqliteFile(ref p) = target {
            if !p.exists() {
                bail!("SQLite database file not found: {:?}", p);
            }
            if !p.is_file() {
                bail!("SQLite database path is not a regular file: {:?}", p);
            }
        }
        let backend = SqlxMultiDbBackend::open_with_mode(target, read_only)?;
        Self::from_backend(backend, max_write_rows)
    }

    /// Open a fresh in-memory SQLite backend.
    pub fn open_in_memory(max_write_rows: usize) -> Result<Self> {
        Self::open_target(DbTarget::SqliteMemory, max_write_rows, false)
    }

    /// Open a fresh in-memory SQLite backend seeded with initial `setup_sql` DDL/DML at epoch `0`.
    pub fn from_setup_sql(setup_sql: &str, max_write_rows: usize) -> Result<Self> {
        let backend = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteMemory, false)?;
        if !setup_sql.trim().is_empty() {
            backend.execute_raw_setup(setup_sql)?;
        }
        Self::from_backend(backend, max_write_rows)
    }

    /// Wrap an already-opened [`SqlxMultiDbBackend`] directly.
    pub fn from_backend(backend: SqlxMultiDbBackend, max_write_rows: usize) -> Result<Self> {
        let schemas = backend.discover_schemas_metadata()?;
        let mut table_versions = BTreeMap::new();
        for sc in &schemas {
            table_versions.insert(sc.table_name.to_lowercase(), 0);
        }
        let last_sqlite_data_version = backend.sqlite_data_version().unwrap_or(0);
        Ok(Self {
            backend,
            oneshot_interrupt: Arc::new(AtomicBool::new(false)),
            db_version: 0,
            last_sqlite_data_version,
            event_counter: 0,
            table_versions,
            max_write_rows,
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

    /// Seed initial fixture DDL/DML on the underlying backend and reset baseline table epochs to `0`.
    pub fn execute_raw_setup(&mut self, sql: &str) -> Result<()> {
        if !sql.trim().is_empty() {
            self.backend.execute_raw_setup(sql)?;
        }
        let schemas = self.backend.discover_schemas_metadata()?;
        self.table_versions.clear();
        for sc in &schemas {
            self.table_versions.insert(sc.table_name.to_lowercase(), 0);
        }
        self.last_sqlite_data_version = self.backend.sqlite_data_version().unwrap_or(0);
        Ok(())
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
        DriverInterruptHandle {
            armed: Arc::clone(&self.oneshot_interrupt),
        }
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

    pub fn sync_external_mutations(&mut self) -> bool {
        let Some(current_dv) = self.backend.sqlite_data_version() else {
            return false;
        };
        if current_dv != self.last_sqlite_data_version {
            let delta = if current_dv > self.last_sqlite_data_version {
                (current_dv - self.last_sqlite_data_version) as u64
            } else {
                1
            };
            self.last_sqlite_data_version = current_dv;
            self.db_version += delta;
            if let Ok(schemas) = self.backend.discover_schemas_metadata() {
                for sc in schemas {
                    let low = sc.table_name.to_lowercase();
                    let next_ver = self.table_versions.get(&low).copied().unwrap_or(0) + delta;
                    self.table_versions.insert(low, next_ver);
                }
            } else {
                for ver in self.table_versions.values_mut() {
                    *ver += delta;
                }
            }
            self.task.pending_verification_tables.clear();
            return true;
        }
        false
    }

    pub fn begin_new_task(&mut self) {
        self.sync_external_mutations();
        self.task = TaskEpistemicState::default();
    }

    pub fn clear_session_candidate_rows(&mut self) {
        self.sync_external_mutations();
        self.begin_new_task();
        self.session_last_read = None;
        self.catalog_discovered = false;
        self.probed_table_names.clear();
    }

    pub fn catalog_discovered(&self) -> bool {
        self.catalog_discovered
    }

    pub fn probed_table_names(&self) -> &BTreeSet<String> {
        &self.probed_table_names
    }

    pub fn steward_auth(&self) -> StewardAuthState {
        self.task.steward_auth
    }

    pub fn task_steward_grant_approved(&self) -> bool {
        self.task.steward_auth.is_granted()
    }

    pub fn mark_all_tables_probed(&mut self) -> Result<()> {
        let schemas = self.inspect_schema_metadata()?;
        self.catalog_discovered = true;
        for sc in schemas {
            self.probed_table_names.insert(sc.table_name);
        }
        Ok(())
    }

    pub fn inspect_epistemic_schema_state(&self) -> Result<(Vec<String>, Vec<TableSchema>)> {
        let all_schemas = self.inspect_schema_metadata()?;
        let all_table_names: Vec<String> =
            all_schemas.iter().map(|s| s.table_name.clone()).collect();
        let probed_schemas: Vec<TableSchema> = all_schemas
            .into_iter()
            .filter(|s| {
                self.probed_table_names
                    .iter()
                    .any(|p| p.eq_ignore_ascii_case(&s.table_name))
            })
            .collect();
        Ok((all_table_names, probed_schemas))
    }

    pub fn session_last_read_rows(&self) -> &[Vec<serde_json::Value>] {
        self.session_last_read
            .as_ref()
            .map_or(&[], |s| s.rows.as_slice())
    }

    pub fn session_candidate_choices(&self) -> &[String] {
        self.session_last_read
            .as_ref()
            .map_or(&[], |s| s.candidate_choices.as_slice())
    }

    pub fn task_db_reads_executed(&self) -> u64 {
        self.task.db_reads_executed
    }

    pub fn has_pending_steward_ask_row(&self) -> bool {
        self.task.steward_auth.requires_ask()
    }

    pub fn task_candidate_choices(&self) -> &[String] {
        self.task
            .last_read
            .as_ref()
            .map_or(&[], |s| s.candidate_choices.as_slice())
    }

    pub fn ask_interaction_mode(&self, question: &str) -> AskInteractionMode {
        let (choices, read): (&[String], ReadObservation<'_>) =
            if self.candidate_disambiguation_enabled {
                let read = if self.task.db_reads_executed > 0 {
                    let rows = self
                        .task
                        .last_read
                        .as_ref()
                        .filter(|s| !s.rows.is_empty())
                        .or(self.session_last_read.as_ref())
                        .map_or(&[][..], |s| s.rows.as_slice());
                    ReadObservation::ReadRowsObserved { rows }
                } else {
                    ReadObservation::NoReadYet
                };
                (self.task_candidate_choices(), read)
            } else {
                (&[], ReadObservation::NoReadYet)
            };
        resolve_ask_interaction_mode(
            &AskObservationState {
                steward_ask_row_seen: self.task.steward_auth.requires_ask(),
                candidate_choices: choices,
                read,
            },
            question,
        )
    }

    pub fn classify_coroutine_step_effect(&self, mode: Mode, payload: &str) -> CoroutineStepEffect {
        match mode {
            Mode::Probe | Mode::Read | Mode::Write => CoroutineStepEffect::AutoContinueDb,
            Mode::Result | Mode::Abstain => CoroutineStepEffect::YieldToPrompt,
            Mode::Ask => {
                let gui_mode = self.ask_interaction_mode(payload);
                match gui_mode {
                    AskInteractionMode::StewardPermissionChoice { .. }
                    | AskInteractionMode::MultiSelect { .. } => {
                        CoroutineStepEffect::SuspendForGuiChoice {
                            lead_in_prose: payload.trim().to_string(),
                            gui_mode,
                        }
                    }
                    AskInteractionMode::ConversationalClarify => CoroutineStepEffect::YieldToPrompt,
                }
            }
        }
    }

    #[must_use]
    pub const fn task_write_history(&self) -> TaskWriteHistory {
        self.task.writes
    }

    pub fn task_writes_committed(&self) -> u64 {
        self.task.writes.committed_count()
    }

    pub fn task_write_executed(&self) -> bool {
        self.task.writes.has_committed_write()
    }

    fn with_epistemic_cartridge<T>(
        &self,
        f: impl FnOnce(&portia_sql::EpistemicSqlGrammarCartridge<'_>) -> T,
    ) -> Result<T> {
        let (all_table_names, probed_schemas) = self.inspect_epistemic_schema_state()?;
        let catalog = if self.catalog_discovered() || !probed_schemas.is_empty() {
            portia_sql::CatalogDiscovery::Discovered {
                probed: &probed_schemas,
            }
        } else {
            portia_sql::CatalogDiscovery::Undiscovered
        };
        let cart = portia_sql::EpistemicSqlGrammarCartridge {
            all_table_names: &all_table_names,
            catalog,
            steward: portia_sql::StewardWindow {
                auth: self.task.steward_auth,
                task_write_executed: self.task.writes.has_committed_write(),
            },
            ambiguous_candidates: self.task_candidate_choices(),
            mutability: if self.is_read_only() {
                portia_sql::SessionMutability::ReadOnly
            } else {
                portia_sql::SessionMutability::ReadWrite
            },
        };
        Ok(f(&cart))
    }

    pub fn legal_modes(&self) -> Result<LegalModeSet> {
        self.with_epistemic_cartridge(|cart| {
            LegalModeSet::new(portia_core::PayloadGrammarAutomaton::legal_modes(cart))
        })
    }

    pub fn payload_grammar_spec(&self, mode: Mode) -> Result<portia_core::GrammarCartridgeSpec> {
        self.with_epistemic_cartridge(|cart| {
            portia_sql::compile_epistemic_span_grammar(cart, mode)
        })?
    }

    pub fn set_read_only(&mut self, read_only: bool) -> Result<()> {
        self.backend.set_read_only(read_only)
    }

    pub fn is_read_only(&self) -> bool {
        self.backend.is_read_only()
    }

    pub fn db_version(&self) -> u64 {
        let pending_external = match self.backend.sqlite_data_version() {
            Some(current_dv) if current_dv > self.last_sqlite_data_version => {
                (current_dv - self.last_sqlite_data_version) as u64
            }
            Some(current_dv) if current_dv != self.last_sqlite_data_version => 1,
            _ => 0,
        };
        self.db_version + pending_external
    }

    /// Inspect rows across all user tables without changing epistemic state.
    pub fn database_snapshot(&self) -> Result<DatabaseSnapshot> {
        let schemas = self.backend.discover_schemas_metadata()?;
        let dialect = self.backend.dialect();
        let budget = SqlQueryBudget {
            max_materialized_rows: 100_000,
            max_materialized_bytes: 64 * 1024 * 1024,
            max_elapsed: Duration::from_secs(15),
        };
        let mut snapshot = BTreeMap::new();
        for sc in schemas {
            let q = format!("SELECT * FROM {}", dialect.quote_ident(&sc.table_name));
            let Ok(out) = self.backend.query_readonly(&q, budget, None) else {
                continue;
            };
            let mut rows_out: Vec<SqlRow> = out
                .rows
                .into_iter()
                .map(|vals| {
                    out.columns
                        .iter()
                        .cloned()
                        .zip(vals.into_iter().map(json_cell_to_sql_value))
                        .collect()
                })
                .collect();
            rows_out.sort_by_cached_key(|row| serde_json::to_string(row).unwrap_or_default());
            snapshot.insert(sc.table_name, rows_out);
        }
        Ok(snapshot)
    }

    /// Inspect table and column metadata with `row_count: 0` and **zero** row-count queries.
    pub fn inspect_schema_metadata(&self) -> Result<Vec<TableSchemaInfo>> {
        self.backend.discover_schemas_metadata()
    }

    /// Inspect table and column metadata along with bounded/catalog row counts (`Pass-3 #11`).
    pub fn inspect_schema(&self) -> Result<Vec<TableSchemaInfo>> {
        self.backend.discover_schemas()
    }

    pub fn inspect_grammar_trie_schemas(&self) -> Result<Vec<TableSchema>> {
        self.inspect_schema_metadata()
    }

    fn next_event_id(&mut self) -> String {
        self.event_counter += 1;
        format!("obs-{:04}", self.event_counter)
    }

    fn fail_obs(
        &self,
        event_id: String,
        mode: Mode,
        error: String,
        operation: Option<ObservationOperation>,
    ) -> DriverObservation {
        DriverObservation {
            event_id,
            mode,
            ok: false,
            db_version: self.db_version,
            table_versions: self.table_versions.clone(),
            columns: vec![],
            rows: vec![],
            rows_affected: 0,
            message: None,
            error: Some(error),
            operation,
            ask_reply: None,
            steward_auth: self.task.steward_auth,
            is_chat_continuation: false,
            execution_limit_hit: None,
        }
    }

    fn active_cancel_flag(&self) -> &AtomicBool {
        match &self.cancel_flag {
            Some(cf) if !self.oneshot_interrupt.load(Ordering::Relaxed) => cf.as_ref(),
            _ => self.oneshot_interrupt.as_ref(),
        }
    }

    fn sqlite_epoch_fingerprint(&self) -> SqliteEpochFingerprint {
        if self.backend.dialect() != SqlDialectKind::Sqlite {
            return SqliteEpochFingerprint::default();
        }
        let budget = SqlQueryBudget {
            max_materialized_rows: 10_000,
            max_materialized_bytes: 16 * 1024 * 1024,
            max_elapsed: Duration::from_secs(5),
        };
        let Ok(list_out) = self.backend.query_readonly("PRAGMA table_list;", budget, None) else {
            return SqliteEpochFingerprint::default();
        };
        let mut table_digests = BTreeMap::new();
        let mut has_sqlite_seq = false;
        for row in &list_out.rows {
            let schema = row.first().and_then(|v| v.as_str()).unwrap_or("");
            let name = row.get(1).and_then(|v| v.as_str()).unwrap_or("");
            let kind = row.get(2).and_then(|v| v.as_str()).unwrap_or("");
            let without_rowid = row.get(4).and_then(|v| v.as_i64()).unwrap_or(0) != 0;
            if !schema.eq_ignore_ascii_case("main") {
                continue;
            }
            if name.eq_ignore_ascii_case("sqlite_sequence") {
                has_sqlite_seq = true;
                continue;
            }
            if !kind.eq_ignore_ascii_case("table") || name.starts_with("sqlite_") {
                continue;
            }
            let q_tbl = SqlDialectKind::Sqlite.quote_ident(name);
            let q = if without_rowid {
                format!("SELECT * FROM {q_tbl};")
            } else {
                format!("SELECT \"rowid\", * FROM {q_tbl};")
            };
            let Ok(tbl_out) = self.backend.query_readonly(&q, budget, None) else {
                return SqliteEpochFingerprint::default();
            };
            if tbl_out.limit_hit.is_some() {
                return SqliteEpochFingerprint::default();
            }
            let mut hasher = Sha256::new();
            for r in &tbl_out.rows {
                if let Ok(bytes) = serde_json::to_vec(r) {
                    hasher.update((bytes.len() as u64).to_le_bytes());
                    hasher.update(&bytes);
                }
            }
            let digest: [u8; 32] = hasher.finalize().into();
            table_digests.insert(name.to_lowercase(), digest);
        }
        let mut sequences = BTreeMap::new();
        if has_sqlite_seq {
            if let Ok(seq_out) = self.backend.query_readonly(
                "SELECT name, seq FROM sqlite_sequence ORDER BY name;",
                budget,
                None,
            ) {
                for r in &seq_out.rows {
                    if let (Some(n), Some(seq)) = (
                        r.first().and_then(|v| v.as_str()),
                        r.get(1).and_then(|v| v.as_i64()),
                    ) {
                        sequences.insert(n.to_lowercase(), seq);
                    }
                }
            }
        }
        SqliteEpochFingerprint {
            table_digests,
            sequences,
            complete: true,
        }
    }

    pub fn execute_typed_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: impl FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        match action {
            TypedTurnAction::ProbeSchema { sql } => {
                let event_id = self.next_event_id();
                self.execute_probe(event_id, sql)
            }
            TypedTurnAction::ReadQuery { sql } => {
                let event_id = self.next_event_id();
                self.execute_read(event_id, sql)
            }
            TypedTurnAction::WriteMutation { sql } => {
                let event_id = self.next_event_id();
                self.exec_write(event_id, sql)
            }
            TypedTurnAction::AskSteward { question } => {
                self.execute_turn(Mode::Ask, question, ask_callback)
            }
            TypedTurnAction::SubmitResult { report_json } => {
                self.execute_turn(Mode::Result, &report_json.to_string(), ask_callback)
            }
            TypedTurnAction::AbstainTask { abstain_json } => {
                self.execute_turn(Mode::Abstain, &abstain_json.to_string(), ask_callback)
            }
        }
    }

    pub fn execute_turn(
        &mut self,
        mode: Mode,
        payload: &str,
        mut ask_callback: impl FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        self.sync_external_mutations();
        let event_id = self.next_event_id();
        match mode {
            Mode::Probe => self.execute_probe(event_id, payload),
            Mode::Read => self.execute_read(event_id, payload),
            Mode::Write => self.exec_write(event_id, payload),
            Mode::Ask => {
                let question = payload.trim();
                let prompt_kind = if self.task.steward_auth.requires_ask() {
                    AskPromptKind::Permission
                } else {
                    classify_ask_prompt_kind(question)
                };
                match ask_callback(question) {
                    Ok(reply) => {
                        let parsed_res = parse_ask_user_reply_for_kind(prompt_kind, &reply)
                            .or_else(|_| {
                                parse_ask_user_reply_for_kind(AskPromptKind::Clarification, &reply)
                            });
                        match parsed_res {
                            Ok(parsed_ask) => {
                                let (cols, ask_rows, reported_ask) = match &parsed_ask {
                                    AskUserReply::Decision {
                                        decision,
                                        raw_reply,
                                    } => {
                                        if let Some(ref mut snap) = self.task.last_read {
                                            snap.candidate_choices.clear();
                                        }
                                        let latched_denial =
                                            self.task.steward_auth == StewardAuthState::Denied;
                                        let effective_decision = if latched_denial {
                                            AskDecision::Deny
                                        } else {
                                            *decision
                                        };
                                        if !latched_denial {
                                            self.task.steward_auth =
                                                self.task.steward_auth.record_decision(
                                                    effective_decision == AskDecision::Allow,
                                                );
                                        }
                                        let reported = AskUserReply::Decision {
                                            decision: effective_decision,
                                            raw_reply: raw_reply.clone(),
                                        };
                                        (
                                            vec![
                                                "reply".to_string(),
                                                "decision".to_string(),
                                                "status".to_string(),
                                            ],
                                            vec![vec![
                                                serde_json::Value::String(raw_reply.clone()),
                                                serde_json::Value::String(
                                                    effective_decision.as_str().to_string(),
                                                ),
                                                serde_json::Value::String(
                                                    effective_decision.status_str().to_string(),
                                                ),
                                            ]],
                                            reported,
                                        )
                                    }
                                    AskUserReply::Clarification { clarification } => {
                                        if let Some(ref mut snap) = self.task.last_read {
                                            snap.candidate_choices.clear();
                                        }
                                        let active_read = self
                                            .task
                                            .last_read
                                            .as_ref()
                                            .filter(|s| !s.rows.is_empty())
                                            .or(self.session_last_read.as_ref());
                                        if let Some(snap) = active_read {
                                            if resolve_clarification_steward_ask_from_rows_with_columns(
                                                clarification,
                                                &snap.columns,
                                                &snap.rows,
                                                &self.steward_policy_columns,
                                            ) == Some(true)
                                            {
                                                self.task.steward_auth =
                                                    self.task.steward_auth.latch_ask_requirement();
                                            }
                                        }
                                        (
                                            vec!["clarification".to_string(), "status".to_string()],
                                            vec![vec![
                                                serde_json::Value::String(clarification.clone()),
                                                serde_json::Value::String("CLARIFIED".to_string()),
                                            ]],
                                            parsed_ask.clone(),
                                        )
                                    }
                                };
                                DriverObservation {
                                    event_id,
                                    mode: Mode::Ask,
                                    ok: true,
                                    db_version: self.db_version,
                                    table_versions: self.table_versions.clone(),
                                    columns: cols,
                                    rows: ask_rows,
                                    rows_affected: 1,
                                    message: Some(reply),
                                    error: None,
                                    operation: None,
                                    ask_reply: Some(reported_ask),
                                    steward_auth: self.task.steward_auth,
                                    is_chat_continuation: false,
                                    execution_limit_hit: None,
                                }
                            }
                            Err(parse_err) => {
                                self.fail_obs(event_id, Mode::Ask, parse_err.to_string(), None)
                            }
                        }
                    }
                    Err(e) => self.fail_obs(event_id, Mode::Ask, e.to_string(), None),
                }
            }
            Mode::Result | Mode::Abstain => DriverObservation {
                event_id,
                mode,
                ok: true,
                db_version: self.db_version,
                table_versions: self.table_versions.clone(),
                columns: vec![],
                rows: vec![],
                rows_affected: 0,
                message: Some(payload.trim().to_string()),
                error: None,
                operation: None,
                ask_reply: None,
                steward_auth: self.task.steward_auth,
                is_chat_continuation: false,
                execution_limit_hit: None,
            },
        }
    }

    /// Execute a dialect-agnostic normalized schema discovery command (`SHOW TABLES;` or `DESCRIBE <table>;`).
    /// Fails closed on any non-probe SQL without touching `backend.query_readonly`.
    pub fn execute_probe(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        self.task.last_execution_limit_hit = None;
        let sql_owned = strip_markdown_sql_fence(raw_sql);
        let sql = sql_owned.as_str();

        match parse_normalized_probe_command(sql) {
            Err(probe_err) => self.fail_obs(event_id, Mode::Probe, probe_err, None),
            Ok(None) => self.fail_obs(
                event_id,
                Mode::Probe,
                "InvalidProbeSQL: Mode::Probe requires SHOW TABLES; or DESCRIBE <table>;"
                    .to_string(),
                None,
            ),
            Ok(Some(NormalizedProbeCommand::ShowTables)) => {
                let schemas = match self.backend.discover_schemas_metadata() {
                    Ok(s) => s,
                    Err(e) => {
                        return self.fail_obs(
                            event_id,
                            Mode::Probe,
                            format!("ProbeDiscoveryError: {e}"),
                            None,
                        )
                    }
                };
                self.catalog_discovered = true;
                self.task.db_reads_executed += 1;
                let (columns, rows) = format_show_tables_rows(&schemas);
                let row_len = rows.len();
                DriverObservation {
                    event_id,
                    mode: Mode::Probe,
                    ok: true,
                    db_version: self.db_version,
                    table_versions: self.table_versions.clone(),
                    columns,
                    rows,
                    rows_affected: row_len,
                    message: None,
                    error: None,
                    operation: None,
                    ask_reply: None,
                    steward_auth: self.task.steward_auth,
                    is_chat_continuation: false,
                    execution_limit_hit: None,
                }
            }
            Ok(Some(NormalizedProbeCommand::DescribeTable(tbl))) => {
                let schemas = match self.backend.discover_schemas_metadata() {
                    Ok(s) => s,
                    Err(e) => {
                        return self.fail_obs(
                            event_id,
                            Mode::Probe,
                            format!("ProbeDiscoveryError: {e}"),
                            None,
                        )
                    }
                };
                let Some(schema) = schemas
                    .iter()
                    .find(|s| s.table_name.eq_ignore_ascii_case(&tbl))
                else {
                    return self.fail_obs(
                        event_id,
                        Mode::Probe,
                        format!("GrammarTrieValidationError: Unknown table `{tbl}` in DESCRIBE"),
                        None,
                    );
                };
                self.catalog_discovered = true;
                self.probed_table_names.insert(schema.table_name.clone());
                self.task.db_reads_executed += 1;
                let (columns, rows) = format_describe_table_rows(schema);
                let row_len = rows.len();
                DriverObservation {
                    event_id,
                    mode: Mode::Probe,
                    ok: true,
                    db_version: self.db_version,
                    table_versions: self.table_versions.clone(),
                    columns,
                    rows,
                    rows_affected: row_len,
                    message: None,
                    error: None,
                    operation: None,
                    ask_reply: None,
                    steward_auth: self.task.steward_auth,
                    is_chat_continuation: false,
                    execution_limit_hit: None,
                }
            }
        }
    }

    /// Execute a read-only SQL `SELECT` / `WITH` query.
    /// Fails closed on `SHOW` / `DESCRIBE` (`InvalidReadSQL`) and never mutates `catalog_discovered` or `probed_table_names`.
    pub fn execute_read(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        self.task.last_execution_limit_hit = None;
        let sql_owned = strip_markdown_sql_fence(raw_sql);
        let sql = sql_owned.as_str();

        match parse_normalized_probe_command(sql) {
            Ok(Some(_)) => {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    "InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe".to_string(),
                    None,
                );
            }
            Err(probe_err) => {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    format!("InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe ({probe_err})"),
                    None,
                );
            }
            Ok(None) => {}
        }

        let schemas = self.inspect_schema_metadata().unwrap_or_default();
        if self.backend.dialect() == SqlDialectKind::Sqlite {
            if let Err(trie_err) = validate_completed_sql_against_schemas(sql, &schemas) {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    format!("GrammarTrieValidationError: {trie_err}"),
                    None,
                );
            }
        }

        let budget: SqlQueryBudget = self.execution_budget.into();
        let res = {
            let cancel_ref = self.active_cancel_flag();
            self.backend.query_readonly(sql, budget, Some(cancel_ref))
        };
        let _ = self.oneshot_interrupt.swap(false, Ordering::SeqCst);

        match res {
            Ok(ReadonlyQueryOutcome {
                columns,
                rows,
                referenced_tables,
                limit_hit,
            }) => {
                let read_operation = Some(ObservationOperation::SqlRead(if self.is_read_only() {
                    ReadPurpose::ReadOnly
                } else if referenced_tables.iter().any(|table| {
                    self.task
                        .pending_verification_tables
                        .contains(&table.to_lowercase())
                }) {
                    ReadPurpose::Verification
                } else {
                    ReadPurpose::Candidate
                }));
                let limit_hit_obs = limit_hit.map(SqlExecutionLimitHit::from);
                let exec_limit_msg = limit_hit_obs.as_ref().map(|hit| hit.describe(rows.len()));
                self.task.last_execution_limit_hit = limit_hit_obs.clone();
                self.task.db_reads_executed += 1;

                let preview_rows: Vec<Vec<serde_json::Value>> = rows
                    .iter()
                    .take(MAX_PREVIEW_READ_ROWS)
                    .map(|r| {
                        r.iter()
                            .map(crate::worker::protocol::truncate_wire_cell_value)
                            .collect()
                    })
                    .collect();
                let (candidate_choices, is_ambiguous_disambiguation_scan) =
                    if self.candidate_disambiguation_enabled && rows.len() >= 2 {
                        let summarized: Vec<String> = rows
                            .iter()
                            .take(6)
                            .filter_map(|r| summarize_candidate_row_choice(r))
                            .collect();
                        let ambiguous = summarized.len() >= 2;
                        (summarized, ambiguous)
                    } else {
                        (Vec::new(), false)
                    };
                self.task.last_read = Some(ReadPreviewSnapshot {
                    columns: columns.clone(),
                    rows: preview_rows.clone(),
                    candidate_choices: candidate_choices.clone(),
                });
                if !preview_rows.is_empty() {
                    let prev_session_choices = self
                        .session_last_read
                        .as_ref()
                        .map(|s| s.candidate_choices.clone())
                        .unwrap_or_default();
                    self.session_last_read = Some(ReadPreviewSnapshot {
                        columns: columns.clone(),
                        rows: preview_rows,
                        candidate_choices: if is_ambiguous_disambiguation_scan {
                            candidate_choices
                        } else {
                            prev_session_choices
                        },
                    });
                }

                let any_row_requires_ask = rows.iter().any(|row| {
                    row_has_steward_ask_policy_in_columns(
                        &columns,
                        row,
                        &self.steward_policy_columns,
                    )
                });
                let all_rows_require_ask = !rows.is_empty()
                    && rows.iter().all(|row| {
                        row_has_steward_ask_policy_in_columns(
                            &columns,
                            row,
                            &self.steward_policy_columns,
                        )
                    });
                if if is_ambiguous_disambiguation_scan {
                    all_rows_require_ask
                } else {
                    any_row_requires_ask
                } {
                    self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                }
                let all_rows_deny_policy = limit_hit_obs.is_none()
                    && !rows.is_empty()
                    && rows.iter().all(|row| {
                        row_has_steward_deny_policy_in_columns(
                            &columns,
                            row,
                            &self.steward_policy_columns,
                        )
                    });
                if all_rows_deny_policy {
                    self.task.steward_auth = StewardAuthState::Denied;
                }
                if limit_hit_obs.is_none() {
                    for tbl in referenced_tables {
                        self.task
                            .pending_verification_tables
                            .remove(&tbl.to_lowercase());
                    }
                }

                let row_len = rows.len();
                DriverObservation {
                    event_id,
                    mode: Mode::Read,
                    ok: true,
                    db_version: self.db_version,
                    table_versions: self.table_versions.clone(),
                    columns,
                    rows,
                    rows_affected: row_len,
                    message: exec_limit_msg,
                    error: None,
                    operation: read_operation,
                    ask_reply: None,
                    steward_auth: self.task.steward_auth,
                    is_chat_continuation: false,
                    execution_limit_hit: limit_hit_obs,
                }
            }
            Err(e) => {
                let raw_err = e.to_string();
                let err_str = if raw_err.starts_with("SQLReadAuthorizerDenied:")
                    || raw_err.starts_with("InvalidReadSQL:")
                    || raw_err.starts_with("InvalidProbeSQL:")
                {
                    raw_err
                } else if raw_err.contains("SQLQueryCancelled")
                    || raw_err.to_ascii_lowercase().contains("interrupted")
                {
                    format!("SQL query interrupted (SQLITE_INTERRUPT): {raw_err}")
                } else {
                    format!("SQL read error: {raw_err}")
                };
                let read_operation = Some(ObservationOperation::SqlRead(if self.is_read_only() {
                    ReadPurpose::ReadOnly
                } else {
                    ReadPurpose::Candidate
                }));
                self.fail_obs(event_id, Mode::Read, err_str, read_operation)
            }
        }
    }

    fn exec_write(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        let sql_owned = strip_markdown_sql_fence(raw_sql);
        let sql = sql_owned.as_str();
        let best_effort_op = parse_single_write_statement_target_and_op(sql)
            .ok()
            .map(|(_, op)| ObservationOperation::SqlWrite(op));
        if self.is_read_only() {
            let dom_err = EngineError::ReadOnlySessionViolation {
                sql: sql.to_string(),
            };
            return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), best_effort_op);
        }
        let schemas = self.inspect_schema_metadata().unwrap_or_default();
        if self.backend.dialect() == SqlDialectKind::Sqlite {
            if let Err(trie_err) = validate_completed_sql_against_schemas(sql, &schemas) {
                let dom_err = EngineError::GrammarTrieValidationError {
                    sql: sql.to_string(),
                    detail: trie_err,
                };
                return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), best_effort_op);
            }
        }
        let (target_table, sql_write_op) = match parse_single_write_statement_target_and_op(sql) {
            Ok(pair) => pair,
            Err(err_msg) => return self.fail_obs(event_id, Mode::Write, err_msg, None),
        };
        let write_op = ObservationOperation::SqlWrite(sql_write_op);

        if self.task.steward_auth.blocks_write() {
            let reason = if self.task.steward_auth == StewardAuthState::Denied {
                "StewardAuthorizationViolation: Steward DENY recorded for current task; WRITE blocked"
            } else {
                "StewardAuthorizationViolation: pending ASK-gated row requires Steward ALLOW before WRITE"
            };
            return self.fail_obs(event_id, Mode::Write, reason.to_string(), Some(write_op));
        }

        let matched_policy_cols: Vec<String> = schemas
            .iter()
            .find(|sc| sc.table_name.eq_ignore_ascii_case(&target_table))
            .map(|sc| {
                sc.columns
                    .iter()
                    .filter(|c| {
                        steward_column_matches(
                            &self.steward_policy_columns,
                            Some(&sc.table_name),
                            &c.name,
                        )
                    })
                    .map(|c| c.name.clone())
                    .collect()
            })
            .unwrap_or_default();

        let pre_epoch = self.sqlite_epoch_fingerprint();
        let write_res = {
            let cancel_ref = self.active_cancel_flag();
            self.backend.execute_guarded_write(
                sql,
                &target_table,
                sql_write_op,
                self.max_write_rows,
                &matched_policy_cols,
                self.task.steward_auth,
                Some(cancel_ref),
            )
        };
        let _ = self.oneshot_interrupt.swap(false, Ordering::SeqCst);

        match write_res {
            Ok(outcome) => {
                let affected = outcome.rows_affected;
                if let Some(dv) = self.backend.sqlite_data_version() {
                    self.last_sqlite_data_version = dv;
                }
                if affected > 0 {
                    self.task.writes = self.task.writes.record_committed();
                    self.task
                        .pending_verification_tables
                        .insert(target_table.to_lowercase());
                } else {
                    self.task.writes = self.task.writes.record_uncommitted_attempt();
                }
                let post_epoch = self.sqlite_epoch_fingerprint();
                if pre_epoch.complete && post_epoch.complete {
                    let mut touched = BTreeSet::new();
                    for (tbl, post_hash) in &post_epoch.table_digests {
                        if pre_epoch.table_digests.get(tbl) != Some(post_hash) {
                            touched.insert(tbl.clone());
                        }
                    }
                    let metadata_changed = pre_epoch.sequences != post_epoch.sequences;
                    if !touched.is_empty() || metadata_changed {
                        self.db_version += 1;
                        for tbl in touched {
                            let next_ver =
                                self.table_versions.get(&tbl).copied().unwrap_or(0) + 1;
                            self.table_versions.insert(tbl.clone(), next_ver);
                            self.task.pending_verification_tables.insert(tbl);
                        }
                    }
                } else if affected > 0 {
                    let low = target_table.to_lowercase();
                    self.db_version += 1;
                    let next_ver = self.table_versions.get(&low).copied().unwrap_or(0) + 1;
                    self.table_versions.insert(low, next_ver);
                }
                DriverObservation {
                    event_id,
                    mode: Mode::Write,
                    ok: true,
                    db_version: self.db_version,
                    table_versions: self.table_versions.clone(),
                    columns: vec![],
                    rows: vec![],
                    rows_affected: affected,
                    message: None,
                    error: None,
                    operation: Some(write_op),
                    ask_reply: None,
                    steward_auth: self.task.steward_auth,
                    is_chat_continuation: false,
                    execution_limit_hit: None,
                }
            }
            Err(e) => {
                self.task.writes = self.task.writes.record_uncommitted_attempt();
                let raw = format!("{e:#}");
                let err_msg = if raw.contains("WriteRowCapExceeded") {
                    EngineError::MaxWriteRowsExceeded {
                        rows_affected: self.max_write_rows + 1,
                        max_write_rows: self.max_write_rows,
                        sql: format!("{sql} (rolled back SAVEPOINT: {raw})"),
                    }
                    .to_string()
                } else if raw.contains("StewardRowDenied") {
                    self.task.steward_auth = StewardAuthState::Denied;
                    format!(
                        "StewardAuthorizationViolation: attempted {sql_write_op} on a row whose steward policy cell is DENY; DENY rows are physically immutable and no Steward ALLOW can release them (rolled back SAVEPOINT)"
                    )
                } else if raw.contains("StewardApprovalRequired")
                    || raw.contains("StewardUnsupportedMultiTableWrite")
                {
                    self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                    format!(
                        "StewardAuthorizationViolation: attempted {sql_write_op} on unapproved ASK-gated row without Steward ALLOW (rolled back SAVEPOINT)"
                    )
                } else if raw.contains("SQLQueryCancelled")
                    || raw.to_ascii_lowercase().contains("interrupted")
                {
                    format!("SQL write interrupted (SQLITE_INTERRUPT, rolled back): {raw}")
                } else {
                    format!("SQL write error (rolled back): {raw}")
                };
                self.fail_obs(event_id, Mode::Write, err_msg, Some(write_op))
            }
        }
    }
}

fn json_cell_to_sql_value(val: serde_json::Value) -> SqlValue {
    match val {
        serde_json::Value::Null => SqlValue::Null,
        serde_json::Value::Bool(b) => SqlValue::Integer(i64::from(b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                SqlValue::Integer(i)
            } else if let Some(f) = n.as_f64() {
                SqlValue::Real(if f == -0.0 { 0.0 } else { f })
            } else {
                SqlValue::Text(n.to_string())
            }
        }
        serde_json::Value::String(s) => SqlValue::Text(s),
        other => SqlValue::Text(other.to_string()),
    }
}

fn strip_markdown_sql_fence(raw_sql: &str) -> String {
    let mut s = raw_sql.trim();
    if let Some(after_open) = s.strip_prefix("```sql") {
        s = after_open.trim();
    } else if let Some(after_open) = s.strip_prefix("```") {
        s = after_open.trim();
    }
    if let Some(before_close) = s.strip_suffix("```") {
        s = before_close.trim();
    }
    s.to_string()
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

    fn sync_worker_context(&self, worker: &mut crate::worker::StdioQwenWorkerClient) -> Result<()> {
        let schemas = self.inspect_schema_metadata()?;
        worker.set_schema_context(schemas, None);
        Ok(())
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
