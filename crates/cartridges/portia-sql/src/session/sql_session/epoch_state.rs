//! Epoch tracking, `(epoch, PRAGMA schema_version)` catalog metadata caching, and epistemic
//! grammar cartridge wiring for [`LiveSqlSessionDriver`].

use super::{DatabaseSnapshot, LiveSqlSessionDriver, TaskEpistemicState};
use crate::backend::SqliteEpochProbe;
use crate::engine::{scalar_from_wire_json, SqlRow};
use crate::schema::TableSchema;
use crate::session::observation::{TableName, TableSchemaInfo};
use crate::{
    CatalogDiscovery, EpistemicSqlGrammarCartridge,
    SessionMutability, SqlDialectKind, SqlQueryBudget,
};
use anyhow::Result;
use portia_core::{LegalModeSet, Mode, WriteConfirmState};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub(super) struct CachedCatalogMetadata {
    pub(super) db_version: u64,
    pub(super) schema_version: SqliteEpochProbe,
    pub(super) schemas: Arc<[TableSchemaInfo]>,
}

#[derive(Clone, Copy)]
struct ObservedEpoch {
    version: u64,
    data: SqliteEpochProbe,
}

struct ObservedCatalog {
    epoch: ObservedEpoch,
    schemas: Arc<[TableSchemaInfo]>,
}

impl LiveSqlSessionDriver {
    #[inline]
    pub(super) fn dialect_table_name(&self, raw: impl Into<String>) -> TableName {
        TableName::for_dialect(raw, self.backend.dialect())
    }

    pub(super) fn store_catalog_metadata_cache(&self, db_version: u64, schemas: Vec<TableSchemaInfo>) {
        let entry = CachedCatalogMetadata {
            db_version,
            schema_version: self.backend.sqlite_schema_version(),
            schemas: schemas.into(),
        };
        if let Ok(mut guard) = self.catalog_metadata_cache.lock() {
            *guard = Some(entry);
        }
    }

    pub(super) fn invalidate_catalog_metadata_cache(&self) {
        if let Ok(mut guard) = self.catalog_metadata_cache.lock() {
            *guard = None;
        }
    }

    /// Seed initial fixture DDL/DML on the underlying backend and reset baseline table epochs to `0`.
    pub fn execute_raw_setup(&mut self, sql: &str) -> Result<()> {
        if !sql.trim().is_empty() {
            self.backend.execute_raw_setup(sql)?;
        }
        let schemas = self.backend.discover_schemas_metadata()?;
        self.table_versions.clear();
        for sc in &schemas {
            let tbl = self.dialect_table_name(sc.table_name.clone());
            self.table_versions.insert(tbl, 0);
        }
        self.last_sqlite_data_version = self.backend.sqlite_data_version();
        self.file_epochs_since_data_probe = 0;
        self.last_sqlite_file_change_counter = self.backend.sqlite_file_change_counter();
        self.store_catalog_metadata_cache(self.db_version, schemas);
        Ok(())
    }

    pub fn sync_external_mutations(&mut self) -> bool {
        self.reconcile_external_epochs(false)
    }

    /// Record an out-of-band transaction issued through this backend connection.
    /// SQLite's data_version only counts commits by *other* connections.
    pub fn observe_external_commit(&mut self) {
        if !self.sync_external_mutations() {
            self.invalidate_external_epochs(1);
        }
    }

    pub(super) fn reconcile_external_epochs(&mut self, local_file_commit: bool) -> bool {
        let current_dv = self.backend.sqlite_data_version();
        let current_fc = self.backend.sqlite_file_change_counter();
        let delta = self.external_epoch_delta(current_dv, current_fc, local_file_commit);
        if current_dv != SqliteEpochProbe::ProbeError {
            self.last_sqlite_data_version = current_dv;
            self.file_epochs_since_data_probe = 0;
        } else {
            self.file_epochs_since_data_probe += delta;
            self.invalidate_catalog_metadata_cache();
        }
        if current_fc.is_some() {
            self.last_sqlite_file_change_counter = current_fc;
        }
        if delta > 0 {
            self.invalidate_external_epochs(delta);
        }
        delta > 0
    }

    fn invalidate_external_epochs(&mut self, delta: u64) {
            self.db_version += delta;
            self.task.observations.roll_to(self.db_version);
            if let Some(read) = self.task.last_read.take() {
                self.task.invalidated_read_version = Some(read.db_version);
            }
            self.task.prior_read = portia_core::PriorReadState::Unread;
            self.session_last_read = None;
            if let Ok(schemas) = self.backend.discover_schemas_metadata() {
                for sc in &schemas {
                    let tbl = self.dialect_table_name(sc.table_name.clone());
                    let next_ver = self.table_versions.get(&tbl).copied().unwrap_or(0) + delta;
                    self.table_versions.insert(tbl, next_ver);
                }
                self.store_catalog_metadata_cache(self.db_version, schemas);
            } else {
                self.invalidate_catalog_metadata_cache();
                for ver in self.table_versions.values_mut() {
                    *ver += delta;
                }
            }
    }

    pub fn begin_new_task(&mut self) {
        self.sync_external_mutations();
        if self.backend.dialect() != crate::SqlDialectKind::Sqlite {
            self.invalidate_catalog_metadata_cache();
        }
        self.task = TaskEpistemicState::default();
    }

    pub fn clear_session_candidate_rows(&mut self) {
        self.sync_external_mutations();
        self.begin_new_task();
        self.session_last_read = None;
        self.catalog_discovered = false;
        self.catalog_page_blocked_by_budget = false;
        self.surfaced_table_names.clear();
        self.disclosed_schemas.clear();
        self.invalidate_catalog_metadata_cache();
    }

    #[must_use]
    pub const fn catalog_discovered(&self) -> bool {
        self.catalog_discovered
    }

    #[must_use]
    pub fn probed_table_names(&self) -> BTreeSet<TableName> {
        if self.disclosed_schemas.is_empty() {
            return BTreeSet::new();
        }
        self.inspect_epistemic_schema_state()
            .map(|(_, current)| current.into_iter().map(|table| self.dialect_table_name(table.table_name)).collect())
            .unwrap_or_default()
    }

    #[must_use]
    pub const fn write_confirm_state(&self) -> WriteConfirmState {
        self.task.write_confirm
    }

    pub fn mark_all_tables_probed(&mut self) -> Result<()> {
        let schemas = self.inspect_schema_metadata()?;
        self.catalog_discovered = true;
        for sc in schemas {
            let tbl = self.dialect_table_name(&sc.table_name);
            self.surfaced_table_names.insert(tbl.clone());
            self.disclosed_schemas.insert(tbl, sc);
        }
        Ok(())
    }

    /// Recheck the disclosure after an operator interaction or a streamed read. Only a
    /// real SQLite schema cookie establishes an unchanged catalog without fresh discovery.
    pub(super) fn revalidate_probed_relations<'a>(
        &self,
        schema_version: SqliteEpochProbe,
        relations: impl IntoIterator<Item = &'a crate::QualifiedTableRef>,
    ) -> Result<()> {
        if matches!(schema_version, SqliteEpochProbe::Valid(_))
            && self.backend.sqlite_schema_version() == schema_version
        {
            return Ok(());
        }
        let (_, probed) = self.inspect_epistemic_schema_state()?;
        self.validate_probed_relations(&probed, relations)
    }

    pub(super) fn validate_probed_relations<'a>(
        &self,
        probed: &[TableSchema],
        relations: impl IntoIterator<Item = &'a crate::QualifiedTableRef>,
    ) -> Result<()> {
        let mut active_schema = None;
        for relation in relations {
            let name = self.dialect_table_name(&relation.table);
            anyhow::ensure!(probed.iter().any(|s| self.dialect_table_name(&s.table_name) == name),
                "Relation is outside the probed catalog");
            if let Some(schema) = &relation.schema {
                if active_schema.is_none() {
                    active_schema = Some(self.backend.active_schema_name()?);
                }
                let active = active_schema.as_deref().unwrap_or_default();
                let matches = match self.dialect() {
                    SqlDialectKind::Sqlite => schema.eq_ignore_ascii_case(active),
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => schema == active,
                };
                anyhow::ensure!(matches, "Relation is outside the probed catalog");
            }
        }
        Ok(())
    }

    pub fn inspect_epistemic_schema_state(&self) -> Result<(Vec<String>, Vec<TableSchema>)> {
        let snapshot = self.observed_catalog()?;
        let names = snapshot.schemas.iter().map(|s| s.table_name.clone()).collect();
        Ok((names, self.probed_schemas_in(&snapshot.schemas).into_owned()))
    }

    /// Borrow a contiguous disclosed prefix, including the fully disclosed catalog.
    fn probed_schemas_in<'a>(&self, schemas: &'a [TableSchema]) -> std::borrow::Cow<'a, [TableSchema]> {
        // A changed shape must return to DESCRIBE before SELECT * can expose new columns.
        let disclosed = |s: &TableSchema| self.disclosed_schemas.get(&self.dialect_table_name(&s.table_name)) == Some(s);
        if self.disclosed_schemas.is_empty() {
            return std::borrow::Cow::Borrowed(&[]);
        }
        let leading = schemas.iter().take_while(|s| disclosed(s)).count();
        let mut remainder = schemas[leading..].iter().filter(|s| disclosed(s)).peekable();
        if remainder.peek().is_none() {
            return std::borrow::Cow::Borrowed(&schemas[..leading]);
        }
        std::borrow::Cow::Owned(schemas[..leading].iter().chain(remainder).cloned().collect())
    }

    #[must_use]
    pub fn session_last_read_rows(&self) -> &[Vec<serde_json::Value>] {
        self.session_last_read().map_or(&[], |s| s.rows.as_slice())
    }

    #[must_use]
    pub const fn task_probes_executed(&self) -> u64 {
        self.task.task_probes_executed
    }

    #[must_use]
    pub const fn task_db_reads_executed(&self) -> u64 {
        self.task.db_reads_executed
    }

    #[must_use]
    pub const fn task_data_observed(&self) -> bool {
        self.task.data_observed()
    }

    #[must_use]
    pub fn task_epistemic_phase(&self) -> crate::EpistemicPhaseState {
        if !self.disclosed_schemas.is_empty() {
            if let Ok(snapshot) = self.observed_catalog() {
                return self.phase_at_observed_epoch(snapshot.epoch, self.probed_schemas_in(&snapshot.schemas).len());
            }
        }
        self.phase_at_observed_epoch(self.active_epoch(), 0)
    }

    fn phase_at_observed_epoch(
        &self,
        ObservedEpoch { version, data }: ObservedEpoch,
        probed_table_count: usize,
    ) -> crate::EpistemicPhaseState {
        let mut phase = self.task.epistemic_phase_at_version(
            version, &self.write_ledger, probed_table_count,
        );
        if data == SqliteEpochProbe::ProbeError {
            phase.prior_read = portia_core::PriorReadState::Unread;
        }
        phase
    }

    #[must_use]
    pub const fn task_writes_committed(&self) -> u64 {
        self.task.committed_writes.len() as u64
    }

    #[must_use]
    pub const fn task_write_executed(&self) -> bool {
        !self.task.committed_writes.is_empty()
    }

    pub(super) fn with_epistemic_cartridge<T>(
        &self,
        f: impl FnOnce(&EpistemicSqlGrammarCartridge<'_>) -> T,
    ) -> Result<T> {
        let snapshot = self.observed_catalog()?;
        let probed_schemas = self.probed_schemas_in(&snapshot.schemas);
        let catalog = if self.catalog_discovered() || !probed_schemas.is_empty() {
            CatalogDiscovery::Discovered {
                probed: &probed_schemas,
            }
        } else if self.catalog_page_blocked_by_budget {
            CatalogDiscovery::PaginationEligible
        } else {
            CatalogDiscovery::Undiscovered
        };
        let epoch = snapshot.epoch;
        let executed_epoch_reads = self.task.executed_reads_for_version(epoch.version);
        let rejected_epoch_writes: Vec<_> = self.task.rejected_writes_for_version(epoch.version).values().cloned().collect();
        let total = snapshot.schemas.len();
        let surfaced: Vec<_> = snapshot.schemas.iter().filter(|s|
            self.surfaced_table_names.contains(&self.dialect_table_name(&s.table_name)))
            .map(|s| s.table_name.clone()).collect();
        let cart = EpistemicSqlGrammarCartridge {
            dialect: self.backend.dialect(),
            surfaced_table_names: &surfaced,
            has_unsurfaced_tables: catalog.is_discovered() && surfaced.len() < total,
            catalog,
            phase: self.phase_at_observed_epoch(epoch, probed_schemas.len()),
            mutability: if self.is_read_only() {
                SessionMutability::ReadOnly
            } else {
                SessionMutability::ReadWrite
            },
            executed_epoch_reads: &executed_epoch_reads,
            pending_write_targets: &self.write_ledger.pending_write_verifications,
            rejected_epoch_writes: &rejected_epoch_writes,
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
            self.grammar_cache.lock().unwrap_or_else(|e| e.into_inner()).at(cart)?.spec(mode)
        })?
    }

    /// Construct [`EpistemicSqlGrammarCartridge`] once for the active turn and compile both
    /// `legal_modes` and every legal mode's [`portia_core::GrammarCartridgeSpec`] in a single pass.
    pub(super) fn prepare_all_legal_mode_grammars(
        &self,
    ) -> Result<(LegalModeSet, BTreeMap<Mode, portia_core::GrammarCartridgeSpec>)> {
        self.with_epistemic_cartridge(|cart| {
            let legal_modes =
                LegalModeSet::new(portia_core::PayloadGrammarAutomaton::legal_modes(cart));
            let mut cache = self.grammar_cache.lock().unwrap_or_else(|e| e.into_inner());
            let mut grammars = cache.at(cart)?;
            let mut specs_by_mode = BTreeMap::new();
            for &mode in legal_modes.as_slice() {
                specs_by_mode.insert(mode, grammars.spec(mode)?);
            }
            Ok((legal_modes, specs_by_mode))
        })?
    }

    #[must_use]
    pub fn db_version(&self) -> u64 {
        self.active_epoch().version
    }

    fn active_epoch(&self) -> ObservedEpoch {
        let data = self.backend.sqlite_data_version();
        ObservedEpoch { version: self.observed_version(data), data }
    }

    pub(super) fn read_cursor_epoch(&self) -> Option<u64> {
        let ObservedEpoch { version, data } = self.active_epoch();
        (data != SqliteEpochProbe::ProbeError).then_some(version)
    }

    fn observed_version(&self, data: SqliteEpochProbe) -> u64 {
        self.db_version
            + self.external_epoch_delta(data, self.backend.sqlite_file_change_counter(), false)
    }

    fn external_epoch_delta(
        &self,
        data: SqliteEpochProbe,
        counter: Option<u32>,
        local_file_commit: bool,
    ) -> u64 {
        use SqliteEpochProbe::{ProbeError, Unsupported, Valid};
        let dv_pending = match (self.last_sqlite_data_version, data) {
            (Valid(prev), Valid(now)) if now != prev => now.saturating_sub(prev).max(1),
            (ProbeError, Valid(_)) => 1,
            (Valid(_) | Unsupported, Valid(_))
            | (Valid(_) | ProbeError | Unsupported, ProbeError | Unsupported) => 0,
        };
        let fc_pending = match (self.last_sqlite_file_change_counter, counter) {
            (Some(prev_fc), Some(cur_fc)) if cur_fc > prev_fc => u64::from(cur_fc - prev_fc),
            (Some(prev_fc), Some(cur_fc)) if cur_fc != prev_fc => 1,
            (Some(_), Some(_)) | (None, _) | (Some(_), None) => 0,
        };
        dv_pending
            .saturating_sub(self.file_epochs_since_data_probe)
            .max(fc_pending.saturating_sub(u64::from(local_file_commit)))
    }

    /// Inspect rows across all user tables without changing epistemic state.
    pub fn database_snapshot(&self) -> Result<DatabaseSnapshot> {
        let schemas = self.inspect_schema_metadata()?;
        let dialect = self.backend.dialect();
        let budget = SqlQueryBudget {
            max_materialized_rows: 100_000,
            max_materialized_bytes: 64 * 1024 * 1024,
            max_elapsed: Duration::from_secs(15),
        };
        let mut snapshot = BTreeMap::new();
        for sc in schemas {
            let q = format!("SELECT * FROM {}", dialect.quote_ident(&sc.table_name));
            let out = self.backend.query_readonly(&q, budget, None).map_err(|e| {
                anyhow::anyhow!(
                    "database_snapshot query failed on table `{}`: {e}",
                    sc.table_name
                )
            })?;
            if let Some(hit) = out.limit_hit {
                anyhow::bail!(
                    "database_snapshot truncated on table `{}` ({hit:?}); refusing partial snapshot",
                    sc.table_name
                );
            }
            let mut rows_out: Vec<SqlRow> = out
                .rows
                .into_iter()
                .map(|vals| {
                    out.columns
                        .iter()
                        .cloned()
                        .zip(vals.iter().map(scalar_from_wire_json))
                        .collect()
                })
                .collect();
            rows_out.sort();
            snapshot.insert(sc.table_name, rows_out);
        }
        Ok(snapshot)
    }

    /// Inspect table and column metadata with unknown cardinality and **zero** row-count queries,
    /// served from the `(db_version, PRAGMA schema_version)` turn cache when unchanged.
    pub fn inspect_schema_metadata(&self) -> Result<Vec<TableSchemaInfo>> {
        Ok(self.observed_catalog()?.schemas.to_vec())
    }

    fn observed_catalog(&self) -> Result<ObservedCatalog> {
        let versions = self.backend.sqlite_catalog_versions();
        let epoch = ObservedEpoch { version: self.observed_version(versions.data), data: versions.data };
        let schema_ver = versions.schema;
        // A server connection has no SQLite schema cookie. Its catalog may change between
        // any two actions in the same task, independently of the local write ledger.
        let cacheable = matches!((epoch.data, schema_ver),
            (SqliteEpochProbe::Valid(_), SqliteEpochProbe::Valid(_)));
        if let Ok(guard) = self.catalog_metadata_cache.lock() {
            if let Some(cached) = guard.as_ref() {
                if cacheable
                    && cached.db_version == epoch.version
                    && cached.schema_version == schema_ver
                {
                    return Ok(ObservedCatalog { epoch, schemas: Arc::clone(&cached.schemas) });
                }
            }
        }
        let schemas: Arc<[TableSchemaInfo]> = self.backend.discover_schemas_metadata()?.into();
        if let Ok(mut guard) = self.catalog_metadata_cache.lock() {
            *guard = cacheable.then(|| CachedCatalogMetadata {
                db_version: epoch.version,
                schema_version: schema_ver,
                schemas: Arc::clone(&schemas),
            });
        }
        Ok(ObservedCatalog { epoch, schemas })
    }

    /// Inspect table and column metadata along with bounded/catalog row counts.
    pub fn inspect_schema(&self) -> Result<Vec<TableSchemaInfo>> {
        self.backend.discover_schemas()
    }

    pub fn inspect_grammar_trie_schemas(&self) -> Result<Vec<TableSchema>> {
        self.inspect_schema_metadata()
    }
}
