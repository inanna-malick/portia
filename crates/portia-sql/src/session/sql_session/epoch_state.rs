//! Epoch tracking, schema discovery, and epistemic grammar cartridge wiring for [`LiveSqlSessionDriver`].

use super::{
    DatabaseSnapshot, DenialSource, LiveSqlSessionDriver, TaskEpistemicState, TaskWriteHistory,
};
use crate::engine::{SqlRow, SqlValue};
use crate::session::observation::{TableName, TableSchemaInfo};
use crate::{
    compile_epistemic_span_grammar, CatalogDiscovery, EpistemicSqlGrammarCartridge,
    SessionMutability, SqlQueryBudget, StewardWindow,
};
use anyhow::Result;
use portia_core::{LegalModeSet, Mode, StewardAuthState, TableSchema};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

pub(super) struct SqliteEpochFingerprint {
    pub(super) table_digests: BTreeMap<TableName, [u8; 32]>,
    pub(super) sequences: BTreeMap<TableName, i64>,
}

impl LiveSqlSessionDriver {
    #[inline]
    pub(super) fn dialect_table_name(&self, raw: impl Into<String>) -> TableName {
        TableName::for_dialect(raw, self.backend.dialect())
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
        self.last_sqlite_data_version = self.backend.sqlite_data_version().unwrap_or(0);
        Ok(())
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
                    let tbl = self.dialect_table_name(sc.table_name);
                    let next_ver = self.table_versions.get(&tbl).copied().unwrap_or(0) + delta;
                    self.table_versions.insert(tbl, next_ver);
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

    #[must_use]
    pub const fn catalog_discovered(&self) -> bool {
        self.catalog_discovered
    }

    #[must_use]
    pub const fn probed_table_names(&self) -> &BTreeSet<TableName> {
        &self.probed_table_names
    }

    #[must_use]
    pub const fn steward_auth(&self) -> StewardAuthState {
        self.task.steward_auth
    }

    #[must_use]
    pub const fn denial_source(&self) -> DenialSource {
        self.task.denial_source
    }

    #[must_use]
    pub const fn task_steward_grant_approved(&self) -> bool {
        self.task.steward_auth.is_granted()
    }

    pub fn mark_all_tables_probed(&mut self) -> Result<()> {
        let schemas = self.inspect_schema_metadata()?;
        self.catalog_discovered = true;
        for sc in schemas {
            let tbl = self.dialect_table_name(sc.table_name);
            self.probed_table_names.insert(tbl);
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
                    .contains(&self.dialect_table_name(s.table_name.as_str()))
            })
            .collect();
        Ok((all_table_names, probed_schemas))
    }

    #[must_use]
    pub fn session_last_read_rows(&self) -> &[Vec<serde_json::Value>] {
        self.session_last_read
            .as_ref()
            .map_or(&[], |s| s.rows.as_slice())
    }

    #[must_use]
    pub fn session_candidate_choices(&self) -> &[String] {
        self.session_last_read
            .as_ref()
            .map_or(&[], |s| s.candidate_choices.as_slice())
    }

    #[must_use]
    pub const fn task_db_reads_executed(&self) -> u64 {
        self.task.db_reads_executed
    }

    #[must_use]
    pub const fn has_pending_steward_ask_row(&self) -> bool {
        self.task.steward_auth.requires_ask()
    }

    #[must_use]
    pub fn task_candidate_choices(&self) -> &[String] {
        self.task
            .last_read
            .as_ref()
            .map_or(&[], |s| s.candidate_choices.as_slice())
    }

    #[must_use]
    pub const fn task_write_history(&self) -> TaskWriteHistory {
        self.task.writes
    }

    #[must_use]
    pub const fn task_writes_committed(&self) -> u64 {
        self.task.writes.committed_count()
    }

    #[must_use]
    pub const fn task_write_executed(&self) -> bool {
        self.task.writes.has_committed_write()
    }

    fn with_epistemic_cartridge<T>(
        &self,
        f: impl FnOnce(&EpistemicSqlGrammarCartridge<'_>) -> T,
    ) -> Result<T> {
        let (all_table_names, probed_schemas) = self.inspect_epistemic_schema_state()?;
        let catalog = if self.catalog_discovered() || !probed_schemas.is_empty() {
            CatalogDiscovery::Discovered {
                probed: &probed_schemas,
            }
        } else {
            CatalogDiscovery::Undiscovered
        };
        let cart = EpistemicSqlGrammarCartridge {
            dialect: self.backend.dialect(),
            all_table_names: &all_table_names,
            catalog,
            steward: StewardWindow::with_row_lock_prior_auth(
                self.task.steward_auth,
                self.task.writes.has_committed_write(),
                self.task.denial_source,
                self.task.auth_before_row_lock,
            ),
            ambiguous_candidates: self.task_candidate_choices(),
            mutability: if self.is_read_only() {
                SessionMutability::ReadOnly
            } else {
                SessionMutability::ReadWrite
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
        self.with_epistemic_cartridge(|cart| compile_epistemic_span_grammar(cart, mode))?
    }

    #[must_use]
    pub fn db_version(&self) -> u64 {
        let pending_external = match self.backend.sqlite_data_version() {
            Some(current_dv) if current_dv > self.last_sqlite_data_version => {
                (current_dv - self.last_sqlite_data_version) as u64
            }
            Some(current_dv) if current_dv != self.last_sqlite_data_version => 1,
            Some(_) | None => 0,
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

    pub(super) fn sqlite_epoch_fingerprint(&self) -> Option<SqliteEpochFingerprint> {
        let snap = self.backend.sqlite_epoch_digests_and_sequences()?;
        Some(SqliteEpochFingerprint {
            table_digests: snap
                .table_digests
                .into_iter()
                .map(|(k, v)| (self.dialect_table_name(k), v))
                .collect(),
            sequences: snap
                .sequences
                .into_iter()
                .map(|(k, v)| (self.dialect_table_name(k), v))
                .collect(),
        })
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
