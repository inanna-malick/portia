//! Streaming `Mode::Read` (`SELECT` / `WITH`) execution, single-pass `BoundSqlStatement`
//! validation (), and bounded read preview capture for [`LiveSqlSessionDriver`].

use super::{LiveSqlSessionDriver, ReadPreviewSnapshot, SqlCancellation};
use crate::bound_sql::{bind_sql_for_dialect, BoundSqlStatement, SqlBindError};
use crate::session::observation::{
    project_wire_read_cells, strip_markdown_code_fence, DriverObservation, ObservationOperation,
    ReadPurpose, RepeatedRead, TableName, MAX_WIRE_OBSERVATION_BYTES,
    MAX_REPEATED_READ_INLINE_ROWS, MAX_WIRE_OBSERVATION_ROWS,
};
use crate::{ReadonlyQueryError, ReadonlyQueryOutcome, SqlDialectKind, SqlQueryBudget};
use portia_core::Mode;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[test]
fn cancellation_after_stream_cleanup_preserves_cursor_and_pending_verification() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items(id INTEGER PRIMARY KEY); INSERT INTO items VALUES (1), (2);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let prior = driver.execute_read("prior".into(), "SELECT id FROM items WHERE id = 1;");
    assert!(prior.ok, "{prior:?}");
    driver.write_ledger.record_committed_write([driver.dialect_table_name("items")]);
    let task = driver.task.clone();
    let ledger = driver.write_ledger.clone();
    let cursor = driver.session_last_read.clone();

    let external = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    driver.set_cancel_flag(Some(external.clone()));
    let cancellation = driver.operation_cancellation();
    let sql = "SELECT id FROM items ORDER BY id;";
    let outcome = driver.backend.query_readonly(sql, Default::default(), Some(&cancellation)).unwrap();
    assert_eq!(outcome.rows.len(), 2);
    let handoff = crate::session::tests::InterruptOnSecondPoll::new(&cancellation, driver.interrupt_handle());
    assert!(!cancellation.is_cancelled());
    let bound = driver.validate_read_sql(sql).unwrap();
    let rejected = driver.finish_read("cancelled".into(), sql, &bound, Ok(outcome), &handoff);
    assert_eq!(handoff.poll_count(), 2);
    assert!(!rejected.ok && rejected.error.unwrap().contains("SQLITE_INTERRUPT"));
    assert!(!external.is_cancelled());
    assert_eq!(driver.task, task);
    assert_eq!(driver.write_ledger, ledger);
    assert_eq!(driver.session_last_read, cursor);
}

#[test]
fn interrupt_during_error_cleanup_takes_precedence_without_touching_task_state() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE items(id INTEGER);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.task.ask_latch.record_nudge();
    driver.task.last_execution_limit_hit = Some(crate::SqlStreamLimitHit::MaxRows { limit: 1 });
    driver.mark_all_tables_probed().unwrap();
    let before = driver.task.clone();
    let cancellation = driver.operation_cancellation();
    let sql = "SELECT missing_column FROM items;";
    let result = driver.backend.query_readonly(sql, Default::default(), Some(&cancellation));
    assert!(matches!(result, Err(ReadonlyQueryError::Database(_))), "{result:?}");
    assert!(!cancellation.is_cancelled());
    driver.interrupt_handle().interrupt();
    let bound = driver.validate_read_sql("SELECT id FROM items;").unwrap();
    let rejected = driver.finish_read("cancelled".into(), sql, &bound, result, &cancellation);
    assert!(!rejected.ok && rejected.error.unwrap().contains("SQLITE_INTERRUPT"));
    assert_eq!(driver.task, before);
}

impl LiveSqlSessionDriver {
    /// Execute a read-only SQL `SELECT` / `WITH` query without mutating `probed_table_names`.
    pub fn execute_read(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        let cancellation = self.operation_cancellation();
        self.sync_external_mutations();
        let sql = strip_markdown_code_fence(raw_sql);
        let schema_version = self.backend.sqlite_schema_version();
        let bound = match self.validate_read_sql(sql) {
            Ok(bound) => bound,
            Err(error) => return self.reject_read(event_id, error, &cancellation),
        };
        let budget: SqlQueryBudget = self.execution_budget.into();
        let result = self.backend.query_readonly(sql, budget, Some(&cancellation));
        let disclosed_refs = bound
            .referenced_qualified_tables
            .iter()
            .filter(|qref| self.disclosed_schemas.contains_key(&self.dialect_table_name(&qref.table)));
        if let Err(err) = self.revalidate_probed_relations(schema_version, disclosed_refs) {
            return self.reject_read(event_id, format!("GrammarTrieValidationError: {err}"), &cancellation);
        }
        self.finish_read(event_id, sql, &bound, result, &cancellation)
    }

    fn reject_read(&mut self, event_id: String, error: String, cancellation: &dyn SqlCancellation) -> DriverObservation {
        if cancellation.is_cancelled() {
            return self.read_error(event_id, ReadonlyQueryError::QueryCancelled);
        }
        self.task.last_execution_limit_hit = None;
        self.fail_obs(event_id, Mode::Read, error, None)
    }

    pub(super) fn validate_active_schema_qualifiers<'a>(
        &self,
        relations: impl IntoIterator<Item = &'a crate::QualifiedTableRef>,
    ) -> anyhow::Result<()> {
        let mut active_schema = None;
        for relation in relations {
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

    fn validate_read_sql(&self, sql: &str) -> Result<crate::BoundReadQuery, String> {
        if self.task.write_confirm.is_vetoed() && !self.with_epistemic_cartridge(|cart| cart.read_legal()).unwrap_or(false) {
            return Err("Mode::Read is sealed by operator veto".into());
        }
        let dialect = self.backend.dialect();
        match crate::parse_normalized_probe_command_typed_for_dialect(sql, dialect) {
            Ok(Some(_)) => return Err("InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe".into()),
            Err(probe_err) => {
                return Err(format!(
                    "InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe ({})",
                    probe_err.detail()
                ));
            }
            Ok(None) => {}
        }
        let (_, probed) = self.inspect_epistemic_schema_state().map_err(|error| format!("SchemaDiscoveryError: {error}"))?;
        match bind_sql_for_dialect(sql, dialect, Some(&probed)) {
            Ok(BoundSqlStatement::Read(read)) => self
                .validate_active_schema_qualifiers(&read.referenced_qualified_tables)
                .and_then(|()| {
                    let disclosed_refs = read
                        .referenced_qualified_tables
                        .iter()
                        .filter(|qref| {
                            self.disclosed_schemas
                                .contains_key(&self.dialect_table_name(&qref.table))
                        });
                    self.validate_probed_relations(&probed, disclosed_refs)
                })
                .map(|()| read)
                .map_err(|err| format!("GrammarTrieValidationError: {err}")),
            Ok(BoundSqlStatement::Probe(_)) => Err("InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe".into()),
            Err(SqlBindError::Probe(probe_err)) => Err(format!("InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe ({probe_err})")),
            Ok(BoundSqlStatement::Write(_)) => Err("InvalidReadSQL: DML requires Mode::Write".into()),
            Err(bind_err) => Err(format!("GrammarTrieValidationError: {bind_err}")),
        }
    }

    fn finish_read(&mut self, event_id: String, sql: &str, bound: &crate::BoundReadQuery, result: Result<ReadonlyQueryOutcome, ReadonlyQueryError>,
        cancellation: &dyn SqlCancellation) -> DriverObservation {
        if cancellation.is_cancelled() {
            return self.read_error(event_id, ReadonlyQueryError::QueryCancelled);
        }
        let mut outcome = match result {
            Ok(outcome) => outcome,
            Err(error) => {
                if !matches!(error, ReadonlyQueryError::QueryCancelled) {
                    self.task.ask_latch.on_db_step();
                    self.task.last_execution_limit_hit = None;
                }
                return self.read_error(event_id, error);
            }
        };
        let dialect = self.backend.dialect();
        let cursor_rows = project_wire_read_cells(&outcome.columns, &outcome.rows, MAX_WIRE_OBSERVATION_ROWS,
            outcome.rows.len(), outcome.limit_hit.is_some(), outcome.null_elimination).unwrap_or_else(|required| {
            outcome.rows.clear();
            outcome.limit_hit = Some(crate::SqlStreamLimitHit::MaxBytes { limit_bytes: MAX_WIRE_OBSERVATION_BYTES, materialized_bytes: required });
            Vec::new()
        });
        let completeness = outcome.completeness();
        let ReadonlyQueryOutcome {
            columns,
            rows,
            referenced_tables,
            limit_hit,
            null_elimination,
        } = outcome;
        // A view names a logical relation while SQLite opens its backing tables.
        // Only physical reads can discharge a pending write on a base table.
        let physical_tables = match dialect {
            SqlDialectKind::Sqlite => match self.backend.sqlite_vdbe_read_tables(sql) {
                Ok(tables) => tables,
                Err(e) => {
                    return self.reject_read(event_id, format!("ReadProvenanceError: {e}"), cancellation);
                }
            },
            SqlDialectKind::Postgres | SqlDialectKind::MySql if self.write_ledger.has_unverified_committed_write() => {
                match self.inspect_schema_metadata().and_then(|catalog| Ok(crate::engine::server_read_base_tables(
                    bound, &catalog, dialect, &self.backend.active_schema_name()?, rows.is_empty(),
                ))) {
                    Ok(tables) => tables,
                    Err(e) => return self.reject_read(event_id, format!("ReadProvenanceError: {e}"), cancellation),
                }
            }
            SqlDialectKind::Postgres | SqlDialectKind::MySql => referenced_tables.clone(),
        };
        let mut phys_keys = BTreeSet::new();
        for table in &physical_tables {
            let name = self.dialect_table_name(table);
            if !self.write_ledger.pending_write_verifications.contains(&name) { continue; }
            if dialect == SqlDialectKind::Sqlite && rows.is_empty() {
                match crate::projected_origins(&self.backend, sql, table) {
                    Ok(origins) if origins.iter().any(Option::is_some) => {}
                    Ok(_) => continue,
                    Err(e) => return self.reject_read(event_id, format!("ReadProvenanceError: {e}"), cancellation),
                }
            }
            phys_keys.insert(name);
        }
        let read_purpose = if self
            .write_ledger
            .pending_write_verifications
            .iter()
            .any(|target| phys_keys.contains(target))
        {
            ReadPurpose::Verification
        } else if self.is_read_only() {
            ReadPurpose::ReadOnly
        } else {
            ReadPurpose::Candidate
        };
        let read_operation = Some(ObservationOperation::SqlRead(read_purpose));
        let limit_hit_obs = limit_hit;
        // Non-deterministic expressions and data on another connection can change
        // independently of our write epoch. Post-write `Verification` reads never
        // mark `already_observed_unchanged` or suppress rows even after a no-op write.
        let signature = limit_hit_obs.is_none().then(|| {
            let mut hash = Sha256::new();
            serde_json::to_writer(&mut hash, &(&columns, &rows, null_elimination))
                .expect("serializing JSON cells into a digest cannot fail");
            hash.finalize().into()
        });
        if cancellation.is_cancelled() {
            return self.read_error(event_id, ReadonlyQueryError::QueryCancelled);
        }
        self.task.ask_latch.on_db_step();
        let repeated = self.task.observations.record_read(
            self.db_version, sql, read_purpose, signature,
        );
        let exec_limit_msg = limit_hit_obs.as_ref().map(|hit| hit.describe(rows.len()));
        self.task.last_execution_limit_hit = limit_hit_obs.clone();
        self.task.db_reads_executed += 1;
        if self
            .task
            .last_read
            .as_ref()
            .is_some_and(|snapshot| snapshot.db_version != self.db_version)
        {
            self.task.last_read = None;
            self.task.prior_read = portia_core::PriorReadState::Unread;
        }
        self.task.prior_read = self.task.prior_read.record_read(completeness);

        let snapshot = ReadPreviewSnapshot {
            db_version: self.db_version,
            sql: completeness.is_complete().then(|| sql.trim().to_owned()),
            columns: columns.clone(),
            rows: cursor_rows,
            referenced_tables: referenced_tables.clone(),
            completeness,
        };
        if !completeness.is_aborted_before_first_row()
            || self
                .task
                .last_read
                .as_ref()
                .is_none_or(|prev| prev.completeness.is_aborted_before_first_row())
        {
            self.task.last_read = Some(snapshot.clone());
            self.task.invalidated_read_version = None;
        }
        if !snapshot.rows.is_empty() {
            self.session_last_read = Some(snapshot);
        }

        if !completeness.is_aborted_before_first_row() {
            for table in referenced_tables.union(&physical_tables) {
                self.task
                    .read_tables
                    .insert(TableName::for_dialect(table, dialect));
            }
        }
        if limit_hit_obs.is_none() {
            self.write_ledger.discharge_verified_tables(&phys_keys);
        }

        let count = rows.len();
        let inline_rows = if repeated && count > MAX_REPEATED_READ_INLINE_ROWS {
            rows.into_iter()
                .take(MAX_REPEATED_READ_INLINE_ROWS)
                .collect()
        } else {
            rows
        };
        let observation = DriverObservation::ok_read(
            event_id,
            self.db_version,
            self.table_versions.clone(),
            columns,
            inline_rows,
            read_operation,
            self.task.write_confirm,
        )
        .with_null_elimination(null_elimination)
        .with_message(exec_limit_msg);
        let repeat = repeated.then(|| {
            let unread_probed_tables: Vec<String> = self
                .probed_table_names()
                .iter()
                .filter(|table| !self.task.read_tables.contains(*table))
                .map(ToString::to_string)
                .collect();
            Box::new(RepeatedRead {
                prior_row_count: count,
                unread_probed_tables,
            })
        });
        self.with_session_facts(observation.with_read_outcome(limit_hit_obs, repeat))
    }

    fn read_error(&self, event_id: String, e: ReadonlyQueryError) -> DriverObservation {
        let dialect = self.backend.dialect();
        let interrupt_code = match dialect {
            SqlDialectKind::Sqlite => "SQLITE_INTERRUPT",
            SqlDialectKind::Postgres | SqlDialectKind::MySql => "DB_QUERY_INTERRUPTED",
        };
        let err_str = match e {
            ReadonlyQueryError::InvalidReadSql(_)
            | ReadonlyQueryError::InvalidProbeSql(_)
            | ReadonlyQueryError::AuthorizerDenied(_) => e.to_string(),
            ReadonlyQueryError::QueryCancelled => {
                format!("SQL query interrupted ({interrupt_code}): {e}")
            }
            ReadonlyQueryError::Database(ref db_err)
                if matches!(
                    db_err,
                    sqlx::Error::Database(d) if d.code().as_deref() == Some("9")
                ) =>
            {
                format!("SQL query interrupted ({interrupt_code}): {e}")
            }
            ReadonlyQueryError::Database(_) | ReadonlyQueryError::Internal(_) => {
                format!("SQL read error: {e}")
            }
        };
        let read_operation = Some(ObservationOperation::SqlRead(if self.is_read_only() {
            ReadPurpose::ReadOnly
        } else {
            ReadPurpose::Candidate
        }));
        self.fail_obs(event_id, Mode::Read, err_str, read_operation)
    }
}
