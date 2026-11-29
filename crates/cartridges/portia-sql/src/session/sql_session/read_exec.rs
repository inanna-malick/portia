//! Streaming `Mode::Read` (`SELECT` / `WITH`) execution, single-pass `BoundSqlStatement`
//! validation (), and bounded read preview capture for [`LiveSqlSessionDriver`].

use super::{LiveSqlSessionDriver, ReadPreviewSnapshot};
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
use std::sync::atomic::Ordering;

impl LiveSqlSessionDriver {
    /// Execute a read-only SQL `SELECT` / `WITH` query without mutating `probed_table_names`.
    pub fn execute_read(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        if self.task.write_confirm.is_vetoed() && !self.with_epistemic_cartridge(|cart| cart.read_legal()).unwrap_or(false) {
            return self.fail_obs(event_id, Mode::Read, "Mode::Read is sealed by operator veto".into(), None);
        }
        self.task.last_execution_limit_hit = None;
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();

        let schemas = match self.inspect_schema_metadata() {
            Ok(s) => s,
            Err(e) => {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    format!("SchemaDiscoveryError: {e}"),
                    None,
                );
            }
        };

        match bind_sql_for_dialect(sql, dialect, Some(&schemas)) {
            Ok(BoundSqlStatement::Read(_)) => {}
            Ok(BoundSqlStatement::Probe(_)) => {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    "InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe".to_string(),
                    None,
                );
            }
            Err(SqlBindError::Probe(probe_err)) => {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    format!("InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe ({probe_err})"),
                    None,
                );
            }
            Ok(BoundSqlStatement::Write(_)) => {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    "InvalidReadSQL: DML requires Mode::Write".to_string(),
                    None,
                );
            }
            Err(bind_err) => {
                return self.fail_obs(
                    event_id,
                    Mode::Read,
                    format!("GrammarTrieValidationError: {bind_err}"),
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
        self.task.ask_nudged_since_last_db_step = false;

        match res {
            Ok(mut outcome) => {
                let cursor_rows = project_wire_read_cells(&outcome.columns, &outcome.rows, MAX_WIRE_OBSERVATION_ROWS,
                    outcome.rows.len(), outcome.limit_hit.is_some()).unwrap_or_else(|required| {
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
                } = outcome;
                // A view names a logical relation while SQLite opens its backing tables.
                // Only physical reads can discharge a pending write on a base table.
                let physical_tables = match dialect {
                    SqlDialectKind::Sqlite => match self.backend.sqlite_vdbe_read_tables(sql) {
                        Ok(tables) => tables,
                        Err(e) => {
                            return self.fail_obs(
                                event_id,
                                Mode::Read,
                                format!("ReadProvenanceError: {e}"),
                                None,
                            )
                        }
                    },
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => referenced_tables.clone(),
                };
                let phys_keys: BTreeSet<TableName> = physical_tables
                    .iter()
                    .map(|table| self.dialect_table_name(table.as_str()))
                    .collect();
                let read_purpose = if self.is_read_only() {
                    ReadPurpose::ReadOnly
                } else if phys_keys
                    .iter()
                    .any(|key| self.write_ledger.unverified_mutated_tables.contains(key))
                {
                    ReadPurpose::Verification
                } else {
                    ReadPurpose::Candidate
                };
                let read_operation = Some(ObservationOperation::SqlRead(read_purpose));
                let limit_hit_obs = limit_hit;
                let version = self.db_version;
                let (epoch, seen) = self
                    .task
                    .seen_reads_at_version
                    .get_or_insert_with(|| (version, Default::default()));
                if *epoch != version {
                    seen.clear();
                    *epoch = version;
                }
                // Non-deterministic expressions and data on another connection can change
                // independently of our write epoch. Post-write `Verification` reads never
                // mark `already_observed_unchanged` or suppress rows even after a no-op write.
                let was_seen_unchanged = limit_hit_obs.is_none() && {
                    let mut hash = Sha256::new();
                    serde_json::to_writer(&mut hash, &(&columns, &rows))
                        .expect("serializing JSON cells into a digest cannot fail");
                    let signature: [u8; 32] = hash.finalize().into();
                    seen.insert(sql.trim().to_owned(), signature) == Some(signature)
                };
                let repeated = read_purpose != ReadPurpose::Verification && was_seen_unchanged;
                if limit_hit_obs.is_none() && read_purpose != ReadPurpose::Verification {
                    let (sat_ep, statements) = self
                        .task
                        .nonverify_reads_at_version
                        .get_or_insert_with(|| (version, BTreeSet::new()));
                    if *sat_ep != version {
                        *sat_ep = version;
                        statements.clear();
                    }
                    statements.insert(sql.trim().to_owned());
                }
                let exec_limit_msg = limit_hit_obs.as_ref().map(|hit| hit.describe(rows.len()));
                self.task.last_execution_limit_hit = limit_hit_obs.clone();
                self.task.db_reads_executed += 1;
                self.task.prior_read = self.task.prior_read.record_read(completeness);

                let snapshot = ReadPreviewSnapshot {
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
                let mut observation = DriverObservation::ok_read(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    inline_rows,
                    read_operation,
                    self.task.write_confirm,
                )
                .with_message(exec_limit_msg)
                .with_execution_limit_hit(limit_hit_obs)
                .with_read_completeness(Some(completeness))
                .with_rows_affected(count);
                if repeated {
                    let unread_probed_tables: Vec<String> = self
                        .probed_table_names
                        .difference(&self.task.read_tables)
                        .map(ToString::to_string)
                        .collect();
                    self.task.unchanged_repeat_read_at_version = Some(self.db_version);
                    observation.repeated_read = Some(Box::new(RepeatedRead {
                        prior_row_count: count,
                        unread_probed_tables,
                    }));
                } else {
                    self.task.unchanged_repeat_read_at_version = None;
                }
                self.with_session_facts(observation)
            }
            Err(e) => {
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
    }
}
