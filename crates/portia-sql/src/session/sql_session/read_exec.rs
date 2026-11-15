//! Streaming `Mode::Read` (`SELECT` / `WITH`) execution, Steward policy latching, and
//! candidate row preview capture for [`LiveSqlSessionDriver`].

use super::{
    DenialSource, LiveSqlSessionDriver, ReadPreviewSnapshot, SqlExecutionLimitHit,
    MAX_PREVIEW_READ_ROWS,
};
use crate::grammar_trie::validate_completed_sql_against_schemas_for_dialect;
use crate::session::ask_protocol::{
    row_has_steward_ask_policy_in_scoped_refs, row_has_steward_deny_policy_in_scoped_refs,
    summarize_candidate_row_choice,
};
use crate::session::observation::{
    strip_markdown_code_fence, DriverObservation, ObservationOperation, ReadPurpose,
};
use crate::{
    parse_normalized_probe_command_for_dialect, ReadonlyQueryError, ReadonlyQueryOutcome,
    SqlDialectKind, SqlQueryBudget,
};
use portia_core::{Mode, StewardAuthState};
use portia_runtime::truncate_wire_cell_value;
use std::sync::atomic::Ordering;

impl LiveSqlSessionDriver {
    /// Execute a read-only SQL `SELECT` / `WITH` query without mutating `probed_table_names`.
    pub fn execute_read(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        self.task.last_execution_limit_hit = None;
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();

        match parse_normalized_probe_command_for_dialect(sql, dialect) {
            Ok(Some(_)) => {
                let err = "InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe".to_string();
                return self.fail_obs(event_id, Mode::Read, err, None);
            }
            Err(probe_err) => {
                let err =
                    format!("InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe ({probe_err})");
                return self.fail_obs(event_id, Mode::Read, err, None);
            }
            Ok(None) => {}
        }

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
        if let Err(trie_err) =
            validate_completed_sql_against_schemas_for_dialect(dialect, sql, &schemas)
        {
            return self.fail_obs(
                event_id,
                Mode::Read,
                format!("GrammarTrieValidationError: {trie_err}"),
                None,
            );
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
                        .contains(&self.dialect_table_name(table.as_str()))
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
                    .map(|r| r.iter().map(truncate_wire_cell_value).collect())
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
                    referenced_tables: referenced_tables.clone(),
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
                        referenced_tables: referenced_tables.clone(),
                    });
                }

                if !self.is_read_only() {
                    let any_row_requires_ask = rows.iter().any(|row| {
                        row_has_steward_ask_policy_in_scoped_refs(
                            &columns,
                            row,
                            &self.steward_policy_column_refs,
                            &referenced_tables,
                            dialect,
                        )
                    });
                    let all_rows_require_ask = !rows.is_empty()
                        && rows.iter().all(|row| {
                            row_has_steward_ask_policy_in_scoped_refs(
                                &columns,
                                row,
                                &self.steward_policy_column_refs,
                                &referenced_tables,
                                dialect,
                            )
                        });
                    let should_latch_ask = if is_ambiguous_disambiguation_scan {
                        all_rows_require_ask
                    } else {
                        any_row_requires_ask
                    };
                    let all_observed_rows_deny = !rows.is_empty()
                        && rows.iter().all(|row| {
                            row_has_steward_deny_policy_in_scoped_refs(
                                &columns,
                                row,
                                &self.steward_policy_column_refs,
                                &referenced_tables,
                                dialect,
                            )
                        });
                    if self.task.denial_source == DenialSource::ObservedRowLock
                        && !rows.is_empty()
                        && !all_observed_rows_deny
                    {
                        self.task.denial_source = DenialSource::None;
                        self.task.steward_auth = StewardAuthState::NotRequired;
                    }
                    if should_latch_ask {
                        self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                    }
                    if limit_hit_obs.is_none()
                        && all_observed_rows_deny
                        && self.task.denial_source != DenialSource::OperatorVeto
                    {
                        self.task.steward_auth = StewardAuthState::Denied;
                        self.task.denial_source = DenialSource::ObservedRowLock;
                    }
                }
                if limit_hit_obs.is_none() {
                    for tbl in referenced_tables {
                        let key = self.dialect_table_name(tbl);
                        self.task.pending_verification_tables.remove(&key);
                    }
                }

                DriverObservation::ok_read(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    read_operation,
                    self.task.steward_auth,
                )
                .with_message(exec_limit_msg)
                .with_execution_limit_hit(limit_hit_obs)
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
