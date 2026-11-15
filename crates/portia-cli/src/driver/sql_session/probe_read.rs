//! `Mode::Probe` (`SHOW TABLES;` / `DESCRIBE <table>;`) and `Mode::Read` (`SELECT` / `WITH`)
//! execution for [`LiveSqlSessionDriver`].

use super::{
    LiveSqlSessionDriver, ReadPreviewSnapshot, SqlExecutionLimitHit, MAX_PREVIEW_READ_ROWS,
};
use crate::driver::ask_protocol::{
    resolve_ask_interaction_mode, row_has_steward_ask_policy_in_scoped_columns,
    row_has_steward_deny_policy_in_scoped_columns, summarize_candidate_row_choice,
    AskInteractionMode, AskObservationState, CoroutineStepEffect, ReadObservation,
};
use crate::driver::observation::{
    strip_markdown_code_fence, DriverObservation, ObservationOperation, ReadPurpose,
};
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, StewardAuthState};
use portia_sql::engine::NormalizedProbeCommand;
use portia_sql::{
    format_describe_table_rows, format_show_tables_rows,
    parse_normalized_probe_command_for_dialect, ReadonlyQueryError, ReadonlyQueryOutcome,
    SqlDialectKind, SqlQueryBudget,
};
use std::sync::atomic::Ordering;

impl LiveSqlSessionDriver {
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
            Mode::Ask => self.execute_ask_turn(event_id, payload, &mut ask_callback),
            Mode::Result | Mode::Abstain => DriverObservation::ok_terminal(
                event_id,
                mode,
                self.db_version,
                self.table_versions.clone(),
                Some(payload.trim().to_string()),
                self.task.steward_auth,
            ),
        }
    }

    /// Execute a dialect-agnostic normalized schema discovery command (`SHOW TABLES;` or `DESCRIBE <table>;`).
    pub fn execute_probe(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        self.task.last_execution_limit_hit = None;
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();

        match parse_normalized_probe_command_for_dialect(sql, dialect) {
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
                DriverObservation::ok_probe(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    self.task.steward_auth,
                )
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
                let target_key = self.dialect_table_name(&tbl);
                let schema_opt = schemas
                    .iter()
                    .find(|s| self.dialect_table_name(&s.table_name) == target_key);
                let Some(schema) = schema_opt else {
                    return self.fail_obs(
                        event_id,
                        Mode::Probe,
                        format!("GrammarTrieValidationError: Unknown table `{tbl}` in DESCRIBE"),
                        None,
                    );
                };
                self.catalog_discovered = true;
                let probed_tbl = self.dialect_table_name(schema.table_name.clone());
                self.probed_table_names.insert(probed_tbl);
                self.task.db_reads_executed += 1;
                let (columns, rows) = format_describe_table_rows(schema);
                DriverObservation::ok_probe(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    columns,
                    rows,
                    self.task.steward_auth,
                )
            }
        }
    }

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
                let err = format!("InvalidReadSQL: SHOW/DESCRIBE requires Mode::Probe ({probe_err})");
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
            portia_sql::grammar_trie::validate_completed_sql_against_schemas_for_dialect(
                dialect,
                sql,
                &schemas,
            )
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
                        row_has_steward_ask_policy_in_scoped_columns(
                            &columns,
                            row,
                            &self.steward_policy_columns,
                            &referenced_tables,
                            dialect,
                        )
                    });
                    let all_rows_require_ask = !rows.is_empty()
                        && rows.iter().all(|row| {
                            row_has_steward_ask_policy_in_scoped_columns(
                                &columns,
                                row,
                                &self.steward_policy_columns,
                                &referenced_tables,
                                dialect,
                            )
                        });
                    if if is_ambiguous_disambiguation_scan {
                        all_rows_require_ask
                    } else {
                        any_row_requires_ask
                    } {
                        self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                    }
                    if limit_hit_obs.is_none()
                        && !rows.is_empty()
                        && rows.iter().all(|row| {
                            row_has_steward_deny_policy_in_scoped_columns(
                                &columns,
                                row,
                                &self.steward_policy_columns,
                                &referenced_tables,
                                dialect,
                            )
                        })
                    {
                        self.task.steward_auth = StewardAuthState::Denied;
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
