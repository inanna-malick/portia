//! Guarded SQL `Mode::Write` & `Mode::Ask` execution, multi-table epoch advancement, and failure
//! classification for [`LiveSqlSessionDriver`].

use super::LiveSqlSessionDriver;
use crate::driver::ask_protocol::{
    classify_ask_prompt_kind, parse_ask_user_reply_for_kind,
    resolve_clarification_steward_ask_from_rows_with_scoped_columns, AskDecision, AskPromptKind,
    AskUserReply,
};
use crate::driver::observation::{
    strip_markdown_code_fence, DriverObservation, ObservationOperation,
};
use anyhow::Result;
use portia_core::{Mode, StewardAuthState, StewardDecision};
use portia_sql::engine::{parse_single_write_qualified_target_and_op_for_dialect, EngineError};
use portia_sql::GuardedWriteError;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

impl LiveSqlSessionDriver {
    pub(super) fn next_event_id(&mut self) -> String {
        self.event_counter += 1;
        format!("obs-{:04}", self.event_counter)
    }

    pub(super) fn fail_obs(
        &self,
        event_id: String,
        mode: Mode,
        error: String,
        operation: Option<ObservationOperation>,
    ) -> DriverObservation {
        DriverObservation::domain_err(
            event_id,
            mode,
            self.db_version,
            self.table_versions.clone(),
            error,
            operation,
            self.task.steward_auth,
        )
    }

    pub(super) fn active_cancel_flag(&self) -> &AtomicBool {
        match &self.cancel_flag {
            Some(cf) if !self.oneshot_interrupt.load(Ordering::Relaxed) => cf.as_ref(),
            Some(_) | None => self.oneshot_interrupt.as_ref(),
        }
    }

    pub(super) fn execute_ask_turn(
        &mut self,
        event_id: String,
        payload: &str,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        let question = payload.trim();
        let prompt_kind = if self.task.steward_auth.requires_ask() {
            AskPromptKind::Permission
        } else {
            classify_ask_prompt_kind(question)
        };
        let reply = match ask_callback(question) {
            Ok(r) => r,
            Err(e) => return self.fail_obs(event_id, Mode::Ask, e.to_string(), None),
        };
        let parsed_ask = match parse_ask_user_reply_for_kind(prompt_kind, &reply)
            .or_else(|_| parse_ask_user_reply_for_kind(AskPromptKind::Clarification, &reply))
        {
            Ok(p) => p,
            Err(parse_err) => {
                return self.fail_obs(event_id, Mode::Ask, parse_err.to_string(), None)
            }
        };
        if let Some(ref mut snap) = self.task.last_read {
            snap.candidate_choices.clear();
        }
        let (cols, ask_rows, reported_ask) = match &parsed_ask {
            AskUserReply::Decision { decision, raw_reply } => {
                let latched_denial = self.task.steward_auth == StewardAuthState::Denied;
                let effective_decision = if latched_denial { AskDecision::Deny } else { *decision };
                if !latched_denial {
                    let steward_decision = match effective_decision {
                        AskDecision::Allow => StewardDecision::Allow,
                        AskDecision::Deny => StewardDecision::Deny,
                    };
                    self.task.steward_auth = self.task.steward_auth.record_decision(steward_decision);
                }
                (
                    vec!["reply".to_string(), "decision".to_string(), "status".to_string()],
                    vec![vec![
                        serde_json::Value::String(raw_reply.clone()),
                        serde_json::Value::String(effective_decision.as_str().to_string()),
                        serde_json::Value::String(effective_decision.status_str().to_string()),
                    ]],
                    AskUserReply::Decision {
                        decision: effective_decision,
                        raw_reply: raw_reply.clone(),
                    },
                )
            }
            AskUserReply::Clarification { clarification } => {
                if !self.is_read_only() {
                    let active_read = self
                        .task
                        .last_read
                        .as_ref()
                        .filter(|s| !s.rows.is_empty())
                        .or(self.session_last_read.as_ref());
                    if let Some(snap) = active_read {
                        if resolve_clarification_steward_ask_from_rows_with_scoped_columns(
                            clarification,
                            &snap.columns,
                            &snap.rows,
                            &self.steward_policy_columns,
                            &snap.referenced_tables,
                            self.backend.dialect(),
                        ) == Some(true)
                        {
                            self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                        }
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
        DriverObservation::ok_ask(
            event_id,
            self.db_version,
            self.table_versions.clone(),
            cols,
            ask_rows,
            1,
            Some(reply),
            Some(reported_ask),
            self.task.steward_auth,
        )
    }

    pub(super) fn exec_write(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();
        let best_effort_op = parse_single_write_qualified_target_and_op_for_dialect(sql, dialect)
            .ok()
            .map(|(_, op)| ObservationOperation::SqlWrite(op));
        if self.is_read_only() {
            let dom_err = EngineError::ReadOnlySessionViolation { sql: sql.to_string() };
            return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), best_effort_op);
        }
        let schemas = match self.inspect_schema_metadata() {
            Ok(s) => s,
            Err(e) => {
                return self.fail_obs(
                    event_id,
                    Mode::Write,
                    format!("SchemaDiscoveryError: {e}"),
                    best_effort_op,
                );
            }
        };
        if let Err(trie_err) =
            portia_sql::grammar_trie::validate_completed_sql_against_schemas_for_dialect(
                dialect, sql, &schemas,
            )
        {
            let dom_err = EngineError::GrammarTrieValidationError {
                sql: sql.to_string(),
                detail: trie_err,
            };
            return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), best_effort_op);
        }
        let (target_ref, sql_write_op) =
            match parse_single_write_qualified_target_and_op_for_dialect(sql, dialect) {
                Ok(pair) => pair,
                Err(err) => return self.fail_obs(event_id, Mode::Write, err.to_string(), None),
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

        let pre_epoch = self.sqlite_epoch_fingerprint();
        let max_write_rows = self.max_write_rows();
        let write_res = {
            let cancel_ref = self.active_cancel_flag();
            self.backend.execute_guarded_write_qualified(
                sql,
                &target_ref,
                sql_write_op,
                max_write_rows,
                &self.steward_policy_columns,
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
                let target_in_active_schema = target_ref.schema.as_deref().is_none_or(|s| {
                    dialect == portia_sql::SqlDialectKind::Sqlite && s.eq_ignore_ascii_case("main")
                });
                let target_tbl_name = self.dialect_table_name(&target_ref.table);
                if affected > 0 {
                    self.task.writes = self.task.writes.record_committed();
                    if target_in_active_schema {
                        self.task.pending_verification_tables.insert(target_tbl_name.clone());
                    }
                } else if pre_epoch.is_none() && !outcome.mutated_tables.is_empty() {
                    self.task.writes = self.task.writes.record_committed();
                } else {
                    self.task.writes = self.task.writes.record_uncommitted_attempt();
                }
                let post_epoch = self.sqlite_epoch_fingerprint();
                if let (Some(pre_epoch), Some(post_epoch)) = (pre_epoch, post_epoch) {
                    let mut touched = BTreeSet::new();
                    for (tbl, post_hash) in &post_epoch.table_digests {
                        if pre_epoch.table_digests.get(tbl) != Some(post_hash) {
                            touched.insert(tbl.clone());
                        }
                    }
                    if !touched.is_empty() || pre_epoch.sequences != post_epoch.sequences {
                        self.db_version += 1;
                        for tbl in touched {
                            let next_ver = self.table_versions.get(&tbl).copied().unwrap_or(0) + 1;
                            self.table_versions.insert(tbl.clone(), next_ver);
                            self.task.pending_verification_tables.insert(tbl);
                        }
                    }
                } else if !outcome.mutated_tables.is_empty() {
                    self.db_version += 1;
                    for qref in outcome.mutated_tables {
                        if qref.schema.is_none() {
                            let tbl = self.dialect_table_name(qref.table);
                            let next_ver = self.table_versions.get(&tbl).copied().unwrap_or(0) + 1;
                            self.table_versions.insert(tbl.clone(), next_ver);
                            self.task.pending_verification_tables.insert(tbl);
                        }
                    }
                } else if affected > 0 {
                    self.db_version += 1;
                    if target_in_active_schema {
                        let next_ver =
                            self.table_versions.get(&target_tbl_name).copied().unwrap_or(0) + 1;
                        self.table_versions.insert(target_tbl_name, next_ver);
                    }
                }
                DriverObservation::ok_write(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    affected,
                    Some(write_op),
                    self.task.steward_auth,
                )
            }
            Err(e) => {
                self.task.writes = self.task.writes.record_uncommitted_attempt();
                let interrupt_code = match dialect {
                    portia_sql::SqlDialectKind::Sqlite => "SQLITE_INTERRUPT",
                    portia_sql::SqlDialectKind::Postgres | portia_sql::SqlDialectKind::MySql => {
                        "DB_WRITE_INTERRUPTED"
                    }
                };
                let err_msg = match e {
                    GuardedWriteError::WriteRowCapExceeded { affected, max_write_rows } => {
                        let detail =
                            GuardedWriteError::WriteRowCapExceeded { affected, max_write_rows };
                        EngineError::MaxWriteRowsExceeded {
                            rows_affected: affected,
                            max_write_rows,
                            sql: format!("{sql} (rolled back SAVEPOINT: {detail})"),
                        }
                        .to_string()
                    }
                    GuardedWriteError::StewardRowDenied { .. } => {
                        self.task.steward_auth = StewardAuthState::Denied;
                        format!(
                            "StewardAuthorizationViolation: attempted {sql_write_op} on a row whose steward policy cell is DENY; DENY rows are physically immutable and no Steward ALLOW can release them (rolled back SAVEPOINT)"
                        )
                    }
                    GuardedWriteError::StewardApprovalRequired { .. }
                    | GuardedWriteError::StewardUnsupportedMultiTableWrite { .. } => {
                        self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                        format!(
                            "StewardAuthorizationViolation: attempted {sql_write_op} on unapproved ASK-gated row without Steward ALLOW (rolled back SAVEPOINT)"
                        )
                    }
                    GuardedWriteError::QueryCancelled => {
                        format!("SQL write interrupted ({interrupt_code}, rolled back): {e}")
                    }
                    GuardedWriteError::Database(ref db_err)
                        if matches!(
                            db_err,
                            sqlx::Error::Database(d) if d.code().as_deref() == Some("9")
                        ) =>
                    {
                        format!("SQL write interrupted ({interrupt_code}, rolled back): {e}")
                    }
                    GuardedWriteError::ReadOnlyBackend => {
                        EngineError::ReadOnlySessionViolation { sql: sql.to_string() }.to_string()
                    }
                    GuardedWriteError::StewardDenied => {
                        "StewardAuthorizationViolation: Steward DENY recorded for current task; WRITE blocked"
                            .to_string()
                    }
                    GuardedWriteError::InvalidWriteSql(_)
                    | GuardedWriteError::Database(_)
                    | GuardedWriteError::Internal(_) => {
                        format!("SQL write error (rolled back): {e}")
                    }
                };
                self.fail_obs(event_id, Mode::Write, err_msg, Some(write_op))
            }
        }
    }
}
