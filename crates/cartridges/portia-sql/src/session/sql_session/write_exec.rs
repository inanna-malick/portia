//! Transactional SQL `Mode::Write` execution, single-pass `BoundSqlStatement` validation
//! (), out-of-context operator confirmation (`Approve | Veto | Revise(note)` + `yolo`),
//! and multi-table epoch advancement.

use super::LiveSqlSessionDriver;
use crate::bound_sql::{bind_sql_for_dialect, BoundSqlStatement, SqlAstError};
use crate::engine::EngineError;
use crate::session::observation::{
    strip_markdown_code_fence, DriverObservation, ObservationOperation, WriteCommitReceipt,
};
use crate::{GuardedWriteError, PendingWriteObligation, SqlDialectKind};
use anyhow::Result;
use portia_core::{Mode, SessionInterruptReply, SessionWritePolicy};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

impl LiveSqlSessionDriver {
    pub(super) fn exec_write(
        &mut self,
        event_id: String,
        raw_sql: &str,
        ask_callback: &mut dyn FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> DriverObservation {
        self.sync_external_mutations();
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();
        if self.is_read_only() {
            let dom_err = EngineError::ReadOnlySessionViolation {
                sql: sql.to_string(),
            };
            return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), None);
        }
        if self.task.write_confirm.is_vetoed() {
            return self.fail_obs(
                event_id,
                Mode::Write,
                "WriteConfirmationVetoed: operator vetoed [MODE: WRITE] for current task; WRITE blocked"
                    .to_string(),
                None,
            );
        }

        let schemas = match self.inspect_schema_metadata() {
            Ok(s) => s,
            Err(e) => {
                return self.fail_obs(
                    event_id,
                    Mode::Write,
                    format!("SchemaDiscoveryError: {e}"),
                    None,
                );
            }
        };
        if schemas.is_empty() {
            let dom_err = EngineError::GrammarTrieValidationError {
                sql: sql.to_string(),
                detail: "Database schema has no user tables".to_string(),
            };
            return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), None);
        }
        let bound_write = match bind_sql_for_dialect(sql, dialect, Some(&schemas)) {
            Ok(BoundSqlStatement::Write(w)) => w,
            Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Probe(_)) => {
                self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                self.task.record_rejected_write(self.db_version, sql);
                let err =
                    SqlAstError::InvalidWriteSql("only INSERT/UPDATE/DELETE permitted".to_string());
                return self.fail_obs(event_id, Mode::Write, err.to_string(), None);
            }
            Err(bind_err) => {
                self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                self.task.record_rejected_write(self.db_version, sql);
                let dom_err = EngineError::GrammarTrieValidationError {
                    sql: sql.to_string(),
                    detail: bind_err.to_string(),
                };
                return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), None);
            }
        };
        let (target_ref, sql_write_op) = (bound_write.target, bound_write.op);
        let write_op = ObservationOperation::SqlWrite(sql_write_op);

        match self.write_policy {
            SessionWritePolicy::ReadOnly => {
                let dom_err = EngineError::ReadOnlySessionViolation {
                    sql: sql.to_string(),
                };
                return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), None);
            }
            SessionWritePolicy::YoloWrites => {}
            SessionWritePolicy::ConfirmWrites => {
                let raw_reply = match ask_callback(sql) {
                    Ok(r) => r,
                    Err(e) => {
                        self.rollback_event_id();
                        return self.fail_obs(
                            event_id,
                            Mode::Write,
                            format!("{e:#}"),
                            Some(write_op),
                        );
                    }
                };
                match raw_reply {
                    SessionInterruptReply::ApproveWrite => {}
                    SessionInterruptReply::VetoWrite => {
                        self.task.record_operator_veto();
                        self.task.unchanged_repeat_read_at_version = None;
                        self.task.nonverify_reads_at_version = None;
                        return DriverObservation::ok_write_vetoed(
                            event_id,
                            self.db_version,
                            self.table_versions.clone(),
                            Some(write_op),
                        );
                    }
                    SessionInterruptReply::ReviseWrite {
                        operator_note: note,
                    } if !note.trim().is_empty() => {
                        self.task.pending_write = PendingWriteObligation::PendingOperatorRevise;
                        self.task.ask_nudged_since_last_db_step = false;
                        self.task.unchanged_repeat_read_at_version = None;
                        self.task.nonverify_reads_at_version = None;
                        return DriverObservation::ok_write_revised(
                            event_id,
                            self.db_version,
                            self.table_versions.clone(),
                            Some(write_op),
                            note,
                        );
                    }
                    SessionInterruptReply::ReviseWrite { .. }
                    | SessionInterruptReply::ClarifyAnswer(_)
                    | SessionInterruptReply::PrematureAskNudge(_)
                    | SessionInterruptReply::YieldTerminalAsk => {
                        self.rollback_event_id();
                        return self.fail_obs(
                            event_id,
                            Mode::Write,
                            "Invalid or empty write confirmation reply".into(),
                            Some(write_op),
                        );
                    }
                }
            }
        }

        let pre_db_version = self.db_version;
        let write_res = {
            let cancel_ref = self.active_cancel_flag();
            self.backend.execute_guarded_write_qualified(
                sql,
                &target_ref,
                sql_write_op,
                self.task.write_confirm,
                Some(cancel_ref),
            )
        };
        let _ = self.oneshot_interrupt.swap(false, Ordering::SeqCst);
        self.task.ask_nudged_since_last_db_step = false;

        match write_res {
            Ok(outcome) => {
                let affected = outcome.rows_affected;
                if let Some(dv) = self.backend.sqlite_data_version() {
                    self.last_sqlite_data_version = dv;
                }
                self.last_sqlite_file_change_counter = self.backend.sqlite_file_change_counter();
                let target_in_active_schema = target_ref.schema.as_deref().is_none_or(|s| {
                    dialect == SqlDialectKind::Sqlite && s.eq_ignore_ascii_case("main")
                });
                let target_tbl_name = self.dialect_table_name(&target_ref.table);
                let has_sqlite_delta = outcome.sqlite_epoch_delta.is_some();
                let (touched, sqlite_epoch_changed) = match outcome.sqlite_epoch_delta {
                    Some(delta) => {
                        let net_tables: BTreeSet<_> = delta
                            .net_changed_tables
                            .into_iter()
                            .filter(|qref| qref.schema.is_none())
                            .map(|qref| self.dialect_table_name(qref.table))
                            .collect();
                        let changed = !net_tables.is_empty() || delta.sequence_changed;
                        (net_tables, changed)
                    }
                    None => (BTreeSet::new(), false),
                };
                let has_mutated_tables = !outcome.mutated_tables.is_empty();
                let active_mutated: BTreeSet<_> = outcome
                    .mutated_tables
                    .into_iter()
                    .filter(|qref| qref.schema.is_none())
                    .map(|qref| self.dialect_table_name(qref.table))
                    .collect();
                let committed = affected > 0
                    || sqlite_epoch_changed
                    || (!has_sqlite_delta && has_mutated_tables);

                if has_sqlite_delta {
                    if sqlite_epoch_changed {
                        self.db_version += 1;
                        for tbl in &touched {
                            let next_ver = self.table_versions.get(tbl).copied().unwrap_or(0) + 1;
                            self.table_versions.insert(tbl.clone(), next_ver);
                        }
                    }
                } else if has_mutated_tables {
                    self.db_version += 1;
                    for tbl in &active_mutated {
                        let next_ver = self.table_versions.get(tbl).copied().unwrap_or(0) + 1;
                        self.table_versions.insert(tbl.clone(), next_ver);
                    }
                } else if affected > 0 {
                    self.db_version += 1;
                    if target_in_active_schema {
                        let next_ver = self
                            .table_versions
                            .get(&target_tbl_name)
                            .copied()
                            .unwrap_or(0)
                            + 1;
                        self.table_versions.insert(target_tbl_name.clone(), next_ver);
                    }
                }
                if self.db_version != pre_db_version {
                    if let Ok(mut guard) = self.catalog_metadata_cache.lock() {
                        if let Some(cached) = guard.as_mut() {
                            cached.db_version = self.db_version;
                        }
                    }
                }

                let commit_receipt = if committed {
                    if self.db_version == pre_db_version {
                        // Value-idempotent SQLite write (`affected > 0`, `sqlite_epoch_changed == false`):
                        // keep `db_version` unchanged so `TurnCycleDetector` keeps prior `Mode::Write`
                        // entries armed and outcome summaries report zero net DB changes, while clearing
                        // `seen_reads_at_version` so post-write verification `SELECT *` is unblocked.
                        self.task.seen_reads_at_version = None;
                    }
                    self.task.writes_committed += 1;
                    self.task.pending_write = PendingWriteObligation::None;
                    let mut verification_clause = BTreeSet::new();
                    if target_in_active_schema {
                        verification_clause.insert(target_tbl_name.clone());
                    }
                    verification_clause.extend(touched);
                    verification_clause.extend(active_mutated);
                    self.write_ledger
                        .record_committed_write(verification_clause.clone());
                    let receipt = WriteCommitReceipt {
                        op: Some(sql_write_op),
                        target_table: Some(target_tbl_name),
                        db_version_before: pre_db_version,
                        db_version_after: self.db_version,
                        rows_affected: affected,
                        mutated_tables: verification_clause,
                    };
                    self.task.committed_writes.push(receipt.clone());
                    Some(receipt)
                } else {
                    self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                    self.task.record_rejected_write(self.db_version, sql);
                    None
                };
                if committed || self.db_version != pre_db_version {
                    self.task.unchanged_repeat_read_at_version = None;
                    self.task.nonverify_reads_at_version = None;
                }
                DriverObservation::ok_write(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    affected,
                    Some(write_op),
                    self.task.write_confirm,
                )
                .with_write_commit_receipt(commit_receipt)
            }
            Err(e) => {
                self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                self.task.record_rejected_write(self.db_version, sql);
                let interrupt_code = match dialect {
                    SqlDialectKind::Sqlite => "SQLITE_INTERRUPT",
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => "DB_WRITE_INTERRUPTED",
                };
                let mut err_msg = match e {
                    GuardedWriteError::OperatorVetoed => {
                        "WriteConfirmationVetoed: operator vetoed [MODE: WRITE] for current task; WRITE blocked"
                            .to_string()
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
                        EngineError::ReadOnlySessionViolation {
                            sql: sql.to_string(),
                        }
                        .to_string()
                    }
                    GuardedWriteError::InvalidWriteSql(_)
                    | GuardedWriteError::Database(_)
                    | GuardedWriteError::Internal(_) => {
                        format!("SQL write error (rolled back): {e}")
                    }
                };
                if err_msg.to_ascii_lowercase().contains("foreign key") {
                    let target_key = self.dialect_table_name(&target_ref.table);
                    if let Some(target_schema) = schemas
                        .iter()
                        .find(|s| self.dialect_table_name(&s.table_name) == target_key)
                    {
                        if let Some(hint) = crate::session::observation::format_fk_violation_hint(
                            target_schema,
                            Some(sql_write_op),
                        ) {
                            err_msg.push(' ');
                            err_msg.push_str(&hint);
                        }
                    }
                }
                self.fail_obs(event_id, Mode::Write, err_msg, Some(write_op))
            }
        }
    }
}
