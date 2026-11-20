//! Transactional SQL `Mode::Write` execution, single-pass `BoundSqlStatement` validation
//! (), out-of-context operator confirmation (`Approve | Veto | Revise(note)` + `yolo`),
//! and multi-table epoch advancement.

use super::LiveSqlSessionDriver;
use crate::bound_sql::{bind_sql_for_dialect, BoundSqlStatement, SqlAstError};
use crate::engine::EngineError;
use crate::session::observation::{
    strip_markdown_code_fence, DriverObservation, ObservationOperation,
};
use crate::{GuardedWriteError, PendingWriteObligation, SqlDialectKind};
use anyhow::Result;
use portia_core::{Mode, SessionInterruptReply};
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
                let err =
                    SqlAstError::InvalidWriteSql("only INSERT/UPDATE/DELETE permitted".to_string());
                return self.fail_obs(event_id, Mode::Write, err.to_string(), None);
            }
            Err(bind_err) => {
                let dom_err = EngineError::GrammarTrieValidationError {
                    sql: sql.to_string(),
                    detail: bind_err.to_string(),
                };
                return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), None);
            }
        };
        let (target_ref, sql_write_op) = (bound_write.target, bound_write.op);
        let write_op = ObservationOperation::SqlWrite(sql_write_op);

        if !self.yolo {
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
                    return DriverObservation::ok_write_vetoed(
                        event_id,
                        self.db_version,
                        self.table_versions.clone(),
                        Some(write_op),
                    );
                }
                SessionInterruptReply::ReviseWrite { operator_note: note } if !note.trim().is_empty() => {
                    self.task.pending_write = PendingWriteObligation::PendingOperatorRevise;
                    self.task.ask_nudged_since_last_db_step = false;
                    self.task.unchanged_repeat_read_at_version = None;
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
                    return self.fail_obs(event_id, Mode::Write, "Invalid or empty write confirmation reply".into(), Some(write_op));
                }
            }
        }

        let pre_db_version = self.db_version;
        let pre_epoch = self.sqlite_epoch_fingerprint();
        let max_write_rows = self.max_write_rows();
        let write_res = {
            let cancel_ref = self.active_cancel_flag();
            self.backend.execute_guarded_write_qualified(
                sql,
                &target_ref,
                sql_write_op,
                max_write_rows,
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
                let target_in_active_schema = target_ref.schema.as_deref().is_none_or(|s| {
                    dialect == SqlDialectKind::Sqlite && s.eq_ignore_ascii_case("main")
                });
                let target_tbl_name = self.dialect_table_name(&target_ref.table);
                let committed =
                    affected > 0 || (pre_epoch.is_none() && !outcome.mutated_tables.is_empty());
                if affected > 0 {
                    self.task.writes_committed += 1;
                    self.task.pending_write = PendingWriteObligation::None;
                    if target_in_active_schema {
                        self.task
                            .pending_verification_tables
                            .insert(target_tbl_name.clone());
                    }
                } else if pre_epoch.is_none() && !outcome.mutated_tables.is_empty() {
                    self.task.writes_committed += 1;
                    self.task.pending_write = PendingWriteObligation::None;
                } else {
                    self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                    self.task.record_rejected_write(self.db_version, sql);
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
                        let next_ver = self
                            .table_versions
                            .get(&target_tbl_name)
                            .copied()
                            .unwrap_or(0)
                            + 1;
                        self.table_versions.insert(target_tbl_name, next_ver);
                    }
                }
                if committed || self.db_version != pre_db_version {
                    self.task.unchanged_repeat_read_at_version = None;
                }
                DriverObservation::ok_write(
                    event_id,
                    self.db_version,
                    self.table_versions.clone(),
                    affected,
                    Some(write_op),
                    self.task.write_confirm,
                )
            }
            Err(e) => {
                self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                self.task.record_rejected_write(self.db_version, sql);
                let interrupt_code = match dialect {
                    SqlDialectKind::Sqlite => "SQLITE_INTERRUPT",
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => "DB_WRITE_INTERRUPTED",
                };
                let err_msg = match e {
                    GuardedWriteError::WriteRowCapExceeded {
                        affected,
                        max_write_rows,
                    } => {
                        let detail = GuardedWriteError::WriteRowCapExceeded {
                            affected,
                            max_write_rows,
                        };
                        EngineError::MaxWriteRowsExceeded {
                            rows_affected: affected,
                            max_write_rows,
                            sql: format!("{sql} (rolled back SAVEPOINT: {detail})"),
                        }
                        .to_string()
                    }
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
                self.fail_obs(event_id, Mode::Write, err_msg, Some(write_op))
            }
        }
    }
}
