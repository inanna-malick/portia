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

impl LiveSqlSessionDriver {
    pub(super) fn exec_write(
        &mut self,
        event_id: String,
        raw_sql: &str,
        ask_callback: &mut dyn FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> DriverObservation {
        let cancellation = self.operation_cancellation();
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
                "WriteConfirmationVetoed: operator vetoed [MODE: Write] for current task; WRITE blocked"
                    .to_string(),
                None,
            );
        }

        if self.task.has_unverified_write(&self.write_ledger) {
            return self.fail_obs(event_id, Mode::Write,
                "A committed write requires verification via Mode::Read before another mutation".into(), None);
        }

        let schema_version = self.backend.sqlite_schema_version();
        let schemas = match self.inspect_epistemic_schema_state() {
            Ok((_, probed)) => probed,
            Err(e) => {
                return self.fail_obs(
                    event_id,
                    Mode::Write,
                    format!("SchemaDiscoveryError: {e}"),
                    None,
                );
            }
        };
        if matches!(
            crate::parse_normalized_probe_command_typed_for_dialect(sql, dialect),
            Ok(Some(_))
        ) {
            self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
            self.task.record_rejected_write(self.db_version, sql, crate::WriteRejection::Statement);
            let err =
                SqlAstError::InvalidWriteSql("only INSERT/UPDATE/DELETE permitted".to_string());
            return self.fail_obs(event_id, Mode::Write, err.to_string(), None);
        }
        let bound_write = match bind_sql_for_dialect(sql, dialect, Some(&schemas)) {
            Ok(BoundSqlStatement::Write(w)) => w,
            Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Probe(_)) => {
                self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                self.task.record_rejected_write(self.db_version, sql, crate::WriteRejection::Statement);
                let err =
                    SqlAstError::InvalidWriteSql("only INSERT/UPDATE/DELETE permitted".to_string());
                return self.fail_obs(event_id, Mode::Write, err.to_string(), None);
            }
            Err(bind_err) => {
                self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                self.task.record_rejected_write(self.db_version, sql, crate::WriteRejection::Statement);
                let dom_err = EngineError::GrammarTrieValidationError {
                    sql: sql.to_string(),
                    detail: bind_err.to_string(),
                };
                return self.fail_obs(event_id, Mode::Write, dom_err.to_string(), None);
            }
        };
        let all_write_refs =
            || std::iter::once(&bound_write.target).chain(&bound_write.referenced_qualified_tables);
        if let Err(err) = self
            .validate_active_schema_qualifiers(all_write_refs())
            .and_then(|()| {
                self.validate_probed_relations(
                    &schemas,
                    all_write_refs().filter(|qref| {
                        self.disclosed_schemas
                            .contains_key(&self.dialect_table_name(&qref.table))
                    }),
                )
            })
        {
            return self.fail_obs(event_id, Mode::Write, format!("GrammarTrieValidationError: {err}"), None);
        }
        let (target_ref, sql_write_op) = (bound_write.target, bound_write.op);
        let target_tbl_name = self.dialect_table_name(&target_ref.table);
        if self.write_ledger.pending_write_verifications.contains(&target_tbl_name) {
            return self.fail_obs(event_id, Mode::Write,
                "The write target requires verification via Mode::Read before another mutation".into(), None);
        }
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
                    SessionInterruptReply::ApproveWrite => {
                        self.sync_external_mutations();
                        let approve_refs = std::iter::once(&target_ref)
                            .chain(&bound_write.referenced_qualified_tables);
                        if let Err(err) = self
                            .validate_active_schema_qualifiers(approve_refs.clone())
                            .and_then(|()| {
                                self.revalidate_probed_relations(
                                    schema_version,
                                    approve_refs.filter(|qref| {
                                        self.disclosed_schemas.contains_key(
                                            &self.dialect_table_name(&qref.table),
                                        )
                                    }),
                                )
                            })
                        {
                            return self.fail_obs(event_id, Mode::Write, format!("GrammarTrieValidationError: {err}"), None);
                        }
                    }
                    SessionInterruptReply::VetoWrite => {
                        self.task.record_operator_veto();
                        self.task.observations.reset_read_saturation();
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
                        self.task.ask_latch.on_db_step();
                        self.task.observations.reset_read_saturation();
                        return DriverObservation::ok_write_revised(
                            event_id,
                            self.db_version,
                            self.table_versions.clone(),
                            Some(write_op),
                            note,
                        );
                    }
                    SessionInterruptReply::ReviseWrite { .. }
                    | SessionInterruptReply::ClarifyAnswer(_) | SessionInterruptReply::PartialClarification(_)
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
        let write_res = self.backend.execute_guarded_write_qualified(
            sql,
            &target_ref,
            sql_write_op,
            self.task.write_confirm,
            Some(&cancellation),
        );
        match write_res {
            Ok(outcome) => {
                self.task.ask_latch.on_db_step();
                let affected = outcome.rows_affected;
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
                self.reconcile_external_epochs(
                    affected > 0 || sqlite_epoch_changed || has_mutated_tables,
                );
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
                    let next_ver = self.table_versions.get(&target_tbl_name).copied().unwrap_or(0) + 1;
                    self.table_versions.insert(target_tbl_name.clone(), next_ver);
                }
                if self.db_version != pre_db_version {
                    if let Ok(mut guard) = self.catalog_metadata_cache.lock() {
                        if let Some(cached) = guard.as_mut() {
                            cached.db_version = self.db_version;
                        }
                    }
                }

                if committed {
                    self.task.observations.invalidate_after_committed_write(self.db_version);
                    self.task.pending_write = PendingWriteObligation::None;
                    if let Some(read) = self.task.last_read.take() {
                        self.task.invalidated_read_version = Some(read.db_version);
                    }
                    self.task.prior_read = portia_core::PriorReadState::Unread;
                    self.session_last_read = None;
                    let mut mutated_tables = BTreeSet::from([target_tbl_name.clone()]);
                    mutated_tables.extend(touched);
                    mutated_tables.extend(active_mutated);
                    self.write_ledger
                        .record_committed_write(mutated_tables.iter().cloned());
                    let receipt = WriteCommitReceipt {
                        op: Some(sql_write_op),
                        target_table: Some(target_tbl_name),
                        db_version_before: pre_db_version,
                        db_version_after: self.db_version,
                        rows_affected: affected,
                        mutated_tables,
                        effect_coverage: outcome.effect_coverage,
                    };
                    self.task.committed_writes.push(receipt.clone());
                    DriverObservation::ok_committed_write(event_id, self.table_versions.clone(),
                        Some(write_op), self.task.write_confirm, receipt)
                } else {
                    self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                    self.task.record_rejected_write(self.db_version, sql, crate::WriteRejection::Statement);
                    DriverObservation::ok_write(event_id, self.db_version, self.table_versions.clone(),
                        Some(write_op), self.task.write_confirm)
                }
            }
            Err(e) => {
                let interrupt_code = match dialect {
                    SqlDialectKind::Sqlite => "SQLITE_INTERRUPT",
                    SqlDialectKind::Postgres | SqlDialectKind::MySql => "DB_WRITE_INTERRUPTED",
                };
                let cancelled = |error: &GuardedWriteError| format!("SQL write interrupted ({interrupt_code}, rolled back): {error}");
                let mut reason = crate::WriteRejection::Statement;
                let err_msg = match &e {
                    GuardedWriteError::OperatorVetoed => {
                        "WriteConfirmationVetoed: operator vetoed [MODE: Write] for current task; WRITE blocked"
                            .to_string()
                    }
                    GuardedWriteError::QueryCancelled => {
                        return self.fail_obs(event_id, Mode::Write, cancelled(&e), Some(write_op));
                    }
                    GuardedWriteError::Database(sqlx::Error::Database(error))
                        if matches!((dialect, error.code().as_deref()), (SqlDialectKind::Sqlite, Some("9")) |
                            (SqlDialectKind::Postgres, Some("57014")) | (SqlDialectKind::MySql, Some("70100"))) =>
                    {
                        return self.fail_obs(event_id, Mode::Write, cancelled(&e), Some(write_op));
                    }
                    GuardedWriteError::Database(sqlx::Error::Database(error)) => {
                        if error.is_foreign_key_violation() {
                            reason = crate::WriteRejection::ForeignKey { op: sql_write_op, target: target_tbl_name.clone() };
                        } else if dialect == SqlDialectKind::Sqlite && sql_write_op == crate::SqlWriteOp::Delete
                            && error.code().as_deref().and_then(|code| code.parse::<i32>().ok()) == Some(libsqlite3_sys::SQLITE_CONSTRAINT_TRIGGER) {
                            reason = crate::WriteRejection::SqliteTriggerOrDeleteRestrict { target: target_tbl_name.clone() };
                        }
                        let disclosed = schemas.into_iter().map(|schema|
                            (self.dialect_table_name(&schema.table_name), schema)).collect();
                        crate::session::observation::format_constraint_rollback(
                            error.as_ref(), dialect, &target_tbl_name,
                            sql_write_op, &disclosed,
                        ).unwrap_or_else(|| format!("SQL write error (rolled back): {e}"))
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
                self.task.ask_latch.on_db_step();
                self.task.pending_write = PendingWriteObligation::UnresolvedRollback;
                self.task.record_rejected_write(self.db_version, sql, reason);
                self.fail_obs(event_id, Mode::Write, err_msg, Some(write_op))
            }
        }
    }
}
