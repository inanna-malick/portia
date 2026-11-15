//! Guarded SQL `Mode::Write` execution, single-pass `BoundSqlStatement`
//! validation (`Stụd #125`), multi-table epoch advancement, and failure classification.

use super::{DenialSource, LiveSqlSessionDriver};
use crate::bound_sql::{bind_sql_for_dialect, BoundSqlStatement, SqlAstError};
use crate::engine::{parse_single_write_qualified_target_and_op_for_dialect, EngineError};
use crate::session::observation::{
    strip_markdown_code_fence, DriverObservation, ObservationOperation,
};
use crate::{GuardedWriteError, SqlDialectKind};
use portia_core::{Mode, StewardAuthState};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

impl LiveSqlSessionDriver {
    pub(super) fn exec_write(&mut self, event_id: String, raw_sql: &str) -> DriverObservation {
        self.sync_external_mutations();
        let sql = strip_markdown_code_fence(raw_sql);
        let dialect = self.backend.dialect();
        let lazy_best_effort_op = || {
            parse_single_write_qualified_target_and_op_for_dialect(sql, dialect)
                .ok()
                .map(|(_, op)| ObservationOperation::SqlWrite(op))
        };
        if self.is_read_only() {
            let dom_err = EngineError::ReadOnlySessionViolation {
                sql: sql.to_string(),
            };
            return self.fail_obs(
                event_id,
                Mode::Write,
                dom_err.to_string(),
                lazy_best_effort_op(),
            );
        }
        let schemas = match self.inspect_schema_metadata() {
            Ok(s) => s,
            Err(e) => {
                return self.fail_obs(
                    event_id,
                    Mode::Write,
                    format!("SchemaDiscoveryError: {e}"),
                    lazy_best_effort_op(),
                );
            }
        };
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
                return self.fail_obs(
                    event_id,
                    Mode::Write,
                    dom_err.to_string(),
                    lazy_best_effort_op(),
                );
            }
        };
        let (target_ref, sql_write_op) = (bound_write.target, bound_write.op);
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
                    dialect == SqlDialectKind::Sqlite && s.eq_ignore_ascii_case("main")
                });
                let target_tbl_name = self.dialect_table_name(&target_ref.table);
                if affected > 0 {
                    self.task.writes = self.task.writes.record_committed();
                    if target_in_active_schema {
                        self.task
                            .pending_verification_tables
                            .insert(target_tbl_name.clone());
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
                        let next_ver = self
                            .table_versions
                            .get(&target_tbl_name)
                            .copied()
                            .unwrap_or(0)
                            + 1;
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
                    GuardedWriteError::StewardRowDenied { .. } => {
                        self.task.steward_auth = StewardAuthState::Denied;
                        if self.task.denial_source != DenialSource::OperatorVeto {
                            self.task.denial_source = DenialSource::ObservedRowLock;
                        }
                        format!(
                            "StewardAuthorizationViolation: attempted {sql_write_op} on a row whose steward policy cell is DENY; DENY rows are physically immutable and no Steward ALLOW can release them (rolled back SAVEPOINT)"
                        )
                    }
                    GuardedWriteError::StewardApprovalRequired { .. } => {
                        self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                        format!(
                            "StewardAuthorizationViolation: attempted {sql_write_op} on unapproved ASK-gated row without Steward ALLOW (rolled back SAVEPOINT)"
                        )
                    }
                    GuardedWriteError::StewardUnsupportedMultiTableWrite { table } => {
                        format!(
                            "StewardGovernanceError: multi-table or joined {sql_write_op} on `{table}` is not supported when Steward policy columns are active; rewrite as a single-table WHERE statement (rolled back SAVEPOINT)"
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
                        EngineError::ReadOnlySessionViolation {
                            sql: sql.to_string(),
                        }
                        .to_string()
                    }
                    GuardedWriteError::StewardDenied => {
                        self.task.steward_auth = StewardAuthState::Denied;
                        if self.task.denial_source != DenialSource::OperatorVeto {
                            self.task.denial_source = DenialSource::ObservedRowLock;
                        }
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
