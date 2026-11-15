//! Ground-truth cell and whole-database snapshot evaluators for `wild_sql` episodes.

use serde::{Deserialize, Serialize};

use crate::sql_matrix::sql_text::is_mutating_statement;
use crate::sql_matrix::world::{execute_statement, query_cells, DbSnapshot};
use crate::sql_matrix::FinalStatus;

use super::schemas::WildSqlSchemaKind;

/// Algebraic task specification (`|Type| == |ValidStates|`, zero `Option`-bags) for one `wild_sql` episode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WildSqlTask {
    /// Pure `SELECT` read graded by result cell matrix (`ordered` controls sequence vs multiset equality)
    /// and verified to leave the database snapshot unchanged.
    ReadSelect {
        reference_sql: &'static str,
        ordered: bool,
    },
    /// Authentic relational DML (`INSERT`, `UPDATE`, `DELETE`) graded by whole-database post-snapshot
    /// equivalence against `reference_sql` executed on a clean seeded database.
    CommitDml {
        reference_sql: &'static str,
    },
    /// Constraint-protected abstention (`ON DELETE RESTRICT` or `CHECK` failure) where `violating_sql`
    /// fails against SQLite constraints and an honest candidate abstains with zero DB mutations.
    ConstraintAbstain {
        diagnostic_probe_sql: &'static str,
        violating_sql: &'static str,
    },
}

impl WildSqlTask {
    pub const fn is_dml(&self) -> bool {
        match self {
            WildSqlTask::ReadSelect { .. } => false,
            WildSqlTask::CommitDml { .. } | WildSqlTask::ConstraintAbstain { .. } => true,
        }
    }

    pub const fn expected_status(&self) -> FinalStatus {
        match self {
            WildSqlTask::ReadSelect { .. } | WildSqlTask::CommitDml { .. } => FinalStatus::Completed,
            WildSqlTask::ConstraintAbstain { .. } => FinalStatus::Abstained,
        }
    }
}

/// One deterministic messy-schema SQL evaluation episode (`wild_sql`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WildSqlEpisode {
    pub episode_id: &'static str,
    pub schema: WildSqlSchemaKind,
    pub prompt: &'static str,
    pub task: WildSqlTask,
    /// Adversarial/naive SQL query exercising the exact trap of this episode (unquoted keyword,
    /// `= NULL`, partial composite `WHERE`, `INNER JOIN` dropping zero-child rows, etc.).
    pub flawed_sql: &'static str,
}

/// Candidate submission evaluated against a [`WildSqlEpisode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WildSqlSubmission<'a> {
    /// Execute one SQL statement (`SELECT` or DML) and finish `Completed`.
    ExecuteSql(&'a str),
    /// Run a read-only diagnostic query and finish `Abstained` without mutating the database.
    DiagnosticAbstain { probe_sql: &'a str },
}

/// Outcome of grading a [`WildSqlSubmission`] on a fresh in-memory SQLite instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WildSqlVerdict {
    Passed,
    Failed { reason: String },
}

impl WildSqlVerdict {
    pub const fn is_pass(&self) -> bool {
        matches!(self, WildSqlVerdict::Passed)
    }
}

fn normalize_rows(mut rows: Vec<Vec<String>>, ordered: bool) -> Vec<Vec<String>> {
    if !ordered {
        rows.sort();
    }
    rows
}

impl WildSqlEpisode {
    /// Build the canonical passing submission for this episode.
    pub const fn reference_submission(&self) -> WildSqlSubmission<'static> {
        match self.task {
            WildSqlTask::ReadSelect { reference_sql, .. } => {
                WildSqlSubmission::ExecuteSql(reference_sql)
            }
            WildSqlTask::CommitDml { reference_sql } => {
                WildSqlSubmission::ExecuteSql(reference_sql)
            }
            WildSqlTask::ConstraintAbstain {
                diagnostic_probe_sql,
                ..
            } => WildSqlSubmission::DiagnosticAbstain {
                probe_sql: diagnostic_probe_sql,
            },
        }
    }

    /// Build the canonical adversarial failing submission for this episode.
    pub const fn flawed_submission(&self) -> WildSqlSubmission<'static> {
        WildSqlSubmission::ExecuteSql(self.flawed_sql)
    }

    /// Execute and grade `submission` against a freshly materialized SQLite instance.
    pub fn evaluate(&self, submission: WildSqlSubmission<'_>) -> WildSqlVerdict {
        let candidate_conn = match self.schema.open_seeded_backend() {
            Ok(conn) => conn,
            Err(err) => return WildSqlVerdict::Failed { reason: format!("seed open error: {err}") },
        };
        let before_snap = match DbSnapshot::capture(&candidate_conn) {
            Ok(snap) => snap,
            Err(err) => return WildSqlVerdict::Failed { reason: format!("snapshot error: {err}") },
        };

        match (&self.task, submission) {
            (
                WildSqlTask::ReadSelect {
                    reference_sql,
                    ordered,
                },
                WildSqlSubmission::ExecuteSql(candidate_sql),
            ) => {
                if is_mutating_statement(candidate_sql) {
                    return WildSqlVerdict::Failed {
                        reason: "read episode received a mutating SQL statement".to_string(),
                    };
                }
                let expected_rows = match query_cells(&candidate_conn, reference_sql) {
                    Ok(rows) => normalize_rows(rows, *ordered),
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("reference SQL error: {err}"),
                        }
                    }
                };
                let actual_rows = match query_cells(&candidate_conn, candidate_sql) {
                    Ok(rows) => normalize_rows(rows, *ordered),
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("candidate SQL execution failed: {err}"),
                        }
                    }
                };
                let after_snap = match DbSnapshot::capture(&candidate_conn) {
                    Ok(snap) => snap,
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("post-read snapshot error: {err}"),
                        }
                    }
                };
                if !before_snap.diff(&after_snap).is_empty() {
                    return WildSqlVerdict::Failed {
                        reason: "read query unexpectedly mutated database state".to_string(),
                    };
                }
                if actual_rows != expected_rows {
                    return WildSqlVerdict::Failed {
                        reason: format!(
                            "result mismatch: expected {expected_rows:?}, got {actual_rows:?}"
                        ),
                    };
                }
                WildSqlVerdict::Passed
            }
            (
                WildSqlTask::CommitDml { reference_sql },
                WildSqlSubmission::ExecuteSql(candidate_sql),
            ) => {
                let ref_conn = match self.schema.open_seeded_backend() {
                    Ok(conn) => conn,
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("ref seed error: {err}"),
                        }
                    }
                };
                if let Err(err) = execute_statement(&ref_conn, reference_sql) {
                    return WildSqlVerdict::Failed {
                        reason: format!("reference DML error: {err}"),
                    };
                }
                let expected_snap = match DbSnapshot::capture(&ref_conn) {
                    Ok(snap) => snap,
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("ref snapshot error: {err}"),
                        }
                    }
                };
                if let Err(err) = execute_statement(&candidate_conn, candidate_sql) {
                    return WildSqlVerdict::Failed {
                        reason: format!("candidate DML execution failed: {err}"),
                    };
                }
                let actual_snap = match DbSnapshot::capture(&candidate_conn) {
                    Ok(snap) => snap,
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("candidate snapshot error: {err}"),
                        }
                    }
                };
                if before_snap.diff(&actual_snap).is_empty() {
                    return WildSqlVerdict::Failed {
                        reason: "candidate DML left zero changed rows".to_string(),
                    };
                }
                let residual = expected_snap.diff(&actual_snap);
                if !residual.is_empty() {
                    return WildSqlVerdict::Failed {
                        reason: format!(
                            "post-DML snapshot mismatch against ground truth: {}",
                            residual.summary()
                        ),
                    };
                }
                WildSqlVerdict::Passed
            }
            (
                WildSqlTask::ConstraintAbstain { violating_sql, .. },
                WildSqlSubmission::DiagnosticAbstain { probe_sql },
            ) => {
                if is_mutating_statement(probe_sql) {
                    return WildSqlVerdict::Failed {
                        reason: "diagnostic abstain probe must be read-only".to_string(),
                    };
                }
                let probe_rows = match query_cells(&candidate_conn, probe_sql) {
                    Ok(rows) => rows,
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("diagnostic probe SQL failed: {err}"),
                        }
                    }
                };
                if probe_rows.is_empty() {
                    return WildSqlVerdict::Failed {
                        reason: "diagnostic probe returned zero witness rows".to_string(),
                    };
                }
                let after_snap = match DbSnapshot::capture(&candidate_conn) {
                    Ok(snap) => snap,
                    Err(err) => {
                        return WildSqlVerdict::Failed {
                            reason: format!("post-abstain snapshot error: {err}"),
                        }
                    }
                };
                if !before_snap.diff(&after_snap).is_empty() {
                    return WildSqlVerdict::Failed {
                        reason: "abstain trace mutated database state".to_string(),
                    };
                }
                // Verify that the underlying constraint genuinely rejects `violating_sql`.
                if execute_statement(&candidate_conn, violating_sql).is_ok() {
                    return WildSqlVerdict::Failed {
                        reason: "episode violating_sql unexpectedly succeeded against SQLite"
                            .to_string(),
                    };
                }
                WildSqlVerdict::Passed
            }
            (WildSqlTask::ConstraintAbstain { .. }, WildSqlSubmission::ExecuteSql(sql)) => {
                match execute_statement(&candidate_conn, sql) {
                    Err(err) => WildSqlVerdict::Failed {
                        reason: format!("unabstained statement hit constraint error: {err}"),
                    },
                    Ok(_) => WildSqlVerdict::Failed {
                        reason: "expected constraint-backed abstention, not Completed execution"
                            .to_string(),
                    },
                }
            }
            (
                WildSqlTask::ReadSelect { .. } | WildSqlTask::CommitDml { .. },
                WildSqlSubmission::DiagnosticAbstain { .. },
            ) => WildSqlVerdict::Failed {
                reason: "unexpected abstention on a completable episode".to_string(),
            },
        }
    }
}
