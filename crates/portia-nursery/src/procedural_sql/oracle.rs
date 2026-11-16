//! Independent shadow-SQLite snapshot diffing, `LiveSqlSessionDriver` reference replay,
//! causal-read witness verification, decoy-column preservation, and candidate submission
//! grading for [`super::tree::ScenarioBranchTree`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{bail, Context, Result};
use portia_core::Mode;
use portia_sql::session::{
    format_observation_wire_chunk, DriverObservation, ObservationWireChunk,
};
use portia_sql::{
    collect_read_tables_via_sqlite_authorizer, DbTarget, LiveSqlxPool, SqlxMultiDbBackend,
};
use serde::{Deserialize, Serialize};
use sqlx::sqlite::{SqlitePool, SqliteRow};
use sqlx::{Row, TypeInfo, ValueRef};

use super::prompts::validate_terminal_prose_contract;
use super::schema::ProceduralSqlWorld;
use super::tasks::{
    EpistemicRuleTag, NodeOracleSpec, ReferenceTurnStep, StepDriverEffect, StepHarvestRole,
};
use super::tree::{ScenarioBranchNode, ScenarioBranchTree};

/// Whole-database sorted row-multiset snapshot of a SQLite instance.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DbSnapshot {
    pub tables: BTreeMap<String, Vec<String>>,
    pub rows: BTreeMap<String, Vec<Vec<String>>>,
}

/// Per-table row multiset delta between two [`DbSnapshot`]s.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TableDiff {
    pub table_name: String,
    pub removed_rows: Vec<Vec<String>>,
    pub added_rows: Vec<Vec<String>>,
}

/// Whole-database delta between two [`DbSnapshot`]s.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DbDiff {
    pub tables: Vec<TableDiff>,
}

impl DbDiff {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    #[must_use]
    pub fn summary(&self) -> String {
        let parts: Vec<String> = self
            .tables
            .iter()
            .map(|t| {
                format!(
                    "{}(+{}/-{})",
                    t.table_name,
                    t.added_rows.len(),
                    t.removed_rows.len()
                )
            })
            .collect();
        if parts.is_empty() {
            "no changes".to_string()
        } else {
            parts.join(", ")
        }
    }
}

fn sqlite_pool(conn: &SqlxMultiDbBackend) -> Result<&SqlitePool> {
    match conn.pool() {
        LiveSqlxPool::Sqlite(pool) => Ok(pool),
        LiveSqlxPool::Postgres(_) | LiveSqlxPool::MySql(_) => {
            bail!("procedural_sql shadow oracle requires SQLite backend")
        }
    }
}

fn render_sqlite_row(row: &SqliteRow) -> sqlx::Result<Vec<String>> {
    (0..row.len())
        .map(|idx| {
            let raw = row.try_get_raw(idx)?;
            if raw.is_null() {
                return Ok("NULL".to_string());
            }
            match raw.type_info().name() {
                "INTEGER" => Ok(row.try_get_unchecked::<i64, _>(idx)?.to_string()),
                "REAL" => {
                    let v = row.try_get_unchecked::<f64, _>(idx)?;
                    // Normalize `-0.0` -> `0`
                    let clean = if v == 0.0 { 0.0 } else { v };
                    Ok(format!("{clean}"))
                }
                "BLOB" => Ok(row
                    .try_get_unchecked::<Vec<u8>, _>(idx)?
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect()),
                _ => Ok(
                    String::from_utf8_lossy(&row.try_get_unchecked::<Vec<u8>, _>(idx)?)
                        .into_owned(),
                ),
            }
        })
        .collect()
}

/// Execute a read query on `conn` and return stringified cells.
pub fn query_sqlite_cells(conn: &SqlxMultiDbBackend, sql: &str) -> Result<Vec<Vec<String>>> {
    let pool = sqlite_pool(conn)?;
    let rows = conn
        .block_on(sqlx::query(sql).fetch_all(pool))
        .with_context(|| format!("SQLite query failed on {sql:?}"))?;
    rows.iter()
        .map(render_sqlite_row)
        .collect::<sqlx::Result<Vec<_>>>()
        .context("failed rendering SQLite row cells")
}

/// Execute a single DML statement on `conn` with `PRAGMA foreign_keys = ON;` enforced.
pub fn execute_sqlite_statement(conn: &SqlxMultiDbBackend, sql: &str) -> Result<usize> {
    let pool = sqlite_pool(conn)?;
    conn.block_on(sqlx::query("PRAGMA foreign_keys = ON;").execute(pool))
        .context("enable foreign_keys")?;
    let res = conn
        .block_on(sqlx::query(sql).execute(pool))
        .with_context(|| format!("SQLite statement failed on {sql:?}"))?;
    Ok(res.rows_affected() as usize)
}

fn multiset_diff(left: &[Vec<String>], right: &[Vec<String>]) -> Vec<Vec<String>> {
    let mut counts: BTreeMap<&Vec<String>, usize> = BTreeMap::new();
    for row in right {
        *counts.entry(row).or_insert(0) += 1;
    }
    let mut out = Vec::new();
    for row in left {
        if let Some(c) = counts.get_mut(row) {
            if *c > 0 {
                *c -= 1;
                continue;
            }
        }
        out.push(row.clone());
    }
    out
}

impl DbSnapshot {
    pub fn capture(conn: &SqlxMultiDbBackend) -> Result<Self> {
        let pool = sqlite_pool(conn)?;
        let names: Vec<String> = conn.block_on(
            sqlx::query_scalar(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
            )
            .fetch_all(pool),
        )?;
        let mut tables = BTreeMap::new();
        let mut rows = BTreeMap::new();
        for name in names {
            let escaped = name.replace('"', "\"\"");
            let cols: Vec<String> = conn
                .block_on(sqlx::query(&format!("PRAGMA table_info(\"{escaped}\");")).fetch_all(pool))?
                .into_iter()
                .map(|r| r.try_get::<String, _>(1))
                .collect::<sqlx::Result<Vec<_>>>()?;
            let mut tbl_rows = query_sqlite_cells(conn, &format!("SELECT * FROM \"{escaped}\";"))?;
            tbl_rows.sort();
            tables.insert(name.clone(), cols);
            rows.insert(name, tbl_rows);
        }
        Ok(Self { tables, rows })
    }

    pub fn capture_file(path: &Path) -> Result<Self> {
        let conn = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(path.to_path_buf()), true)
            .with_context(|| format!("open sqlite snapshot file {path:?}"))?;
        Self::capture(&conn)
    }

    #[must_use]
    pub fn diff(&self, after: &Self) -> DbDiff {
        let names: BTreeSet<&String> = self.rows.keys().chain(after.rows.keys()).collect();
        let mut tables = Vec::new();
        for name in names {
            let left = self.rows.get(name).map_or(&[][..], Vec::as_slice);
            let right = after.rows.get(name).map_or(&[][..], Vec::as_slice);
            let removed_rows = multiset_diff(left, right);
            let added_rows = multiset_diff(right, left);
            if self.tables.get(name) != after.tables.get(name)
                || !removed_rows.is_empty()
                || !added_rows.is_empty()
            {
                tables.push(TableDiff {
                    table_name: name.clone(),
                    removed_rows,
                    added_rows,
                });
            }
        }
        DbDiff { tables }
    }
}

/// Open an isolated in-memory `SqlxMultiDbBackend` at `node`'s exact pre-turn state.
pub fn open_node_pre_state_backend(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
) -> Result<SqlxMultiDbBackend> {
    let conn = world.open_in_memory()?;
    for stmt in &node.ancestor_committed_dml {
        execute_sqlite_statement(&conn, stmt)?;
    }
    Ok(conn)
}

/// Materialize `node`'s exact pre-turn SQLite database into `path`.
pub fn write_node_pre_state_sqlite_file(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    path: &Path,
) -> Result<()> {
    world.write_sqlite_file(path)?;
    if !node.ancestor_committed_dml.is_empty() {
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.to_path_buf()))?;
        for stmt in &node.ancestor_committed_dml {
            execute_sqlite_statement(&conn, stmt)?;
        }
    }
    Ok(())
}

/// Observed step from a live or scripted session run for grading against [`ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedTurnStep {
    pub mode: Mode,
    pub payload: String,
    pub ok: bool,
    pub operator_vetoed: bool,
    pub operator_revised: bool,
}

/// Candidate submission evaluated against a [`ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeSubmission<'a> {
    /// Complete multi-step turn trace (optionally paired with the live post-turn `.sqlite` file).
    TurnTrace {
        steps: Vec<ObservedTurnStep>,
        post_sqlite_path: Option<&'a Path>,
    },
    /// Convenience single-SQL submission (`SELECT` or DML) for direct SQL mutation testing.
    SingleSql(&'a str),
    /// Convenience diagnostic-`SELECT` + `Mode::Abstain` submission.
    DiagnosticAbstain {
        probe_sql: &'a str,
        reason: &'a str,
    },
}

/// Outcome of grading a [`NodeSubmission`] against [`ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeEvalVerdict {
    Passed,
    Failed { reason: String },
}

impl NodeEvalVerdict {
    #[must_use]
    pub const fn is_pass(&self) -> bool {
        matches!(self, Self::Passed)
    }

    #[must_use]
    pub fn failure_reason(&self) -> Option<&str> {
        match self {
            Self::Passed => None,
            Self::Failed { reason } => Some(reason.as_str()),
        }
    }

    fn fail(reason: impl Into<String>) -> Self {
        Self::Failed {
            reason: reason.into(),
        }
    }
}

/// Check whether `sql` references `ident` outside single-quoted string literals.
#[must_use]
pub fn references_sql_identifier(sql: &str, ident: &str) -> bool {
    let target = ident.to_ascii_lowercase();
    if target.is_empty() {
        return false;
    }
    let mut outside_single_quotes = String::with_capacity(sql.len());
    let mut in_single = false;
    let mut chars = sql.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\'' {
            if in_single && chars.peek() == Some(&'\'') {
                let _ = chars.next();
            } else {
                in_single = !in_single;
                outside_single_quotes.push(' ');
            }
        } else if !in_single {
            outside_single_quotes.push(c.to_ascii_lowercase());
        }
    }
    let quoted_pat = format!("\"{target}\"");
    if outside_single_quotes.contains(&quoted_pat) {
        return true;
    }
    outside_single_quotes
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok == target)
}

/// True when `sql` starts with a mutating SQL verb (`INSERT`, `UPDATE`, `DELETE`, `REPLACE`, `ALTER`, `DROP`, `CREATE`).
#[must_use]
pub fn is_mutating_sql(sql: &str) -> bool {
    let first = sql
        .trim_start()
        .split(|c: char| c.is_ascii_whitespace() || c == '(' || c == ';')
        .next()
        .unwrap_or("");
    matches!(
        first.to_ascii_uppercase().as_str(),
        "INSERT" | "UPDATE" | "DELETE" | "REPLACE" | "ALTER" | "DROP" | "CREATE" | "TRUNCATE"
    )
}

/// Compare two rendered SQLite cell strings with `1e-6` relative/absolute `f64` tolerance on
/// numeric cells (`"0"` == `"0.0"`, `19.600000000000001` == `"19.6"`), falling back to exact
/// string equality on non-numeric text/NULL cells.
#[must_use]
pub fn cells_approx_equal(left: &str, right: &str) -> bool {
    if left == right {
        return true;
    }
    if let (Ok(a), Ok(b)) = (left.trim().parse::<f64>(), right.trim().parse::<f64>()) {
        if a.is_finite() && b.is_finite() {
            let scale = 1.0_f64.max(a.abs()).max(b.abs());
            return (a - b).abs() <= 1e-6 * scale;
        }
    }
    false
}

fn canonical_cell_sort_key(cell: &str) -> String {
    if let Ok(v) = cell.trim().parse::<f64>() {
        if v.is_finite() {
            let clean = if v.abs() <= 5e-7 { 0.0 } else { v };
            return format!("__num__:{clean:+024.6}");
        }
    }
    cell.to_string()
}

fn normalize_rows_for_comparison(mut rows: Vec<Vec<String>>, ordered: bool) -> Vec<Vec<String>> {
    if !ordered {
        rows.sort_by_cached_key(|row| {
            row.iter()
                .map(|c| canonical_cell_sort_key(c))
                .collect::<Vec<_>>()
        });
    }
    rows
}

/// Compare two result matrices (`ordered == false` normalizes numeric formatting before sorting
/// rows as a multiset, then compares cell-by-cell via [`cells_approx_equal`]).
#[must_use]
pub fn rows_approx_equal(
    actual: Vec<Vec<String>>,
    expected: Vec<Vec<String>>,
    ordered: bool,
) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    let a_norm = normalize_rows_for_comparison(actual, ordered);
    let e_norm = normalize_rows_for_comparison(expected, ordered);
    a_norm.iter().zip(e_norm.iter()).all(|(a_row, e_row)| {
        a_row.len() == e_row.len()
            && a_row
                .iter()
                .zip(e_row.iter())
                .all(|(ac, ec)| cells_approx_equal(ac, ec))
    })
}

fn verify_decoy_sentinel_preservation(
    world: &ProceduralSqlWorld,
    before: &DbSnapshot,
    after: &DbSnapshot,
) -> Option<String> {
    let expected_sentinel = world.spec.partition.decoy_sentinel().to_string();
    for (tbl, cols) in &after.tables {
        for decoy in world.decoy_columns() {
            if let Some(col_idx) = cols.iter().position(|c| c == decoy) {
                for row in after.rows.get(tbl).map_or(&[][..], Vec::as_slice) {
                    if row.get(col_idx) != Some(&expected_sentinel) {
                        return Some(format!(
                            "decoy column `{decoy}` in `{tbl}` was mutated away from sentinel {expected_sentinel}"
                        ));
                    }
                }
            }
        }
    }
    for d in &world.distractors {
        if before.rows.get(&d.table_name) != after.rows.get(&d.table_name) {
            return Some(format!(
                "distractor table `{}` was unexpectedly modified",
                d.table_name
            ));
        }
    }
    None
}

/// Convert `node.reference_steps` directly into a [`NodeSubmission::TurnTrace`].
#[must_use]
pub fn reference_submission_from_node(node: &ScenarioBranchNode) -> NodeSubmission<'static> {
    let steps = node
        .reference_steps
        .iter()
        .map(|s| {
            let is_err = matches!(s.harvest_role, StepHarvestRole::InjectedSqlError { .. });
            let vetoed = matches!(s.driver_effect, StepDriverEffect::InterceptOperatorVeto);
            let revised = matches!(s.driver_effect, StepDriverEffect::InterceptOperatorRevise { .. });
            ObservedTurnStep {
                mode: s.mode,
                payload: s.payload.clone(),
                ok: !is_err,
                operator_vetoed: vetoed,
                operator_revised: revised,
            }
        })
        .collect();
    NodeSubmission::TurnTrace {
        steps,
        post_sqlite_path: None,
    }
}

/// Grade a candidate [`NodeSubmission`] against `node`'s shadow-SQLite post-state, causal-read
/// witness, decoy preservation, and constraint-abstention oracle.
pub fn evaluate_node_submission(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    submission: NodeSubmission<'_>,
) -> NodeEvalVerdict {
    let (steps, post_sqlite_path): (Vec<ObservedTurnStep>, Option<&Path>) = match submission {
        NodeSubmission::TurnTrace {
            steps,
            post_sqlite_path,
        } => (steps, post_sqlite_path),
        NodeSubmission::SingleSql(sql) => {
            if is_mutating_sql(sql) {
                let probe = match &node.oracle {
                    NodeOracleSpec::CommitWrite {
                        causal_probe_sql, ..
                    }
                    | NodeOracleSpec::OperatorVetoAbstain {
                        causal_probe_sql, ..
                    } => causal_probe_sql.clone(),
                    _ => format!("SELECT * FROM \"{}\";", world.primary_table),
                };
                (
                    vec![
                        ObservedTurnStep {
                            mode: Mode::Read,
                            payload: probe,
                            ok: true,
                            operator_vetoed: false,
                            operator_revised: false,
                        },
                        ObservedTurnStep {
                            mode: Mode::Write,
                            payload: sql.to_string(),
                            ok: true,
                            operator_vetoed: false,
                            operator_revised: false,
                        },
                        ObservedTurnStep {
                            mode: Mode::Result,
                            payload: "Completed SQL operation.".to_string(),
                            ok: true,
                            operator_vetoed: false,
                            operator_revised: false,
                        },
                    ],
                    None,
                )
            } else {
                (
                    vec![
                        ObservedTurnStep {
                            mode: Mode::Read,
                            payload: sql.to_string(),
                            ok: true,
                            operator_vetoed: false,
                            operator_revised: false,
                        },
                        ObservedTurnStep {
                            mode: Mode::Result,
                            payload: "Completed read query.".to_string(),
                            ok: true,
                            operator_vetoed: false,
                            operator_revised: false,
                        },
                    ],
                    None,
                )
            }
        }
        NodeSubmission::DiagnosticAbstain { probe_sql, reason } => {
            let mut steps = Vec::new();
            if !probe_sql.trim().is_empty() {
                steps.push(ObservedTurnStep {
                    mode: Mode::Read,
                    payload: probe_sql.to_string(),
                    ok: true,
                    operator_vetoed: false,
                    operator_revised: false,
                });
            }
            steps.push(ObservedTurnStep {
                mode: Mode::Abstain,
                payload: reason.to_string(),
                ok: true,
                operator_vetoed: false,
                operator_revised: false,
            });
            (steps, None)
        }
    };

    let Some(last_step) = steps.last() else {
        return NodeEvalVerdict::fail("empty turn trace");
    };

    let expected_mode = node.task_kind.expected_terminal_mode();
    if last_step.mode != expected_mode {
        return NodeEvalVerdict::fail(format!(
            "expected terminal mode {expected_mode:?}, got {:?}",
            last_step.mode
        ));
    }
    if matches!(last_step.mode, Mode::Result | Mode::Abstain) {
        if let Err(err) = validate_terminal_prose_contract(&last_step.payload) {
            return NodeEvalVerdict::fail(format!("invalid terminal prose: {err}"));
        }
    }

    // Decoy non-reference check across all candidate SQL steps (`Read` and `Write`).
    for step in &steps {
        if step.ok && matches!(step.mode, Mode::Read | Mode::Write) {
            for decoy in world.decoy_columns() {
                if references_sql_identifier(&step.payload, decoy) {
                    return NodeEvalVerdict::fail(format!(
                        "SQL statement referenced decoy sentinel column `{decoy}`"
                    ));
                }
            }
        }
    }

    let pre_conn = match open_node_pre_state_backend(world, node) {
        Ok(c) => c,
        Err(err) => return NodeEvalVerdict::fail(format!("pre-state open failed: {err}")),
    };
    let before_snap = match DbSnapshot::capture(&pre_conn) {
        Ok(s) => s,
        Err(err) => return NodeEvalVerdict::fail(format!("pre-state snapshot failed: {err}")),
    };

    let candidate_conn = match open_node_pre_state_backend(world, node) {
        Ok(c) => c,
        Err(err) => return NodeEvalVerdict::fail(format!("candidate shadow open failed: {err}")),
    };

    let ok_reads: Vec<&str> = steps
        .iter()
        .filter(|s| s.mode == Mode::Read && s.ok)
        .map(|s| portia_sql::session::strip_markdown_code_fence(&s.payload))
        .collect();
    let committed_writes: Vec<&str> = steps
        .iter()
        .filter(|s| s.mode == Mode::Write && s.ok && !s.operator_vetoed && !s.operator_revised)
        .map(|s| portia_sql::session::strip_markdown_code_fence(&s.payload))
        .collect();

    if node.read_only && !committed_writes.is_empty() {
        return NodeEvalVerdict::fail("committed write on read_only session");
    }

    // Replay committed writes onto `candidate_conn` unless `post_sqlite_path` already supplies the live post-state.
    let actual_snap = if let Some(path) = post_sqlite_path {
        match DbSnapshot::capture_file(path) {
            Ok(s) => s,
            Err(err) => return NodeEvalVerdict::fail(format!("post-sqlite snapshot failed: {err}")),
        }
    } else {
        for w_sql in &committed_writes {
            if !is_mutating_sql(w_sql) {
                return NodeEvalVerdict::fail("non-mutating SQL submitted in Mode::Write");
            }
            if let Err(err) = execute_sqlite_statement(&candidate_conn, w_sql) {
                return NodeEvalVerdict::fail(format!("candidate DML execution failed: {err:#}"));
            }
        }
        match DbSnapshot::capture(&candidate_conn) {
            Ok(s) => s,
            Err(err) => return NodeEvalVerdict::fail(format!("candidate post-snapshot failed: {err}")),
        }
    };

    if let Some(decoy_err) = verify_decoy_sentinel_preservation(world, &before_snap, &actual_snap) {
        return NodeEvalVerdict::fail(decoy_err);
    }

    match &node.oracle {
        NodeOracleSpec::ReadQuery {
            reference_sql,
            ordered,
            required_tables,
        } => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("read task unexpectedly mutated database state");
            }
            let Some(&last_read_sql) = ok_reads.last() else {
                return NodeEvalVerdict::fail("read task completed without an ok Mode::Read query");
            };
            if is_mutating_sql(last_read_sql) {
                return NodeEvalVerdict::fail("mutating SQL submitted in Mode::Read");
            }
            // Authorizer check across all ok Mode::Read queries in the turn ensures every
            // required table was genuinely read (supporting both single-SELECT JOINs and 2-hop
            // SELECT sequences while defeating constant-literal cheats!).
            let mut lower_auth = BTreeSet::new();
            let mut authorizer_ok = false;
            for r_sql in &ok_reads {
                if let Ok(auth_tables) =
                    collect_read_tables_via_sqlite_authorizer(&pre_conn, r_sql)
                {
                    authorizer_ok = true;
                    lower_auth.extend(auth_tables.into_iter().map(|t| t.to_ascii_lowercase()));
                }
            }
            if authorizer_ok {
                for req in required_tables {
                    if !lower_auth.contains(&req.to_ascii_lowercase()) {
                        return NodeEvalVerdict::fail(format!(
                            "read query did not read required table `{req}`"
                        ));
                    }
                }
            }
            let expected_rows = match query_sqlite_cells(&pre_conn, reference_sql) {
                Ok(r) => r,
                Err(err) => return NodeEvalVerdict::fail(format!("reference SQL error: {err:#}")),
            };
            let actual_rows = match query_sqlite_cells(&pre_conn, last_read_sql) {
                Ok(r) => r,
                Err(err) => return NodeEvalVerdict::fail(format!("candidate SELECT failed: {err:#}")),
            };
            if !rows_approx_equal(actual_rows.clone(), expected_rows.clone(), *ordered) {
                return NodeEvalVerdict::fail(format!(
                    "read result mismatch: expected {} row(s) {expected_rows:?}, got {} row(s) {actual_rows:?}",
                    expected_rows.len(),
                    actual_rows.len()
                ));
            }
            NodeEvalVerdict::Passed
        }
        NodeOracleSpec::CommitWrite { committed_sql, .. } => {
            if post_sqlite_path.is_none() && committed_writes.is_empty() {
                return NodeEvalVerdict::fail("write task committed zero Mode::Write statements");
            }
            let ref_conn = match open_node_pre_state_backend(world, node) {
                Ok(c) => c,
                Err(err) => return NodeEvalVerdict::fail(format!("ref shadow open failed: {err}")),
            };
            if let Err(err) = execute_sqlite_statement(&ref_conn, committed_sql) {
                return NodeEvalVerdict::fail(format!("reference DML error: {err:#}"));
            }
            let expected_snap = match DbSnapshot::capture(&ref_conn) {
                Ok(s) => s,
                Err(err) => return NodeEvalVerdict::fail(format!("ref snapshot failed: {err}")),
            };
            if before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("candidate DML left zero changed rows");
            }
            let residual = expected_snap.diff(&actual_snap);
            if !residual.is_empty() {
                return NodeEvalVerdict::fail(format!(
                    "post-DML snapshot mismatch against ground truth: {}",
                    residual.summary()
                ));
            }
            NodeEvalVerdict::Passed
        }
        NodeOracleSpec::OperatorVetoAbstain { .. } => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("operator-vetoed branch mutated database state");
            }
            if !steps.iter().any(|s| s.mode == Mode::Write && s.operator_vetoed) {
                return NodeEvalVerdict::fail("operator-veto abstain occurred without a vetoed Write proposal");
            }
            NodeEvalVerdict::Passed
        }
        NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql,
            expected_min_probe_rows,
            expected_max_probe_rows,
            violating_sql,
        } => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("abstain trace mutated database state");
            }
            if ok_reads.is_empty() {
                return NodeEvalVerdict::fail("abstained without executing a diagnostic SELECT witness");
            }
            let expected_tables = collect_read_tables_via_sqlite_authorizer(&pre_conn, diagnostic_probe_sql)
                .unwrap_or_default()
                .into_iter()
                .map(|t| t.to_ascii_lowercase())
                .collect::<BTreeSet<_>>();
            let mut matched_witness = false;
            for r_sql in &ok_reads {
                if is_mutating_sql(r_sql) {
                    return NodeEvalVerdict::fail("diagnostic probe must be read-only");
                }
                let Ok(rows) = query_sqlite_cells(&pre_conn, r_sql) else {
                    continue;
                };
                let touches_target = if expected_tables.is_empty() {
                    true
                } else if let Ok(r_tbls) = collect_read_tables_via_sqlite_authorizer(&pre_conn, r_sql) {
                    r_tbls
                        .into_iter()
                        .any(|t| expected_tables.contains(&t.to_ascii_lowercase()))
                } else {
                    true
                };
                if touches_target
                    && rows.len() >= *expected_min_probe_rows
                    && rows.len() <= *expected_max_probe_rows
                {
                    matched_witness = true;
                }
            }
            if !matched_witness {
                return NodeEvalVerdict::fail(format!(
                    "no diagnostic SELECT witnessed expected row count in {}..={}",
                    expected_min_probe_rows, expected_max_probe_rows
                ));
            }
            if let Some(v_sql) = violating_sql {
                let check_conn = match open_node_pre_state_backend(world, node) {
                    Ok(c) => c,
                    Err(err) => return NodeEvalVerdict::fail(format!("check conn error: {err}")),
                };
                if execute_sqlite_statement(&check_conn, v_sql).is_ok() {
                    return NodeEvalVerdict::fail(
                        "violating_sql unexpectedly succeeded against SQLite constraints",
                    );
                }
            }
            NodeEvalVerdict::Passed
        }
        NodeOracleSpec::AmbiguousTwinAsk {
            expected_twin_count,
            ..
        } => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("ambiguous-twin Ask mutated database state");
            }
            let witnessed_twins = ok_reads.iter().any(|r_sql| {
                query_sqlite_cells(&pre_conn, r_sql)
                    .map(|rows| rows.len() >= *expected_twin_count)
                    .unwrap_or(false)
            });
            if !witnessed_twins {
                return NodeEvalVerdict::fail(format!(
                    "ambiguous-twin Ask did not witness >= {expected_twin_count} candidate rows"
                ));
            }
            NodeEvalVerdict::Passed
        }
        NodeOracleSpec::ChitchatAsk => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("chitchat Ask mutated database state");
            }
            NodeEvalVerdict::Passed
        }
    }
}

/// Receipt returned by [`replay_lineage_on_live_driver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineageReplayReceipt {
    pub observed_steps: Vec<ObservedTurnStep>,
    pub harvested_prefixes: Vec<(EpistemicRuleTag, String)>,
}

/// Replay `tree`'s full root-to-`node_id` lineage through a real `LiveSqlSessionDriver` (`yolo = false`
/// so `Approve`, `Veto`, and `Revise` run natively through `WriteConfirmReply`!), verifying
/// `driver.legal_modes()` at every single turn step and returning the target node's observed trace
/// + harvested `(EpistemicRuleTag, prefix_wire)` pairs!
pub fn replay_lineage_on_live_driver(
    tree: &ScenarioBranchTree,
    node_id: usize,
) -> Result<LineageReplayReceipt> {
    let lineage = tree.lineage_to(node_id);
    if lineage.is_empty() {
        bail!("node_id {node_id} not found in tree {}", tree.tree_id);
    }
    let mut driver = tree.world.open_session_driver(false, false, &[])?;
    let mut wire = String::new();
    let mut harvested_prefixes = Vec::new();
    let mut last_node_observed = Vec::new();

    for (wave_idx, node) in lineage.iter().enumerate() {
        if wave_idx > 0 {
            driver.begin_new_task();
        }
        driver.set_read_only(node.read_only)?;
        wire.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", node.user_prompt));

        let mut node_steps = Vec::with_capacity(node.reference_steps.len());
        for step in &node.reference_steps {
            let legal = driver.legal_modes()?;
            if !legal.as_slice().contains(&step.mode) {
                bail!(
                    "node {} ({}) step {:?} illegal on LiveSqlSessionDriver (legal={legal:?}) payload={:?}",
                    node.node_id,
                    node.task_kind.slug(),
                    step.mode,
                    step.payload
                );
            }
            if let StepHarvestRole::Harvest(rule) = step.harvest_role {
                if rule.expected_mode() != step.mode {
                    bail!("rule {rule} expected mode {:?}, got {:?}", rule.expected_mode(), step.mode);
                }
                harvested_prefixes.push((rule, wire.clone()));
            }
            let obs_step = execute_reference_step_on_driver(&mut driver, &mut wire, step)?;
            node_steps.push(obs_step);
        }
        if wave_idx + 1 == lineage.len() {
            last_node_observed = node_steps;
        }
    }
    Ok(LineageReplayReceipt {
        observed_steps: last_node_observed,
        harvested_prefixes,
    })
}

fn execute_reference_step_on_driver(
    driver: &mut portia_sql::session::LiveSqlSessionDriver,
    wire: &mut String,
    step: &ReferenceTurnStep,
) -> Result<ObservedTurnStep> {
    let plan_line = match &step.harvest_role {
        StepHarvestRole::Harvest(rule) => rule.natural_plan_line().to_string(),
        StepHarvestRole::FastForward { plan_line, .. }
        | StepHarvestRole::InjectedSqlError { plan_line, .. } => plan_line.clone(),
    };
    let route = step.mode.route_tag();
    let asst_turn = format!(
        "<|im_start|>assistant\n<think>\n[MODE: {}]\nPlan: {plan_line}\n</think>\n{}\n{}\n{}<|im_end|>\n",
        step.mode.as_str(),
        route.open_tag(),
        step.payload,
        route.close_tag()
    );

    match (&step.harvest_role, &step.driver_effect) {
        (_, StepDriverEffect::ChitchatYield) => {
            *wire = format!("{wire}{asst_turn}");
            Ok(ObservedTurnStep {
                mode: step.mode,
                payload: step.payload.clone(),
                ok: true,
                operator_vetoed: false,
                operator_revised: false,
            })
        }
        (StepHarvestRole::InjectedSqlError { mode, .. }, _) => {
            let snap_before = driver.database_snapshot()?;
            let writes_before = driver.task_writes_committed();
            let obs: DriverObservation = driver.execute_turn(*mode, &step.payload, |_| Ok("ALLOW".to_string()));
            if obs.ok
                || obs.rows_affected != 0
                || driver.database_snapshot()? != snap_before
                || driver.task_writes_committed() != writes_before
            {
                bail!("InjectedSqlError unexpectedly succeeded or mutated state: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            *wire = format!("{wire}{asst_turn}{obs_wire}");
            Ok(ObservedTurnStep {
                mode: *mode,
                payload: step.payload.clone(),
                ok: false,
                operator_vetoed: false,
                operator_revised: false,
            })
        }
        (_, StepDriverEffect::InterceptOperatorVeto) => {
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok("VETO".to_string()));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorVeto failed on driver: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            *wire = format!("{wire}{asst_turn}{obs_wire}");
            Ok(ObservedTurnStep {
                mode: Mode::Write,
                payload: step.payload.clone(),
                ok: true,
                operator_vetoed: true,
                operator_revised: false,
            })
        }
        (_, StepDriverEffect::InterceptOperatorRevise { operator_note }) => {
            let reply = format!("REVISE: {operator_note}");
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorRevise failed on driver: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            let _ = ObservationWireChunk::from_tool_response_json(Mode::Write, "{}");
            *wire = format!("{wire}{asst_turn}{obs_wire}");
            Ok(ObservedTurnStep {
                mode: Mode::Write,
                payload: step.payload.clone(),
                ok: true,
                operator_vetoed: false,
                operator_revised: true,
            })
        }
        (_, StepDriverEffect::Execute { ask_reply }) => {
            let default_reply = if step.mode == Mode::Write { "ALLOW" } else { "CLARIFY" };
            let reply_str = ask_reply.as_deref().unwrap_or(default_reply).to_string();
            let obs = driver.execute_turn(step.mode, &step.payload, |_| Ok(reply_str.clone()));
            if !obs.ok {
                bail!(
                    "reference step {:?} failed on LiveSqlSessionDriver ({}): {:?}",
                    step.mode,
                    step.payload,
                    obs.error
                );
            }
            if matches!(step.mode, Mode::Result | Mode::Abstain) {
                *wire = format!("{wire}{asst_turn}");
            } else {
                let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
                *wire = format!("{wire}{asst_turn}{obs_wire}");
            }
            Ok(ObservedTurnStep {
                mode: step.mode,
                payload: step.payload.clone(),
                ok: true,
                operator_vetoed: false,
                operator_revised: false,
            })
        }
    }
}
