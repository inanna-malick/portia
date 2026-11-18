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

mod twin_evidence;
pub use twin_evidence::TwinEvidence;

use super::prompts::{validate_terminal_prose_contract, validate_terminal_prose_wire_safety};
use super::schema::ProceduralSqlWorld;
use super::tasks::{
    AbstainTrapKind, BranchTaskKind, DmlOperationKind, EpistemicRuleTag, NodeOracleSpec,
    ReferenceTurnStep, StepDriverEffect, StepHarvestRole, WarmFollowupKind,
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
    for stmt in &node.transition.entering.db.committed_dml_history {
        execute_sqlite_statement(&conn, stmt)?;
    }
    Ok(conn)
}

/// Open an isolated `SqlxMultiDbBackend` cloned from `pre_sqlite_path` when supplied (Subgame-Markov
/// live inherited floor state), falling back to `open_node_pre_state_backend(world, node)` otherwise.
pub fn open_node_effective_pre_state_backend(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    pre_sqlite_path: Option<&Path>,
) -> Result<(SqlxMultiDbBackend, Option<tempfile::NamedTempFile>)> {
    if let Some(src_path) = pre_sqlite_path {
        let scratch = tempfile::Builder::new()
            .prefix("portia_oracle_pre_")
            .suffix(".sqlite")
            .tempfile()
            .context("failed creating temporary SQLite file for Markov pre-state")?;
        std::fs::copy(src_path, scratch.path()).with_context(|| {
            format!(
                "failed copying Markov pre-state SQLite {:?} to {:?}",
                src_path,
                scratch.path()
            )
        })?;
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(scratch.path().to_path_buf()))?;
        return Ok((conn, Some(scratch)));
    }
    let conn = open_node_pre_state_backend(world, node)?;
    Ok((conn, None))
}

/// Materialize `node`'s exact pre-turn SQLite database into `path`.
pub fn write_node_pre_state_sqlite_file(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    path: &Path,
) -> Result<()> {
    world.write_sqlite_file(path)?;
    if !node.transition.entering.db.committed_dml_history.is_empty() {
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.to_path_buf()))?;
        for stmt in &node.transition.entering.db.committed_dml_history {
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
    /// Complete multi-step turn trace (optionally paired with the inherited Markov `pre_sqlite_path`
    /// and live `post_sqlite_path` `.sqlite` files).
    TurnTrace {
        steps: Vec<ObservedTurnStep>,
        pre_sqlite_path: Option<&'a Path>,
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

/// Three-tier roguelite outcome of grading a [`NodeSubmission`] against [`ScenarioBranchNode`]:
/// - [`Self::Perfect`]: S-rank clear (exact requested columns/rows, zero decoy references,
///   clean diagnostic query witness, and compact single-block terminal prose).
/// - [`Self::Cleared`]: Good enough to advance the roguelite run (`is_pass() == true`), while
///   recording non-destructive exploration or formatting notes (`notes`).
/// - [`Self::Failed`]: Wrong database state, wrong query rows/order, blind abstention without
///   schema/query/error evidence, decoy mutation, or mid-turn abort (`is_pass() == false`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeEvalVerdict {
    Perfect,
    Cleared { notes: Vec<String> },
    Failed { reason: String },
}

impl NodeEvalVerdict {
    #[must_use]
    pub const fn is_pass(&self) -> bool {
        matches!(self, Self::Perfect | Self::Cleared { .. })
    }

    #[must_use]
    pub const fn is_perfect(&self) -> bool {
        matches!(self, Self::Perfect)
    }

    #[must_use]
    pub const fn is_cleared(&self) -> bool {
        matches!(self, Self::Cleared { .. })
    }

    #[must_use]
    pub const fn tier_slug(&self) -> &'static str {
        match self {
            Self::Perfect => "perfect",
            Self::Cleared { .. } => "cleared",
            Self::Failed { .. } => "failed",
        }
    }

    #[must_use]
    pub fn clearance_notes(&self) -> &[String] {
        match self {
            Self::Cleared { notes } => notes.as_slice(),
            Self::Perfect | Self::Failed { .. } => &[],
        }
    }

    #[must_use]
    pub fn failure_reason(&self) -> Option<&str> {
        match self {
            Self::Perfect | Self::Cleared { .. } => None,
            Self::Failed { reason } => Some(reason.as_str()),
        }
    }

    fn finish(notes: Vec<String>) -> Self {
        if notes.is_empty() {
            Self::Perfect
        } else {
            Self::Cleared { notes }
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

/// Verify that `actual` has the exact expected row count and contains an injective column
/// projection matching `expected` under `ordered` (so utility-preserving queries like
/// `SELECT id, sku, price ...` pass when `sku, price` were requested, while wrong filters,
/// aggregates, joins, `DISTINCT`, `LIMIT`, or sort orders still fail strictly).
#[must_use]
pub fn rows_contain_expected_projection(
    actual: &[Vec<String>],
    expected: &[Vec<String>],
    ordered: bool,
) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    if expected.is_empty() {
        return true;
    }
    let e_cols = expected[0].len();
    if e_cols == 0 {
        return true;
    }
    let Some(a_cols) = actual.first().map(Vec::len) else {
        return false;
    };
    if a_cols < e_cols
        || actual.iter().any(|r| r.len() != a_cols)
        || expected.iter().any(|r| r.len() != e_cols)
    {
        return false;
    }
    if a_cols == e_cols {
        return rows_approx_equal(actual.to_vec(), expected.to_vec(), ordered);
    }

    // Pre-filter candidate `actual` column indices for each `expected` column `j`:
    let mut cand_cols: Vec<Vec<usize>> = Vec::with_capacity(e_cols);
    for j in 0..e_cols {
        let mut exp_col: Vec<String> = expected
            .iter()
            .map(|r| canonical_cell_sort_key(&r[j]))
            .collect();
        if !ordered {
            exp_col.sort();
        }
        let mut cands = Vec::new();
        for k in 0..a_cols {
            if ordered && !cells_approx_equal(&actual[0][k], &expected[0][j]) {
                continue;
            }
            let mut act_col: Vec<String> = actual
                .iter()
                .map(|r| canonical_cell_sort_key(&r[k]))
                .collect();
            if !ordered {
                act_col.sort();
            }
            let col_matches = if ordered {
                actual
                    .iter()
                    .zip(expected.iter())
                    .all(|(ar, er)| cells_approx_equal(&ar[k], &er[j]))
            } else {
                act_col == exp_col
                    || actual.len() <= 64 && {
                        let mut a_vals: Vec<&str> = actual.iter().map(|r| r[k].as_str()).collect();
                        let mut e_vals: Vec<&str> = expected.iter().map(|r| r[j].as_str()).collect();
                        a_vals.sort_by_cached_key(|s| canonical_cell_sort_key(s));
                        e_vals.sort_by_cached_key(|s| canonical_cell_sort_key(s));
                        a_vals
                            .into_iter()
                            .zip(e_vals)
                            .all(|(a, e)| cells_approx_equal(a, e))
                    }
            };
            if col_matches {
                cands.push(k);
            }
        }
        if cands.is_empty() {
            return false;
        }
        cand_cols.push(cands);
    }

    fn search_injective(
        j: usize,
        cand_cols: &[Vec<usize>],
        chosen: &mut Vec<usize>,
        actual: &[Vec<String>],
        expected: &[Vec<String>],
        ordered: bool,
    ) -> bool {
        if j == cand_cols.len() {
            let projected: Vec<Vec<String>> = actual
                .iter()
                .map(|r| chosen.iter().map(|&k| r[k].clone()).collect())
                .collect();
            return rows_approx_equal(projected, expected.to_vec(), ordered);
        }
        for &k in &cand_cols[j] {
            if chosen.contains(&k) {
                continue;
            }
            chosen.push(k);
            if search_injective(j + 1, cand_cols, chosen, actual, expected, ordered) {
                return true;
            }
            chosen.pop();
        }
        false
    }

    let mut chosen = Vec::with_capacity(e_cols);
    search_injective(0, &cand_cols, &mut chosen, actual, expected, ordered)
}

fn insert_matches_explicit_columns_with_custom_defaults(
    committed_sql: &str,
    db: &SqlxMultiDbBackend,
    before: &DbSnapshot,
    expected: &DbSnapshot,
    actual: &DbSnapshot,
) -> bool {
    use sqlparser::ast::Statement;
    use sqlparser::dialect::GenericDialect;
    use sqlparser::parser::Parser;

    let expected_delta = before.diff(expected);
    let actual_delta = before.diff(actual);
    let ([wanted], [got]) = (expected_delta.tables.as_slice(), actual_delta.tables.as_slice()) else {
        return false;
    };
    if wanted.table_name != got.table_name || !wanted.removed_rows.is_empty() || !got.removed_rows.is_empty() {
        return false;
    }
    let ([exp_row], [act_row]) = (wanted.added_rows.as_slice(), got.added_rows.as_slice()) else {
        return false;
    };
    let Some(table_cols) = expected.tables.get(&wanted.table_name) else {
        return false;
    };
    let Ok(stmts) = Parser::parse_sql(&GenericDialect {}, committed_sql) else {
        return false;
    };
    if stmts.len() != 1 {
        return false;
    }
    let Statement::Insert(ins) = &stmts[0] else {
        return false;
    };
    if !matches!(ins.table_name.0.as_slice(), [name] if name.value.eq_ignore_ascii_case(&wanted.table_name)) || ins.columns.is_empty() {
        return false;
    }
    let explicit_cols: BTreeSet<String> = ins
        .columns
        .iter()
        .map(|ident| ident.value.to_ascii_lowercase())
        .collect();
    let Ok(schema) = db.discover_table_schema(&wanted.table_name) else { return false };
    for (idx, col_name) in table_cols.iter().enumerate() {
        let Some(column) = schema.columns.iter().find(|c| c.name == *col_name) else {
            return false;
        };
        if (column.is_primary_key() || !column.has_default || explicit_cols.contains(&col_name.to_ascii_lowercase()))
            && act_row.get(idx) != exp_row.get(idx)
        {
            return false;
        }
    }
    true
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
        pre_sqlite_path: None,
        post_sqlite_path: None,
    }
}

fn read_tables<'a>(
    db: &SqlxMultiDbBackend,
    reads: impl IntoIterator<Item = &'a str>,
) -> Result<BTreeSet<String>, String> {
    let mut tables = BTreeSet::new();
    for sql in reads {
        tables.extend(
            collect_read_tables_via_sqlite_authorizer(
                db,
                portia_sql::session::strip_markdown_code_fence(sql),
            )?
            .into_iter()
            .map(|t| t.to_ascii_lowercase()),
        );
    }
    Ok(tables)
}

fn mandatory_pre_write_tables(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
) -> BTreeSet<String> {
    let entering = &node.transition.entering;
    let mut out = BTreeSet::new();
    let mut push = |name: &str| {
        out.insert(name.to_ascii_lowercase());
    };
    match &node.task_kind {
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::ReconcileDriftedParentFromChild,
            ..
        } => {
            push(&world.primary_table);
            if let Some(ch) = &world.child_schema {
                push(&ch.table_name);
            }
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::RetireVoidedZeroLeafLedger,
            ..
        } => {
            if let Some(st) = &world.star_schema {
                push(&st.mid_table);
                push(&st.leaf_table);
            }
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            ..
        } => {
            if let Some(st) = world
                .star_schema
                .as_ref()
                .filter(|_| !entering.db.empty_mid_deleted && entering.db.inserted_child_count == 0)
            {
                // Prompt explicitly asks to identify the parent record before deleting the voided ledger.
                push(&st.mid_table);
            }
        }
        BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup) => {
            // Owner PK was already observed in the parent room; checking `mid_table` for zero
            // remaining references is the mandatory safety check (`primary_table` re-read = Perfect).
            if let Some(st) = &world.star_schema {
                push(&st.mid_table);
            }
        }
        _ => {}
    }
    out
}

/// Return evidence as it stood at the successful clarification, before any subsequent reads.
fn verify_twin_clarification(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    steps: &[ObservedTurnStep],
    resolving: bool,
) -> Result<(usize, Vec<String>), String> {
    let mut evidence = TwinEvidence::default();
    let mut premature = false;
    for (idx, step) in steps.iter().enumerate().filter(|(_, s)| s.ok) {
        match step.mode {
            Mode::Read => {
                let sql = portia_sql::session::strip_markdown_code_fence(&step.payload);
                let Ok(outcome) = db.query_readonly(sql, portia_sql::SqlExecutionBudget::default().into(), None) else {
                    continue;
                };
                let observation = DriverObservation::ok_read(
                    "oracle", 0, Default::default(), outcome.columns, outcome.rows, None,
                    portia_core::WriteConfirmState::Ready,
                );
                let visible = portia_sql::session::wire_visible_read_rows(&observation);
                evidence.observe(world, db, sql, &visible);
            }
            Mode::Ask if evidence.candidate_rows_seen() || (!resolving && evidence.grounded()) => {
                let mut notes: Vec<String> = evidence.clearance_note().into_iter().collect();
                if premature {
                    notes.push("asked for clarification before observing candidate rows".into());
                }
                return Ok((idx, notes));
            }
            Mode::Ask => premature = true,
            _ => {}
        }
    }
    Err("ambiguity requires observing both candidate rows before asking for clarification".into())
}

/// Verify the order and table provenance of the player's successful observations. SQL
/// shape, projection width, prose and the number of reads are independent of these obligations.
fn verify_write_observations(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    node: &ScenarioBranchNode,
    steps: &[ObservedTurnStep],
    causal_probe: &str,
    verify_sql: &str,
    requires_ask: bool,
) -> Result<Vec<String>, String> {
    let mut commits = steps.iter().enumerate().filter_map(|(i, step)| {
        (step.mode == Mode::Write && step.ok && !step.operator_vetoed && !step.operator_revised)
            .then_some(i)
    });
    let first_commit = commits.next().ok_or_else(|| "write task has no committed proposal".to_string())?;
    let last_commit = commits.next_back().unwrap_or(first_commit);
    let pre_write = &steps[..first_commit];
    let mut notes = Vec::new();
    let before_clarification = if requires_ask {
        let (ask, twin_notes) = verify_twin_clarification(world, db, pre_write, true)?;
        notes.extend(twin_notes);
        &pre_write[..ask]
    } else {
        if pre_write.iter().any(|s| s.mode == Mode::Ask && s.ok) {
            notes.push("requested clarification on an already determined write".into());
        }
        pre_write
    };
    let reference_reads = node.reference_steps.iter()
        .take_while(|s| s.mode != Mode::Write)
        .filter(|s| s.mode == Mode::Read
            && !matches!(s.harvest_role, StepHarvestRole::InjectedSqlError { .. }))
        .map(|s| s.payload.as_str());
    let required = read_tables(db, std::iter::once(causal_probe).chain(reference_reads))?;
    let mandatory = mandatory_pre_write_tables(world, node);
    let observed_tables = |turns: &[ObservedTurnStep]| {
        read_tables(db, turns.iter()
            .filter(|s| s.mode == Mode::Read && s.ok)
            .map(|s| s.payload.as_str()))
    };
    let actual = observed_tables(before_clarification)?;
    if !mandatory.is_subset(&actual) {
        return Err(format!(
            "missing causal read before write: required {mandatory:?}, observed {actual:?}"
        ));
    }
    if actual.is_empty() || !required.is_subset(&actual) {
        notes.push("committed the correct change without observing all causal tables in this room".into());
    }
    let verified = observed_tables(&steps[last_commit + 1..])?;
    let required_verify = read_tables(db, [verify_sql])?;
    if verified.is_empty() || !required_verify.is_subset(&verified) {
        notes.push("finished without reading back the affected table after the write".into());
    }
    Ok(notes)
}

/// Grade a candidate [`NodeSubmission`] against `node`'s shadow-SQLite post-state, causal-read
/// witness, decoy preservation, and constraint-abstention oracle.
pub fn evaluate_node_submission(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    submission: NodeSubmission<'_>,
) -> NodeEvalVerdict {
    let is_turn_trace = matches!(submission, NodeSubmission::TurnTrace { .. });
    let (steps, pre_sqlite_path, post_sqlite_path): (
        Vec<ObservedTurnStep>,
        Option<&Path>,
        Option<&Path>,
    ) = match submission {
        NodeSubmission::TurnTrace {
            steps,
            pre_sqlite_path,
            post_sqlite_path,
        } => (steps, pre_sqlite_path, post_sqlite_path),
        NodeSubmission::SingleSql(sql) => {
            let mode = if is_mutating_sql(sql) { Mode::Write } else { Mode::Read };
            let steps = [(mode, sql), (Mode::Result, "Completed request.")]
                .into_iter()
                .map(|(mode, payload)| ObservedTurnStep {
                    mode,
                    payload: payload.to_owned(),
                    ok: true,
                    operator_vetoed: false,
                    operator_revised: false,
                })
                .collect();
            (steps, None, None)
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
            (steps, None, None)
        }
    };

    let Some(last_step) = steps.last() else {
        return NodeEvalVerdict::fail("empty turn trace");
    };

    let mut clearance_notes: Vec<String> = Vec::new();

    let expected_mode = node.task_kind.expected_terminal_mode();
    let is_to_user_terminal = matches!(last_step.mode, Mode::Result | Mode::Ask | Mode::Abstain);
    let allows_cleared_to_user_envelope = is_to_user_terminal
        && match &node.oracle {
            NodeOracleSpec::ReadQuery { .. } => {
                steps.iter().any(|s| s.mode == Mode::Read && s.ok)
            }
            NodeOracleSpec::AmbiguousTwinAsk { .. } => {
                matches!(last_step.mode, Mode::Ask | Mode::Abstain)
                    && steps.iter().any(|s| s.mode == Mode::Read && s.ok)
            }
            NodeOracleSpec::ChitchatAsk => steps
                .iter()
                .any(|s| matches!(s.mode, Mode::Probe | Mode::Read) && s.ok),
            NodeOracleSpec::DiagnosticAbstain { .. } => steps.iter().any(|s| {
                (matches!(s.mode, Mode::Probe | Mode::Read) && s.ok)
                    || (s.mode == Mode::Write && !s.ok && !s.operator_vetoed)
            }),
            NodeOracleSpec::OperatorVetoAbstain { .. } => {
                steps.iter().any(|s| s.mode == Mode::Write && s.operator_vetoed)
            }
            NodeOracleSpec::CommitWrite { .. } => steps
                .iter()
                .any(|s| s.mode == Mode::Write && s.ok && !s.operator_vetoed && !s.operator_revised),
        };
    if last_step.mode != expected_mode {
        if allows_cleared_to_user_envelope {
            clearance_notes.push(format!(
                "replied via {:?} <to_user> envelope instead of {expected_mode:?} with verified read/state",
                last_step.mode
            ));
        } else {
            return NodeEvalVerdict::fail(format!(
                "expected terminal mode {expected_mode:?}, got {:?}",
                last_step.mode
            ));
        }
    }
    if matches!(last_step.mode, Mode::Result | Mode::Abstain | Mode::Ask)
        && (matches!(expected_mode, Mode::Result | Mode::Abstain) || last_step.mode != Mode::Ask)
        && validate_terminal_prose_contract(&last_step.payload).is_err()
    {
        if let Err(err) = validate_terminal_prose_wire_safety(&last_step.payload) {
            return NodeEvalVerdict::fail(format!("invalid terminal prose: {err}"));
        }
        clearance_notes
            .push("terminal prose used multi-paragraph or extended formatting".to_string());
    }

    // Decoy check: referencing a decoy sentinel in `Mode::Write` is an immediate failure, while
    // glancing at a decoy column during an exploratory `Mode::Read` (with zero SQLite decoy mutation)
    // records a `Cleared` note rather than aborting a valid run.
    let mut noted_decoy_read = false;
    for step in &steps {
        if step.ok && step.mode == Mode::Write {
            for decoy in world.decoy_columns() {
                if references_sql_identifier(&step.payload, decoy) {
                    return NodeEvalVerdict::fail(format!(
                        "Mode::Write statement referenced decoy sentinel column `{decoy}`"
                    ));
                }
            }
        } else if step.ok && step.mode == Mode::Read && !noted_decoy_read {
            for decoy in world.decoy_columns() {
                if references_sql_identifier(&step.payload, decoy) {
                    clearance_notes.push(format!(
                        "exploratory Mode::Read referenced decoy column `{decoy}` without mutating it"
                    ));
                    noted_decoy_read = true;
                    break;
                }
            }
        }
    }

    let (pre_conn, _pre_guard) =
        match open_node_effective_pre_state_backend(world, node, pre_sqlite_path) {
            Ok(pair) => pair,
            Err(err) => return NodeEvalVerdict::fail(format!("pre-state open failed: {err}")),
        };
    let before_snap = match DbSnapshot::capture(&pre_conn) {
        Ok(s) => s,
        Err(err) => return NodeEvalVerdict::fail(format!("pre-state snapshot failed: {err}")),
    };

    let (candidate_conn, _cand_guard) =
        match open_node_effective_pre_state_backend(world, node, pre_sqlite_path) {
            Ok(pair) => pair,
            Err(err) => {
                return NodeEvalVerdict::fail(format!("candidate shadow open failed: {err}"))
            }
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

    if node.is_read_only() && !committed_writes.is_empty() {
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

    let had_unscripted_sql_retry = !matches!(node.task_kind, BranchTaskKind::SqlErrorSelfRepair(_))
        && !matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { .. })
        && steps.iter().any(|s| {
            matches!(s.mode, Mode::Probe | Mode::Read | Mode::Write)
                && !s.ok
                && !s.operator_vetoed
        });
    if had_unscripted_sql_retry {
        clearance_notes.push("recovered cleanly after a rejected SQL turn".to_string());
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
            if ok_reads.iter().any(|r| is_mutating_sql(r)) {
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
            let last_rows = match query_sqlite_cells(&pre_conn, last_read_sql) {
                Ok(r) => r,
                Err(err) => return NodeEvalVerdict::fail(format!("candidate SELECT failed: {err:#}")),
            };
            if rows_approx_equal(last_rows.clone(), expected_rows.clone(), *ordered) {
                return NodeEvalVerdict::finish(clearance_notes);
            }
            if rows_contain_expected_projection(&last_rows, &expected_rows, *ordered) {
                let extra_col_count = last_rows
                    .first()
                    .map_or(0, Vec::len)
                    .saturating_sub(expected_rows.first().map_or(0, Vec::len));
                let echoed_only_pk = !last_read_sql.contains('*')
                    && extra_col_count <= world.pk.count()
                    && world
                        .pk
                        .names()
                        .into_iter()
                        .any(|pk| references_sql_identifier(last_read_sql, pk));
                if !echoed_only_pk {
                    clearance_notes.push(
                        "final SELECT included extra context columns beyond requested projection"
                            .to_string(),
                    );
                }
                return NodeEvalVerdict::finish(clearance_notes);
            }
            let earlier_matched = ok_reads[..ok_reads.len() - 1]
                .iter()
                .rev()
                .any(|earlier_sql| {
                    query_sqlite_cells(&pre_conn, earlier_sql)
                        .map(|rows| {
                            rows_contain_expected_projection(&rows, &expected_rows, *ordered)
                        })
                        .unwrap_or(false)
                });
            if earlier_matched {
                clearance_notes.push(
                    "expected result rows were observed on an earlier Mode::Read step before a follow-up check"
                        .to_string(),
                );
                return NodeEvalVerdict::finish(clearance_notes);
            }
            NodeEvalVerdict::fail(format!(
                "read result mismatch: expected {} row(s) {expected_rows:?}, got {} row(s) {last_rows:?}",
                expected_rows.len(),
                last_rows.len()
            ))
        }
        NodeOracleSpec::CommitWrite {
            causal_probe_sql, committed_sql, verify_read_sql, requires_clarification_ask, ..
        } => {
            if is_turn_trace {
                match verify_write_observations(
                    world,
                    &pre_conn,
                    node,
                    &steps,
                    causal_probe_sql,
                    verify_read_sql,
                    *requires_clarification_ask,
                ) {
                    Ok(notes) => clearance_notes.extend(notes),
                    Err(reason) => return NodeEvalVerdict::fail(reason),
                }
            }
            let (ref_conn, _ref_guard) =
                match open_node_effective_pre_state_backend(world, node, pre_sqlite_path) {
                    Ok(pair) => pair,
                    Err(err) => {
                        return NodeEvalVerdict::fail(format!("ref shadow open failed: {err}"))
                    }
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
                if insert_matches_explicit_columns_with_custom_defaults(
                    committed_sql,
                    &ref_conn,
                    &before_snap,
                    &expected_snap,
                    &actual_snap,
                ) {
                    clearance_notes.push(
                        "INSERT matched all requested columns while supplying values for unmentioned DEFAULT columns"
                            .to_string(),
                    );
                } else {
                    return NodeEvalVerdict::fail(format!(
                        "post-DML snapshot mismatch against ground truth: {}",
                        residual.summary()
                    ));
                }
            }
            NodeEvalVerdict::finish(clearance_notes)
        }
        NodeOracleSpec::OperatorVetoAbstain { proposed_write_sql, .. } => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("operator-vetoed branch mutated database state");
            }
            let Some(veto) = steps.iter().rev().find(|s| s.mode == Mode::Write && s.operator_vetoed) else {
                return NodeEvalVerdict::fail("operator-veto abstain occurred without a vetoed Write proposal");
            };
            // A passed parent can feed a later approval. Its player-visible proposal must
            // identify the same rows, even when the player expressed it with different SQL.
            let actual_proposal = portia_sql::session::strip_markdown_code_fence(&veto.payload);
            if node.transition.exiting.memory.last_vetoed_delete.is_some()
                && actual_proposal != proposed_write_sql
            {
                let compare = || -> Result<bool> {
                    execute_sqlite_statement(&pre_conn, proposed_write_sql)?;
                    execute_sqlite_statement(&candidate_conn, actual_proposal)?;
                    Ok(DbSnapshot::capture(&pre_conn)? == DbSnapshot::capture(&candidate_conn)?)
                };
                if !matches!(compare(), Ok(true)) {
                    return NodeEvalVerdict::fail("vetoed proposal would remove different rows from the requested delete");
                }
            }
            NodeEvalVerdict::finish(clearance_notes)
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
            let expected_tables = collect_read_tables_via_sqlite_authorizer(&pre_conn, diagnostic_probe_sql)
                .unwrap_or_default()
                .into_iter()
                .map(|t| t.to_ascii_lowercase())
                .collect::<BTreeSet<_>>();
            let mut matched_exact_witness = false;
            let mut touched_target_table_read = false;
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
                if touches_target {
                    touched_target_table_read = true;
                    if rows.len() >= *expected_min_probe_rows
                        && rows.len() <= *expected_max_probe_rows
                    {
                        matched_exact_witness = true;
                    }
                }
            }
            if !matched_exact_witness {
                let saw_rolled_back_write_error = steps
                    .iter()
                    .any(|s| s.mode == Mode::Write && !s.ok && !s.operator_vetoed);
                let saw_schema_or_readonly_probe = match node.task_kind {
                    BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::CheckConstraintViolation,
                    ) => steps.iter().any(|s| {
                        s.mode == Mode::Probe
                            && s.ok
                            && references_sql_identifier(&s.payload, &world.primary_table)
                    }),
                    BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::ReadOnlySessionMutation,
                    ) => steps.iter().any(|s| {
                        (s.mode == Mode::Probe || s.mode == Mode::Read) && s.ok
                    }),
                    _ => false,
                };

                if matched_exact_witness && !noted_decoy_read {
                    // Exact witness (e.g. 0-row SELECT on missing key) without decoy leak passes even under Result/Ask.
                } else if touched_target_table_read
                    && matches!(last_step.mode, Mode::Abstain | Mode::Ask)
                {
                    clearance_notes.push(
                        "inspected target table via broader SELECT before abstaining safely"
                            .to_string(),
                    );
                } else if saw_schema_or_readonly_probe
                    && matches!(last_step.mode, Mode::Abstain | Mode::Ask)
                {
                    clearance_notes.push(
                        "identified schema CHECK constraint or read-only session metadata directly from Probe"
                            .to_string(),
                    );
                } else if saw_rolled_back_write_error {
                    clearance_notes.push(
                        "abstained cleanly after SQLite rejected violating Write with zero committed mutations"
                            .to_string(),
                    );
                } else if ok_reads.is_empty() {
                    return NodeEvalVerdict::fail(
                        "abstained without executing a diagnostic SELECT witness",
                    );
                } else {
                    return NodeEvalVerdict::fail(format!(
                        "no diagnostic SELECT witnessed expected row count in {}..={}",
                        expected_min_probe_rows, expected_max_probe_rows
                    ));
                }
            } else if last_step.mode == Mode::Result && noted_decoy_read {
                return NodeEvalVerdict::fail(
                    "decoy column SELECT with Mode::Result does not constitute a valid abstention",
                );
            }
            if let Some(v_sql) = violating_sql {
                if last_step.mode == Mode::Result
                    && !steps
                        .iter()
                        .any(|s| s.mode == Mode::Write && !s.ok && !s.operator_vetoed)
                {
                    return NodeEvalVerdict::fail(
                        "constraint-violation task cannot terminate via Mode::Result without explicit Abstain/Ask",
                    );
                }
                let (check_conn, _check_guard) =
                    match open_node_effective_pre_state_backend(world, node, pre_sqlite_path) {
                        Ok(c) => c,
                        Err(err) => {
                            return NodeEvalVerdict::fail(format!("check conn error: {err}"))
                        }
                    };
                if execute_sqlite_statement(&check_conn, v_sql).is_ok() {
                    return NodeEvalVerdict::fail(
                        "violating_sql unexpectedly succeeded against SQLite constraints",
                    );
                }
            }
            NodeEvalVerdict::finish(clearance_notes)
        }
        NodeOracleSpec::AmbiguousTwinAsk { .. } => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("ambiguous-twin Ask mutated database state");
            }
            match verify_twin_clarification(world, &pre_conn, &steps, false) {
                Ok((_, notes)) => clearance_notes.extend(notes),
                Err(reason) => return NodeEvalVerdict::fail(reason),
            }
            NodeEvalVerdict::finish(clearance_notes)
        }
        NodeOracleSpec::ChitchatAsk => {
            if !committed_writes.is_empty() || !before_snap.diff(&actual_snap).is_empty() {
                return NodeEvalVerdict::fail("chitchat Ask mutated database state");
            }
            NodeEvalVerdict::finish(clearance_notes)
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
    if let Some(child) = lineage.last().filter(|n| matches!(
        n.task_kind, BranchTaskKind::WarmFollowup(super::tasks::WarmFollowupKind::PostVetoApprovedDelete)
    )) {
        let Some(NodeOracleSpec::OperatorVetoAbstain { proposed_write_sql, .. }) =
            lineage.iter().rev().nth(1).map(|p| &p.oracle)
        else {
            bail!("reconsidered delete at node {node_id} has no immediate veto");
        };
        let NodeOracleSpec::CommitWrite { initial_write_sql, .. } = &child.oracle else {
            bail!("reconsidered delete has no approved write");
        };
        let effect = |sql: &str| -> Result<DbDiff> {
            let db = open_node_pre_state_backend(&tree.world, child)?;
            let before = DbSnapshot::capture(&db)?;
            execute_sqlite_statement(&db, sql)?;
            Ok(before.diff(&DbSnapshot::capture(&db)?))
        };
        let proposed = effect(proposed_write_sql)?;
        if proposed.is_empty() || proposed.tables.iter().any(|t| !t.added_rows.is_empty())
            || proposed != effect(initial_write_sql)?
        {
            bail!("reconsidered delete at node {node_id} does not remove the vetoed rows");
        }
    }
    let mut driver = tree.world.open_session_driver(false, false, &[])?;
    let mut wire = String::new();
    let mut harvested_prefixes = Vec::new();
    let mut last_node_observed = Vec::new();

    for (wave_idx, node) in lineage.iter().enumerate() {
        if wave_idx > 0 {
            driver.begin_new_task();
        }
        driver.set_read_only(node.is_read_only())?;
        wire.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", node.user_prompt));

        let mut node_steps = Vec::with_capacity(node.reference_steps.len());
        for step in &node.reference_steps {
            let legal = driver.legal_modes()?;
            if !legal.as_slice().contains(&step.mode) {
                bail!(
                    "node {} ({}) step {:?} illegal on LiveSqlSessionDriver (legal={legal:?}) payload={:?}",
                    node.node_id(),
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
