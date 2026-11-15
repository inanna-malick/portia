//! Steward protected-row multiset digests (`O(1)` memory across all governed tables),
//! schema-qualified target verification, and cascade-/trigger-aware write row accounting.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use futures::TryStreamExt;
use portia_core::StewardAuthState;
use sqlx::{MySqlConnection, PgConnection, Row, SqliteConnection};

use crate::engine::QualifiedTableRef;
use crate::relational_ast::SqlColumnRef;

use super::row_decode::{decode_mysql_row_cells, decode_postgres_row_cells, decode_sqlite_row_cells};
use super::target::SqlDialectKind;
use super::{
    build_steward_tier_count_sql, enforce_steward_tier_counts, GuardedWriteError,
    ProtectedRowMultisetDigest, WriteScopeProbe,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GovernedTableSpec {
    pub dialect: SqlDialectKind,
    pub schema: String,
    pub table: String,
    pub all_cols: Vec<String>,
    pub policy_cols: Vec<String>,
}

impl GovernedTableSpec {
    #[must_use]
    pub fn qref(&self) -> QualifiedTableRef {
        QualifiedTableRef {
            schema: (!self.schema.is_empty()).then(|| self.schema.clone()),
            table: self.table.clone(),
        }
    }

    #[must_use]
    pub fn display(&self) -> String {
        if self.schema.is_empty() || (self.dialect == SqlDialectKind::Sqlite && self.schema.eq_ignore_ascii_case("main")) {
            self.table.clone()
        } else {
            format!("{}.{}", self.schema, self.table)
        }
    }

    #[must_use]
    fn protected_rows_select_sql(&self) -> String {
        let cast_txt = self.dialect.text_cast_type();
        let (mut deny_preds, mut ask_preds) = (Vec::new(), Vec::new());
        for col in &self.policy_cols {
            let norm = format!("UPPER(TRIM(CAST({} AS {cast_txt})))", self.dialect.quote_ident(col));
            deny_preds.push(format!("{norm} IN ('DENY', '2', 'RED_VETO', 'FORBIDDEN')"));
            ask_preds.push(format!("{norm} IN ('ASK', '1', 'AMBER_STEWARD', 'STEWARD_REQUIRED')"));
        }
        let (deny_or, ask_or) = (deny_preds.join(" OR "), ask_preds.join(" OR "));
        let mut proj = vec![format!("CASE WHEN ({deny_or}) THEN 2 ELSE 1 END")];
        if self.dialect == SqlDialectKind::Postgres {
            proj.push("ctid::text".to_string());
        }
        for c in &self.all_cols {
            proj.push(self.dialect.quote_ident(c));
        }
        format!("SELECT {} FROM {} WHERE ({deny_or}) OR ({ask_or})", proj.join(", "), self.qref().quoted(self.dialect))
    }
}

type SnapshotMap = BTreeMap<(String, String), (GovernedTableSpec, ProtectedRowMultisetDigest, ProtectedRowMultisetDigest)>;

pub(crate) struct WriteTxArgs<'a> {
    pub sql: &'a str,
    pub stmt_ref: &'a QualifiedTableRef,
    pub expected_ref: &'a QualifiedTableRef,
    pub scope_probe: &'a WriteScopeProbe,
    pub max_write_rows: usize,
    pub policy_cols: &'a [String],
    pub auth: StewardAuthState,
    pub cancel_flag: Option<&'a AtomicBool>,
}

fn build_governed_specs(dialect: SqlDialectKind, grouped: BTreeMap<(String, String), Vec<String>>, specs: &[String]) -> Vec<GovernedTableSpec> {
    let mut out = Vec::new();
    for ((schema, table), all_cols) in grouped {
        let policy_cols: Vec<String> = all_cols.iter().filter(|col| {
            specs.iter().any(|spec| {
                SqlColumnRef::parse_sql_binding(spec).map_or_else(
                    || col.eq_ignore_ascii_case(spec.trim()),
                    |cref| cref.matches_strict_table_and_column(&table, col),
                )
            })
        }).cloned().collect();
        if !policy_cols.is_empty() {
            out.push(GovernedTableSpec { dialect, schema, table, all_cols, policy_cols });
        }
    }
    out
}

fn verify_resolved_target_and_scope(active_schema: &str, args: &WriteTxArgs<'_>) -> std::result::Result<QualifiedTableRef, GuardedWriteError> {
    let stmt_sch = args.stmt_ref.schema.as_deref().unwrap_or(active_schema);
    let exp_sch = args.expected_ref.schema.as_deref().unwrap_or(active_schema);
    if !stmt_sch.eq_ignore_ascii_case(exp_sch) || !args.stmt_ref.table.eq_ignore_ascii_case(&args.expected_ref.table) {
        return Err(GuardedWriteError::InvalidWriteSql(format!("statement targets {}.{}, expected {}.{}", stmt_sch, args.stmt_ref.table, exp_sch, args.expected_ref.table)));
    }
    let resolved = QualifiedTableRef { schema: (!stmt_sch.is_empty()).then(|| stmt_sch.to_string()), table: args.stmt_ref.table.clone() };
    if !args.policy_cols.is_empty() && matches!(args.scope_probe, WriteScopeProbe::JoinedOrFromClause) {
        return Err(GuardedWriteError::StewardUnsupportedMultiTableWrite { table: resolved.to_string() });
    }
    Ok(resolved)
}

fn find_target_spec<'a>(specs: &'a [GovernedTableSpec], resolved: &QualifiedTableRef) -> Option<&'a GovernedTableSpec> {
    specs.iter().find(|s| s.table.eq_ignore_ascii_case(&resolved.table) && resolved.schema.as_deref().is_none_or(|sch| s.schema.eq_ignore_ascii_case(sch)))
}

fn verify_protected_snapshots(before: &SnapshotMap, after: &SnapshotMap, auth: StewardAuthState) -> std::result::Result<(), GuardedWriteError> {
    let keys: BTreeSet<(String, String)> = before.keys().chain(after.keys()).cloned().collect();
    for k in &keys {
        let (b, a) = (before.get(k), after.get(k));
        let Some(spec) = a.or(b).map(|(s, _, _)| s) else { continue };
        let b_deny = b.map_or_else(ProtectedRowMultisetDigest::default, |(_, d, _)| *d);
        let a_deny = a.map_or_else(ProtectedRowMultisetDigest::default, |(_, d, _)| *d);
        if a_deny != b_deny { return Err(GuardedWriteError::StewardRowDenied { table: spec.display() }); }
    }
    if !auth.is_granted() {
        for k in &keys {
            let (b, a) = (before.get(k), after.get(k));
            let Some(spec) = a.or(b).map(|(s, _, _)| s) else { continue };
            let b_ask = b.map_or_else(ProtectedRowMultisetDigest::default, |(_, _, d)| *d);
            let a_ask = a.map_or_else(ProtectedRowMultisetDigest::default, |(_, _, d)| *d);
            if a_ask != b_ask { return Err(GuardedWriteError::StewardApprovalRequired { table: spec.display(), auth }); }
        }
    }
    Ok(())
}

async fn snapshot_sqlite(
    conn: &mut SqliteConnection,
    pcols: &[String],
) -> std::result::Result<(Vec<GovernedTableSpec>, SnapshotMap), GuardedWriteError> {
    let names: Vec<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
    ).fetch_all(&mut *conn).await?;
    let mut grouped = BTreeMap::new();
    for n in names {
        let q = SqlDialectKind::Sqlite.quote_ident(&n);
        let cols: Vec<String> = sqlx::query(&format!("PRAGMA table_info({q})"))
            .fetch_all(&mut *conn).await?.into_iter().filter_map(|r| r.try_get(1).ok()).collect();
        grouped.insert(("main".to_string(), n), cols);
    }
    let specs = build_governed_specs(SqlDialectKind::Sqlite, grouped, pcols);
    let mut snaps = BTreeMap::new();
    for spec in &specs {
        let (mut deny, mut ask) = (ProtectedRowMultisetDigest::default(), ProtectedRowMultisetDigest::default());
        let sql = spec.protected_rows_select_sql();
        {
            let mut st = sqlx::query(&sql).fetch(&mut *conn);
            while let Some(row) = st.try_next().await? {
                let (vals, _) = decode_sqlite_row_cells(&row).map_err(|e| GuardedWriteError::Internal(e.to_string()))?;
                ProtectedRowMultisetDigest::fold_decoded_row(&vals, &mut deny, &mut ask).map_err(|e| GuardedWriteError::Internal(e.to_string()))?;
            }
        }
        snaps.insert((spec.schema.to_lowercase(), spec.table.to_lowercase()), (spec.clone(), deny, ask));
    }
    Ok((specs, snaps))
}

async fn snapshot_postgres(
    conn: &mut PgConnection,
    pcols: &[String],
) -> std::result::Result<(Vec<GovernedTableSpec>, SnapshotMap), GuardedWriteError> {
    let rows: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT t.table_schema, c.table_name, c.column_name FROM information_schema.tables t JOIN information_schema.columns c ON t.table_schema = c.table_schema AND t.table_name = c.table_name WHERE t.table_type = 'BASE TABLE' AND t.table_schema NOT IN ('pg_catalog', 'information_schema') AND t.table_schema NOT LIKE 'pg_toast%' ORDER BY t.table_schema, c.table_name, c.ordinal_position",
    ).fetch_all(&mut *conn).await?;
    let mut grouped: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    for (s, t, c) in rows { grouped.entry((s, t)).or_default().push(c); }
    let specs = build_governed_specs(SqlDialectKind::Postgres, grouped, pcols);
    let mut snaps = BTreeMap::new();
    for spec in &specs {
        let (mut deny, mut ask) = (ProtectedRowMultisetDigest::default(), ProtectedRowMultisetDigest::default());
        let sql = spec.protected_rows_select_sql();
        {
            let mut st = sqlx::query(&sql).fetch(&mut *conn);
            while let Some(row) = st.try_next().await? {
                let (vals, _) = decode_postgres_row_cells(&row).map_err(|e| GuardedWriteError::Internal(e.to_string()))?;
                ProtectedRowMultisetDigest::fold_decoded_row(&vals, &mut deny, &mut ask).map_err(|e| GuardedWriteError::Internal(e.to_string()))?;
            }
        }
        snaps.insert((spec.schema.to_lowercase(), spec.table.to_lowercase()), (spec.clone(), deny, ask));
    }
    Ok((specs, snaps))
}

async fn snapshot_mysql(
    conn: &mut MySqlConnection,
    pcols: &[String],
) -> std::result::Result<(Vec<GovernedTableSpec>, SnapshotMap), GuardedWriteError> {
    let rows: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT t.TABLE_SCHEMA, c.TABLE_NAME, c.COLUMN_NAME FROM information_schema.tables t JOIN information_schema.columns c ON t.TABLE_SCHEMA = c.TABLE_SCHEMA AND t.TABLE_NAME = c.TABLE_NAME WHERE t.TABLE_TYPE = 'BASE TABLE' AND t.TABLE_SCHEMA NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys') ORDER BY t.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION",
    ).fetch_all(&mut *conn).await?;
    let mut grouped: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    for (s, t, c) in rows { grouped.entry((s, t)).or_default().push(c); }
    let specs = build_governed_specs(SqlDialectKind::MySql, grouped, pcols);
    let mut snaps = BTreeMap::new();
    for spec in &specs {
        let (mut deny, mut ask) = (ProtectedRowMultisetDigest::default(), ProtectedRowMultisetDigest::default());
        let sql = spec.protected_rows_select_sql();
        {
            let mut st = sqlx::query(&sql).fetch(&mut *conn);
            while let Some(row) = st.try_next().await? {
                let (vals, _) = decode_mysql_row_cells(&row).map_err(|e| GuardedWriteError::Internal(e.to_string()))?;
                ProtectedRowMultisetDigest::fold_decoded_row(&vals, &mut deny, &mut ask).map_err(|e| GuardedWriteError::Internal(e.to_string()))?;
            }
        }
        snaps.insert((spec.schema.to_lowercase(), spec.table.to_lowercase()), (spec.clone(), deny, ask));
    }
    Ok((specs, snaps))
}

pub(crate) async fn run_sqlite_write(
    conn: &mut SqliteConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<usize, GuardedWriteError> {
    let resolved = verify_resolved_target_and_scope("main", args)?;
    let before = if !args.policy_cols.is_empty() {
        let (specs, snaps) = snapshot_sqlite(conn, args.policy_cols).await?;
        if let (Some(tspec), WriteScopeProbe::SingleTableWhere { alias, where_sql }) = (find_target_spec(&specs, &resolved), args.scope_probe) {
            let pre_sql = build_steward_tier_count_sql(SqlDialectKind::Sqlite, &tspec.qref(), &tspec.policy_cols, alias.as_deref(), where_sql.as_deref());
            let (d, a): (i64, i64) = sqlx::query_as(&pre_sql).fetch_one(&mut *conn).await?;
            enforce_steward_tier_counts(d, a, &tspec.display(), args.auth)?;
        }
        Some(snaps)
    } else { None };
    let t0: i64 = sqlx::query_scalar("SELECT total_changes()").fetch_one(&mut *conn).await.unwrap_or(0);
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let t1: i64 = sqlx::query_scalar("SELECT total_changes()").fetch_one(&mut *conn).await.unwrap_or(t0);
    let affected = usize::try_from(done.rows_affected()).unwrap_or(usize::MAX).max(t1.saturating_sub(t0) as usize);
    if affected > args.max_write_rows {
        return Err(GuardedWriteError::WriteRowCapExceeded { affected, max_write_rows: args.max_write_rows });
    }
    if let Some(before_snaps) = before {
        let (_, after_snaps) = snapshot_sqlite(conn, args.policy_cols).await?;
        verify_protected_snapshots(&before_snaps, &after_snaps, args.auth)?;
    }
    if args.cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) { return Err(GuardedWriteError::QueryCancelled); }
    Ok(affected)
}

pub(crate) async fn run_postgres_write(
    conn: &mut PgConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<usize, GuardedWriteError> {
    let active_schema: String = sqlx::query_scalar("SELECT COALESCE(current_schema(), 'public')").fetch_one(&mut *conn).await?;
    let resolved = verify_resolved_target_and_scope(&active_schema, args)?;
    let before = if !args.policy_cols.is_empty() {
        let (specs, snaps) = snapshot_postgres(conn, args.policy_cols).await?;
        if let (Some(tspec), WriteScopeProbe::SingleTableWhere { alias, where_sql }) = (find_target_spec(&specs, &resolved), args.scope_probe) {
            let pre_sql = build_steward_tier_count_sql(SqlDialectKind::Postgres, &tspec.qref(), &tspec.policy_cols, alias.as_deref(), where_sql.as_deref());
            let (d, a): (i64, i64) = sqlx::query_as(&pre_sql).fetch_one(&mut *conn).await?;
            enforce_steward_tier_counts(d, a, &tspec.display(), args.auth)?;
        }
        Some(snaps)
    } else { None };
    const PG_TUP_SQL: &str = "SELECT COALESCE(SUM(n_tup_ins + n_tup_upd + n_tup_del), 0)::bigint FROM pg_stat_xact_user_tables";
    let pg0: i64 = sqlx::query_scalar(PG_TUP_SQL).fetch_one(&mut *conn).await.unwrap_or(0);
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let pg1: i64 = sqlx::query_scalar(PG_TUP_SQL).fetch_one(&mut *conn).await.unwrap_or(pg0);
    let affected = usize::try_from(done.rows_affected()).unwrap_or(usize::MAX).max(pg1.saturating_sub(pg0) as usize);
    if affected > args.max_write_rows {
        return Err(GuardedWriteError::WriteRowCapExceeded { affected, max_write_rows: args.max_write_rows });
    }
    if let Some(before_snaps) = before {
        let (_, after_snaps) = snapshot_postgres(conn, args.policy_cols).await?;
        verify_protected_snapshots(&before_snaps, &after_snaps, args.auth)?;
    }
    if args.cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) { return Err(GuardedWriteError::QueryCancelled); }
    Ok(affected)
}

pub(crate) async fn run_mysql_write(
    conn: &mut MySqlConnection,
    args: &WriteTxArgs<'_>,
) -> std::result::Result<usize, GuardedWriteError> {
    let active_schema: String = sqlx::query_scalar("SELECT COALESCE(DATABASE(), '')").fetch_one(&mut *conn).await?;
    let resolved = verify_resolved_target_and_scope(&active_schema, args)?;
    let before = if !args.policy_cols.is_empty() {
        let (specs, snaps) = snapshot_mysql(conn, args.policy_cols).await?;
        if let (Some(tspec), WriteScopeProbe::SingleTableWhere { alias, where_sql }) = (find_target_spec(&specs, &resolved), args.scope_probe) {
            let pre_sql = build_steward_tier_count_sql(SqlDialectKind::MySql, &tspec.qref(), &tspec.policy_cols, alias.as_deref(), where_sql.as_deref());
            let (d, a): (i64, i64) = sqlx::query_as(&pre_sql).fetch_one(&mut *conn).await?;
            enforce_steward_tier_counts(d, a, &tspec.display(), args.auth)?;
        }
        Some(snaps)
    } else { None };
    const MY_TUP_SQL: &str = "SELECT CAST(COALESCE(SUM(CAST(VARIABLE_VALUE AS UNSIGNED)), 0) AS SIGNED) FROM performance_schema.session_status WHERE VARIABLE_NAME IN ('Innodb_rows_inserted', 'Innodb_rows_updated', 'Innodb_rows_deleted')";
    let my0: i64 = sqlx::query_scalar(MY_TUP_SQL).fetch_one(&mut *conn).await.unwrap_or(0);
    let done = sqlx::query(args.sql).execute(&mut *conn).await?;
    let my1: i64 = sqlx::query_scalar(MY_TUP_SQL).fetch_one(&mut *conn).await.unwrap_or(my0);
    let affected = usize::try_from(done.rows_affected()).unwrap_or(usize::MAX).max(my1.saturating_sub(my0) as usize);
    if affected > args.max_write_rows {
        return Err(GuardedWriteError::WriteRowCapExceeded { affected, max_write_rows: args.max_write_rows });
    }
    if let Some(before_snaps) = before {
        let (_, after_snaps) = snapshot_mysql(conn, args.policy_cols).await?;
        verify_protected_snapshots(&before_snaps, &after_snaps, args.auth)?;
    }
    if args.cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) { return Err(GuardedWriteError::QueryCancelled); }
    Ok(affected)
}
